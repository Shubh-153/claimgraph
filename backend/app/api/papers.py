"""Paper upload and SSE job progress streaming endpoints."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Annotated
from uuid import UUID, uuid4

import redis.asyncio as aioredis
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.config import get_settings
from app.db.postgres import Job, Paper, get_session_factory
from app.db.s3 import upload_bytes
from app.worker.tasks import ingest_paper_task

router = APIRouter()

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
PDF_MAGIC_BYTES = b"%PDF-"
TERMINAL_JOB_STATUSES = {"completed", "failed"}


class UploadPaperResponse(BaseModel):
    """Response returned when a PDF upload is accepted and queued."""

    job_id: str
    arxiv_id: str
    status: str


def _sanitize_arxiv_id(raw_arxiv_id: str | None, content: bytes) -> str:
    """Resolve a safe arxiv_id or derive upload-<sha256[:12]> when omitted."""
    if raw_arxiv_id and raw_arxiv_id.strip():
        cleaned = raw_arxiv_id.strip()
        if "/" in cleaned or ".." in cleaned or not re.fullmatch(r"[A-Za-z0-9._-]+", cleaned):
            raise HTTPException(status_code=400, detail="Invalid arxiv_id format.")
        return cleaned
    digest = hashlib.sha256(content).hexdigest()[:12]
    return f"upload-{digest}"


def _job_to_event_payload(job: Job) -> dict[str, object]:
    """Serialize a Postgres Job ORM row into the SSE event payload shape."""
    return {
        "job_id": str(job.job_id),
        "arxiv_id": job.arxiv_id,
        "stage": job.stage,
        "status": job.status,
        "detail": {"error": job.error} if job.error else {},
        "timestamp": (job.updated_at or datetime.now(UTC)).isoformat(),
    }


@router.post("/papers/upload", response_model=UploadPaperResponse)
async def upload_paper(
    file: Annotated[UploadFile, File(...)],
    arxiv_id: Annotated[str | None, Form()] = None,
    title: Annotated[str | None, Form()] = None,
) -> UploadPaperResponse:
    """Validate and store a PDF, record Postgres job/paper rows, and enqueue ingestion."""
    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded PDF exceeds 25 MB maximum size.")
    if not content.startswith(PDF_MAGIC_BYTES):
        raise HTTPException(status_code=400, detail="Invalid file: expected PDF (%PDF-) header.")

    resolved_arxiv_id = _sanitize_arxiv_id(arxiv_id, content)
    resolved_title = (title or "").strip() or (
        (file.filename or resolved_arxiv_id).removesuffix(".pdf")
    )

    job_id = str(uuid4())
    s3_key = f"papers/{resolved_arxiv_id}.pdf"
    upload_bytes(s3_key, content, content_type="application/pdf")

    now = datetime.now(UTC)
    factory = get_session_factory()
    async with factory() as session:
        async with session.begin():
            paper_stmt = (
                pg_insert(Paper)
                .values(
                    arxiv_id=resolved_arxiv_id,
                    title=resolved_title,
                    authors=[],
                    s3_pdf_key=s3_key,
                    ingestion_status="queued",
                )
                .on_conflict_do_update(
                    index_elements=[Paper.arxiv_id],
                    set_={
                        "title": resolved_title,
                        "s3_pdf_key": s3_key,
                        "ingestion_status": "queued",
                    },
                )
            )
            await session.execute(paper_stmt)

            job_stmt = pg_insert(Job).values(
                job_id=UUID(job_id),
                arxiv_id=resolved_arxiv_id,
                stage="stored",
                status="queued",
                updated_at=now,
            )
            await session.execute(job_stmt)

    ingest_paper_task.delay(job_id, resolved_arxiv_id, s3_key)
    return UploadPaperResponse(job_id=job_id, arxiv_id=resolved_arxiv_id, status="queued")


@router.get("/jobs/{job_id}/events")
async def stream_job_events(job_id: str) -> StreamingResponse:
    """Emit current Postgres job state, then stream Redis pub/sub events via SSE."""
    try:
        job_uuid = UUID(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid job_id UUID.") from exc

    settings = get_settings()
    factory = get_session_factory()

    async def event_stream() -> AsyncIterator[str]:
        client = aioredis.from_url(settings.redis_url)
        pubsub = client.pubsub()
        channel = f"job:{job_id}"
        await pubsub.subscribe(channel)
        try:
            async with factory() as session:
                job = (
                    await session.execute(select(Job).where(Job.job_id == job_uuid))
                ).scalar_one_or_none()

            if job is not None:
                initial_payload = _job_to_event_payload(job)
                yield f"data: {json.dumps(initial_payload)}\n\n"
                if job.status in TERMINAL_JOB_STATUSES:
                    return

            idle_ticks = 0
            while True:
                message = await pubsub.get_message(ignore_subscribe_messages=True, timeout=0.5)
                if message and message.get("data"):
                    idle_ticks = 0
                    data = message["data"]
                    if isinstance(data, bytes):
                        data = data.decode("utf-8")
                    yield f"data: {data}\n\n"
                    try:
                        parsed = json.loads(data)
                        if parsed.get("status") in TERMINAL_JOB_STATUSES:
                            break
                    except json.JSONDecodeError:
                        pass
                else:
                    idle_ticks += 1
                    if idle_ticks >= 10:
                        idle_ticks = 0
                        async with factory() as poll_session:
                            latest = (
                                await poll_session.execute(
                                    select(Job).where(Job.job_id == job_uuid)
                                )
                            ).scalar_one_or_none()
                        if latest is not None and latest.status in TERMINAL_JOB_STATUSES:
                            yield f"data: {json.dumps(_job_to_event_payload(latest))}\n\n"
                            break
                    await asyncio.sleep(0.05)
        finally:
            await pubsub.unsubscribe(channel)
            await pubsub.aclose()
            await client.aclose()

    return StreamingResponse(event_stream(), media_type="text/event-stream")
