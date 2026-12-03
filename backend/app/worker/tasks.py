"""Celery worker tasks, 5-stage resumable ingestion, and Redis progress emitters."""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import redis
from celery import Celery
from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.config import get_settings
from app.db.neo4j import (
    GraphClaimEdgeInput,
    GraphClaimInput,
    close_neo4j_driver,
    upsert_paper_graph,
)
from app.db.postgres import ClaimRecord, Job, Paper, close_engine, get_session_factory
from app.db.s3 import download_bytes, object_exists, upload_bytes
from app.gemini.gateway import GeminiGateway
from app.ingest.chunk_embed import process_paper_extraction
from app.ingest.contradictions import classify_claims_against_corpus
from app.ingest.extract import extract_paper
from app.ingest.resolve import resolve_claims_entities

logger = logging.getLogger(__name__)

settings = get_settings()

celery_app = Celery(
    "claimgraph_worker",
    broker=settings.redis_url,
    backend=settings.redis_url,
)
celery_app.conf.update(
    broker_connection_retry_on_startup=True,
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    task_acks_late=True,
)

INGEST_STAGES = ("stored", "extracted", "resolved", "classified", "inserted")


def edges_cache_key(arxiv_id: str) -> str:
    """Return the S3/local key caching classified claim edges for stage-resume safety."""
    return f"artifacts/{arxiv_id}/edges.json"


def publish_job_event(
    job_id: str,
    stage: str,
    status: str,
    detail: dict[str, Any] | None = None,
    *,
    arxiv_id: str | None = None,
) -> dict[str, Any]:
    """Publish a structured job progress event to Redis pub/sub channel job:{job_id}."""
    event = {
        "job_id": job_id,
        "arxiv_id": arxiv_id,
        "stage": stage,
        "status": status,
        "detail": detail or {},
        "timestamp": datetime.now(UTC).isoformat(),
    }
    client = redis.Redis.from_url(get_settings().redis_url)
    try:
        client.publish(f"job:{job_id}", json.dumps(event))
    finally:
        client.close()
    return event


def determine_resume_stage_index(job: Job | None) -> int:
    """Return the 0-based index in INGEST_STAGES from which execution should resume."""
    if job is None or not job.stage or job.stage not in INGEST_STAGES:
        return 0
    idx = INGEST_STAGES.index(job.stage)
    if job.status == "failed":
        return idx
    if job.status == "completed" and job.stage == "inserted":
        return len(INGEST_STAGES)
    if job.status == "queued" and job.stage == "stored":
        return 0
    return idx + 1


async def _update_job_state(
    *,
    job_id: str,
    arxiv_id: str,
    stage: str,
    status: str,
    error: str | None = None,
) -> None:
    """Upsert jobs table progress in PostgreSQL."""
    factory = get_session_factory()
    now = datetime.now(UTC)
    async with factory() as session:
        async with session.begin():
            stmt = (
                pg_insert(Job)
                .values(
                    job_id=UUID(job_id),
                    arxiv_id=arxiv_id,
                    stage=stage,
                    status=status,
                    error=error,
                    updated_at=now,
                )
                .on_conflict_do_update(
                    index_elements=[Job.job_id],
                    set_={
                        "stage": stage,
                        "status": status,
                        "error": error,
                        "updated_at": now,
                    },
                )
            )
            await session.execute(stmt)


async def run_ingest_pipeline(
    *,
    job_id: str,
    arxiv_id: str,
    s3_key: str,
    gateway: GeminiGateway | None = None,
) -> dict[str, Any]:
    """Execute the 5-stage resumable ingestion pipeline for a single paper."""
    gw = gateway or GeminiGateway()
    factory = get_session_factory()

    async with factory() as session:
        job = (
            await session.execute(select(Job).where(Job.job_id == UUID(job_id)))
        ).scalar_one_or_none()
        paper = (
            await session.execute(select(Paper).where(Paper.arxiv_id == arxiv_id))
        ).scalar_one_or_none()

    start_idx = determine_resume_stage_index(job)
    if start_idx >= len(INGEST_STAGES):
        return {"job_id": job_id, "arxiv_id": arxiv_id, "status": "completed"}

    current_stage = INGEST_STAGES[start_idx]
    cached_edges: list[GraphClaimEdgeInput] | None = None

    try:
        # Stage 1: stored
        if start_idx <= 0:
            current_stage = "stored"
            if not object_exists(s3_key):
                raise FileNotFoundError(f"Uploaded PDF not found at {s3_key}")
            detail = {"s3_key": s3_key, "stage_status": "completed"}
            await _update_job_state(
                job_id=job_id,
                arxiv_id=arxiv_id,
                stage="stored",
                status="in_progress",
            )
            publish_job_event(job_id, "stored", "in_progress", detail, arxiv_id=arxiv_id)

        # Stage 2: extracted
        if start_idx <= 1:
            current_stage = "extracted"
            extracted_paper, _ = await extract_paper(arxiv_id, gw)
            async with factory() as session:
                extract_summary = await process_paper_extraction(
                    arxiv_id,
                    gateway=gw,
                    session=session,
                )
                if paper is not None and extracted_paper.title:
                    async with session.begin():
                        await session.execute(
                            update(Paper)
                            .where(Paper.arxiv_id == arxiv_id)
                            .values(
                                title=(
                                    extracted_paper.title
                                    if paper.title == arxiv_id or paper.title.startswith("upload-")
                                    else paper.title
                                ),
                                authors=extracted_paper.authors or paper.authors,
                            )
                        )
            detail = {**extract_summary, "stage_status": "completed"}
            await _update_job_state(
                job_id=job_id,
                arxiv_id=arxiv_id,
                stage="extracted",
                status="in_progress",
            )
            publish_job_event(job_id, "extracted", "in_progress", detail, arxiv_id=arxiv_id)

        # Stage 3: resolved
        if start_idx <= 2:
            current_stage = "resolved"
            async with factory() as session:
                paper_claims = list(
                    (
                        await session.execute(
                            select(ClaimRecord).where(ClaimRecord.arxiv_id == arxiv_id)
                        )
                    )
                    .scalars()
                    .all()
                )
                await resolve_claims_entities(paper_claims, session=session, gateway=gw)
            detail = {"claims_resolved": len(paper_claims), "stage_status": "completed"}
            await _update_job_state(
                job_id=job_id,
                arxiv_id=arxiv_id,
                stage="resolved",
                status="in_progress",
            )
            publish_job_event(job_id, "resolved", "in_progress", detail, arxiv_id=arxiv_id)

        # Stage 4: classified
        if start_idx <= 3:
            current_stage = "classified"
            async with factory() as session:
                completed_ids = set(
                    (
                        await session.execute(
                            select(Paper.arxiv_id).where(Paper.ingestion_status == "completed")
                        )
                    )
                    .scalars()
                    .all()
                )
                relevant_ids = completed_ids | {arxiv_id}
                all_claims = list(
                    (
                        await session.execute(
                            select(ClaimRecord).where(ClaimRecord.arxiv_id.in_(relevant_ids))
                        )
                    )
                    .scalars()
                    .all()
                )
                resolved_map = await resolve_claims_entities(
                    all_claims, session=session, gateway=gw
                )

            new_claim_ids = {str(c.claim_id) for c in all_claims if c.arxiv_id == arxiv_id}
            cached_edges, bucket_count, pairs_classified = await classify_claims_against_corpus(
                all_claims=all_claims,
                resolved_map=resolved_map,
                new_claim_ids=new_claim_ids,
                gateway=gw,
            )
            upload_bytes(
                edges_cache_key(arxiv_id),
                json.dumps([asdict(edge) for edge in cached_edges], indent=2).encode("utf-8"),
                content_type="application/json",
            )
            detail = {
                "buckets": bucket_count,
                "pairs_classified": pairs_classified,
                "edges_classified": len(cached_edges),
                "stage_status": "completed",
            }
            await _update_job_state(
                job_id=job_id,
                arxiv_id=arxiv_id,
                stage="classified",
                status="in_progress",
            )
            publish_job_event(job_id, "classified", "in_progress", detail, arxiv_id=arxiv_id)

        # Stage 5: inserted
        if start_idx <= 4:
            current_stage = "inserted"
            if cached_edges is None and object_exists(edges_cache_key(arxiv_id)):
                raw_edges = json.loads(download_bytes(edges_cache_key(arxiv_id)).decode("utf-8"))
                cached_edges = [GraphClaimEdgeInput(**item) for item in raw_edges]

            async with factory() as session:
                paper_row = (
                    await session.execute(select(Paper).where(Paper.arxiv_id == arxiv_id))
                ).scalar_one()
                paper_claims = list(
                    (
                        await session.execute(
                            select(ClaimRecord).where(ClaimRecord.arxiv_id == arxiv_id)
                        )
                    )
                    .scalars()
                    .all()
                )
                resolved_map = await resolve_claims_entities(
                    paper_claims, session=session, gateway=gw
                )

            graph_claims = [
                GraphClaimInput(
                    claim_id=str(c.claim_id),
                    statement=c.statement,
                    claim_type=c.claim_type,
                    conditions=c.conditions or {},
                    quantitative_value=(c.conditions or {}).get("quantitative_value"),
                    section_ref=str((c.conditions or {}).get("section_ref") or ""),
                    chunk_id=str(c.chunk_id) if c.chunk_id else None,
                    methods=resolved_map[c.claim_id].methods,
                    datasets=resolved_map[c.claim_id].datasets,
                    metrics=resolved_map[c.claim_id].metrics,
                )
                for c in paper_claims
            ]

            await upsert_paper_graph(
                arxiv_id=paper_row.arxiv_id,
                title=paper_row.title,
                year=paper_row.published_date.year if paper_row.published_date else None,
                s3_key=paper_row.s3_pdf_key or s3_key,
                claims=graph_claims,
                claim_edges=cached_edges or [],
            )

            async with factory() as session:
                async with session.begin():
                    await session.execute(
                        update(Paper)
                        .where(Paper.arxiv_id == arxiv_id)
                        .values(ingestion_status="completed")
                    )

            detail = {
                "claims_inserted": len(graph_claims),
                "edges_inserted": len(cached_edges or []),
                "stage_status": "completed",
            }
            await _update_job_state(
                job_id=job_id,
                arxiv_id=arxiv_id,
                stage="inserted",
                status="completed",
            )
            publish_job_event(job_id, "inserted", "completed", detail, arxiv_id=arxiv_id)

        return {"job_id": job_id, "arxiv_id": arxiv_id, "status": "completed"}

    except Exception as exc:
        logger.exception(
            "Ingestion job %s (%s) failed at stage %s", job_id, arxiv_id, current_stage
        )
        await _update_job_state(
            job_id=job_id,
            arxiv_id=arxiv_id,
            stage=current_stage,
            status="failed",
            error=str(exc),
        )
        publish_job_event(
            job_id,
            current_stage,
            "failed",
            {"error": str(exc)},
            arxiv_id=arxiv_id,
        )
        raise


async def _run_ingest_and_cleanup(job_id: str, arxiv_id: str, s3_key: str) -> dict[str, Any]:
    try:
        return await run_ingest_pipeline(job_id=job_id, arxiv_id=arxiv_id, s3_key=s3_key)
    finally:
        await close_neo4j_driver()
        await close_engine()


@celery_app.task(name="claimgraph.ingest_paper")
def ingest_paper_task(job_id: str, arxiv_id: str, s3_key: str) -> dict[str, Any]:
    """Run staged ingestion for an uploaded or queued arXiv paper."""
    return asyncio.run(_run_ingest_and_cleanup(job_id, arxiv_id, s3_key))
