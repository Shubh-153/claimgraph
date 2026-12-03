"""Integration and unit tests for /papers/upload, /jobs/{id}/events SSE, and stage resume."""

import hashlib
import json
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from app.api import papers as papers_api
from app.db.neo4j import GraphClaimEdgeInput
from app.db.postgres import ClaimRecord, Job, Paper
from app.gemini.schemas import ExtractedPaper
from app.ingest.resolve import ResolvedClaimEntities
from app.main import create_app
from app.worker.tasks import determine_resume_stage_index, run_ingest_pipeline


def _mock_session_factory(execute_results: list[object] | None = None) -> MagicMock:
    """Build an async session factory mock supporting `async with factory() as session:`."""
    results_iter = iter(execute_results or [])

    def _make_session() -> MagicMock:
        session = MagicMock()
        tx_ctx = AsyncMock()
        session.begin.return_value = tx_ctx

        async def _execute(*_args, **_kwargs):
            try:
                val = next(results_iter)
            except StopIteration:
                val = None
            res = MagicMock()
            res.scalar_one_or_none.return_value = val
            res.scalar_one.return_value = val
            scalars_mock = MagicMock()
            scalars_mock.all.return_value = val if isinstance(val, list) else []
            res.scalars.return_value = scalars_mock
            return res

        session.execute = AsyncMock(side_effect=_execute)
        session_ctx = AsyncMock()
        session_ctx.__aenter__.return_value = session
        return session_ctx

    return MagicMock(side_effect=_make_session)


def test_upload_rejects_non_pdf_and_oversized_files() -> None:
    """POST /papers/upload must return 400 on invalid magic bytes and 413 when > limit."""
    app = create_app()
    client = TestClient(app)

    bad_resp = client.post(
        "/papers/upload",
        files={"file": ("not_a_pdf.txt", b"hello world", "text/plain")},
    )
    assert bad_resp.status_code == 400

    with patch.object(papers_api, "MAX_UPLOAD_BYTES", 10):
        big_resp = client.post(
            "/papers/upload",
            files={"file": ("huge.pdf", b"%PDF-1.4 too large bytes", "application/pdf")},
        )
    assert big_resp.status_code == 413


def test_upload_stores_pdf_creates_rows_and_enqueues_task() -> None:
    """POST /papers/upload derives upload-<sha256[:12]>, writes Postgres, and queues Celery."""
    app = create_app()
    client = TestClient(app)
    pdf_bytes = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n"
    expected_id = f"upload-{hashlib.sha256(pdf_bytes).hexdigest()[:12]}"

    mock_factory = _mock_session_factory()
    with (
        patch("app.api.papers.upload_bytes") as mock_upload,
        patch("app.api.papers.get_session_factory", return_value=mock_factory),
        patch("app.api.papers.ingest_paper_task.delay") as mock_delay,
    ):
        resp = client.post(
            "/papers/upload",
            files={"file": ("draft.pdf", pdf_bytes, "application/pdf")},
            data={"title": "My Quantization Draft"},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["arxiv_id"] == expected_id
    assert body["status"] == "queued"
    UUID(body["job_id"])

    mock_upload.assert_called_once_with(
        f"papers/{expected_id}.pdf",
        pdf_bytes,
        content_type="application/pdf",
    )
    mock_delay.assert_called_once_with(
        body["job_id"],
        expected_id,
        f"papers/{expected_id}.pdf",
    )


def test_sse_events_streams_initial_job_state_and_redis_pubsub_until_completed() -> None:
    """GET /jobs/{id}/events emits Postgres job state then streams Redis frames to completion."""
    job_id = str(uuid4())
    initial_job = SimpleNamespace(
        job_id=UUID(job_id),
        arxiv_id="demo-live-test",
        stage="stored",
        status="queued",
        error=None,
        updated_at=datetime.now(UTC),
    )
    mock_factory = _mock_session_factory([initial_job])

    redis_events = [
        {
            "job_id": job_id,
            "arxiv_id": "demo-live-test",
            "stage": "extracted",
            "status": "in_progress",
        },
        {
            "job_id": job_id,
            "arxiv_id": "demo-live-test",
            "stage": "inserted",
            "status": "completed",
        },
    ]
    pubsub_messages = [{"data": json.dumps(evt).encode("utf-8")} for evt in redis_events]

    mock_pubsub = MagicMock()
    mock_pubsub.subscribe = AsyncMock()
    mock_pubsub.unsubscribe = AsyncMock()
    mock_pubsub.aclose = AsyncMock()
    mock_pubsub.get_message = AsyncMock(side_effect=pubsub_messages)

    mock_redis = MagicMock()
    mock_redis.pubsub.return_value = mock_pubsub
    mock_redis.aclose = AsyncMock()

    app = create_app()
    client = TestClient(app)

    with (
        patch("app.api.papers.get_session_factory", return_value=mock_factory),
        patch("app.api.papers.aioredis.from_url", return_value=mock_redis),
    ):
        resp = client.get(f"/jobs/{job_id}/events")

    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]

    frames = [
        json.loads(line.removeprefix("data: "))
        for line in resp.text.splitlines()
        if line.startswith("data: ")
    ]
    assert [f["stage"] for f in frames] == ["stored", "extracted", "inserted"]
    assert frames[0]["status"] == "queued"
    assert frames[-1]["status"] == "completed"


def test_determine_resume_stage_index() -> None:
    """Failed jobs resume at their failing stage; completed jobs skip all stages."""
    assert determine_resume_stage_index(None) == 0
    assert determine_resume_stage_index(SimpleNamespace(stage="stored", status="queued")) == 0
    assert determine_resume_stage_index(SimpleNamespace(stage="resolved", status="failed")) == 2
    assert determine_resume_stage_index(SimpleNamespace(stage="classified", status="failed")) == 3
    assert determine_resume_stage_index(SimpleNamespace(stage="inserted", status="completed")) == 5


async def test_run_ingest_pipeline_resumes_from_failed_stage_without_reextracting() -> None:
    """After a simulated failure at resolved, retrying resumes at resolved -> inserted."""
    job_id = str(uuid4())
    arxiv_id = "demo-resume-test"
    s3_key = f"papers/{arxiv_id}.pdf"
    claim_id = uuid4()

    job_state = Job(
        job_id=UUID(job_id),
        arxiv_id=arxiv_id,
        stage="stored",
        status="queued",
        error=None,
        updated_at=datetime.now(UTC),
    )
    paper_row = Paper(
        arxiv_id=arxiv_id,
        title=arxiv_id,
        authors=[],
        s3_pdf_key=s3_key,
        ingestion_status="queued",
    )
    claim_row = ClaimRecord(
        claim_id=claim_id,
        arxiv_id=arxiv_id,
        chunk_id=uuid4(),
        statement="AWQ preserves 4-bit accuracy",
        claim_type="empirical_result",
        conditions={"methods": ["AWQ"], "datasets": ["WikiText2"], "metrics": ["perplexity"]},
    )

    published: list[tuple[str, str]] = []

    def _fake_publish(j_id: str, stage: str, status: str, detail=None, *, arxiv_id=None):
        published.append((stage, status))
        return {"job_id": j_id, "stage": stage, "status": status}

    async def _fake_update_job(*, job_id: str, arxiv_id: str, stage: str, status: str, error=None):
        job_state.stage = stage
        job_state.status = status
        job_state.error = error

    def _make_dynamic_factory() -> MagicMock:
        def _ctx():
            session = MagicMock()
            session.begin.return_value = AsyncMock()

            async def _execute(stmt, *_a, **_k):
                res = MagicMock()
                sql_str = str(stmt)
                if "FROM jobs" in sql_str:
                    res.scalar_one_or_none.return_value = job_state
                elif "FROM papers" in sql_str:
                    res.scalar_one_or_none.return_value = paper_row
                    res.scalar_one.return_value = paper_row
                    scalars = MagicMock()
                    scalars.all.return_value = [arxiv_id]
                    res.scalars.return_value = scalars
                elif "FROM claims" in sql_str:
                    scalars = MagicMock()
                    scalars.all.return_value = [claim_row]
                    res.scalars.return_value = scalars
                return res

            session.execute = AsyncMock(side_effect=_execute)
            ctx = AsyncMock()
            ctx.__aenter__.return_value = session
            return ctx

        return MagicMock(side_effect=_ctx)

    mock_extract_paper = AsyncMock(
        return_value=(
            ExtractedPaper(
                title="AWQ", core_contribution="Salient weights", claims=[], sections=[]
            ),
            False,
        )
    )
    mock_process_extract = AsyncMock(
        return_value={"arxiv_id": arxiv_id, "from_cache": False, "chunks": 2, "claims": 1}
    )
    # Fail on first resolve call, succeed on subsequent calls
    mock_resolve = AsyncMock(
        side_effect=[
            RuntimeError("Transient embedding error"),
            {claim_id: ResolvedClaimEntities(["AWQ"], ["WikiText2"], ["perplexity"])},
            {claim_id: ResolvedClaimEntities(["AWQ"], ["WikiText2"], ["perplexity"])},
            {claim_id: ResolvedClaimEntities(["AWQ"], ["WikiText2"], ["perplexity"])},
        ]
    )
    mock_classify = AsyncMock(
        return_value=(
            [GraphClaimEdgeInput(str(claim_id), str(uuid4()), "SUPPORTS", 0.9, "Matches")],
            1,
            1,
        )
    )

    with (
        patch("app.worker.tasks.get_session_factory", new=_make_dynamic_factory),
        patch("app.worker.tasks._update_job_state", side_effect=_fake_update_job),
        patch("app.worker.tasks.publish_job_event", side_effect=_fake_publish),
        patch("app.worker.tasks.object_exists", return_value=True),
        patch("app.worker.tasks.extract_paper", new=mock_extract_paper),
        patch("app.worker.tasks.process_paper_extraction", new=mock_process_extract),
        patch("app.worker.tasks.resolve_claims_entities", new=mock_resolve),
        patch("app.worker.tasks.classify_claims_against_corpus", new=mock_classify),
        patch("app.worker.tasks.upload_bytes") as mock_upload_edges,
        patch("app.worker.tasks.upsert_paper_graph", new=AsyncMock()) as mock_neo4j,
    ):
        # Attempt 1: fails at resolved
        with pytest.raises(RuntimeError, match="Transient embedding error"):
            await run_ingest_pipeline(
                job_id=job_id, arxiv_id=arxiv_id, s3_key=s3_key, gateway=MagicMock()
            )
        assert job_state.stage == "resolved"
        assert job_state.status == "failed"
        assert published == [
            ("stored", "in_progress"),
            ("extracted", "in_progress"),
            ("resolved", "failed"),
        ]

        # Attempt 2: resumes at resolved WITHOUT re-running extract_paper
        published.clear()
        res = await run_ingest_pipeline(
            job_id=job_id, arxiv_id=arxiv_id, s3_key=s3_key, gateway=MagicMock()
        )
        assert res["status"] == "completed"
        assert job_state.stage == "inserted"
        assert job_state.status == "completed"
        assert mock_extract_paper.await_count == 1
        assert mock_process_extract.await_count == 1
        mock_upload_edges.assert_called_once()
        mock_neo4j.assert_awaited_once()
        assert published == [
            ("resolved", "in_progress"),
            ("classified", "in_progress"),
            ("inserted", "completed"),
        ]
