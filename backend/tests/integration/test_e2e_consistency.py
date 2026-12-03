"""Cross-store Postgres <-> Neo4j consistency and Nginx reverse-proxy E2E tests."""

from __future__ import annotations

import os
import socket

import httpx
import pytest
from sqlalchemy import func, select

from app.config import get_settings
from app.db.neo4j import close_neo4j_driver, run_read_query
from app.db.postgres import ClaimRecord, DocumentChunk, close_engine, get_session_factory


def ensure_host_reachable_urls() -> None:
    """Map Docker service names (postgres, neo4j, redis) to 127.0.0.1 when running on host."""
    try:
        socket.getaddrinfo("neo4j", 7687)
        return
    except OSError:
        pass

    settings = get_settings()
    if "@postgres:" in settings.database_url:
        os.environ["DATABASE_URL"] = settings.database_url.replace("@postgres:", "@127.0.0.1:")
    if "//neo4j:" in settings.neo4j_uri:
        os.environ["NEO4J_URI"] = settings.neo4j_uri.replace("//neo4j:", "//127.0.0.1:")
    if "//redis:" in settings.redis_url:
        os.environ["REDIS_URL"] = settings.redis_url.replace("//redis:", "//127.0.0.1:")
    get_settings.cache_clear()


def find_orphaned_neo4j_claims(
    neo4j_claim_ids: set[str],
    pg_grounded_claim_ids: set[str],
) -> list[str]:
    """Return sorted Neo4j claim IDs that lack a valid Postgres Claim + non-empty chunk."""
    return sorted(neo4j_claim_ids - pg_grounded_claim_ids)


def test_cross_store_consistency_validator_detects_orphans() -> None:
    """Risk R10 check must catch Neo4j Claim IDs missing from Postgres/document_chunks."""
    assert find_orphaned_neo4j_claims({"c1", "c2"}, {"c1", "c2", "c3"}) == []
    assert find_orphaned_neo4j_claims({"c1", "orphan-99"}, {"c1"}) == ["orphan-99"]


def _is_live_stack_available() -> bool:
    """Return True when the local ClaimGraph Docker stack is reachable on 127.0.0.1."""
    try:
        resp = httpx.get("http://127.0.0.1/api/health", timeout=1.5)
        return resp.status_code == 200
    except Exception:
        return False


requires_live_stack = pytest.mark.skipif(
    not _is_live_stack_available(),
    reason="Live ClaimGraph Docker stack is not running on http://127.0.0.1",
)


@requires_live_stack
async def test_live_postgres_neo4j_consistency_risk_r10() -> None:
    """Every Claim node in Neo4j must exist in PostgreSQL claims with a non-empty chunk."""
    ensure_host_reachable_urls()
    try:
        neo_rows = await run_read_query("MATCH (c:Claim) RETURN c.claim_id AS claim_id")
        neo4j_ids = {str(row["claim_id"]) for row in neo_rows if row.get("claim_id")}
        assert len(neo4j_ids) > 0, "Expected populated Claim nodes in Neo4j"

        factory = get_session_factory()
        async with factory() as session:
            stmt = (
                select(ClaimRecord.claim_id)
                .join(DocumentChunk, ClaimRecord.chunk_id == DocumentChunk.chunk_id)
                .where(func.length(func.btrim(DocumentChunk.content)) > 0)
            )
            pg_ids = {str(cid) for cid in (await session.execute(stmt)).scalars().all()}

        orphans = find_orphaned_neo4j_claims(neo4j_ids, pg_ids)
        assert orphans == [], f"Orphaned Neo4j Claim nodes detected: {orphans[:10]}"
    finally:
        await close_neo4j_driver()
        await close_engine()


@requires_live_stack
def test_live_nginx_reverse_proxy_end_to_end() -> None:
    """Exercise /api/health, /graph, /claims/{id}, /gaps, /review, /export/bibtex via Nginx."""
    base = "http://127.0.0.1/api"
    with httpx.Client(timeout=90.0) as client:
        health_resp = client.get(f"{base}/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"

        graph_resp = client.get(f"{base}/graph", params={"limit": 20})
        assert graph_resp.status_code == 200
        graph_data = graph_resp.json()
        assert len(graph_data["nodes"]) > 0
        claim_id = str(graph_data["nodes"][0]["claim_id"] or graph_data["nodes"][0]["id"])

        claim_resp = client.get(f"{base}/claims/{claim_id}")
        assert claim_resp.status_code == 200
        claim_detail = claim_resp.json()
        assert claim_detail["claim"]["statement"]
        assert claim_detail["chunk"]["content"]

        gaps_resp = client.post(f"{base}/gaps", json={"topic": "quantization", "limit": 5})
        assert gaps_resp.status_code == 200
        gaps_data = gaps_resp.json()
        assert len(gaps_data["proposals"]) >= 1
        assert "subgraph" in gaps_data

        review_resp = client.post(
            f"{base}/review",
            json={
                "abstract": (
                    "We evaluate 4-bit round-to-nearest weight quantization on WikiText2 for "
                    "LLaMA-3-8B without activation scaling or calibration datasets."
                )
            },
        )
        assert review_resp.status_code == 200
        review_data = review_resp.json()
        assert review_data["summary"]
        assert len(review_data["bibtex_entries"]) >= 1

        export_resp = client.get(f"{base}/export/bibtex")
        assert export_resp.status_code == 200
        export_data = export_resp.json()
        assert "@article{" in export_data["content"]
