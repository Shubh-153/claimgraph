"""Hybrid pgvector + tsvector lexical anchor search merged via Reciprocal Rank Fusion."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from sqlalchemy import desc, extract, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.postgres import ClaimRecord, DocumentChunk, Paper
from app.gemini.gateway import GeminiGateway


@dataclass(slots=True)
class AnchorClaim:
    """Ranked anchor claim returned by hybrid search."""

    claim_id: str
    arxiv_id: str
    chunk_id: str | None
    statement: str
    claim_type: str
    section_ref: str
    conditions: dict[str, Any] = field(default_factory=dict)
    rrf_score: float = 0.0
    chunk_content: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize anchor claim for tool outputs and traces."""
        return {
            "claim_id": self.claim_id,
            "arxiv_id": self.arxiv_id,
            "chunk_id": self.chunk_id,
            "statement": self.statement,
            "claim_type": self.claim_type,
            "section_ref": self.section_ref,
            "conditions": self.conditions,
            "rrf_score": round(self.rrf_score, 6),
        }


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    *,
    k: int = 60,
    top_n: int = 10,
) -> list[tuple[str, float]]:
    """Merge ranked ID lists using RRF score = sum(1 / (k + rank))."""
    scores: dict[str, float] = defaultdict(float)
    for items in ranked_lists:
        seen_in_list: set[str] = set()
        for rank, item_id in enumerate(items, start=1):
            if item_id in seen_in_list:
                continue
            seen_in_list.add(item_id)
            scores[item_id] += 1.0 / (k + rank)
    ordered = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
    return ordered[:top_n]


def _apply_paper_year_filters(stmt: Any, filters: dict[str, Any] | None) -> Any:
    if not filters:
        return stmt
    year_min = filters.get("year_min")
    year_max = filters.get("year_max")
    if year_min is not None or year_max is not None:
        stmt = stmt.join(Paper, Paper.arxiv_id == ClaimRecord.arxiv_id)
        if year_min is not None:
            stmt = stmt.where(extract("year", Paper.published_date) >= int(year_min))
        if year_max is not None:
            stmt = stmt.where(extract("year", Paper.published_date) <= int(year_max))
    return stmt


async def _claims_for_ranked_chunks(
    session: AsyncSession,
    ranked_chunk_ids: list[UUID],
    *,
    filters: dict[str, Any] | None = None,
) -> list[str]:
    """Map ranked chunk UUIDs to ordered ClaimRecord IDs."""
    if not ranked_chunk_ids:
        return []
    stmt = select(ClaimRecord.claim_id, ClaimRecord.chunk_id).where(
        ClaimRecord.chunk_id.in_(ranked_chunk_ids)
    )
    stmt = _apply_paper_year_filters(stmt, filters)
    rows = (await session.execute(stmt)).all()
    by_chunk: dict[UUID, list[str]] = defaultdict(list)
    for claim_id, chunk_id in rows:
        if chunk_id is not None:
            by_chunk[chunk_id].append(str(claim_id))

    ordered_claims: list[str] = []
    for chunk_id in ranked_chunk_ids:
        ordered_claims.extend(by_chunk.get(chunk_id, []))
    return ordered_claims


async def hybrid_search(
    query: str,
    *,
    session: AsyncSession,
    gateway: GeminiGateway,
    top_k: int = 10,
    candidate_limit: int = 30,
    filters: dict[str, Any] | None = None,
) -> list[AnchorClaim]:
    """Run dense pgvector (claims + chunks) and tsvector BM25 search, fused with RRF."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return []

    vectors = await gateway.embed_texts([cleaned_query])
    query_vec = vectors[0] if vectors else []

    dense_claim_ids: list[str] = []
    dense_chunk_claim_ids: list[str] = []
    if query_vec:
        dense_claims_stmt = (
            select(ClaimRecord.claim_id)
            .where(ClaimRecord.embedding.is_not(None))
            .order_by(ClaimRecord.embedding.cosine_distance(query_vec))
            .limit(candidate_limit)
        )
        dense_claims_stmt = _apply_paper_year_filters(dense_claims_stmt, filters)
        dense_claim_ids = [
            str(cid) for cid in (await session.execute(dense_claims_stmt)).scalars().all()
        ]

        dense_chunks_stmt = (
            select(DocumentChunk.chunk_id)
            .where(DocumentChunk.embedding.is_not(None))
            .order_by(DocumentChunk.embedding.cosine_distance(query_vec))
            .limit(candidate_limit)
        )
        ranked_dense_chunks = list((await session.execute(dense_chunks_stmt)).scalars().all())
        dense_chunk_claim_ids = await _claims_for_ranked_chunks(
            session, ranked_dense_chunks, filters=filters
        )

    tsq = func.plainto_tsquery("english", cleaned_query)
    lexical_stmt = (
        select(DocumentChunk.chunk_id, func.ts_rank(DocumentChunk.search_tsv, tsq).label("score"))
        .where(DocumentChunk.search_tsv.op("@@")(tsq))
        .order_by(desc("score"))
        .limit(candidate_limit)
    )
    ranked_lexical_chunks = [row[0] for row in (await session.execute(lexical_stmt)).all()]
    lexical_claim_ids = await _claims_for_ranked_chunks(
        session, ranked_lexical_chunks, filters=filters
    )

    fused = reciprocal_rank_fusion(
        [dense_claim_ids, dense_chunk_claim_ids, lexical_claim_ids],
        k=60,
        top_n=top_k,
    )
    if not fused:
        return []

    claim_uuids = [UUID(cid) for cid, _ in fused]

    fetch_stmt = (
        select(ClaimRecord, DocumentChunk.content)
        .outerjoin(DocumentChunk, ClaimRecord.chunk_id == DocumentChunk.chunk_id)
        .where(ClaimRecord.claim_id.in_(claim_uuids))
    )
    rows = (await session.execute(fetch_stmt)).all()
    row_by_id = {str(claim.claim_id): (claim, chunk_text or "") for claim, chunk_text in rows}

    anchors: list[AnchorClaim] = []
    for cid, rrf_score in fused:
        pair = row_by_id.get(cid)
        if not pair:
            continue
        claim, chunk_text = pair
        cond = claim.conditions or {}
        anchors.append(
            AnchorClaim(
                claim_id=cid,
                arxiv_id=claim.arxiv_id,
                chunk_id=str(claim.chunk_id) if claim.chunk_id else None,
                statement=claim.statement,
                claim_type=claim.claim_type,
                section_ref=str(cond.get("section_ref") or ""),
                conditions=cond,
                rrf_score=rrf_score,
                chunk_content=chunk_text,
            )
        )
    return anchors
