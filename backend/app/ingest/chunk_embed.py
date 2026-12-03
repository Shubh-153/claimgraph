"""Deterministic section chunking, 768-dim embedding, and transactional pgvector upsert."""

from __future__ import annotations

import argparse
import asyncio
import logging
import re
import uuid
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from sqlalchemy import delete, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.postgres import (
    ClaimRecord,
    DocumentChunk,
    Paper,
    close_engine,
    get_session_factory,
)
from app.gemini.gateway import GeminiGateway
from app.gemini.schemas import ExtractedClaim, ExtractedPaper
from app.ingest.extract import extract_paper

logger = logging.getLogger(__name__)

CLAIMGRAPH_UUID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_DNS, "claimgraph.ai")
MAX_SECTION_REF_LEN = 64


@dataclass(slots=True)
class PreparedChunk:
    """Deterministic chunk ready for embedding and document_chunks insertion."""

    chunk_id: UUID
    arxiv_id: str
    section_ref: str
    content: str


@dataclass(slots=True)
class PreparedClaim:
    """Deterministic claim linked to a PreparedChunk and ready for claims insertion."""

    claim_id: UUID
    arxiv_id: str
    chunk_id: UUID
    statement: str
    claim_type: str
    conditions: dict[str, Any]


def make_chunk_id(arxiv_id: str, chunk_index: int, section_ref: str) -> UUID:
    """Derive a deterministic UUID5 for a document chunk."""
    return uuid.uuid5(
        CLAIMGRAPH_UUID_NAMESPACE,
        f"chunk:{arxiv_id}:{chunk_index}:{section_ref}",
    )


def make_claim_id(arxiv_id: str, claim_index: int, section_ref: str, statement: str) -> UUID:
    """Derive a deterministic UUID5 for an extracted claim."""
    return uuid.uuid5(
        CLAIMGRAPH_UUID_NAMESPACE,
        f"claim:{arxiv_id}:{claim_index}:{section_ref}:{statement}",
    )


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _normalize_section_key(section_ref: str) -> str:
    cleaned = section_ref.strip().lower()
    cleaned = re.sub(r"\bsec(?:tion)?\.?\s*", "section ", cleaned)
    return _normalize_ws(cleaned)


def _split_section_text(content: str, max_chars: int = 2400) -> list[str]:
    """Split long section prose on paragraph boundaries without cutting mid-sentence."""
    text = content.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paragraphs) <= 1:
        paragraphs = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for part in paragraphs:
        added_len = len(part) + (2 if current else 0)
        if current and current_len + added_len > max_chars:
            chunks.append("\n\n".join(current))
            current = [part]
            current_len = len(part)
        else:
            current.append(part)
            current_len += added_len

    if current:
        chunks.append("\n\n".join(current))
    return chunks


def build_claim_conditions_payload(claim: ExtractedClaim) -> dict[str, Any]:
    """Build structured JSONB payload containing entities, values, and experimental settings."""
    return {
        "methods": list(claim.methods),
        "datasets": list(claim.datasets),
        "metrics": list(claim.metrics),
        "quantitative_value": claim.quantitative_value,
        "section_ref": claim.section_ref,
        "verbatim_span": claim.verbatim_span,
        "settings": claim.conditions.model_dump(exclude_none=True),
    }


def _find_matching_chunk_index(
    draft_chunks: list[tuple[str, str]],
    claim: ExtractedClaim,
) -> int | None:
    """Locate the chunk containing or matching the claim's verbatim_span and section_ref."""
    span = claim.verbatim_span.strip()
    span_lower = span.lower()
    span_norm = _normalize_ws(span_lower)
    claim_sec_key = _normalize_section_key(claim.section_ref)

    # 1. Exact or normalized substring match, preferring matching section_ref.
    for prefer_same_section in (True, False):
        for idx, (sec_ref, content) in enumerate(draft_chunks):
            if prefer_same_section and _normalize_section_key(sec_ref) != claim_sec_key:
                continue
            content_lower = content.lower()
            if span_lower in content_lower or span_norm in _normalize_ws(content_lower):
                return idx

    # 2. Match by normalized section_ref.
    for idx, (sec_ref, _content) in enumerate(draft_chunks):
        if _normalize_section_key(sec_ref) == claim_sec_key:
            return idx

    return None


def prepare_chunks_and_claims(
    arxiv_id: str,
    paper: ExtractedPaper,
    *,
    max_chunk_chars: int = 2400,
) -> tuple[list[PreparedChunk], list[PreparedClaim]]:
    """Chunk extracted sections deterministically and link every claim to a preserved span."""
    draft_chunks: list[tuple[str, str]] = []
    for section in paper.sections:
        for piece in _split_section_text(section.content, max_chars=max_chunk_chars):
            draft_chunks.append((section.section_ref, piece))

    if not draft_chunks and paper.core_contribution.strip():
        draft_chunks.append(("Abstract", paper.core_contribution.strip()))

    claim_chunk_indices: list[int] = []
    for claim in paper.claims:
        matched_idx = _find_matching_chunk_index(draft_chunks, claim)
        if matched_idx is None:
            draft_chunks.append((claim.section_ref, claim.verbatim_span))
            matched_idx = len(draft_chunks) - 1
        else:
            sec_ref, content = draft_chunks[matched_idx]
            if claim.verbatim_span not in content:
                draft_chunks[matched_idx] = (sec_ref, f"{content}\n\n{claim.verbatim_span}")
        claim_chunk_indices.append(matched_idx)

    prepared_chunks = [
        PreparedChunk(
            chunk_id=make_chunk_id(arxiv_id, idx, sec_ref),
            arxiv_id=arxiv_id,
            section_ref=sec_ref[:MAX_SECTION_REF_LEN],
            content=content,
        )
        for idx, (sec_ref, content) in enumerate(draft_chunks)
    ]

    prepared_claims = [
        PreparedClaim(
            claim_id=make_claim_id(arxiv_id, idx, claim.section_ref, claim.statement),
            arxiv_id=arxiv_id,
            chunk_id=prepared_chunks[claim_chunk_indices[idx]].chunk_id,
            statement=claim.statement,
            claim_type=str(claim.claim_type),
            conditions=build_claim_conditions_payload(claim),
        )
        for idx, claim in enumerate(paper.claims)
    ]

    return prepared_chunks, prepared_claims


async def embed_batch(texts: list[str], gateway: GeminiGateway) -> list[list[float]]:
    """Embed a list of text chunks or claim statements into 768-dim vectors."""
    return await gateway.embed_texts(texts)


async def upsert_paper_chunks_and_claims(
    session: AsyncSession,
    *,
    arxiv_id: str,
    chunks: list[PreparedChunk],
    chunk_embeddings: list[list[float]],
    claims: list[PreparedClaim],
    claim_embeddings: list[list[float]],
) -> None:
    """Persist chunks, claims, and paper status='extracted' in one Postgres transaction."""
    if len(chunks) != len(chunk_embeddings):
        raise ValueError("chunk_embeddings length must match chunks length.")
    if len(claims) != len(claim_embeddings):
        raise ValueError("claim_embeddings length must match claims length.")

    async with session.begin():
        await session.execute(delete(ClaimRecord).where(ClaimRecord.arxiv_id == arxiv_id))
        await session.execute(delete(DocumentChunk).where(DocumentChunk.arxiv_id == arxiv_id))

        if chunks:
            chunk_rows = [
                {
                    "chunk_id": chunk.chunk_id,
                    "arxiv_id": chunk.arxiv_id,
                    "section_ref": chunk.section_ref,
                    "content": chunk.content,
                    "embedding": emb,
                }
                for chunk, emb in zip(chunks, chunk_embeddings, strict=True)
            ]
            await session.execute(pg_insert(DocumentChunk).values(chunk_rows))

        if claims:
            claim_rows = [
                {
                    "claim_id": claim.claim_id,
                    "arxiv_id": claim.arxiv_id,
                    "chunk_id": claim.chunk_id,
                    "statement": claim.statement,
                    "claim_type": claim.claim_type,
                    "conditions": claim.conditions,
                    "embedding": emb,
                }
                for claim, emb in zip(claims, claim_embeddings, strict=True)
            ]
            await session.execute(pg_insert(ClaimRecord).values(claim_rows))

        await session.execute(
            update(Paper).where(Paper.arxiv_id == arxiv_id).values(ingestion_status="extracted")
        )


async def process_paper_extraction(
    arxiv_id: str,
    *,
    gateway: GeminiGateway,
    session: AsyncSession,
    force: bool = False,
) -> dict[str, Any]:
    """Run Stage 2 (cached extract) + Stage 3 (chunk, embed, upsert) for one paper."""
    paper, from_cache = await extract_paper(arxiv_id, gateway, force=force)
    chunks, claims = prepare_chunks_and_claims(arxiv_id, paper)

    all_texts = [c.content for c in chunks] + [cl.statement for cl in claims]
    all_embeddings = await gateway.embed_texts(all_texts) if all_texts else []
    chunk_embeddings = all_embeddings[: len(chunks)]
    claim_embeddings = all_embeddings[len(chunks) :]

    await upsert_paper_chunks_and_claims(
        session,
        arxiv_id=arxiv_id,
        chunks=chunks,
        chunk_embeddings=chunk_embeddings,
        claims=claims,
        claim_embeddings=claim_embeddings,
    )

    return {
        "arxiv_id": arxiv_id,
        "from_cache": from_cache,
        "chunks": len(chunks),
        "claims": len(claims),
    }


async def process_fetched_papers(
    *,
    limit: int = 10,
    force: bool = False,
    gateway: GeminiGateway | None = None,
) -> list[dict[str, Any]]:
    """Select papers from Postgres (fetched, or extracted if force=True) and index them."""
    gw = gateway or GeminiGateway()
    factory = get_session_factory()
    target_statuses = ["fetched", "extracted"] if force else ["fetched"]

    async with factory() as query_session:
        stmt = (
            select(Paper.arxiv_id)
            .where(Paper.ingestion_status.in_(target_statuses))
            .order_by(Paper.created_at.asc(), Paper.arxiv_id.asc())
            .limit(limit)
        )
        arxiv_ids = list((await query_session.execute(stmt)).scalars().all())

    results: list[dict[str, Any]] = []
    failed_ids: list[str] = []
    for arxiv_id in arxiv_ids:
        async with factory() as paper_session:
            try:
                result = await process_paper_extraction(
                    arxiv_id,
                    gateway=gw,
                    session=paper_session,
                    force=force,
                )
            except Exception as exc:
                failed_ids.append(arxiv_id)
                logger.error("Failed to extract/index %s: %s", arxiv_id, exc)
                continue
            results.append(result)
            logger.info(
                "Indexed %s (cached=%s, chunks=%d, claims=%d)",
                arxiv_id,
                result["from_cache"],
                result["chunks"],
                result["claims"],
            )

    if failed_ids:
        logger.warning("Completed with %d failed paper(s): %s", len(failed_ids), failed_ids)

    return results


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract claims from fetched PDFs and index chunks/claims into pgvector.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Maximum number of fetched papers to process (default: 10).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore cached artifacts/<arxiv_id>/extracted.json and re-run extraction.",
    )
    return parser


async def _async_main(args: argparse.Namespace) -> None:
    gateway = GeminiGateway()
    try:
        results = await process_fetched_papers(
            limit=args.limit,
            force=args.force,
            gateway=gateway,
        )
        total_chunks = sum(r["chunks"] for r in results)
        total_claims = sum(r["claims"] for r in results)
        cache_hits = sum(1 for r in results if r["from_cache"])
        print(
            f"Processed {len(results)} papers "
            f"(cache_hits={cache_hits}, chunks={total_chunks}, claims={total_claims}, "
            f"telemetry={gateway.trace_collector.summary()})"
        )
    finally:
        await close_engine()


def main() -> None:
    """CLI entrypoint for Stage 2 + Stage 3 extraction and pgvector indexing."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _build_arg_parser().parse_args()
    asyncio.run(_async_main(args))


if __name__ == "__main__":
    main()
