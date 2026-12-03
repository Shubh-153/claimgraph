"""Bucketed pairwise contradiction classification and Neo4j graph orchestration."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations, product
from typing import Any
from uuid import UUID

from sqlalchemy import select, update

from app.db.neo4j import (
    GraphClaimEdgeInput,
    GraphClaimInput,
    close_neo4j_driver,
    fetch_existing_classified_pairs,
    get_graph_counts,
    upsert_claim_edges,
    upsert_paper_graph,
)
from app.db.postgres import ClaimRecord, Paper, close_engine, get_session_factory
from app.gemini.gateway import GeminiGateway
from app.gemini.prompts.classify import build_contradiction_prompt
from app.gemini.schemas import ContradictionClassification, EdgeLabel
from app.ingest.resolve import ResolvedClaimEntities, resolve_claims_entities

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class BucketClaimItem:
    """Claim metadata needed for bucketing and pairwise contradiction classification."""

    claim_id: str
    arxiv_id: str
    statement: str
    claim_type: str
    conditions: dict[str, Any]
    methods: list[str]
    datasets: list[str]
    metrics: list[str]


def build_new_vs_existing_pairs(
    new_claim_ids: list[str],
    existing_claim_ids: list[str],
) -> list[tuple[str, str]]:
    """Generate only new x existing pairs within a shared (Method, Dataset, Metric) bucket."""
    return [
        (new_id, old_id)
        for new_id, old_id in product(new_claim_ids, existing_claim_ids)
        if new_id != old_id
    ]


def build_comparison_buckets(
    claims: list[BucketClaimItem],
    *,
    min_bucket_size: int = 2,
    max_bucket_size: int = 15,
) -> dict[tuple[str, str, str], list[BucketClaimItem]]:
    """Group claims sharing resolved (Method, Dataset, Metric) into bounded buckets."""
    raw_buckets: dict[tuple[str, str, str], list[BucketClaimItem]] = defaultdict(list)
    for claim in claims:
        if not (claim.methods and claim.datasets and claim.metrics):
            continue
        for method, dataset, metric in product(claim.methods, claim.datasets, claim.metrics):
            raw_buckets[(method, dataset, metric)].append(claim)

    filtered: dict[tuple[str, str, str], list[BucketClaimItem]] = {}
    for key, items in raw_buckets.items():
        distinct_papers = {item.arxiv_id for item in items}
        if len(items) < min_bucket_size or len(distinct_papers) < 2:
            continue
        filtered[key] = items[:max_bucket_size]
    return filtered


def generate_candidate_pairs(
    buckets: dict[tuple[str, str, str], list[BucketClaimItem]],
    *,
    new_claim_ids: set[str] | None = None,
    existing_pairs: set[tuple[str, str]] | None = None,
) -> list[tuple[BucketClaimItem, BucketClaimItem, tuple[str, str, str]]]:
    """Generate deduplicated cross-paper new x existing pairs across buckets."""
    already_done = set(existing_pairs or set())
    candidates: list[tuple[BucketClaimItem, BucketClaimItem, tuple[str, str, str]]] = []

    for bucket_key, items in buckets.items():
        for claim_a, claim_b in combinations(items, 2):
            if claim_a.arxiv_id == claim_b.arxiv_id:
                continue
            if new_claim_ids is not None and (
                claim_a.claim_id not in new_claim_ids and claim_b.claim_id not in new_claim_ids
            ):
                continue
            ordered = (
                (claim_a.claim_id, claim_b.claim_id)
                if claim_a.claim_id < claim_b.claim_id
                else (claim_b.claim_id, claim_a.claim_id)
            )
            if ordered in already_done:
                continue
            already_done.add(ordered)
            candidates.append((claim_a, claim_b, bucket_key))

    return candidates


def format_claim_summary(claim: BucketClaimItem) -> str:
    """Format a concise structured summary of a claim and its settings for classification."""
    cond = claim.conditions or {}
    settings = cond.get("settings") or {}
    quant = cond.get("quantitative_value") or "n/a"
    return (
        f"[arXiv:{claim.arxiv_id}, {cond.get('section_ref', 'n/a')}] ({claim.claim_type}) "
        f"{claim.statement}\n"
        f"Methods: {', '.join(claim.methods)} | Datasets: {', '.join(claim.datasets)} | "
        f"Metrics: {', '.join(claim.metrics)} | Value: {quant}\n"
        f"Settings: {json.dumps(settings, sort_keys=True)}"
    )


async def classify_claim_pair(
    claim_a_summary: str,
    claim_b_summary: str,
    gateway: GeminiGateway,
) -> ContradictionClassification:
    """Classify two comparable claims via GEMINI_MODEL_FAST with Risk R2 guardrails."""
    prompt = build_contradiction_prompt(claim_a_summary, claim_b_summary)
    result = await gateway.classify_fast(prompt, ContradictionClassification)
    if result.label == EdgeLabel.CONDITIONAL_NUANCE and not result.condition_delta.strip():
        result = result.model_copy(
            update={"condition_delta": result.explanation or "Experimental settings differ."}
        )
    return result


async def classify_claims_against_corpus(
    *,
    all_claims: list[ClaimRecord],
    resolved_map: dict[UUID, ResolvedClaimEntities],
    new_claim_ids: set[str],
    gateway: GeminiGateway,
) -> tuple[list[GraphClaimEdgeInput], int, int]:
    """Bucket claims by resolved entities and classify cross-paper new x existing pairs."""
    bucket_items = [
        BucketClaimItem(
            claim_id=str(c.claim_id),
            arxiv_id=c.arxiv_id,
            statement=c.statement,
            claim_type=c.claim_type,
            conditions=c.conditions or {},
            methods=resolved_map[c.claim_id].methods,
            datasets=resolved_map[c.claim_id].datasets,
            metrics=resolved_map[c.claim_id].metrics,
        )
        for c in all_claims
    ]

    buckets = build_comparison_buckets(bucket_items)
    existing_pairs = await fetch_existing_classified_pairs()
    candidate_pairs = generate_candidate_pairs(
        buckets,
        new_claim_ids=new_claim_ids,
        existing_pairs=existing_pairs,
    )

    edges_to_write: list[GraphClaimEdgeInput] = []
    for claim_a, claim_b, bucket_key in candidate_pairs:
        classification = await classify_claim_pair(
            format_claim_summary(claim_a),
            format_claim_summary(claim_b),
            gateway,
        )
        if classification.label == EdgeLabel.UNRELATED:
            continue
        edges_to_write.append(
            GraphClaimEdgeInput(
                source_claim_id=claim_a.claim_id,
                target_claim_id=claim_b.claim_id,
                label=str(classification.label),
                confidence=classification.confidence,
                explanation=classification.explanation,
                condition_delta=classification.condition_delta,
            )
        )
        logger.info(
            "Bucket %s pair (%s vs %s) -> %s",
            bucket_key,
            claim_a.arxiv_id,
            claim_b.arxiv_id,
            classification.label,
        )

    return edges_to_write, len(buckets), len(candidate_pairs)


async def run_graph_and_contradiction_pipeline(
    *,
    limit: int = 10,
    gateway: GeminiGateway | None = None,
) -> dict[str, Any]:
    """Run entity resolution, Neo4j upsert, and bucketed contradiction classification."""
    gw = gateway or GeminiGateway()
    factory = get_session_factory()

    async with factory() as session:
        paper_stmt = (
            select(Paper)
            .where(Paper.ingestion_status == "extracted")
            .order_by(Paper.created_at.asc(), Paper.arxiv_id.asc())
            .limit(limit)
        )
        target_papers = list((await session.execute(paper_stmt)).scalars().all())
        if not target_papers:
            counts = await get_graph_counts()
            return {
                "papers_processed": 0,
                "pairs_classified": 0,
                "edges_written": 0,
                "counts": counts,
            }

        target_arxiv_ids = [p.arxiv_id for p in target_papers]
        completed_ids_stmt = select(Paper.arxiv_id).where(Paper.ingestion_status == "completed")
        completed_arxiv_ids = set((await session.execute(completed_ids_stmt)).scalars().all())
        graph_arxiv_ids = set(target_arxiv_ids) | completed_arxiv_ids

        all_claims_stmt = select(ClaimRecord).where(ClaimRecord.arxiv_id.in_(graph_arxiv_ids))
        all_claims = list((await session.execute(all_claims_stmt)).scalars().all())

        resolved_map: dict[UUID, ResolvedClaimEntities] = await resolve_claims_entities(
            all_claims,
            session=session,
            gateway=gw,
        )

    claims_by_paper: dict[str, list[ClaimRecord]] = defaultdict(list)
    for claim in all_claims:
        claims_by_paper[claim.arxiv_id].append(claim)

    new_claim_ids: set[str] = set()
    for paper in target_papers:
        paper_claims = claims_by_paper.get(paper.arxiv_id, [])
        graph_claims: list[GraphClaimInput] = []
        for c in paper_claims:
            resolved = resolved_map[c.claim_id]
            cond = c.conditions or {}
            graph_claims.append(
                GraphClaimInput(
                    claim_id=str(c.claim_id),
                    statement=c.statement,
                    claim_type=c.claim_type,
                    conditions=cond,
                    quantitative_value=cond.get("quantitative_value"),
                    section_ref=str(cond.get("section_ref") or ""),
                    chunk_id=str(c.chunk_id) if c.chunk_id else None,
                    methods=resolved.methods,
                    datasets=resolved.datasets,
                    metrics=resolved.metrics,
                )
            )
            new_claim_ids.add(str(c.claim_id))

        await upsert_paper_graph(
            arxiv_id=paper.arxiv_id,
            title=paper.title,
            year=paper.published_date.year if paper.published_date else None,
            s3_key=paper.s3_pdf_key,
            claims=graph_claims,
        )

        async with factory() as status_session:
            async with status_session.begin():
                await status_session.execute(
                    update(Paper)
                    .where(Paper.arxiv_id == paper.arxiv_id)
                    .values(ingestion_status="completed")
                )

    edges_to_write, bucket_count, pairs_classified = await classify_claims_against_corpus(
        all_claims=all_claims,
        resolved_map=resolved_map,
        new_claim_ids=new_claim_ids,
        gateway=gw,
    )

    await upsert_claim_edges(edges_to_write)
    counts = await get_graph_counts()
    return {
        "papers_processed": len(target_papers),
        "buckets": bucket_count,
        "pairs_classified": pairs_classified,
        "edges_written": len(edges_to_write),
        "counts": counts,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resolve entities, upsert Neo4j graph, and classify bucketed contradictions.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Maximum number of extracted papers to process (default: 10).",
    )
    return parser


async def _async_main(args: argparse.Namespace) -> None:
    gateway = GeminiGateway()
    try:
        summary = await run_graph_and_contradiction_pipeline(limit=args.limit, gateway=gateway)
        print(json.dumps(summary, indent=2))
    finally:
        await close_neo4j_driver()
        await close_engine()


def main() -> None:
    """CLI entrypoint for Stages 4, 5, and 6."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _build_arg_parser().parse_args()
    asyncio.run(_async_main(args))


if __name__ == "__main__":
    main()
