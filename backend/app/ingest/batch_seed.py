"""Resumable batch orchestrator chaining fetch, cached extraction, resolution, and graph sync."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from typing import Any

import httpx
from sqlalchemy import select

from app.config import get_settings
from app.db.neo4j import close_neo4j_driver, get_graph_counts
from app.db.postgres import Paper, close_engine, get_session_factory
from app.db.s3 import object_exists, upload_bytes
from app.gemini.gateway import GeminiGateway
from app.ingest.arxiv_fetch import (
    ArxivPaperRecord,
    PoliteRateLimiter,
    enrich_citations_neo4j,
    fetch_arxiv_metadata_batch,
    fetch_arxiv_pdf,
    merge_paper_neo4j,
    read_seed_list,
    resolve_seed_list_path,
    upsert_paper_postgres,
)
from app.ingest.chunk_embed import process_paper_extraction
from app.ingest.contradictions import run_graph_and_contradiction_pipeline

logger = logging.getLogger(__name__)


async def _load_existing_paper_statuses(arxiv_ids: list[str]) -> dict[str, str]:
    """Fetch current ingestion_status from PostgreSQL for candidate arxiv_ids."""
    if not arxiv_ids:
        return {}
    factory = get_session_factory()
    async with factory() as session:
        stmt = select(Paper.arxiv_id, Paper.ingestion_status).where(Paper.arxiv_id.in_(arxiv_ids))
        rows = (await session.execute(stmt)).all()
    return {str(row[0]): str(row[1]) for row in rows}


async def _fetch_batch_entries(
    entries: list[ArxivPaperRecord],
    *,
    existing_statuses: dict[str, str],
    seed_ids: set[str],
    include_citations: bool,
) -> tuple[list[str], dict[str, int]]:
    """Fetch any batch papers missing PDFs or DB metadata without overwriting completed rows."""
    settings = get_settings()
    to_fetch: list[ArxivPaperRecord] = []
    for entry in entries:
        status = existing_statuses.get(entry.arxiv_id)
        s3_key = f"papers/{entry.arxiv_id}.pdf"
        has_pdf = object_exists(s3_key)
        if status in {"fetched", "extracted", "completed"} and has_pdf:
            continue
        to_fetch.append(entry)

    if not to_fetch:
        return [], {"downloaded": 0, "skipped_existing": len(entries), "citation_edges": 0}

    rate_limiter = PoliteRateLimiter(settings.arxiv_rate_limit_seconds)
    downloaded = 0
    fetched_ids: list[str] = []

    async with httpx.AsyncClient(timeout=45.0, follow_redirects=True) as client:
        metadata_map = await fetch_arxiv_metadata_batch(
            [e.arxiv_id for e in to_fetch],
            client=client,
            rate_limiter=rate_limiter,
        )
        for entry in to_fetch:
            s3_key = f"papers/{entry.arxiv_id}.pdf"
            if not object_exists(s3_key):
                pdf_bytes = await fetch_arxiv_pdf(
                    entry.arxiv_id,
                    rate_limiter=rate_limiter,
                    client=client,
                )
                upload_bytes(s3_key, pdf_bytes, content_type="application/pdf")
                downloaded += 1

            record = metadata_map.get(entry.arxiv_id) or ArxivPaperRecord(
                arxiv_id=entry.arxiv_id,
                title=entry.title,
                year=entry.year,
                topic_tag=entry.topic_tag,
            )
            if not record.title:
                record.title = entry.title
            record.topic_tag = entry.topic_tag

            prev_status = existing_statuses.get(entry.arxiv_id)
            next_status = prev_status if prev_status in {"extracted", "completed"} else "fetched"
            await upsert_paper_postgres(record, s3_key, ingestion_status=next_status)
            await merge_paper_neo4j(record, s3_key)
            existing_statuses[entry.arxiv_id] = next_status
            fetched_ids.append(entry.arxiv_id)

    citation_edges = 0
    if include_citations and fetched_ids:
        citation_edges = await enrich_citations_neo4j(
            fetched_ids,
            seed_ids=seed_ids,
            settings=settings,
        )

    return fetched_ids, {
        "downloaded": downloaded,
        "skipped_existing": len(entries) - len(to_fetch),
        "citation_edges": citation_edges,
    }


async def run_batch_seed(
    *,
    target: int = 120,
    batch_size: int = 10,
    force: bool = False,
    include_citations: bool = True,
    gateway: GeminiGateway | None = None,
) -> dict[str, Any]:
    """Process up to `target` seed papers in resumable batches across all ingestion stages."""
    all_seed_entries = read_seed_list(resolve_seed_list_path())
    seed_ids = {entry.arxiv_id for entry in all_seed_entries}
    target_entries = all_seed_entries[: max(1, target)]
    safe_batch = max(1, batch_size)

    statuses = await _load_existing_paper_statuses([e.arxiv_id for e in target_entries])
    pending_entries = [
        entry for entry in target_entries if force or statuses.get(entry.arxiv_id) != "completed"
    ]
    skipped_completed = len(target_entries) - len(pending_entries)

    if not pending_entries:
        counts = await get_graph_counts()
        return {
            "target": len(target_entries),
            "skipped_completed": skipped_completed,
            "batches_run": 0,
            "extracted": 0,
            "from_cache": 0,
            "papers_completed": 0,
            "edges_written": 0,
            "failed_arxiv_ids": [],
            "counts": counts,
        }

    gw = gateway or GeminiGateway()
    factory = get_session_factory()
    total_downloaded = 0
    total_extracted = 0
    total_from_cache = 0
    total_completed = 0
    total_edges_written = 0
    batches_run = 0
    failed_arxiv_ids: list[str] = []

    for start in range(0, len(pending_entries), safe_batch):
        batch = pending_entries[start : start + safe_batch]
        batches_run += 1
        logger.info(
            "Batch %d: processing %d seed papers (%s..%s)",
            batches_run,
            len(batch),
            batch[0].arxiv_id,
            batch[-1].arxiv_id,
        )

        _, fetch_stats = await _fetch_batch_entries(
            batch,
            existing_statuses=statuses,
            seed_ids=seed_ids,
            include_citations=include_citations,
        )
        total_downloaded += fetch_stats["downloaded"]

        for entry in batch:
            cur_status = statuses.get(entry.arxiv_id, "fetched")
            if not force and cur_status in {"extracted", "completed"}:
                continue
            async with factory() as paper_session:
                try:
                    ext_res = await process_paper_extraction(
                        entry.arxiv_id,
                        gateway=gw,
                        session=paper_session,
                        force=force,
                    )
                    statuses[entry.arxiv_id] = "extracted"
                    total_extracted += 1
                    if ext_res.get("from_cache"):
                        total_from_cache += 1
                except Exception as exc:
                    logger.error("Batch extraction failed for %s: %s", entry.arxiv_id, exc)
                    failed_arxiv_ids.append(entry.arxiv_id)

        graph_summary = await run_graph_and_contradiction_pipeline(
            limit=max(len(batch), 10),
            gateway=gw,
        )
        total_completed += int(graph_summary.get("papers_processed", 0))
        total_edges_written += int(graph_summary.get("edges_written", 0))

    final_statuses = await _load_existing_paper_statuses([e.arxiv_id for e in target_entries])
    completed_in_target = sum(1 for st in final_statuses.values() if st == "completed")
    counts = await get_graph_counts()

    return {
        "target": len(target_entries),
        "skipped_completed": skipped_completed,
        "batches_run": batches_run,
        "downloaded": total_downloaded,
        "extracted": total_extracted,
        "from_cache": total_from_cache,
        "papers_completed": total_completed,
        "completed_in_target": completed_in_target,
        "edges_written": total_edges_written,
        "failed_arxiv_ids": failed_arxiv_ids,
        "counts": counts,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resumable batch orchestrator over data/seed_list.csv.",
    )
    parser.add_argument(
        "--target",
        type=int,
        default=120,
        help="Target number of seed papers from data/seed_list.csv (default: 120).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Number of papers per resume-safe batch (default: 10).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Bypass completion & cached extraction checks and reprocess target papers.",
    )
    parser.add_argument(
        "--skip-citations",
        action="store_true",
        help="Skip Semantic Scholar citation enrichment during fetch.",
    )
    return parser


async def _async_main(args: argparse.Namespace) -> None:
    gateway = GeminiGateway()
    try:
        summary = await run_batch_seed(
            target=args.target,
            batch_size=args.batch_size,
            force=args.force,
            include_citations=not args.skip_citations,
            gateway=gateway,
        )
        print(json.dumps(summary, indent=2))
    finally:
        await close_neo4j_driver()
        await close_engine()


def main() -> None:
    """CLI entrypoint for resumable seed corpus ingestion."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _build_arg_parser().parse_args()
    asyncio.run(_async_main(args))


if __name__ == "__main__":
    main()
