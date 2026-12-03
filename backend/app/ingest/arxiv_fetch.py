"""Seed discovery, polite arXiv fetcher, and Semantic Scholar citation enrichment."""

from __future__ import annotations

import argparse
import asyncio
import csv
import logging
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.config import Settings, get_settings
from app.db.neo4j import close_neo4j_driver, run_read_query, run_write_query
from app.db.postgres import Paper, close_engine, get_session_factory
from app.db.s3 import object_exists, upload_bytes

logger = logging.getLogger(__name__)

ARXIV_API_URL = "https://export.arxiv.org/api/query"
SEMANTIC_SCHOLAR_PAPER_URL = "https://api.semanticscholar.org/graph/v1/paper/ARXIV:{arxiv_id}"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
PDF_MAGIC_BYTES = b"%PDF-"

SEED_DISCOVERY_QUERIES: tuple[str, ...] = (
    '(cat:cs.CL OR cat:cs.LG) AND all:"post-training quantization" '
    'AND (all:"LLM" OR all:"language model" OR all:"large language model")',
    '(cat:cs.CL OR cat:cs.LG) AND (all:"AWQ" OR all:"GPTQ" OR all:"SmoothQuant" '
    'OR all:"BitNet" OR all:"SpinQuant" OR all:"QuIP" OR all:"QuaRot")',
    '(cat:cs.CL OR cat:cs.LG) AND all:"weight quantization" '
    'AND (all:"transformer" OR all:"LLM" OR all:"language model")',
    '(cat:cs.CL OR cat:cs.LG) AND all:"quantization" '
    'AND (all:"large language model" OR all:"LLM") '
    'AND (all:"4-bit" OR all:"int4" OR all:"int8" OR all:"1-bit" OR all:"low-bit")',
    '(cat:cs.CL OR cat:cs.LG) AND all:"KV cache" AND all:"quantization"',
    '(cat:cs.CL OR cat:cs.LG) AND all:"activation quantization" '
    'AND (all:"large language model" OR all:"LLM" OR all:"transformer")',
)

RELEVANCE_QUANT_TERMS = (
    "quantiz",
    "post-training",
    "low-bit",
    "1-bit",
    "2-bit",
    "3-bit",
    "4-bit",
    "8-bit",
    "int4",
    "int8",
    "fp4",
    "fp8",
    "awq",
    "gptq",
    "smoothquant",
    "bitnet",
    "quip",
    "spinquant",
    "quarot",
    "qlora",
    "llm.int8",
    "ternary",
    "binary weight",
)

RELEVANCE_LLM_TERMS = (
    "llm",
    "large language model",
    "language model",
    "transformer",
    "kv cache",
    "gpt",
    "llama",
    "foundation model",
    "autoregressive",
)

TOPIC_TAG_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("awq", ("awq", "activation-aware weight")),
    ("gptq", ("gptq",)),
    ("smoothquant", ("smoothquant",)),
    ("bitnet", ("bitnet", "1.58-bit", "1-bit llm")),
    ("quip", ("quip#", "quip")),
    ("spinquant", ("spinquant",)),
    ("quarot", ("quarot",)),
    ("qlora", ("qlora",)),
    ("kv_cache", ("kv cache", "kv-cache")),
    ("accuracy_latency", ("latency", "throughput", "speedup", "kernel", "inference")),
    ("weight_quantization", ("weight quantization", "weight-only")),
)


@dataclass(slots=True)
class SeedEntry:
    """Single row in data/seed_list.csv."""

    arxiv_id: str
    title: str
    year: int
    topic_tag: str


@dataclass(slots=True)
class ArxivPaperRecord:
    """Normalized metadata parsed from the arXiv Atom API."""

    arxiv_id: str
    title: str
    authors: list[str] = field(default_factory=list)
    published_date: date | None = None
    year: int = 2024
    abstract: str = ""
    topic_tag: str = "ptq_llm"
    categories: list[str] = field(default_factory=list)


class PoliteRateLimiter:
    """Async rate limiter ensuring a minimum interval between consecutive requests."""

    def __init__(self, min_delay_seconds: float = 3.0) -> None:
        self.min_delay_seconds = max(0.0, min_delay_seconds)
        self._last_request_monotonic: float | None = None
        self._lock = asyncio.Lock()

    async def wait(self) -> None:
        """Sleep if needed so min_delay_seconds has elapsed since the previous request."""
        async with self._lock:
            now = time.monotonic()
            if self._last_request_monotonic is not None and self.min_delay_seconds > 0:
                elapsed = now - self._last_request_monotonic
                remaining = self.min_delay_seconds - elapsed
                if remaining > 0:
                    await asyncio.sleep(remaining)
            self._last_request_monotonic = time.monotonic()


def normalize_arxiv_id(raw_id: str) -> str:
    """Normalize an arXiv URL or ID and strip version suffixes (e.g. v1, v2)."""
    cleaned = raw_id.strip()
    cleaned = re.sub(r"^https?://arxiv\.org/(?:abs|pdf)/", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^arXiv:", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.removesuffix(".pdf").strip("/")
    cleaned = re.sub(r"v\d+$", "", cleaned, flags=re.IGNORECASE)
    return cleaned


def resolve_seed_list_path(configured_path: str | Path | None = None) -> Path:
    """Resolve data/seed_list.csv relative to repo root or Docker /app."""
    raw = Path(configured_path or get_settings().seed_list_path)
    if raw.is_absolute():
        return raw

    module_path = Path(__file__).resolve()
    for ancestor_idx in (2, 3):
        if ancestor_idx < len(module_path.parents):
            candidate_base = module_path.parents[ancestor_idx]
            if (candidate_base / "data").exists():
                return candidate_base / raw

    return Path.cwd() / raw


def _collapse_ws(value: str | None) -> str:
    return re.sub(r"\s+", " ", (value or "")).strip()


def assign_topic_tag(title: str, abstract: str) -> str:
    """Assign a focused LLM quantization topic tag from title and abstract."""
    haystack = f"{title} {abstract}".lower()
    for tag, keywords in TOPIC_TAG_RULES:
        if any(kw in haystack for kw in keywords):
            return tag
    return "ptq_llm"


def is_relevant_quantization_paper(title: str, abstract: str) -> bool:
    """Filter arXiv entries to LLM/transformer quantization literature."""
    haystack = f"{title} {abstract}".lower()
    has_quant = any(term in haystack for term in RELEVANCE_QUANT_TERMS)
    has_llm = any(term in haystack for term in RELEVANCE_LLM_TERMS)
    return has_quant and has_llm


def parse_arxiv_atom_feed(xml_text: str) -> list[ArxivPaperRecord]:
    """Parse an arXiv Atom XML response into normalized ArxivPaperRecord items."""
    root = ET.fromstring(xml_text)
    records: list[ArxivPaperRecord] = []

    for entry in root.findall("atom:entry", ATOM_NS):
        raw_id = _collapse_ws(entry.findtext("atom:id", default="", namespaces=ATOM_NS))
        arxiv_id = normalize_arxiv_id(raw_id)
        if not arxiv_id:
            continue

        title = _collapse_ws(entry.findtext("atom:title", default="", namespaces=ATOM_NS))
        abstract = _collapse_ws(entry.findtext("atom:summary", default="", namespaces=ATOM_NS))
        published_raw = _collapse_ws(
            entry.findtext("atom:published", default="", namespaces=ATOM_NS)
        )
        published_date: date | None = None
        year = 2024
        if len(published_raw) >= 10:
            try:
                published_date = date.fromisoformat(published_raw[:10])
                year = published_date.year
            except ValueError:
                pass

        authors = [
            _collapse_ws(author_el.findtext("atom:name", default="", namespaces=ATOM_NS))
            for author_el in entry.findall("atom:author", ATOM_NS)
        ]
        authors = [a for a in authors if a]

        categories = [
            cat.attrib["term"]
            for cat in entry.findall("atom:category", ATOM_NS)
            if "term" in cat.attrib
        ]

        records.append(
            ArxivPaperRecord(
                arxiv_id=arxiv_id,
                title=title,
                authors=authors,
                published_date=published_date,
                year=year,
                abstract=abstract,
                topic_tag=assign_topic_tag(title, abstract),
                categories=categories,
            )
        )

    return records


async def _request_with_backoff(
    client: httpx.AsyncClient,
    url: str,
    *,
    rate_limiter: PoliteRateLimiter,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    max_retries: int = 4,
    base_delay: float = 3.0,
) -> httpx.Response:
    """Execute a polite HTTP GET with rate limiting and exponential backoff on 429/5xx."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        await rate_limiter.wait()
        try:
            response = await client.get(url, params=params, headers=headers)
        except httpx.TransportError as exc:
            last_exc = exc
            if attempt < max_retries:
                await asyncio.sleep(base_delay * (2**attempt))
                continue
            raise

        if response.status_code == 429 or 500 <= response.status_code < 600:
            if attempt < max_retries:
                retry_after = response.headers.get("Retry-After")
                delay = (
                    float(retry_after)
                    if retry_after and retry_after.isdigit()
                    else base_delay * (2**attempt)
                )
                logger.warning(
                    "HTTP %s from %s; backing off %.1fs (attempt %d/%d)",
                    response.status_code,
                    url,
                    delay,
                    attempt + 1,
                    max_retries,
                )
                await asyncio.sleep(delay)
                continue

        response.raise_for_status()
        return response

    assert last_exc is not None
    raise last_exc


def read_seed_list(path: Path | None = None, limit: int | None = None) -> list[SeedEntry]:
    """Read seed papers from CSV, normalizing IDs and deduplicating."""
    csv_path = path or resolve_seed_list_path()
    entries: list[SeedEntry] = []
    seen: set[str] = set()

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            arxiv_id = normalize_arxiv_id(row.get("arxiv_id", ""))
            if not arxiv_id or arxiv_id in seen:
                continue
            seen.add(arxiv_id)
            title = _collapse_ws(row.get("title", ""))
            year_raw = (row.get("year") or "").strip()
            year = int(year_raw) if year_raw.isdigit() else 2024
            topic_tag = (row.get("topic_tag") or row.get("subfield") or "ptq_llm").strip()
            entries.append(
                SeedEntry(
                    arxiv_id=arxiv_id,
                    title=title,
                    year=year,
                    topic_tag=topic_tag or "ptq_llm",
                )
            )
            if limit is not None and len(entries) >= limit:
                break

    return entries


def write_seed_list(entries: list[SeedEntry], path: Path | None = None) -> Path:
    """Write seed entries to CSV with columns arxiv_id,title,year,topic_tag."""
    csv_path = path or resolve_seed_list_path()
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["arxiv_id", "title", "year", "topic_tag"],
        )
        writer.writeheader()
        for entry in entries:
            writer.writerow(
                {
                    "arxiv_id": entry.arxiv_id,
                    "title": entry.title,
                    "year": entry.year,
                    "topic_tag": entry.topic_tag,
                }
            )
    return csv_path


async def discover_seed_papers(
    *,
    target_count: int = 120,
    output_path: Path | None = None,
    delay_seconds: float | None = None,
) -> list[SeedEntry]:
    """Query export.arxiv.org for LLM quantization papers and write data/seed_list.csv."""
    settings = get_settings()
    rate_limiter = PoliteRateLimiter(
        delay_seconds if delay_seconds is not None else settings.arxiv_rate_limit_seconds
    )
    collected: dict[str, SeedEntry] = {}

    # Preserve canonical anchor papers if already listed, refreshed via arXiv id_list.
    existing_path = output_path or resolve_seed_list_path()
    anchor_ids = (
        [e.arxiv_id for e in read_seed_list(existing_path)] if existing_path.is_file() else []
    )

    async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
        if anchor_ids:
            for start in range(0, len(anchor_ids), 25):
                batch_ids = anchor_ids[start : start + 25]
                resp = await _request_with_backoff(
                    client,
                    ARXIV_API_URL,
                    rate_limiter=rate_limiter,
                    params={"id_list": ",".join(batch_ids), "max_results": len(batch_ids)},
                )
                for rec in parse_arxiv_atom_feed(resp.text):
                    if rec.arxiv_id not in collected:
                        collected[rec.arxiv_id] = SeedEntry(
                            arxiv_id=rec.arxiv_id,
                            title=rec.title,
                            year=rec.year,
                            topic_tag=rec.topic_tag,
                        )

        for query in SEED_DISCOVERY_QUERIES:
            if len(collected) >= target_count:
                break
            for page_start in (0, 100):
                if len(collected) >= target_count:
                    break
                resp = await _request_with_backoff(
                    client,
                    ARXIV_API_URL,
                    rate_limiter=rate_limiter,
                    params={
                        "search_query": query,
                        "start": page_start,
                        "max_results": 100,
                        "sortBy": "relevance",
                        "sortOrder": "descending",
                    },
                )
                records = parse_arxiv_atom_feed(resp.text)
                if not records:
                    break
                for rec in records:
                    if rec.arxiv_id in collected:
                        continue
                    if not is_relevant_quantization_paper(rec.title, rec.abstract):
                        continue
                    collected[rec.arxiv_id] = SeedEntry(
                        arxiv_id=rec.arxiv_id,
                        title=rec.title,
                        year=rec.year,
                        topic_tag=rec.topic_tag,
                    )
                    if len(collected) >= target_count:
                        break
                if len(records) < 100:
                    break

    entries = list(collected.values())[:target_count]
    write_seed_list(entries, existing_path)
    return entries


async def fetch_arxiv_metadata_batch(
    arxiv_ids: list[str],
    *,
    client: httpx.AsyncClient,
    rate_limiter: PoliteRateLimiter,
) -> dict[str, ArxivPaperRecord]:
    """Fetch Atom metadata from export.arxiv.org for batches of normalized arXiv IDs."""
    records_by_id: dict[str, ArxivPaperRecord] = {}
    for start in range(0, len(arxiv_ids), 25):
        batch = arxiv_ids[start : start + 25]
        resp = await _request_with_backoff(
            client,
            ARXIV_API_URL,
            rate_limiter=rate_limiter,
            params={"id_list": ",".join(batch), "max_results": len(batch)},
        )
        for rec in parse_arxiv_atom_feed(resp.text):
            records_by_id[rec.arxiv_id] = rec
    return records_by_id


def validate_pdf_bytes(content: bytes, arxiv_id: str) -> None:
    """Verify downloaded payload starts with PDF magic bytes (%PDF-)."""
    if not content.startswith(PDF_MAGIC_BYTES):
        raise ValueError(f"Downloaded payload for {arxiv_id} is not a valid PDF.")


async def fetch_arxiv_pdf(
    arxiv_id: str,
    *,
    delay_seconds: float = 3.0,
    timeout_seconds: float = 45.0,
    rate_limiter: PoliteRateLimiter | None = None,
    client: httpx.AsyncClient | None = None,
) -> bytes:
    """Download a single arXiv PDF with polite rate limiting, backoff, and magic-byte check."""
    normalized = normalize_arxiv_id(arxiv_id)
    limiter = rate_limiter or PoliteRateLimiter(delay_seconds)
    url = f"https://arxiv.org/pdf/{normalized}.pdf"

    if client is not None:
        resp = await _request_with_backoff(client, url, rate_limiter=limiter)
        validate_pdf_bytes(resp.content, normalized)
        return resp.content

    async with httpx.AsyncClient(timeout=timeout_seconds, follow_redirects=True) as owned_client:
        resp = await _request_with_backoff(owned_client, url, rate_limiter=limiter)
        validate_pdf_bytes(resp.content, normalized)
        return resp.content


async def upsert_paper_postgres(
    paper: ArxivPaperRecord,
    s3_key: str,
    *,
    ingestion_status: str = "fetched",
) -> None:
    """Upsert paper metadata into the PostgreSQL papers table."""
    factory = get_session_factory()
    async with factory() as session:
        stmt = (
            pg_insert(Paper)
            .values(
                arxiv_id=paper.arxiv_id,
                title=paper.title,
                authors=paper.authors,
                published_date=paper.published_date,
                abstract=paper.abstract,
                s3_pdf_key=s3_key,
                ingestion_status=ingestion_status,
            )
            .on_conflict_do_update(
                index_elements=[Paper.arxiv_id],
                set_={
                    "title": paper.title,
                    "authors": paper.authors,
                    "published_date": paper.published_date,
                    "abstract": paper.abstract,
                    "s3_pdf_key": s3_key,
                    "ingestion_status": ingestion_status,
                },
            )
        )
        await session.execute(stmt)
        await session.commit()


async def merge_paper_neo4j(paper: ArxivPaperRecord, s3_key: str) -> None:
    """Idempotently MERGE a (:Paper) node into Neo4j."""
    cypher = """
    MERGE (p:Paper {arxiv_id: $arxiv_id})
    SET p.title = $title,
        p.year = $year,
        p.s3_key = $s3_key,
        p.arxiv_url = $arxiv_url,
        p.topic_tag = $topic_tag
    """
    await run_write_query(
        cypher,
        {
            "arxiv_id": paper.arxiv_id,
            "title": paper.title,
            "year": paper.year,
            "s3_key": s3_key,
            "arxiv_url": f"https://arxiv.org/abs/{paper.arxiv_id}",
            "topic_tag": paper.topic_tag,
        },
    )


def extract_semantic_scholar_links(
    payload: dict[str, Any],
    *,
    allowed_ids: set[str],
    self_arxiv_id: str,
) -> tuple[list[str], list[str]]:
    """Extract normalized ArXiv reference and citation IDs matching allowed_ids."""
    references: list[str] = []
    citations: list[str] = []

    for ref in payload.get("references") or []:
        ext = ref.get("externalIds") or {}
        raw_ref_id = ext.get("ArXiv")
        if raw_ref_id:
            norm = normalize_arxiv_id(str(raw_ref_id))
            if norm and norm != self_arxiv_id and norm in allowed_ids:
                references.append(norm)

    for cit in payload.get("citations") or []:
        ext = cit.get("externalIds") or {}
        raw_cit_id = ext.get("ArXiv")
        if raw_cit_id:
            norm = normalize_arxiv_id(str(raw_cit_id))
            if norm and norm != self_arxiv_id and norm in allowed_ids:
                citations.append(norm)

    return sorted(set(references)), sorted(set(citations))


async def fetch_semantic_scholar_payload(
    arxiv_id: str,
    *,
    client: httpx.AsyncClient,
    rate_limiter: PoliteRateLimiter,
    api_key: str = "",
) -> dict[str, Any] | None:
    """Fetch references and citations from Semantic Scholar, returning None on 404/429."""
    url = SEMANTIC_SCHOLAR_PAPER_URL.format(arxiv_id=arxiv_id)
    headers = {"x-api-key": api_key} if api_key else None
    try:
        resp = await _request_with_backoff(
            client,
            url,
            rate_limiter=rate_limiter,
            params={"fields": "references.externalIds,citations.externalIds"},
            headers=headers,
            max_retries=2,
            base_delay=2.0,
        )
        return dict(resp.json())
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code in {404, 429}:
            logger.info(
                "Semantic Scholar skipped for %s (HTTP %s)", arxiv_id, exc.response.status_code
            )
            return None
        logger.warning("Semantic Scholar HTTP error for %s: %s", arxiv_id, exc)
        return None
    except httpx.HTTPError as exc:
        logger.warning("Semantic Scholar transport error for %s: %s", arxiv_id, exc)
        return None


async def enrich_citations_neo4j(
    target_arxiv_ids: list[str],
    seed_ids: set[str],
    *,
    settings: Settings | None = None,
) -> int:
    """Enrich (:Paper)-[:CITES]->(:Paper) edges in Neo4j using Semantic Scholar."""
    cfg = settings or get_settings()
    existing_rows = await run_read_query("MATCH (p:Paper) RETURN p.arxiv_id AS arxiv_id")
    existing_neo4j_ids = {row["arxiv_id"] for row in existing_rows if row.get("arxiv_id")}
    allowed_ids = seed_ids | existing_neo4j_ids

    s2_delay = 0.25 if cfg.semantic_scholar_api_key else 1.1
    s2_limiter = PoliteRateLimiter(s2_delay)
    merged_edges = 0

    edge_cypher = """
    MATCH (src:Paper {arxiv_id: $src_id}), (dst:Paper {arxiv_id: $dst_id})
    MERGE (src)-[:CITES]->(dst)
    """

    async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
        for arxiv_id in target_arxiv_ids:
            payload = await fetch_semantic_scholar_payload(
                arxiv_id,
                client=client,
                rate_limiter=s2_limiter,
                api_key=cfg.semantic_scholar_api_key,
            )
            if not payload:
                continue
            refs, cits = extract_semantic_scholar_links(
                payload,
                allowed_ids=allowed_ids,
                self_arxiv_id=arxiv_id,
            )
            for ref_id in refs:
                if ref_id in existing_neo4j_ids:
                    await run_write_query(edge_cypher, {"src_id": arxiv_id, "dst_id": ref_id})
                    merged_edges += 1
            for cit_id in cits:
                if cit_id in existing_neo4j_ids:
                    await run_write_query(edge_cypher, {"src_id": cit_id, "dst_id": arxiv_id})
                    merged_edges += 1

    return merged_edges


async def ingest_seed_corpus(
    *,
    limit: int = 120,
    seed_path: Path | None = None,
    include_citations: bool = True,
) -> dict[str, int]:
    """Fetch PDFs and metadata for up to `limit` seed papers into S3, Postgres, and Neo4j."""
    settings = get_settings()
    resolved_path = seed_path or resolve_seed_list_path()
    all_seed_entries = read_seed_list(resolved_path)
    seed_ids = {entry.arxiv_id for entry in all_seed_entries}
    entries = all_seed_entries[:limit]

    rate_limiter = PoliteRateLimiter(settings.arxiv_rate_limit_seconds)
    downloaded_count = 0
    skipped_count = 0
    fetched_ids: list[str] = []

    async with httpx.AsyncClient(timeout=45.0, follow_redirects=True) as client:
        metadata_map = await fetch_arxiv_metadata_batch(
            [e.arxiv_id for e in entries],
            client=client,
            rate_limiter=rate_limiter,
        )

        for entry in entries:
            s3_key = f"papers/{entry.arxiv_id}.pdf"
            if object_exists(s3_key):
                skipped_count += 1
            else:
                pdf_bytes = await fetch_arxiv_pdf(
                    entry.arxiv_id,
                    rate_limiter=rate_limiter,
                    client=client,
                )
                upload_bytes(s3_key, pdf_bytes, content_type="application/pdf")
                downloaded_count += 1

            record = metadata_map.get(entry.arxiv_id) or ArxivPaperRecord(
                arxiv_id=entry.arxiv_id,
                title=entry.title,
                year=entry.year,
                topic_tag=entry.topic_tag,
            )
            if not record.title:
                record.title = entry.title
            record.topic_tag = entry.topic_tag

            await upsert_paper_postgres(record, s3_key, ingestion_status="fetched")
            await merge_paper_neo4j(record, s3_key)
            fetched_ids.append(entry.arxiv_id)

    citation_edges = 0
    if include_citations and fetched_ids:
        citation_edges = await enrich_citations_neo4j(
            fetched_ids,
            seed_ids=seed_ids,
            settings=settings,
        )

    return {
        "processed": len(fetched_ids),
        "downloaded": downloaded_count,
        "skipped": skipped_count,
        "citation_edges": citation_edges,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Discover and fetch the ClaimGraph LLM quantization seed corpus.",
    )
    parser.add_argument(
        "--discover-seed",
        action="store_true",
        help="Query export.arxiv.org and populate data/seed_list.csv.",
    )
    parser.add_argument(
        "--target",
        type=int,
        default=120,
        help="Target number of papers for --discover-seed (default: 120).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=120,
        help="Maximum seed papers to fetch and store (default: 120).",
    )
    parser.add_argument(
        "--skip-citations",
        action="store_true",
        help="Skip Semantic Scholar citation enrichment.",
    )
    return parser


async def _async_main(args: argparse.Namespace) -> None:
    try:
        if args.discover_seed:
            entries = await discover_seed_papers(target_count=args.target)
            print(f"Discovered and wrote {len(entries)} papers to {resolve_seed_list_path()}")
            return

        summary = await ingest_seed_corpus(
            limit=args.limit,
            include_citations=not args.skip_citations,
        )
        print(
            f"Ingested {summary['processed']} papers "
            f"(downloaded={summary['downloaded']}, skipped={summary['skipped']}, "
            f"citation_edges={summary['citation_edges']})"
        )
    finally:
        await close_neo4j_driver()
        await close_engine()


def main() -> None:
    """CLI entrypoint for seed discovery and polite ingestion."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _build_arg_parser().parse_args()
    asyncio.run(_async_main(args))


if __name__ == "__main__":
    main()
