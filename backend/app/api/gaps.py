"""Structural-hole thesis gap finder and Markdown/BibTeX export endpoints."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.postgres import ClaimRecord, DocumentChunk, Paper, get_session_factory
from app.db.s3 import create_presigned_url, upload_bytes
from app.gaps.structural_holes import (
    find_high_conflict_clusters,
    find_unexplored_combinations,
    generate_thesis_gaps,
)
from app.gemini.gateway import GeminiGateway

router = APIRouter()


class GapRequest(BaseModel):
    """Filter options for structural-hole thesis gap discovery."""

    topic: str | None = None
    method: str | None = None
    dataset: str | None = None
    limit: int = Field(default=8, ge=1, le=20)


class ExportRequest(BaseModel):
    """Optional filter options for POST /export/{kind}."""

    arxiv_ids: list[str] | None = None
    topic: str | None = None
    method: str | None = None
    dataset: str | None = None


def sanitize_bibtex_key(arxiv_id: str) -> str:
    """Create a LaTeX/BibTeX-safe citation key from an arXiv or upload ID."""
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", arxiv_id.strip()).strip("_")
    return f"claimgraph_{cleaned or 'paper'}"


def _format_authors(authors: Any) -> str:
    """Normalize stored JSONB authors metadata into a BibTeX author string."""
    if not isinstance(authors, list) or not authors:
        return "Unknown Authors"
    names: list[str] = []
    for entry in authors:
        if isinstance(entry, str) and entry.strip():
            names.append(entry.strip())
        elif isinstance(entry, dict):
            name = str(entry.get("name") or entry.get("author") or "").strip()
            if name:
                names.append(name)
    return " and ".join(names) if names else "Unknown Authors"


def _escape_bibtex(value: str) -> str:
    """Escape braces minimally while preserving clean LaTeX readability."""
    return value.replace("{", "").replace("}", "").replace("\n", " ").strip()


def format_paper_bibtex(paper: Paper) -> str:
    """Render a PostgreSQL Paper row as a ready-to-compile @article BibTeX entry."""
    key = sanitize_bibtex_key(paper.arxiv_id)
    year = (
        str(paper.published_date.year)
        if paper.published_date is not None
        else str(paper.created_at.year if paper.created_at else datetime.now(UTC).year)
    )
    title = _escape_bibtex(paper.title)
    author = _escape_bibtex(_format_authors(paper.authors))
    is_arxiv = not paper.arxiv_id.startswith("upload-")

    lines = [
        f"@article{{{key},",
        f"  title = {{{title}}},",
        f"  author = {{{author}}},",
        f"  year = {{{year}}},",
    ]
    if is_arxiv:
        lines.extend(
            [
                f"  eprint = {{{paper.arxiv_id}}},",
                "  archivePrefix = {arXiv},",
                f"  journal = {{arXiv preprint arXiv:{paper.arxiv_id}}},",
            ]
        )
    else:
        lines.append(f"  note = {{ClaimGraph Document ID: {paper.arxiv_id}}},")
    lines.append("}")
    return "\n".join(lines)


async def load_papers_metadata(
    session: AsyncSession,
    arxiv_ids: list[str] | None = None,
) -> list[Paper]:
    """Load Paper rows filtered by arxiv_ids or defaulting to completed corpus papers."""
    if arxiv_ids:
        cleaned = [aid.strip() for aid in arxiv_ids if aid and aid.strip()]
        if not cleaned:
            return []
        stmt = (
            select(Paper)
            .where(Paper.arxiv_id.in_(cleaned))
            .order_by(Paper.created_at.desc(), Paper.arxiv_id)
        )
        return list((await session.execute(stmt)).scalars().all())

    completed_stmt = (
        select(Paper)
        .where(Paper.ingestion_status == "completed")
        .order_by(Paper.created_at.desc(), Paper.arxiv_id)
    )
    completed = list((await session.execute(completed_stmt)).scalars().all())
    if completed:
        return completed

    fallback_stmt = (
        select(Paper)
        .join(ClaimRecord, ClaimRecord.arxiv_id == Paper.arxiv_id)
        .distinct()
        .order_by(Paper.created_at.desc(), Paper.arxiv_id)
    )
    return list((await session.execute(fallback_stmt)).scalars().all())


def build_bibtex_export(papers: list[Paper]) -> str:
    """Combine formatted BibTeX entries for exported papers."""
    if not papers:
        return "% No completed papers available in ClaimGraph for BibTeX export.\n"
    header = (
        f"% ClaimGraph BibTeX Export ({len(papers)} papers)\n"
        f"% Generated at {datetime.now(UTC).isoformat()}\n\n"
    )
    return header + "\n\n".join(format_paper_bibtex(paper) for paper in papers) + "\n"


def build_markdown_export(
    papers: list[Paper],
    claims_with_sections: list[tuple[ClaimRecord, str | None]],
    holes: list[dict[str, Any]],
    clusters: list[dict[str, Any]],
) -> str:
    """Build a structured Markdown research briefing from grounded claims and gaps."""
    lines = [
        "# ClaimGraph Literature Briefing & Structural Gaps",
        "",
        f"Generated: {datetime.now(UTC).isoformat()}",
        f"Papers Covered: {len(papers)} | Claims Grounded: {len(claims_with_sections)}",
        "",
        "## 1. Structural Holes (Unexplored Method x Dataset Combinations)",
        "",
    ]
    if holes:
        for hole in holes:
            metrics = ", ".join(hole.get("known_metrics") or []) or "N/A"
            lines.append(
                f"- **{hole['method']} x {hole['dataset']}** "
                f"(centrality={hole.get('centrality_score', 0)}, metrics: {metrics})"
            )
    else:
        lines.append("- No unexplored Method x Dataset pairs matched the current filter.")

    lines.extend(["", "## 2. High-Conflict & Limitation Clusters", ""])
    if clusters:
        for cluster in clusters:
            lines.append(
                f"- **{cluster['method']} on {cluster['dataset']}**: "
                f"{cluster.get('contradiction_count', 0)} contradictions, "
                f"{cluster.get('limitation_count', 0)} limitations"
            )
    else:
        lines.append("- No contradiction or limitation clusters matched the current filter.")

    lines.extend(["", "## 3. Grounded Claims by Paper", ""])
    claims_by_paper: dict[str, list[tuple[ClaimRecord, str | None]]] = {}
    for claim, sec_ref in claims_with_sections:
        claims_by_paper.setdefault(claim.arxiv_id, []).append((claim, sec_ref))

    for paper in papers:
        year = paper.published_date.year if paper.published_date else "n.d."
        lines.append(f"### [{paper.arxiv_id}] {paper.title} ({year})")
        paper_claims = claims_by_paper.get(paper.arxiv_id, [])
        if not paper_claims:
            lines.append("- _No extracted claims stored yet._")
        else:
            for claim, sec_ref in paper_claims[:12]:
                sec = sec_ref or "Unspecified Section"
                citation = f"[arXiv:{paper.arxiv_id}, {sec}]"
                lines.append(f"- **({claim.claim_type})** {claim.statement} `{citation}`")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _parse_arxiv_ids_query(raw_ids: list[str] | None) -> list[str] | None:
    """Normalize repeated or comma-separated arxiv_ids query parameters."""
    if not raw_ids:
        return None
    parsed: list[str] = []
    for item in raw_ids:
        for part in item.split(","):
            cleaned = part.strip()
            if cleaned and cleaned not in parsed:
                parsed.append(cleaned)
    return parsed or None


async def _render_and_store_export(
    kind: str,
    *,
    session: AsyncSession,
    arxiv_ids: list[str] | None = None,
    topic: str | None = None,
    method: str | None = None,
    dataset: str | None = None,
) -> dict[str, Any]:
    """Generate Markdown or BibTeX export, persist to S3/local disk, and presign URL."""
    normalized_kind = kind.strip().lower()
    if normalized_kind not in {"markdown", "bibtex"}:
        raise HTTPException(
            status_code=400,
            detail="Unsupported export kind. Expected 'markdown' or 'bibtex'.",
        )

    papers = await load_papers_metadata(session, arxiv_ids=arxiv_ids)
    if normalized_kind == "bibtex":
        content = build_bibtex_export(papers)
        ext = "bib"
        content_type = "application/x-bibtex; charset=utf-8"
    else:
        paper_ids = [p.arxiv_id for p in papers]
        claims_rows: list[tuple[ClaimRecord, str | None]] = []
        if paper_ids:
            stmt = (
                select(ClaimRecord, DocumentChunk.section_ref)
                .outerjoin(DocumentChunk, ClaimRecord.chunk_id == DocumentChunk.chunk_id)
                .where(ClaimRecord.arxiv_id.in_(paper_ids))
                .order_by(ClaimRecord.arxiv_id, ClaimRecord.claim_id)
            )
            claims_rows = [(row[0], row[1]) for row in (await session.execute(stmt)).all()]
        holes = await find_unexplored_combinations(
            topic=topic, method=method, dataset=dataset, limit=10
        )
        clusters = await find_high_conflict_clusters(
            topic=topic, method=method, dataset=dataset, limit=10
        )
        content = build_markdown_export(papers, claims_rows, holes, clusters)
        ext = "md"
        content_type = "text/markdown; charset=utf-8"

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    filename = f"{timestamp}-{normalized_kind}.{ext}"
    s3_key = f"exports/{filename}"
    upload_bytes(s3_key, content.encode("utf-8"), content_type=content_type)
    download_url = create_presigned_url(s3_key)

    return {
        "kind": normalized_kind,
        "filename": filename,
        "s3_key": s3_key,
        "download_url": download_url,
        "paper_count": len(papers),
        "content": content,
    }


@router.post("/gaps")
async def discover_gaps(request: GapRequest) -> dict[str, Any]:
    """Find graph structural holes and conflict clusters, then synthesize thesis proposals."""
    factory = get_session_factory()
    gateway = GeminiGateway()
    async with factory() as session:
        return await generate_thesis_gaps(
            session=session,
            gateway=gateway,
            topic=request.topic,
            method=request.method,
            dataset=request.dataset,
            limit=request.limit,
        )


@router.get("/export/{kind}")
async def export_artifact_get(
    kind: str,
    arxiv_ids: Annotated[list[str] | None, Query()] = None,
    topic: str | None = None,
    method: str | None = None,
    dataset: str | None = None,
) -> dict[str, Any]:
    """Generate, store, and return a Markdown or BibTeX export via GET."""
    factory = get_session_factory()
    async with factory() as session:
        return await _render_and_store_export(
            kind,
            session=session,
            arxiv_ids=_parse_arxiv_ids_query(arxiv_ids),
            topic=topic,
            method=method,
            dataset=dataset,
        )


@router.post("/export/{kind}")
async def export_artifact_post(
    kind: str,
    request: ExportRequest | None = None,
) -> dict[str, Any]:
    """Generate, store, and return a Markdown or BibTeX export via POST."""
    req = request or ExportRequest()
    factory = get_session_factory()
    async with factory() as session:
        return await _render_and_store_export(
            kind,
            session=session,
            arxiv_ids=req.arxiv_ids,
            topic=req.topic,
            method=req.method,
            dataset=req.dataset,
        )
