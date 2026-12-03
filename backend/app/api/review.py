"""Reviewer #2 draft stress-testing endpoint backed by Neo4j and PostgreSQL."""

from __future__ import annotations

import json
import re
from typing import Any

from fastapi import APIRouter, HTTPException, Request, UploadFile

from app.api.gaps import format_paper_bibtex, load_papers_metadata
from app.db.neo4j import run_read_query
from app.db.postgres import get_session_factory
from app.gemini.gateway import GeminiGateway
from app.gemini.prompts.synthesis import REVIEWER_AUDIT_PROMPT
from app.gemini.schemas import (
    CounterClaimFinding,
    DraftEntitiesExtraction,
    MissingBaseline,
    ReviewerAuditResult,
)
from app.retrieval.grounding import (
    extract_citations,
    filter_grounded_sentences,
    load_grounded_arxiv_ids,
)

router = APIRouter()

MAX_REVIEW_PDF_BYTES = 25 * 1024 * 1024

_MISSING_BASELINES_QUERY = """
MATCH (p:Paper)-[:PROPOSES]->(c:Claim)-[:EVALUATED_ON]->(d:Dataset)
MATCH (c)-[:USES_METHOD]->(m:Method)
OPTIONAL MATCH (c)-[:MEASURES]->(met:Metric)
WHERE (size($datasets) = 0 OR any(ds IN $datasets WHERE toLower(d.canonical_name) CONTAINS ds))
  AND (size($methods) = 0 OR none(dm IN $methods WHERE toLower(m.canonical_name) CONTAINS dm))
RETURN m.canonical_name AS method,
       d.canonical_name AS dataset,
       p.arxiv_id AS arxiv_id,
       c.claim_id AS claim_id,
       c.statement AS statement,
       coalesce(c.section_ref, 'Abstract') AS section_ref,
       c.quantitative_value AS quantitative_value,
       collect(DISTINCT met.name)[0..4] AS metrics
LIMIT 15
"""

_COUNTER_CLAIMS_QUERY = """
MATCH (p:Paper)-[:PROPOSES]->(c:Claim)
OPTIONAL MATCH (c)-[:USES_METHOD]->(m:Method)
OPTIONAL MATCH (c)-[:EVALUATED_ON]->(d:Dataset)
OPTIONAL MATCH (c)-[rel:CONTRADICTS]-(other:Claim)<-[:PROPOSES]-(op:Paper)
WHERE (size($methods) > 0 AND any(dm IN $methods WHERE toLower(m.canonical_name) CONTAINS dm))
   OR (size($datasets) > 0 AND any(ds IN $datasets WHERE toLower(d.canonical_name) CONTAINS ds))
   OR c.claim_type = 'limitation'
   OR rel IS NOT NULL
WITH DISTINCT p, c, rel, op, other,
     CASE WHEN rel IS NOT NULL THEN 0 WHEN c.claim_type = 'limitation' THEN 1 ELSE 2 END AS priority
RETURN p.arxiv_id AS arxiv_id,
       c.claim_id AS claim_id,
       c.statement AS statement,
       c.claim_type AS claim_type,
       coalesce(c.section_ref, 'Abstract') AS section_ref,
       coalesce(
           rel.label,
           CASE WHEN c.claim_type = 'limitation' THEN 'LIMITATION' ELSE 'CLAIM' END
       ) AS kind,
       rel.condition_delta AS condition_delta,
       rel.explanation AS explanation,
       op.arxiv_id AS opposing_arxiv_id,
       other.statement AS opposing_statement,
       priority
ORDER BY priority
LIMIT 18
"""


def _normalize_terms(values: list[str]) -> list[str]:
    """Lowercase and deduplicate search terms while dropping blank values."""
    cleaned: list[str] = []
    for item in values:
        term = item.strip().lower()
        if term and term not in cleaned:
            cleaned.append(term)
    return cleaned


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    """Deduplicate strings preserving insertion order."""
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        norm = item.strip()
        if norm and norm not in seen:
            seen.add(norm)
            result.append(norm)
    return result


async def _parse_review_input(request: Request) -> tuple[str | None, bytes | None]:
    """Parse abstract text or PDF upload from either JSON or multipart form requests."""
    content_type = request.headers.get("content-type", "").lower()

    if "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
        form = await request.form()
        upload = form.get("file")
        if upload is not None and hasattr(upload, "read"):
            pdf_file: UploadFile = upload  # type: ignore[assignment]
            pdf_bytes = await pdf_file.read()
            if pdf_bytes:
                if len(pdf_bytes) > MAX_REVIEW_PDF_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="Uploaded draft PDF exceeds 25 MB limit.",
                    )
                if not pdf_bytes.startswith(b"%PDF-"):
                    raise HTTPException(
                        status_code=400,
                        detail="Uploaded file is not a valid PDF (%PDF- header missing).",
                    )
                return None, pdf_bytes

        raw_abstract = form.get("abstract") or form.get("abstract_text")
        if isinstance(raw_abstract, str) and raw_abstract.strip():
            return raw_abstract.strip(), None
        raise HTTPException(
            status_code=422,
            detail="Provide either a non-empty 'abstract' / 'abstract_text' or a PDF 'file'.",
        )

    try:
        payload = await request.json()
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail="Invalid request body. Send JSON {abstract} or multipart form data.",
        ) from exc

    if not isinstance(payload, dict):
        raise HTTPException(status_code=422, detail="JSON body must be an object.")

    raw_abstract = payload.get("abstract") or payload.get("abstract_text")
    if not isinstance(raw_abstract, str) or not raw_abstract.strip():
        raise HTTPException(
            status_code=422,
            detail="Provide a non-empty 'abstract' or 'abstract_text' field.",
        )
    return raw_abstract.strip(), None


async def _extract_draft_entities(
    gateway: GeminiGateway,
    *,
    abstract_text: str | None,
    pdf_bytes: bytes | None,
) -> tuple[DraftEntitiesExtraction, str]:
    """Extract candidate methods, datasets, metrics, and hypotheses from a draft."""
    if pdf_bytes is not None:
        extracted = await gateway.extract_paper_pdf(pdf_bytes)
        methods = _dedupe_preserve_order([m for c in extracted.claims for m in c.methods])
        datasets = _dedupe_preserve_order([d for c in extracted.claims for d in c.datasets])
        metrics = _dedupe_preserve_order([met for c in extracted.claims for met in c.metrics])
        hypotheses = [c.statement for c in extracted.claims[:8]]
        draft_summary = f"Title: {extracted.title}\n" + "\n".join(hypotheses)
        return (
            DraftEntitiesExtraction(
                methods=methods,
                datasets=datasets,
                metrics=metrics,
                hypotheses=hypotheses,
            ),
            draft_summary,
        )

    assert abstract_text is not None
    extract_prompt = (
        "Extract the evaluated quantization/LLM methods, benchmark datasets, evaluation metrics, "
        "and core empirical/theoretical hypotheses from this draft abstract.\n\n"
        f"Draft Abstract:\n{abstract_text}"
    )
    entities = await gateway.classify_fast(extract_prompt, schema=DraftEntitiesExtraction)
    return entities, abstract_text


def _ground_audit_result(
    audit: ReviewerAuditResult,
    valid_arxiv_ids: set[str],
) -> tuple[ReviewerAuditResult, int]:
    """Verify Reviewer #2 critique citations and referenced arXiv IDs against Postgres."""
    dropped = 0

    summary_res = filter_grounded_sentences(audit.summary, valid_arxiv_ids)
    dropped += summary_res.dropped_sentences

    grounded_critiques: list[str] = []
    for item in audit.critique_items:
        res = filter_grounded_sentences(item, valid_arxiv_ids)
        dropped += res.dropped_sentences
        if res.grounded_text.strip():
            grounded_critiques.append(res.grounded_text.strip())

    grounded_baselines = [
        MissingBaseline(
            method=b.method,
            dataset=b.dataset,
            arxiv_id=b.arxiv_id,
            reported_metric=b.reported_metric,
        )
        for b in audit.missing_baselines
        if b.arxiv_id in valid_arxiv_ids
    ]

    grounded_counters: list[CounterClaimFinding] = []
    for cc in audit.counter_claims:
        if cc.arxiv_id not in valid_arxiv_ids:
            dropped += 1
            continue
        stmt_res = filter_grounded_sentences(cc.statement, valid_arxiv_ids)
        delta_res = filter_grounded_sentences(cc.condition_delta, valid_arxiv_ids)
        dropped += stmt_res.dropped_sentences + delta_res.dropped_sentences
        if stmt_res.grounded_text.strip():
            grounded_counters.append(
                CounterClaimFinding(
                    arxiv_id=cc.arxiv_id,
                    statement=stmt_res.grounded_text.strip(),
                    condition_delta=delta_res.grounded_text.strip(),
                )
            )

    return (
        ReviewerAuditResult(
            summary=summary_res.grounded_text.strip() or "Grounded review audit completed.",
            critique_items=grounded_critiques,
            missing_baselines=grounded_baselines,
            counter_claims=grounded_counters,
            bibtex_entries=[],
        ),
        dropped,
    )


@router.post("/review")
async def review_draft(request: Request) -> dict[str, Any]:
    """Audit a draft abstract or PDF against ClaimGraph literature baselines & counter-claims."""
    abstract_text, pdf_bytes = await _parse_review_input(request)
    gateway = GeminiGateway()
    factory = get_session_factory()

    draft_entities, draft_repr = await _extract_draft_entities(
        gateway,
        abstract_text=abstract_text,
        pdf_bytes=pdf_bytes,
    )

    method_terms = _normalize_terms(draft_entities.methods)
    dataset_terms = _normalize_terms(draft_entities.datasets)
    if not method_terms and not dataset_terms and abstract_text:
        # Lightweight keyword fallback so even minimal abstracts retrieve relevant graph baselines.
        tokens = re.findall(r"[A-Za-z0-9\-]+", abstract_text)
        known_hints = [
            tok.lower()
            for tok in tokens
            if tok.lower()
            in {
                "awq",
                "gptq",
                "smoothquant",
                "bitnet",
                "spinquant",
                "quip",
                "wikitext",
                "mmlu",
                "llama",
                "int4",
                "int8",
                "fp4",
            }
        ]
        method_terms = _normalize_terms(known_hints)

    baseline_rows = await run_read_query(
        _MISSING_BASELINES_QUERY,
        {"datasets": dataset_terms, "methods": method_terms},
    )
    counter_rows = await run_read_query(
        _COUNTER_CLAIMS_QUERY,
        {"datasets": dataset_terms, "methods": method_terms},
    )

    async with factory() as session:
        valid_arxiv_ids = await load_grounded_arxiv_ids(session)

        filtered_baselines = [r for r in baseline_rows if r.get("arxiv_id") in valid_arxiv_ids]
        filtered_counters = [r for r in counter_rows if r.get("arxiv_id") in valid_arxiv_ids]

        audit_prompt = (
            f"{REVIEWER_AUDIT_PROMPT}\n\n"
            f"Draft Submission:\n{draft_repr}\n\n"
            f"Extracted Draft Entities:\n{draft_entities.model_dump_json(indent=2)}\n\n"
            f"Candidate Missing Competing Baselines from Neo4j:\n"
            f"{json.dumps(filtered_baselines, indent=2, default=str)}\n\n"
            f"Relevant Literature Claims, Limitations, and Contradictions from Neo4j:\n"
            f"{json.dumps(filtered_counters, indent=2, default=str)}\n\n"
            "Produce a rigorous Reviewer #2 audit strictly grounded in the arXiv IDs above "
            "using inline [arXiv:ID, Sec. X] citations."
        )

        raw_audit = await gateway.generate_structured_synthesis(
            audit_prompt,
            schema=ReviewerAuditResult,
            thinking_level="HIGH",
        )
        grounded_audit, dropped_sentences = _ground_audit_result(raw_audit, valid_arxiv_ids)

        cited_ids: list[str] = []
        for aid in (
            [b.arxiv_id for b in grounded_audit.missing_baselines]
            + [c.arxiv_id for c in grounded_audit.counter_claims]
            + [
                ref.arxiv_id
                for ref in extract_citations(
                    grounded_audit.summary + " " + " ".join(grounded_audit.critique_items)
                )
            ]
            + [str(r["arxiv_id"]) for r in filtered_baselines[:5]]
            + [str(r["arxiv_id"]) for r in filtered_counters[:5]]
        ):
            if aid in valid_arxiv_ids and aid not in cited_ids:
                cited_ids.append(aid)

        papers = await load_papers_metadata(session, arxiv_ids=cited_ids[:15])
        bibtex_entries = [format_paper_bibtex(paper) for paper in papers]

    result_payload = grounded_audit.model_dump()
    result_payload["bibtex_entries"] = bibtex_entries
    result_payload["extracted_entities"] = draft_entities.model_dump()
    result_payload["grounding"] = {
        "dropped_sentences": dropped_sentences,
        "verified_arxiv_ids": cited_ids,
    }
    result_payload["trace"] = {
        "summary": gateway.trace_collector.summary(),
        "records": gateway.trace_collector.to_dicts(),
    }
    return result_payload
