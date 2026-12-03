"""Structural-hole and conflict-cluster detection plus grounded thesis synthesis."""

from __future__ import annotations

import json
import logging
from collections import Counter
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.db.neo4j import run_read_query
from app.gemini.gateway import GeminiGateway
from app.gemini.prompts.synthesis import GAP_FINDER_PROMPT
from app.gemini.schemas import GapSynthesisResult, ThesisProposal
from app.retrieval.grounding import (
    filter_grounded_sentences,
    load_grounded_arxiv_ids,
)

logger = logging.getLogger(__name__)

UNEXPLORED_COMBINATIONS_QUERY = """
MATCH (m:Method)<-[:USES_METHOD]-(mc:Claim)<-[:PROPOSES]-(mp:Paper)
WHERE ($method IS NULL OR toLower(m.canonical_name) CONTAINS toLower($method))
  AND ($topic IS NULL
       OR toLower(coalesce(mp.title, '')) CONTAINS toLower($topic)
       OR toLower(mc.statement) CONTAINS toLower($topic))
WITH m,
     count(DISTINCT mc) AS method_degree,
     collect(DISTINCT {
         claim_id: mc.claim_id,
         arxiv_id: mp.arxiv_id,
         section_ref: coalesce(mc.section_ref, 'Abstract'),
         statement: mc.statement
     })[0..4] AS method_claims
MATCH (d:Dataset)<-[:EVALUATED_ON]-(dc:Claim)<-[:PROPOSES]-(dp:Paper)
WHERE ($dataset IS NULL OR toLower(d.canonical_name) CONTAINS toLower($dataset))
  AND ($topic IS NULL
       OR toLower(coalesce(dp.title, '')) CONTAINS toLower($topic)
       OR toLower(dc.statement) CONTAINS toLower($topic))
  AND NOT EXISTS {
      MATCH (c:Claim)-[:USES_METHOD]->(m), (c)-[:EVALUATED_ON]->(d)
  }
OPTIONAL MATCH (dc)-[:MEASURES]->(met:Metric)
WITH m, d, method_degree, method_claims,
     count(DISTINCT dc) AS dataset_degree,
     collect(DISTINCT met.name)[0..5] AS known_metrics,
     collect(DISTINCT {
         claim_id: dc.claim_id,
         arxiv_id: dp.arxiv_id,
         section_ref: coalesce(dc.section_ref, 'Abstract'),
         statement: dc.statement
     })[0..4] AS dataset_claims
RETURN m.canonical_name AS method,
       d.canonical_name AS dataset,
       method_degree,
       dataset_degree,
       (method_degree * dataset_degree) AS centrality_score,
       known_metrics,
       method_claims,
       dataset_claims
ORDER BY centrality_score DESC, method_degree DESC, dataset_degree DESC
LIMIT $limit
"""

HIGH_CONFLICT_CLUSTERS_QUERY = """
MATCH (p:Paper)-[:PROPOSES]->(c:Claim)-[:USES_METHOD]->(m:Method)
MATCH (c)-[:EVALUATED_ON]->(d:Dataset)
WHERE ($method IS NULL OR toLower(m.canonical_name) CONTAINS toLower($method))
  AND ($dataset IS NULL OR toLower(d.canonical_name) CONTAINS toLower($dataset))
  AND ($topic IS NULL
       OR toLower(coalesce(p.title, '')) CONTAINS toLower($topic)
       OR toLower(c.statement) CONTAINS toLower($topic))
OPTIONAL MATCH (c)-[rel:CONTRADICTS]-(other:Claim)<-[:PROPOSES]-(op:Paper)
OPTIONAL MATCH (c)-[:MEASURES]->(met:Metric)
WITH m, d,
     count(DISTINCT rel) AS contradiction_count,
     count(DISTINCT CASE WHEN c.claim_type = 'limitation' THEN c END) AS limitation_count,
     count(DISTINCT c) AS total_claims,
     collect(DISTINCT met.name)[0..5] AS metrics,
     collect(DISTINCT {
         claim_id: c.claim_id,
         arxiv_id: p.arxiv_id,
         section_ref: coalesce(c.section_ref, 'Abstract'),
         claim_type: c.claim_type,
         statement: c.statement
     })[0..5] AS cluster_claims,
     collect(DISTINCT CASE WHEN rel IS NOT NULL THEN {
         source_claim_id: c.claim_id,
         source_arxiv_id: p.arxiv_id,
         target_claim_id: other.claim_id,
         target_arxiv_id: op.arxiv_id,
         label: coalesce(rel.label, 'CONTRADICTS'),
         condition_delta: rel.condition_delta,
         explanation: rel.explanation
     } END)[0..4] AS conflict_edges
WHERE contradiction_count > 0 OR limitation_count > 0
RETURN m.canonical_name AS method,
       d.canonical_name AS dataset,
       contradiction_count,
       limitation_count,
       total_claims,
       (contradiction_count * 2 + limitation_count) AS density_score,
       metrics,
       cluster_claims,
       [edge IN conflict_edges WHERE edge IS NOT NULL] AS conflict_edges
ORDER BY density_score DESC, contradiction_count DESC, limitation_count DESC
LIMIT $limit
"""

GAP_SUBGRAPH_QUERY = """
MATCH (p:Paper)-[:PROPOSES]->(c:Claim)
WHERE c.claim_id IN $claim_ids
OPTIONAL MATCH (c)-[r:SUPPORTS|CONTRADICTS]-(other:Claim)<-[:PROPOSES]-(op:Paper)
OPTIONAL MATCH (c)-[:USES_METHOD]->(cm:Method)
OPTIONAL MATCH (c)-[:EVALUATED_ON]->(cd:Dataset)
OPTIONAL MATCH (c)-[:MEASURES]->(cmet:Metric)
RETURN p, c, r,
       type(r) AS rel_type,
       startNode(r).claim_id AS rel_start,
       endNode(r).claim_id AS rel_end,
       other,
       op,
       collect(DISTINCT cm.canonical_name) AS methods,
       collect(DISTINCT cd.canonical_name) AS datasets,
       collect(DISTINCT cmet.name) AS metrics
LIMIT 120
"""


async def find_structural_holes(limit: int = 10) -> list[dict[str, Any]]:
    """Return top unexplored (Method, Dataset) combinations via Neo4j."""
    return await find_unexplored_combinations(limit=limit)


async def find_unexplored_combinations(
    *,
    topic: str | None = None,
    method: str | None = None,
    dataset: str | None = None,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Detect (Method, Dataset) pairs with zero EVALUATED_ON bridge edges, ranked by centrality."""
    safe_limit = max(1, min(limit, 30))
    rows = await run_read_query(
        UNEXPLORED_COMBINATIONS_QUERY,
        {
            "topic": topic.strip() if topic else None,
            "method": method.strip() if method else None,
            "dataset": dataset.strip() if dataset else None,
            "limit": safe_limit,
        },
    )
    return rows


async def find_high_conflict_clusters(
    *,
    topic: str | None = None,
    method: str | None = None,
    dataset: str | None = None,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Detect (Method, Dataset) clusters with dense CONTRADICTS edges or limitation claims."""
    safe_limit = max(1, min(limit, 30))
    return await run_read_query(
        HIGH_CONFLICT_CLUSTERS_QUERY,
        {
            "topic": topic.strip() if topic else None,
            "method": method.strip() if method else None,
            "dataset": dataset.strip() if dataset else None,
            "limit": safe_limit,
        },
    )


async def build_gap_subgraph(
    holes: list[dict[str, Any]],
    clusters: list[dict[str, Any]],
) -> dict[str, Any]:
    """Assemble a UI-compatible Neo4j subgraph around candidate holes and conflict clusters."""
    claim_ids: list[str] = []
    seen_ids: set[str] = set()

    for hole in holes[:6]:
        for bucket in ("method_claims", "dataset_claims"):
            for item in hole.get(bucket) or []:
                cid = str(item.get("claim_id") or "").strip()
                if cid and cid not in seen_ids:
                    seen_ids.add(cid)
                    claim_ids.append(cid)

    for cluster in clusters[:6]:
        for item in cluster.get("cluster_claims") or []:
            cid = str(item.get("claim_id") or "").strip()
            if cid and cid not in seen_ids:
                seen_ids.add(cid)
                claim_ids.append(cid)

    if not claim_ids:
        return {
            "nodes": [],
            "edges": [],
            "stats": {"node_count": 0, "edge_count": 0, "edge_type_counts": {}},
        }

    rows = await run_read_query(GAP_SUBGRAPH_QUERY, {"claim_ids": claim_ids[:40]})
    nodes: dict[str, dict[str, Any]] = {}
    edges_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}

    for row in rows:
        paper = row.get("p") or {}
        claim = row.get("c")
        if claim and "claim_id" in claim:
            cid = str(claim["claim_id"])
            nodes[cid] = {
                "id": cid,
                "arxiv_id": paper.get("arxiv_id"),
                "paper_title": paper.get("title"),
                "year": paper.get("year"),
                "methods": row.get("methods") or [],
                "datasets": row.get("datasets") or [],
                "metrics": row.get("metrics") or [],
                **claim,
            }

        other = row.get("other")
        other_paper = row.get("op") or {}
        rel = row.get("r")
        if other and "claim_id" in other:
            oid = str(other["claim_id"])
            if oid not in nodes:
                nodes[oid] = {
                    "id": oid,
                    "arxiv_id": other_paper.get("arxiv_id"),
                    "paper_title": other_paper.get("title"),
                    "year": other_paper.get("year"),
                    **other,
                }
            if rel is not None and claim:
                src = str(row.get("rel_start") or claim["claim_id"])
                dst = str(row.get("rel_end") or oid)
                rel_type = str(row.get("rel_type") or "CONTRADICTS")
                rel_props = dict(rel) if isinstance(rel, dict) else {}
                label = str(rel_props.get("label") or rel_type)
                dedupe_key = (min(src, dst), max(src, dst), rel_type)
                edges_by_key[dedupe_key] = {
                    "source": src,
                    "target": dst,
                    "type": rel_type,
                    "label": label,
                    "data": rel_props,
                }

    edges = list(edges_by_key.values())
    return {
        "nodes": list(nodes.values()),
        "edges": edges,
        "stats": {
            "node_count": len(nodes),
            "edge_count": len(edges),
            "edge_type_counts": dict(Counter(edge["label"] for edge in edges)),
        },
    }


def _ground_proposal(
    proposal: ThesisProposal,
    valid_arxiv_ids: set[str],
) -> tuple[ThesisProposal | None, int, list[dict[str, str | None]]]:
    """Verify inline citations and supporting arXiv IDs on a single proposal."""
    problem_res = filter_grounded_sentences(proposal.problem_statement, valid_arxiv_ids)
    rationale_res = filter_grounded_sentences(proposal.rationale, valid_arxiv_ids)
    dropped = problem_res.dropped_sentences + rationale_res.dropped_sentences

    verified_refs = problem_res.verified_citations + rationale_res.verified_citations
    verified_ids: list[str] = []
    for aid in proposal.supporting_arxiv_ids:
        if aid in valid_arxiv_ids and aid not in verified_ids:
            verified_ids.append(aid)
    for ref in verified_refs:
        if ref.arxiv_id in valid_arxiv_ids and ref.arxiv_id not in verified_ids:
            verified_ids.append(ref.arxiv_id)

    # Also strip hallucinated inline citations from title if any slipped in.
    title_res = filter_grounded_sentences(proposal.title, valid_arxiv_ids)
    dropped += title_res.dropped_sentences

    grounded_problem = problem_res.grounded_text.strip()
    grounded_rationale = rationale_res.grounded_text.strip()
    if not grounded_problem and not grounded_rationale:
        return None, dropped, []

    cleaned = ThesisProposal(
        title=title_res.grounded_text.strip() or proposal.title,
        problem_statement=grounded_problem or proposal.untested_pair,
        untested_pair=proposal.untested_pair,
        target_dataset=proposal.target_dataset,
        target_metrics=proposal.target_metrics,
        starter_baselines=proposal.starter_baselines,
        rationale=grounded_rationale,
        supporting_arxiv_ids=verified_ids,
    )
    ref_dicts = [
        {"arxiv_id": ref.arxiv_id, "section_ref": ref.section_ref}
        for ref in verified_refs
        if ref.arxiv_id in valid_arxiv_ids
    ]
    return cleaned, dropped, ref_dicts


async def generate_thesis_gaps(
    *,
    session: AsyncSession,
    gateway: GeminiGateway,
    topic: str | None = None,
    method: str | None = None,
    dataset: str | None = None,
    limit: int = 8,
) -> dict[str, Any]:
    """Detect graph structural holes + conflict clusters and synthesize grounded proposals."""
    holes = await find_unexplored_combinations(
        topic=topic,
        method=method,
        dataset=dataset,
        limit=limit,
    )
    clusters = await find_high_conflict_clusters(
        topic=topic,
        method=method,
        dataset=dataset,
        limit=limit,
    )
    subgraph = await build_gap_subgraph(holes, clusters)
    valid_arxiv_ids = await load_grounded_arxiv_ids(session)

    if not holes and not clusters:
        return {
            "proposals": [],
            "structural_holes": [],
            "conflict_clusters": [],
            "subgraph": subgraph,
            "grounding": {"dropped_sentences": 0, "verified_citations": []},
            "trace": {
                "summary": gateway.trace_collector.summary(),
                "records": gateway.trace_collector.to_dicts(),
            },
        }

    prompt_context = {
        "filters": {"topic": topic, "method": method, "dataset": dataset},
        "unexplored_combinations": holes,
        "high_conflict_clusters": clusters,
    }
    prompt = (
        f"{GAP_FINDER_PROMPT}\n\n"
        f"Grounded Neo4j Structural Analysis Context:\n"
        f"{json.dumps(prompt_context, indent=2, default=str)}\n\n"
        "Generate 3 to 5 concrete, defensible thesis proposals strictly grounded in the "
        "claim records above with inline [arXiv:ID, Sec. X] citations."
    )

    synthesis = await gateway.generate_structured_synthesis(
        prompt,
        schema=GapSynthesisResult,
        thinking_level="HIGH",
    )

    grounded_proposals: list[dict[str, Any]] = []
    total_dropped = 0
    verified_citations: list[dict[str, str | None]] = []

    for proposal in synthesis.proposals:
        cleaned, dropped, refs = _ground_proposal(proposal, valid_arxiv_ids)
        total_dropped += dropped
        verified_citations.extend(refs)
        if cleaned is not None:
            grounded_proposals.append(cleaned.model_dump())

    return {
        "proposals": grounded_proposals,
        "structural_holes": holes,
        "conflict_clusters": clusters,
        "subgraph": subgraph,
        "grounding": {
            "dropped_sentences": total_dropped,
            "verified_citations": verified_citations,
        },
        "trace": {
            "summary": gateway.trace_collector.summary(),
            "records": gateway.trace_collector.to_dicts(),
        },
    }
