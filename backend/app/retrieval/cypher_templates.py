"""Fixed, strictly bounded parameterised Cypher traversal templates for Neo4j."""

from __future__ import annotations

from typing import Any

from app.db.neo4j import run_read_query

MAX_HOPS = 3
MAX_LIMIT = 30

EXPAND_CLAIM_SUBGRAPH_QUERY = """
MATCH (c:Claim)
WHERE c.claim_id IN $anchor_ids
CALL {
    WITH c
    MATCH path = (c)-[r:SUPPORTS|CONTRADICTS*1..3]-(neighbor:Claim)
    RETURN neighbor, r
    LIMIT $limit
}
RETURN c.claim_id AS anchor_id, neighbor, r
"""

GET_CLAIM_DETAIL_QUERY = """
MATCH (p:Paper)-[:PROPOSES]->(c:Claim {claim_id: $claim_id})
OPTIONAL MATCH (c)-[:USES_METHOD]->(m:Method)
OPTIONAL MATCH (c)-[ev:EVALUATED_ON]->(d:Dataset)
OPTIONAL MATCH (c)-[:MEASURES]->(met:Metric)
OPTIONAL MATCH (c)-[r:SUPPORTS|CONTRADICTS]-(other:Claim)<-[:PROPOSES]-(op:Paper)
RETURN p, c, collect(DISTINCT m) AS methods,
       collect(DISTINCT {dataset: d, score: ev.score, split: ev.split}) AS evaluations,
       collect(DISTINCT met) AS metrics,
       collect(DISTINCT {
           edge_type: type(r),
           label: coalesce(r.label, type(r)),
           condition_delta: r.condition_delta,
           explanation: r.explanation,
           confidence: r.confidence,
           direction: CASE WHEN startNode(r) = c THEN 'outgoing' ELSE 'incoming' END,
           other_claim_id: other.claim_id,
           other_statement: other.statement,
           other_arxiv_id: op.arxiv_id
       }) AS claim_edges
"""

STRUCTURAL_HOLES_QUERY = """
MATCH (m:Method), (d:Dataset)
WHERE NOT EXISTS {
    MATCH (c:Claim)-[:USES_METHOD]->(m), (c)-[:EVALUATED_ON]->(d)
}
RETURN m.canonical_name AS method, d.canonical_name AS dataset
LIMIT $limit
"""

_EXPAND_BY_HOPS_TEMPLATE = """
MATCH (p1:Paper)-[:PROPOSES]->(c:Claim)
WHERE c.claim_id IN $anchor_ids
OPTIONAL MATCH (c)-[rels:SUPPORTS|CONTRADICTS*1..{hops}]-(neighbor:Claim)
OPTIONAL MATCH (p2:Paper)-[:PROPOSES]->(neighbor)
OPTIONAL MATCH (neighbor)-[:USES_METHOD]->(m:Method)
OPTIONAL MATCH (neighbor)-[:EVALUATED_ON]->(d:Dataset)
OPTIONAL MATCH (neighbor)-[:MEASURES]->(met:Metric)
WITH c, p1, neighbor, p2, rels,
     collect(DISTINCT m.canonical_name) AS methods,
     collect(DISTINCT d.canonical_name) AS datasets,
     collect(DISTINCT met.name) AS metrics
RETURN c.claim_id AS anchor_id,
       p1.arxiv_id AS anchor_arxiv_id,
       c.statement AS anchor_statement,
       neighbor.claim_id AS neighbor_claim_id,
       p2.arxiv_id AS neighbor_arxiv_id,
       neighbor.statement AS neighbor_statement,
       neighbor.section_ref AS neighbor_section_ref,
       neighbor.quantitative_value AS neighbor_quantitative_value,
       neighbor.conditions AS neighbor_conditions,
       methods AS neighbor_methods,
       datasets AS neighbor_datasets,
       metrics AS neighbor_metrics,
       [rel IN coalesce(rels, []) | {{
           type: type(rel),
           label: coalesce(rel.label, type(rel)),
           condition_delta: rel.condition_delta,
           explanation: rel.explanation,
           confidence: rel.confidence,
           source_claim_id: startNode(rel).claim_id,
           target_claim_id: endNode(rel).claim_id
       }}] AS path_edges
LIMIT $limit
"""

FIND_CONTRADICTIONS_QUERY = """
MATCH (p1:Paper)-[:PROPOSES]->(c1:Claim)-[r:CONTRADICTS]->(c2:Claim)<-[:PROPOSES]-(p2:Paper)
WHERE ($arxiv_id IS NULL OR p1.arxiv_id = $arxiv_id OR p2.arxiv_id = $arxiv_id)
  AND ($method IS NULL OR EXISTS {
      MATCH (c1)-[:USES_METHOD]->(m:Method)
      WHERE toLower(m.canonical_name) CONTAINS toLower($method)
  } OR EXISTS {
      MATCH (c2)-[:USES_METHOD]->(m2:Method)
      WHERE toLower(m2.canonical_name) CONTAINS toLower($method)
  })
  AND ($dataset IS NULL OR EXISTS {
      MATCH (c1)-[:EVALUATED_ON]->(d:Dataset)
      WHERE toLower(d.canonical_name) CONTAINS toLower($dataset)
  } OR EXISTS {
      MATCH (c2)-[:EVALUATED_ON]->(d2:Dataset)
      WHERE toLower(d2.canonical_name) CONTAINS toLower($dataset)
  })
RETURN c1.claim_id AS claim_a_id,
       p1.arxiv_id AS arxiv_a,
       c1.statement AS statement_a,
       c1.section_ref AS section_a,
       c2.claim_id AS claim_b_id,
       p2.arxiv_id AS arxiv_b,
       c2.statement AS statement_b,
       c2.section_ref AS section_b,
       coalesce(r.label, type(r)) AS label,
       r.condition_delta AS condition_delta,
       r.explanation AS explanation,
       r.confidence AS confidence
LIMIT $limit
"""

METHOD_BENCHMARK_LINEAGE_QUERY = """
MATCH (p:Paper)-[:PROPOSES]->(c:Claim)-[:USES_METHOD]->(m:Method)
WHERE toLower(m.canonical_name) CONTAINS toLower($method)
OPTIONAL MATCH (c)-[:EVALUATED_ON]->(d:Dataset)
WHERE ($dataset IS NULL OR toLower(d.canonical_name) CONTAINS toLower($dataset))
OPTIONAL MATCH (c)-[:MEASURES]->(met:Metric)
OPTIONAL MATCH (p)-[:CITES]->(cited:Paper)
RETURN p.arxiv_id AS arxiv_id,
       p.title AS title,
       p.year AS year,
       c.claim_id AS claim_id,
       c.statement AS statement,
       c.section_ref AS section_ref,
       c.quantitative_value AS quantitative_value,
       m.canonical_name AS method,
       collect(DISTINCT d.canonical_name) AS datasets,
       collect(DISTINCT met.name) AS metrics,
       collect(DISTINCT cited.arxiv_id) AS cites_arxiv_ids
ORDER BY p.year ASC
LIMIT $limit
"""


def clamp_hops(hops: int) -> int:
    """Enforce hard Neo4j traversal depth bound 1 <= hops <= 3."""
    return max(1, min(int(hops), MAX_HOPS))


def clamp_limit(limit: int) -> int:
    """Enforce hard Neo4j result bound 1 <= limit <= 30."""
    return max(1, min(int(limit), MAX_LIMIT))


def build_expand_query(hops: int) -> str:
    """Select bounded Cypher expansion query for 1..3 hops."""
    bounded_hops = clamp_hops(hops)
    return _EXPAND_BY_HOPS_TEMPLATE.format(hops=bounded_hops)


async def cypher_expand_neighborhood(
    anchor_ids: list[str],
    *,
    hops: int = 2,
    limit: int = MAX_LIMIT,
) -> dict[str, Any]:
    """Expand 1..3 hops around anchor claim_ids using strictly parameterised Cypher."""
    if not anchor_ids:
        return {"hops": clamp_hops(hops), "limit": clamp_limit(limit), "results": []}
    bounded_hops = clamp_hops(hops)
    bounded_limit = clamp_limit(limit)
    cypher = build_expand_query(bounded_hops)
    rows = await run_read_query(
        cypher,
        {"anchor_ids": list(anchor_ids), "limit": bounded_limit},
    )
    return {"hops": bounded_hops, "limit": bounded_limit, "results": rows}


async def cypher_find_contradictions(
    *,
    method: str | None = None,
    dataset: str | None = None,
    arxiv_id: str | None = None,
    limit: int = MAX_LIMIT,
) -> list[dict[str, Any]]:
    """Retrieve CONTRADICTS and CONDITIONAL_NUANCE claim pairs bounded by LIMIT <= 30."""
    bounded_limit = clamp_limit(limit)
    return await run_read_query(
        FIND_CONTRADICTIONS_QUERY,
        {
            "method": method,
            "dataset": dataset,
            "arxiv_id": arxiv_id,
            "limit": bounded_limit,
        },
    )


async def cypher_method_benchmark_lineage(
    method: str,
    *,
    dataset: str | None = None,
    limit: int = MAX_LIMIT,
) -> list[dict[str, Any]]:
    """Trace claims, datasets, metrics, and citation lineage for a method (LIMIT <= 30)."""
    bounded_limit = clamp_limit(limit)
    return await run_read_query(
        METHOD_BENCHMARK_LINEAGE_QUERY,
        {"method": method, "dataset": dataset, "limit": bounded_limit},
    )
