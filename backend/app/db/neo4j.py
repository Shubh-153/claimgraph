"""Async Neo4j driver management and idempotent transactional MERGE helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from neo4j import AsyncDriver, AsyncGraphDatabase

from app.config import get_settings

_driver: AsyncDriver | None = None


@dataclass(slots=True)
class GraphClaimInput:
    """Normalized claim payload passed into upsert_paper_graph."""

    claim_id: str
    statement: str
    claim_type: str
    conditions: dict[str, Any] = field(default_factory=dict)
    quantitative_value: str | None = None
    section_ref: str = ""
    chunk_id: str | None = None
    methods: list[str] = field(default_factory=list)
    datasets: list[str] = field(default_factory=list)
    metrics: list[str] = field(default_factory=list)


@dataclass(slots=True)
class GraphClaimEdgeInput:
    """Pairwise SUPPORTS / CONTRADICTS edge payload persisted between Claim nodes."""

    source_claim_id: str
    target_claim_id: str
    label: str
    confidence: float = 0.0
    explanation: str = ""
    condition_delta: str = ""


def get_neo4j_driver() -> AsyncDriver:
    """Return a lazily initialized async Neo4j driver."""
    global _driver
    if _driver is None:
        settings = get_settings()
        _driver = AsyncGraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password),
        )
    return _driver


async def check_neo4j_health() -> bool:
    """Verify Neo4j Bolt connectivity by executing RETURN 1."""
    try:
        driver = get_neo4j_driver()
        async with driver.session() as session:
            result = await session.run("RETURN 1 AS ok")
            record = await result.single()
            return bool(record and record["ok"] == 1)
    except Exception:
        return False


async def close_neo4j_driver() -> None:
    """Close the Neo4j driver on application shutdown."""
    global _driver
    if _driver is not None:
        await _driver.close()
        _driver = None


async def run_read_query(cypher: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Execute a parameterized read-only Cypher query."""
    driver = get_neo4j_driver()
    async with driver.session() as session:
        result = await session.run(cypher, params or {})
        return [record.data() async for record in result]


async def run_write_query(
    cypher: str, params: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    """Execute a parameterized write Cypher query."""
    driver = get_neo4j_driver()
    async with driver.session() as session:
        result = await session.run(cypher, params or {})
        return [record.data() async for record in result]


def build_paper_graph_payload(
    *,
    arxiv_id: str,
    title: str,
    year: int | None,
    s3_key: str | None,
    claims: list[GraphClaimInput],
) -> dict[str, Any]:
    """Build deterministic parameterised MERGE payloads for a paper and its claims."""
    claim_rows = [
        {
            "claim_id": claim.claim_id,
            "statement": claim.statement,
            "claim_type": claim.claim_type,
            "conditions": json.dumps(claim.conditions, sort_keys=True),
            "quantitative_value": claim.quantitative_value,
            "section_ref": claim.section_ref,
            "chunk_id": claim.chunk_id,
            "methods": claim.methods,
            "datasets": claim.datasets,
            "metrics": claim.metrics,
        }
        for claim in claims
    ]
    return {
        "paper": {
            "arxiv_id": arxiv_id,
            "title": title,
            "year": year,
            "s3_key": s3_key,
            "arxiv_url": f"https://arxiv.org/abs/{arxiv_id}",
        },
        "claims": claim_rows,
    }


async def upsert_paper_graph(
    *,
    arxiv_id: str,
    title: str,
    year: int | None,
    s3_key: str | None,
    claims: list[GraphClaimInput],
    claim_edges: list[GraphClaimEdgeInput] | None = None,
) -> None:
    """Upsert a Paper, its Claims, resolved entities, and edges in one Neo4j transaction."""
    payload = build_paper_graph_payload(
        arxiv_id=arxiv_id,
        title=title,
        year=year,
        s3_key=s3_key,
        claims=claims,
    )

    merge_paper_cypher = """
    MERGE (p:Paper {arxiv_id: $paper.arxiv_id})
    SET p.title = $paper.title,
        p.year = $paper.year,
        p.s3_key = $paper.s3_key,
        p.arxiv_url = $paper.arxiv_url
    """

    merge_claims_cypher = """
    MATCH (p:Paper {arxiv_id: $arxiv_id})
    UNWIND $claims AS item
    MERGE (c:Claim {claim_id: item.claim_id})
    SET c.statement = item.statement,
        c.claim_type = item.claim_type,
        c.conditions = item.conditions,
        c.quantitative_value = item.quantitative_value,
        c.section_ref = item.section_ref,
        c.chunk_id = item.chunk_id
    MERGE (p)-[:PROPOSES]->(c)
    WITH c, item
    FOREACH (method_name IN item.methods |
        MERGE (m:Method {canonical_name: method_name})
        MERGE (c)-[:USES_METHOD]->(m)
    )
    FOREACH (dataset_name IN item.datasets |
        MERGE (d:Dataset {canonical_name: dataset_name})
        MERGE (c)-[:EVALUATED_ON]->(d)
    )
    FOREACH (metric_name IN item.metrics |
        MERGE (met:Metric {name: metric_name})
        MERGE (c)-[:MEASURES]->(met)
    )
    """

    driver = get_neo4j_driver()
    async with driver.session() as session:
        async with await session.begin_transaction() as tx:
            await tx.run(merge_paper_cypher, {"paper": payload["paper"]})
            if payload["claims"]:
                await tx.run(
                    merge_claims_cypher,
                    {"arxiv_id": arxiv_id, "claims": payload["claims"]},
                )
            if claim_edges:
                await _write_claim_edges_in_tx(tx, claim_edges)
            await tx.commit()


async def _write_claim_edges_in_tx(tx: Any, edges: list[GraphClaimEdgeInput]) -> None:
    """Write SUPPORTS and CONTRADICTS (including CONDITIONAL_NUANCE) edges inside an open tx."""
    supports_rows = [
        {
            "src": e.source_claim_id,
            "dst": e.target_claim_id,
            "confidence": e.confidence,
            "explanation": e.explanation,
        }
        for e in edges
        if e.label == "SUPPORTS"
    ]
    contradicts_rows = [
        {
            "src": e.source_claim_id,
            "dst": e.target_claim_id,
            "label": e.label,
            "conflict_type": e.label,
            "condition_delta": e.condition_delta,
            "confidence": e.confidence,
            "explanation": e.explanation,
        }
        for e in edges
        if e.label in {"CONTRADICTS", "CONDITIONAL_NUANCE"}
    ]

    if supports_rows:
        await tx.run(
            """
            UNWIND $edges AS edge
            MATCH (a:Claim {claim_id: edge.src}), (b:Claim {claim_id: edge.dst})
            MERGE (a)-[r:SUPPORTS]->(b)
            SET r.confidence = edge.confidence,
                r.explanation = edge.explanation
            """,
            {"edges": supports_rows},
        )

    if contradicts_rows:
        await tx.run(
            """
            UNWIND $edges AS edge
            MATCH (a:Claim {claim_id: edge.src}), (b:Claim {claim_id: edge.dst})
            MERGE (a)-[r:CONTRADICTS]->(b)
            SET r.label = edge.label,
                r.conflict_type = edge.conflict_type,
                r.condition_delta = edge.condition_delta,
                r.confidence = edge.confidence,
                r.explanation = edge.explanation
            """,
            {"edges": contradicts_rows},
        )


async def upsert_claim_edges(edges: list[GraphClaimEdgeInput]) -> None:
    """Persist SUPPORTS and CONTRADICTS edges in a single Neo4j transaction."""
    if not edges:
        return
    driver = get_neo4j_driver()
    async with driver.session() as session:
        async with await session.begin_transaction() as tx:
            await _write_claim_edges_in_tx(tx, edges)
            await tx.commit()


async def fetch_existing_classified_pairs() -> set[tuple[str, str]]:
    """Return unordered claim_id pairs that already have a SUPPORTS or CONTRADICTS edge."""
    rows = await run_read_query("""
        MATCH (a:Claim)-[:SUPPORTS|CONTRADICTS]-(b:Claim)
        WHERE a.claim_id < b.claim_id
        RETURN a.claim_id AS id_a, b.claim_id AS id_b
        """)
    return {(str(row["id_a"]), str(row["id_b"])) for row in rows}


async def get_graph_counts() -> dict[str, int]:
    """Return Neo4j node and relationship counts by label for verification."""
    labels = ("Paper", "Claim", "Method", "Dataset", "Metric")
    rel_types = (
        "PROPOSES",
        "CITES",
        "USES_METHOD",
        "EVALUATED_ON",
        "MEASURES",
        "SUPPORTS",
        "CONTRADICTS",
    )
    counts: dict[str, int] = {}
    for label in labels:
        rows = await run_read_query(f"MATCH (n:{label}) RETURN count(n) AS cnt")
        counts[label] = int(rows[0]["cnt"]) if rows else 0
    for rel_type in rel_types:
        rows = await run_read_query(f"MATCH ()-[r:{rel_type}]->() RETURN count(r) AS cnt")
        counts[rel_type] = int(rows[0]["cnt"]) if rows else 0
    return counts
