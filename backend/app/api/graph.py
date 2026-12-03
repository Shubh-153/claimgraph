"""Claim graph retrieval and single-claim evidence detail endpoints."""

from __future__ import annotations

from collections import Counter
from typing import Any
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy import select

from app.db.neo4j import run_read_query
from app.db.postgres import ClaimRecord, DocumentChunk, Paper, get_session_factory
from app.db.s3 import create_presigned_url
from app.retrieval.cypher_templates import GET_CLAIM_DETAIL_QUERY

router = APIRouter()


class GraphResponse(BaseModel):
    """Subgraph payload rendered by the frontend canvas."""

    nodes: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    stats: dict[str, Any]


@router.get("/graph", response_model=GraphResponse)
async def get_graph(
    year: int | None = Query(default=None),
    year_min: int | None = Query(default=None),
    year_max: int | None = Query(default=None),
    method: str | None = Query(default=None),
    dataset: str | None = Query(default=None),
    edge_type: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> GraphResponse:
    """Return a filtered subgraph of claims, edges, and summary statistics."""
    resolved_year_min = year_min if year_min is not None else year
    resolved_year_max = year_max if year_max is not None else year

    cypher = """
    MATCH (p:Paper)-[:PROPOSES]->(c:Claim)
    WHERE ($year_min IS NULL OR p.year >= $year_min)
      AND ($year_max IS NULL OR p.year <= $year_max)
      AND ($method IS NULL OR EXISTS {
          MATCH (c)-[:USES_METHOD]->(m:Method)
          WHERE toLower(m.canonical_name) CONTAINS toLower($method)
      })
      AND ($dataset IS NULL OR EXISTS {
          MATCH (c)-[:EVALUATED_ON]->(d:Dataset)
          WHERE toLower(d.canonical_name) CONTAINS toLower($dataset)
      })
    OPTIONAL MATCH (c)-[r:SUPPORTS|CONTRADICTS]-(other:Claim)
    WHERE ($edge_type IS NULL
           OR ($edge_type = 'CONDITIONAL_NUANCE' AND type(r) = 'CONTRADICTS'
               AND r.label = 'CONDITIONAL_NUANCE')
           OR ($edge_type <> 'CONDITIONAL_NUANCE' AND type(r) = $edge_type))
    OPTIONAL MATCH (c)-[:USES_METHOD]->(cm:Method)
    OPTIONAL MATCH (c)-[:EVALUATED_ON]->(cd:Dataset)
    OPTIONAL MATCH (c)-[:MEASURES]->(cmet:Metric)
    RETURN p, c, r,
           type(r) AS rel_type,
           startNode(r).claim_id AS rel_start,
           endNode(r).claim_id AS rel_end,
           other,
           collect(DISTINCT cm.canonical_name) AS methods,
           collect(DISTINCT cd.canonical_name) AS datasets,
           collect(DISTINCT cmet.name) AS metrics
    LIMIT $limit
    """
    rows = await run_read_query(
        cypher,
        {
            "year_min": resolved_year_min,
            "year_max": resolved_year_max,
            "method": method,
            "dataset": dataset,
            "edge_type": edge_type,
            "limit": limit,
        },
    )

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
        rel = row.get("r")
        if other and "claim_id" in other:
            oid = str(other["claim_id"])
            if oid not in nodes:
                nodes[oid] = {"id": oid, **other}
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
    edge_type_counts = dict(Counter(e["label"] for e in edges))
    return GraphResponse(
        nodes=list(nodes.values()),
        edges=edges,
        stats={
            "node_count": len(nodes),
            "edge_count": len(edges),
            "edge_type_counts": edge_type_counts,
        },
    )


@router.get("/claims/{claim_id}")
async def get_claim_detail(claim_id: str) -> dict[str, Any]:
    """Return claim metadata, Neo4j edges, verbatim chunk text, and presigned PDF URL."""
    rows = await run_read_query(GET_CLAIM_DETAIL_QUERY, {"claim_id": claim_id})

    factory = get_session_factory()
    pg_claim: ClaimRecord | None = None
    pg_chunk_text: str | None = None
    pg_paper: Paper | None = None

    try:
        claim_uuid = UUID(claim_id)
    except ValueError:
        claim_uuid = None

    if claim_uuid is not None:
        async with factory() as session:
            stmt = (
                select(ClaimRecord, DocumentChunk.content, Paper)
                .outerjoin(DocumentChunk, ClaimRecord.chunk_id == DocumentChunk.chunk_id)
                .outerjoin(Paper, ClaimRecord.arxiv_id == Paper.arxiv_id)
                .where(ClaimRecord.claim_id == claim_uuid)
            )
            result = (await session.execute(stmt)).first()
            if result is not None:
                pg_claim, pg_chunk_text, pg_paper = result

    if not rows and pg_claim is None:
        raise HTTPException(status_code=404, detail=f"Claim {claim_id} not found")

    neo = rows[0] if rows else {}
    paper_node = neo.get("p") or (
        {
            "arxiv_id": pg_paper.arxiv_id,
            "title": pg_paper.title,
            "s3_key": pg_paper.s3_pdf_key,
        }
        if pg_paper
        else {}
    )
    claim_node = neo.get("c") or (
        {
            "claim_id": str(pg_claim.claim_id),
            "statement": pg_claim.statement,
            "claim_type": pg_claim.claim_type,
            "conditions": pg_claim.conditions,
            "chunk_id": str(pg_claim.chunk_id) if pg_claim.chunk_id else None,
        }
        if pg_claim
        else {}
    )

    s3_key = paper_node.get("s3_key") or (pg_paper.s3_pdf_key if pg_paper else None)
    pdf_url: str | None = None
    if s3_key:
        try:
            pdf_url = create_presigned_url(str(s3_key))
        except Exception:
            pdf_url = None

    claim_edges = [
        edge
        for edge in (neo.get("claim_edges") or [])
        if edge and edge.get("other_claim_id") is not None
    ]

    return {
        "claim": claim_node,
        "paper": paper_node,
        "methods": neo.get("methods") or [],
        "evaluations": [
            ev for ev in (neo.get("evaluations") or []) if ev and ev.get("dataset") is not None
        ],
        "metrics": neo.get("metrics") or [],
        "edges": claim_edges,
        "conditions": pg_claim.conditions if pg_claim else claim_node.get("conditions"),
        "chunk": {
            "chunk_id": str(pg_claim.chunk_id) if pg_claim and pg_claim.chunk_id else None,
            "content": pg_chunk_text,
        },
        "pdf_url": pdf_url,
    }
