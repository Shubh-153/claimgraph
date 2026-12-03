"""GraphRAG multi-hop tool-calling agent loop and query trace persistence."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID, uuid4

from google.genai import types
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.neo4j import run_read_query
from app.db.postgres import ClaimRecord, DocumentChunk, QueryTrace
from app.gemini.gateway import GeminiGateway
from app.gemini.prompts.classify import build_intent_prompt
from app.gemini.prompts.synthesis import build_synthesis_prompt
from app.gemini.schemas import QueryIntent, QueryIntentType
from app.retrieval.cypher_templates import (
    GET_CLAIM_DETAIL_QUERY,
    cypher_expand_neighborhood,
    cypher_find_contradictions,
)
from app.retrieval.grounding import (
    CitationRef,
    load_grounded_arxiv_ids,
    split_sentences,
    verify_sentence_grounding,
)
from app.retrieval.hybrid import AnchorClaim, hybrid_search

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class AgentTraceEvent:
    """Telemetry event emitted for the UI TraceDrawer."""

    kind: str
    detail: dict[str, Any] = field(default_factory=dict)


async def classify_query_intent(query: str, gateway: GeminiGateway) -> QueryIntent:
    """Route user query intent via the fast Gemini model."""
    return await gateway.classify_fast(build_intent_prompt(query), QueryIntent)


def build_agent_tools() -> list[types.Tool]:
    """Build function-calling tool declarations for the GraphRAG agent."""
    return [
        types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name="hybrid_search",
                    description=(
                        "Run dense pgvector and full-text BM25 hybrid search for top anchor claims."
                    ),
                    parameters={
                        "type": "OBJECT",
                        "properties": {
                            "query": {"type": "STRING", "description": "Search query text."},
                            "top_k": {"type": "INTEGER", "description": "Number of claims (1-20)."},
                        },
                        "required": ["query"],
                    },
                ),
                types.FunctionDeclaration(
                    name="cypher_expand",
                    description=(
                        "Expand 1 to 3 hops from anchor claim_ids in Neo4j to retrieve connected "
                        "SUPPORTS and CONTRADICTS/CONDITIONAL_NUANCE claims."
                    ),
                    parameters={
                        "type": "OBJECT",
                        "properties": {
                            "anchor_ids": {
                                "type": "ARRAY",
                                "items": {"type": "STRING"},
                                "description": "List of anchor claim_id UUID strings.",
                            },
                            "hops": {"type": "INTEGER", "description": "Traversal hops (1-3)."},
                            "limit": {"type": "INTEGER", "description": "Max rows (1-30)."},
                        },
                        "required": ["anchor_ids"],
                    },
                ),
                types.FunctionDeclaration(
                    name="find_contradictions",
                    description=(
                        "Find CONTRADICTS and CONDITIONAL_NUANCE claim pairs optionally filtered "
                        "by method, dataset, or arxiv_id."
                    ),
                    parameters={
                        "type": "OBJECT",
                        "properties": {
                            "method": {"type": "STRING"},
                            "dataset": {"type": "STRING"},
                            "arxiv_id": {"type": "STRING"},
                            "limit": {"type": "INTEGER"},
                        },
                    },
                ),
                types.FunctionDeclaration(
                    name="get_claim_evidence",
                    description=(
                        "Fetch verbatim document chunk text, experimental conditions, and "
                        "graph edges for a specific claim_id."
                    ),
                    parameters={
                        "type": "OBJECT",
                        "properties": {
                            "claim_id": {"type": "STRING", "description": "Claim UUID."},
                        },
                        "required": ["claim_id"],
                    },
                ),
            ]
        )
    ]


async def execute_agent_tool(
    name: str,
    args: dict[str, Any],
    *,
    session: AsyncSession,
    gateway: GeminiGateway,
) -> dict[str, Any]:
    """Execute one declared GraphRAG retrieval tool against Postgres/Neo4j."""
    if name == "hybrid_search":
        query = str(args.get("query") or "")
        top_k = max(1, min(int(args.get("top_k") or 10), 20))
        anchors = await hybrid_search(query, session=session, gateway=gateway, top_k=top_k)
        return {"anchors": [a.to_dict() for a in anchors]}

    if name == "cypher_expand":
        anchor_ids = [str(cid) for cid in (args.get("anchor_ids") or [])]
        hops = int(args.get("hops") or 2)
        limit = int(args.get("limit") or 30)
        return await cypher_expand_neighborhood(anchor_ids, hops=hops, limit=limit)

    if name == "find_contradictions":
        rows = await cypher_find_contradictions(
            method=args.get("method"),
            dataset=args.get("dataset"),
            arxiv_id=args.get("arxiv_id"),
            limit=int(args.get("limit") or 30),
        )
        return {"contradictions": rows}

    if name == "get_claim_evidence":
        claim_id = str(args.get("claim_id") or "")
        try:
            claim_uuid = UUID(claim_id)
        except ValueError:
            return {"error": f"Invalid claim_id UUID: {claim_id}"}

        stmt = (
            select(ClaimRecord, DocumentChunk.content)
            .outerjoin(DocumentChunk, ClaimRecord.chunk_id == DocumentChunk.chunk_id)
            .where(ClaimRecord.claim_id == claim_uuid)
        )
        row = (await session.execute(stmt)).first()
        neo_rows = await run_read_query(GET_CLAIM_DETAIL_QUERY, {"claim_id": claim_id})
        if row is None and not neo_rows:
            return {"error": f"Claim {claim_id} not found"}
        claim_obj = row[0] if row else None
        chunk_text = row[1] if row else ""
        return {
            "claim_id": claim_id,
            "arxiv_id": claim_obj.arxiv_id if claim_obj else None,
            "statement": claim_obj.statement if claim_obj else None,
            "conditions": claim_obj.conditions if claim_obj else {},
            "verbatim_chunk": chunk_text or "",
            "graph": neo_rows[0] if neo_rows else {},
        }

    return {"error": f"Unknown tool: {name}"}


def _format_anchor_blocks(anchors: list[AnchorClaim]) -> list[str]:
    blocks: list[str] = []
    for anchor in anchors:
        settings = (anchor.conditions or {}).get("settings") or {}
        methods = ", ".join((anchor.conditions or {}).get("methods") or [])
        datasets = ", ".join((anchor.conditions or {}).get("datasets") or [])
        metrics = ", ".join((anchor.conditions or {}).get("metrics") or [])
        snippet = anchor.chunk_content[:500]
        sec_label = anchor.section_ref or "n/a"
        blocks.append(
            f"- claim_id={anchor.claim_id} | [arXiv:{anchor.arxiv_id}, {sec_label}] "
            f"(rrf={anchor.rrf_score:.4f})\n"
            f"  Statement: {anchor.statement}\n"
            f"  Entities: methods=[{methods}] datasets=[{datasets}] metrics=[{metrics}]\n"
            f"  Settings: {json.dumps(settings, sort_keys=True)}\n"
            f"  Excerpt: {snippet}"
        )
    return blocks


async def _persist_query_trace(
    session: AsyncSession,
    *,
    trace_id: UUID,
    query: str,
    events: dict[str, Any],
) -> None:
    """Save query execution trace and telemetry into PostgreSQL query_traces."""
    stmt = pg_insert(QueryTrace).values(
        trace_id=trace_id,
        query=query,
        events=events,
    )
    await session.execute(stmt)
    await session.commit()


async def stream_graphrag_agent(
    query: str,
    *,
    session: AsyncSession,
    gateway: GeminiGateway,
    top_k: int = 10,
    filters: dict[str, Any] | None = None,
    max_tool_rounds: int = 4,
) -> AsyncIterator[dict[str, Any]]:
    """Run intent routing, hybrid search, tool-calling synthesis, grounding, and trace logging."""
    trace_id = uuid4()
    trace_events: list[dict[str, Any]] = []

    intent = await classify_query_intent(query, gateway)
    intent_event = {
        "type": "intent",
        "intent": str(intent.intent),
        "entities": intent.extracted_entities,
        "model": gateway.model_for_stage("fast"),
    }
    trace_events.append(intent_event)
    yield intent_event

    if intent.intent == QueryIntentType.OUT_OF_SCOPE:
        msg = (
            "This question is outside the ClaimGraph LLM post-training quantization "
            "research corpus."
        )
        token_evt = {"type": "token", "text": msg, "model": gateway.model_for_stage("fast")}
        grounding_evt = {
            "type": "grounding",
            "verified_citations": [],
            "dropped_sentences": 0,
        }
        trace_events.extend([token_evt, grounding_evt])
        yield token_evt
        yield grounding_evt
        await _persist_query_trace(
            session,
            trace_id=trace_id,
            query=query,
            events={
                "trace": trace_events,
                "gemini_calls": gateway.trace_collector.to_dicts(),
                "telemetry": gateway.trace_collector.summary(),
            },
        )
        yield {
            "type": "done",
            "trace_id": str(trace_id),
            "telemetry": gateway.trace_collector.summary(),
            "gemini_calls": gateway.trace_collector.to_dicts(),
        }
        return

    anchors = await hybrid_search(
        query,
        session=session,
        gateway=gateway,
        top_k=top_k,
        filters=filters,
    )
    anchor_call_evt = {
        "type": "tool_call",
        "name": "hybrid_search",
        "args": {"query": query, "top_k": top_k, "filters": filters or {}},
    }
    anchor_res_evt = {
        "type": "tool_result",
        "name": "hybrid_search",
        "count": len(anchors),
        "claim_ids": [a.claim_id for a in anchors],
    }
    trace_events.extend([anchor_call_evt, anchor_res_evt])
    yield anchor_call_evt
    yield anchor_res_evt

    valid_arxiv_ids = await load_grounded_arxiv_ids(session)
    prompt_text = build_synthesis_prompt(query, _format_anchor_blocks(anchors))
    conversation: list[Any] = [
        types.Content(role="user", parts=[types.Part.from_text(text=prompt_text)])
    ]
    tools = build_agent_tools()

    verified_citations: list[CitationRef] = []
    dropped_sentences = 0
    emitted_tokens = False

    async def _flush_stream_round(
        round_tools: list[Any] | None,
    ) -> tuple[list[Any], list[Any], str, list[dict[str, Any]]]:
        nonlocal dropped_sentences, emitted_tokens
        fn_calls: list[Any] = []
        model_parts: list[Any] = []
        sentence_buffer = ""
        active_model = gateway.model_for_stage("agent")
        emitted: list[dict[str, Any]] = []

        async for chunk in gateway.stream_agent_synthesis(conversation, tools=round_tools):
            if chunk.model:
                active_model = chunk.model
            if chunk.parts:
                model_parts.extend(chunk.parts)
            if chunk.function_calls:
                fn_calls.extend(chunk.function_calls)
            if chunk.text and not fn_calls:
                sentence_buffer += chunk.text
                sentences = split_sentences(sentence_buffer)
                if len(sentences) > 1:
                    for complete_sentence in sentences[:-1]:
                        ok, refs = verify_sentence_grounding(complete_sentence, valid_arxiv_ids)
                        if ok:
                            verified_citations.extend(refs)
                            emitted_tokens = True
                            emitted.append(
                                {
                                    "type": "token",
                                    "text": complete_sentence + " ",
                                    "model": active_model,
                                }
                            )
                        else:
                            dropped_sentences += 1
                    sentence_buffer = sentences[-1]
        return fn_calls, model_parts, sentence_buffer, emitted

    for _round_idx in range(max_tool_rounds):
        sentence_buffer = ""
        active_model = gateway.model_for_stage("agent")
        try:
            round_fn_calls, round_model_parts, sentence_buffer, round_tokens = (
                await _flush_stream_round(tools)
            )
            for tok_evt in round_tokens:
                yield tok_evt
        except Exception as exc:
            logger.warning("Agent synthesis interrupted mid-stream: %s", exc)
            err_evt = {"type": "error", "error": str(exc)}
            trace_events.append(err_evt)
            yield err_evt
            break

        if round_fn_calls:
            if not round_model_parts:
                round_model_parts = [
                    types.Part.from_function_call(
                        name=getattr(fc, "name", ""),
                        args=dict(getattr(fc, "args", None) or {}),
                    )
                    for fc in round_fn_calls
                ]
            conversation.append(types.Content(role="model", parts=round_model_parts))

            response_parts: list[types.Part] = []
            for fc in round_fn_calls:
                tool_name = str(getattr(fc, "name", ""))
                tool_args = dict(getattr(fc, "args", None) or {})
                call_evt = {"type": "tool_call", "name": tool_name, "args": tool_args}
                trace_events.append(call_evt)
                yield call_evt

                tool_output = await execute_agent_tool(
                    tool_name,
                    tool_args,
                    session=session,
                    gateway=gateway,
                )
                result_evt = {
                    "type": "tool_result",
                    "name": tool_name,
                    "summary": {
                        k: (len(v) if isinstance(v, list) else v)
                        for k, v in tool_output.items()
                        if k != "verbatim_chunk"
                    },
                }
                trace_events.append(result_evt)
                yield result_evt

                response_parts.append(
                    types.Part.from_function_response(name=tool_name, response=tool_output)
                )

            conversation.append(types.Content(role="user", parts=response_parts))
            continue

        # Final round: flush any remaining text in sentence_buffer through grounding guard.
        for tail_sentence in split_sentences(sentence_buffer.strip()):
            ok, refs = verify_sentence_grounding(tail_sentence, valid_arxiv_ids)
            if ok:
                verified_citations.extend(refs)
                emitted_tokens = True
                yield {
                    "type": "token",
                    "text": tail_sentence + " ",
                    "model": active_model,
                }
            else:
                dropped_sentences += 1
        break

    # If the agent spent all tool rounds gathering evidence, run one synthesis-only pass.
    if not emitted_tokens:
        try:
            _fc, _mp, tail_buf, final_tokens = await _flush_stream_round(None)
            for tok_evt in final_tokens:
                yield tok_evt
            for tail_sentence in split_sentences(tail_buf.strip()):
                ok, refs = verify_sentence_grounding(tail_sentence, valid_arxiv_ids)
                if ok:
                    verified_citations.extend(refs)
                    yield {
                        "type": "token",
                        "text": tail_sentence + " ",
                        "model": gateway.model_for_stage("agent"),
                    }
                else:
                    dropped_sentences += 1
        except Exception as exc:
            logger.warning("Final synthesis pass failed: %s", exc)
            err_evt = {"type": "error", "error": str(exc)}
            trace_events.append(err_evt)
            yield err_evt

    grounding_evt = {
        "type": "grounding",
        "verified_citations": [
            {"arxiv_id": ref.arxiv_id, "section_ref": ref.section_ref} for ref in verified_citations
        ],
        "dropped_sentences": dropped_sentences,
    }
    trace_events.append(grounding_evt)
    yield grounding_evt

    telemetry = gateway.trace_collector.summary()
    gemini_calls = gateway.trace_collector.to_dicts()
    await _persist_query_trace(
        session,
        trace_id=trace_id,
        query=query,
        events={
            "trace": trace_events,
            "gemini_calls": gemini_calls,
            "telemetry": telemetry,
        },
    )

    yield {
        "type": "done",
        "trace_id": str(trace_id),
        "telemetry": telemetry,
        "gemini_calls": gemini_calls,
    }


__all__ = [
    "AgentTraceEvent",
    "build_agent_tools",
    "build_synthesis_prompt",
    "classify_query_intent",
    "execute_agent_tool",
    "stream_graphrag_agent",
]
