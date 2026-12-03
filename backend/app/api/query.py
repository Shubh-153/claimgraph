"""GraphRAG natural-language query endpoint with SSE streaming."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.db.postgres import get_session_factory
from app.gemini.gateway import GeminiGateway
from app.retrieval.agent import stream_graphrag_agent

router = APIRouter()


class QueryRequest(BaseModel):
    """Natural-language GraphRAG query payload."""

    query: str = Field(..., min_length=1)
    filters: dict[str, Any] | None = None
    top_k: int = Field(default=10, ge=1, le=25)


@router.post("/query")
async def query_graphrag(request: QueryRequest) -> StreamingResponse:
    """Execute hybrid retrieval + Neo4j traversal and stream grounded synthesis via SSE."""
    factory = get_session_factory()
    gateway = GeminiGateway()

    async def event_stream() -> AsyncIterator[str]:
        async with factory() as session:
            async for event in stream_graphrag_agent(
                request.query,
                session=session,
                gateway=gateway,
                top_k=request.top_k,
                filters=request.filters,
            ):
                yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
