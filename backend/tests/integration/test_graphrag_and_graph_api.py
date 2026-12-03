"""Tests for Hybrid RRF retrieval, bounded Cypher, grounding guard, and Graph/Query APIs."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from fastapi.testclient import TestClient

from app.gemini.gateway import AgentStreamChunk, TraceCollector
from app.gemini.schemas import QueryIntent, QueryIntentType
from app.main import create_app
from app.retrieval.agent import stream_graphrag_agent
from app.retrieval.cypher_templates import (
    MAX_HOPS,
    MAX_LIMIT,
    build_expand_query,
    clamp_hops,
    clamp_limit,
    cypher_expand_neighborhood,
    cypher_find_contradictions,
)
from app.retrieval.grounding import filter_grounded_sentences, verify_and_filter_text
from app.retrieval.hybrid import AnchorClaim, reciprocal_rank_fusion


def test_rrf_fusion_deduplicates_within_list_and_ranks_overlap_highest() -> None:
    """RRF (k=60) ignores duplicates inside one list and prioritizes multi-list hits."""
    dense_claims = ["c1", "c1", "c2", "c3"]
    dense_chunks = ["c3", "c2"]
    lexical = ["c2", "c4"]

    fused = reciprocal_rank_fusion([dense_claims, dense_chunks, lexical], k=60, top_n=2)
    assert len(fused) == 2
    assert fused[0][0] == "c2"  # present in all 3 lists
    assert fused[0][1] > fused[1][1]


async def test_cypher_templates_enforce_hop_and_limit_bounds() -> None:
    """Cypher helpers must clamp hops <= 3 and limit <= 30 and remain strictly parameterised."""
    assert clamp_hops(10) == MAX_HOPS == 3
    assert clamp_hops(0) == 1
    assert clamp_limit(500) == MAX_LIMIT == 30
    assert clamp_limit(-5) == 1
    assert "*1..3" in build_expand_query(99)

    with patch(
        "app.retrieval.cypher_templates.run_read_query", new=AsyncMock(return_value=[])
    ) as m:
        res = await cypher_expand_neighborhood(["c1"], hops=10, limit=999)
        assert res["hops"] == 3
        assert res["limit"] == 30
        assert m.await_args.args[1] == {"anchor_ids": ["c1"], "limit": 30}

        await cypher_find_contradictions(method="GPTQ", limit=200)
        assert m.await_args.args[1]["limit"] == 30


async def test_sentence_grounding_strips_fake_arxiv_ids_against_postgres() -> None:
    """Sentences citing unverified/fake arXiv IDs must be stripped before UI delivery."""
    text = (
        "GPTQ achieves 5.63 perplexity on WikiText2 [arXiv:2210.17323, Sec. 4.1]. "
        "HallucinatedNet gets 0.1 perplexity [arXiv:9999.99999, Sec. 2]. "
        "LLaMA3 loses accuracy at 2-bit [arXiv:2404.14047]."
    )

    mock_scalars = MagicMock()
    mock_scalars.all.return_value = ["2210.17323", "2404.14047"]
    mock_result = MagicMock()
    mock_result.scalars.return_value = mock_scalars
    mock_session = MagicMock()
    mock_session.execute = AsyncMock(return_value=mock_result)

    grounded = await verify_and_filter_text(text, session=mock_session)
    assert grounded.dropped_sentences == 1
    assert "9999.99999" not in grounded.grounded_text
    assert "2210.17323" in grounded.grounded_text
    assert "2404.14047" in grounded.grounded_text
    assert [c.arxiv_id for c in grounded.verified_citations] == ["2210.17323", "2404.14047"]

    # Sync helper check
    sync_res = filter_grounded_sentences(text, {"2210.17323"})
    assert sync_res.dropped_sentences == 2


def test_graph_endpoint_filters_and_deduplicates_edges() -> None:
    """GET /graph returns {nodes, edges, stats} with filters and deduplicated undirected edges."""
    neo_rows = [
        {
            "p": {"arxiv_id": "2210.17323", "title": "GPTQ", "year": 2022},
            "c": {"claim_id": "c1", "statement": "GPTQ 4-bit", "claim_type": "empirical_result"},
            "r": {"label": "CONDITIONAL_NUANCE", "condition_delta": "4-bit vs 2-bit"},
            "rel_type": "CONTRADICTS",
            "rel_start": "c1",
            "rel_end": "c2",
            "other": {
                "claim_id": "c2",
                "statement": "LLaMA3 2-bit",
                "claim_type": "empirical_result",
            },
            "methods": ["GPTQ"],
            "datasets": ["WikiText2"],
            "metrics": ["perplexity"],
        },
        {
            "p": {"arxiv_id": "2404.14047", "title": "LLaMA3 Quant", "year": 2024},
            "c": {"claim_id": "c2", "statement": "LLaMA3 2-bit", "claim_type": "empirical_result"},
            "r": {"label": "CONDITIONAL_NUANCE", "condition_delta": "4-bit vs 2-bit"},
            "rel_type": "CONTRADICTS",
            "rel_start": "c1",
            "rel_end": "c2",
            "other": {
                "claim_id": "c1",
                "statement": "GPTQ 4-bit",
                "claim_type": "empirical_result",
            },
            "methods": ["GPTQ"],
            "datasets": ["WikiText2"],
            "metrics": ["perplexity"],
        },
    ]

    app = create_app()
    client = TestClient(app)
    with patch("app.api.graph.run_read_query", new=AsyncMock(return_value=neo_rows)) as mock_q:
        resp = client.get(
            "/graph?year_min=2022&year_max=2025&method=GPTQ&dataset=WikiText2&edge_type=CONDITIONAL_NUANCE&limit=50"
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["stats"]["node_count"] == 2
    assert body["stats"]["edge_count"] == 1  # undirected duplicate collapsed
    assert body["stats"]["edge_type_counts"] == {"CONDITIONAL_NUANCE": 1}
    assert mock_q.await_args.args[1] == {
        "year_min": 2022,
        "year_max": 2025,
        "method": "GPTQ",
        "dataset": "WikiText2",
        "edge_type": "CONDITIONAL_NUANCE",
        "limit": 50,
    }


def test_claim_detail_endpoint_returns_neo4j_postgres_and_presigned_url() -> None:
    """GET /claims/{claim_id} combines Neo4j graph details, Postgres chunk text, and PDF URL."""
    claim_id = str(uuid4())
    chunk_id = str(uuid4())
    neo_rows = [
        {
            "p": {"arxiv_id": "2210.17323", "title": "GPTQ", "s3_key": "papers/2210.17323.pdf"},
            "c": {
                "claim_id": claim_id,
                "statement": "GPTQ 4-bit",
                "claim_type": "empirical_result",
            },
            "methods": [{"canonical_name": "GPTQ"}],
            "evaluations": [
                {"dataset": {"canonical_name": "WikiText2"}, "score": None, "split": None}
            ],
            "metrics": [{"name": "perplexity"}],
            "claim_edges": [
                {
                    "edge_type": "CONTRADICTS",
                    "label": "CONDITIONAL_NUANCE",
                    "condition_delta": "4-bit vs 2-bit",
                    "other_claim_id": "c2",
                }
            ],
        }
    ]
    pg_claim = SimpleNamespace(
        claim_id=claim_id,
        chunk_id=chunk_id,
        conditions={"methods": ["GPTQ"], "section_ref": "Section 4.1"},
    )
    pg_paper = SimpleNamespace(
        arxiv_id="2210.17323",
        title="GPTQ",
        s3_pdf_key="papers/2210.17323.pdf",
    )

    mock_res = MagicMock()
    mock_res.first.return_value = (pg_claim, "Verbatim chunk text from Section 4.1.", pg_paper)
    mock_session = MagicMock()
    mock_session.execute = AsyncMock(return_value=mock_res)
    session_ctx = AsyncMock()
    session_ctx.__aenter__.return_value = mock_session
    mock_factory = MagicMock(return_value=session_ctx)

    app = create_app()
    client = TestClient(app)
    with (
        patch("app.api.graph.run_read_query", new=AsyncMock(return_value=neo_rows)),
        patch("app.api.graph.get_session_factory", return_value=mock_factory),
        patch("app.api.graph.create_presigned_url", return_value="file:///local/2210.17323.pdf"),
    ):
        resp = client.get(f"/claims/{claim_id}")

    assert resp.status_code == 200
    body = resp.json()
    assert body["claim"]["claim_id"] == claim_id
    assert body["chunk"]["content"] == "Verbatim chunk text from Section 4.1."
    assert body["pdf_url"] == "file:///local/2210.17323.pdf"
    assert len(body["edges"]) == 1


async def test_graphrag_agent_and_query_sse_tool_calls_grounding_and_trace() -> None:
    """Agent executes tool calls, strips ungrounded sentence, emits SSE events, and logs trace."""
    trace = TraceCollector()
    mock_gateway = MagicMock()
    mock_gateway.trace_collector = trace
    mock_gateway.model_for_stage.side_effect = lambda stage: {
        "fast": "gemini-3.5-flash-lite",
        "agent": "gemini-4-hydrogen",
        "embed": "gemini-embedding-001",
    }[stage]
    mock_gateway.classify_fast = AsyncMock(
        return_value=QueryIntent(intent=QueryIntentType.COMPARE, extracted_entities=["GPTQ"])
    )

    fn_call = SimpleNamespace(name="cypher_expand", args={"anchor_ids": ["c1"], "hops": 2})

    async def _round_1_stream(*_args, **_kwargs):
        yield AgentStreamChunk(function_calls=[fn_call], model="gemini-4-hydrogen", is_final=False)
        yield AgentStreamChunk(model="gemini-4-hydrogen", is_final=True)

    async def _round_2_stream(*_args, **_kwargs):
        yield AgentStreamChunk(
            text="GPTQ preserves 4-bit accuracy [arXiv:2210.17323, Sec. 4.1]. ",
            model="gemini-4-hydrogen",
            is_final=False,
        )
        yield AgentStreamChunk(
            text="InventedMethod breaks everything [arXiv:9999.99999, Sec. 9].",
            model="gemini-4-hydrogen",
            is_final=False,
        )
        yield AgentStreamChunk(model="gemini-4-hydrogen", is_final=True)

    mock_gateway.stream_agent_synthesis = MagicMock(
        side_effect=[_round_1_stream(), _round_2_stream()]
    )

    mock_session = MagicMock()
    mock_session.execute = AsyncMock()
    mock_session.commit = AsyncMock()

    anchors = [
        AnchorClaim(
            claim_id="c1",
            arxiv_id="2210.17323",
            chunk_id="ch1",
            statement="GPTQ preserves 4-bit accuracy.",
            claim_type="empirical_result",
            section_ref="Section 4.1",
            conditions={"methods": ["GPTQ"], "datasets": ["WikiText2"], "metrics": ["perplexity"]},
            rrf_score=0.032,
            chunk_content="GPTQ preserves 4-bit accuracy on WikiText2.",
        )
    ]

    with (
        patch("app.retrieval.agent.hybrid_search", new=AsyncMock(return_value=anchors)),
        patch(
            "app.retrieval.agent.load_grounded_arxiv_ids",
            new=AsyncMock(return_value={"2210.17323"}),
        ),
        patch(
            "app.retrieval.agent.execute_agent_tool",
            new=AsyncMock(return_value={"hops": 2, "limit": 30, "results": []}),
        ),
    ):
        events = [
            ev
            async for ev in stream_graphrag_agent(
                "Compare GPTQ on WikiText2",
                session=mock_session,
                gateway=mock_gateway,
            )
        ]

    event_types = [e["type"] for e in events]
    assert "intent" in event_types
    assert "tool_call" in event_types
    assert "tool_result" in event_types
    assert "token" in event_types
    assert "grounding" in event_types
    assert event_types[-1] == "done"

    emitted_text = "".join(e["text"] for e in events if e["type"] == "token")
    assert "2210.17323" in emitted_text
    assert "9999.99999" not in emitted_text

    grounding_evt = next(e for e in events if e["type"] == "grounding")
    assert grounding_evt["dropped_sentences"] == 1
    assert grounding_evt["verified_citations"][0]["arxiv_id"] == "2210.17323"
    # query_traces insert executed
    mock_session.execute.assert_awaited_once()
