"""Integration tests for gap discovery, Reviewer #2 audit, exports, and structured fallback."""

from datetime import UTC, date, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from fastapi.testclient import TestClient
from google.genai.errors import APIError

from app.config import Settings
from app.db.postgres import ClaimRecord, Paper
from app.gaps.structural_holes import generate_thesis_gaps
from app.gemini.gateway import GeminiGateway
from app.gemini.schemas import (
    ClaimConditions,
    ClaimType,
    CounterClaimFinding,
    DraftEntitiesExtraction,
    ExtractedClaim,
    ExtractedPaper,
    GapSynthesisResult,
    MissingBaseline,
    ReviewerAuditResult,
    ThesisProposal,
)
from app.main import create_app


def _make_mock_session_factory(valid_ids: set[str], papers: list[Paper] | None = None):
    """Build a mock async session factory supporting grounding and paper/claim queries."""
    mock_session = MagicMock()
    papers_list = papers or []

    async def _fake_execute(stmt):
        sql_text = str(stmt)
        result = MagicMock()
        if "FROM papers" in sql_text and "JOIN document_chunks" in sql_text:
            result.scalars.return_value.all.return_value = list(valid_ids)
        elif "FROM claims" in sql_text:
            fake_claim = ClaimRecord(
                claim_id=uuid4(),
                arxiv_id=next(iter(valid_ids), "2306.00978"),
                chunk_id=uuid4(),
                statement="AWQ retains FP16 perplexity on WikiText2 at W4A16.",
                claim_type="empirical_result",
                conditions={"bit_width": "W4A16"},
            )
            result.all.return_value = [(fake_claim, "Section 4.1")]
        else:
            result.scalars.return_value.all.return_value = papers_list
        return result

    mock_session.execute = AsyncMock(side_effect=_fake_execute)

    ctx = MagicMock()

    async def _aenter():
        return mock_session

    async def _aexit(*_args):
        return False

    ctx.__aenter__.side_effect = _aenter
    ctx.__aexit__.side_effect = _aexit
    return MagicMock(return_value=ctx), mock_session


async def test_generate_structured_synthesis_fallback_cascade() -> None:
    """Structured synthesis cascades 429/503 across fallback models and logs telemetry."""
    settings = Settings(
        gemini_api_key="test-key",
        gemini_model_agent="gemini-4-hydrogen",
        gemini_model_extract_fallback="gemini-3.8-flash",
        gemini_model_fast="gemini-3.5-flash-lite",
        gemini_max_retries=1,
        gemini_retry_base_delay=0.01,
    )
    called_models: list[str] = []
    expected = GapSynthesisResult(
        proposals=[
            ThesisProposal(
                title="Evaluate SpinQuant on LongBench",
                problem_statement=(
                    "SpinQuant lacks long-context evaluation [arXiv:2405.16406, Sec. 4]."
                ),
                untested_pair="SpinQuant x LongBench",
                target_dataset="LongBench",
                target_metrics=["Perplexity", "Accuracy"],
                starter_baselines=["AWQ", "GPTQ"],
                rationale="High centrality gap.",
                supporting_arxiv_ids=["2405.16406"],
            )
        ]
    )

    async def _fake_generate_content(*, model, contents, config):
        del contents, config
        called_models.append(model)
        if model == "gemini-4-hydrogen":
            raise APIError(503, {"error": {"message": "Service unavailable"}})
        if model == "gemini-3.8-flash":
            raise APIError(429, {"error": {"message": "Quota exceeded"}})
        return SimpleNamespace(
            text=expected.model_dump_json(),
            parsed=expected,
            usage_metadata=SimpleNamespace(prompt_token_count=120, candidates_token_count=80),
        )

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content=_fake_generate_content))
    )
    gateway = GeminiGateway(settings=settings, client=fake_client)
    res = await gateway.generate_structured_synthesis("Find thesis gaps", schema=GapSynthesisResult)

    assert len(res.proposals) == 1
    model_sequence = [
        m for idx, m in enumerate(called_models) if idx == 0 or m != called_models[idx - 1]
    ]
    assert model_sequence == [
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
    ]
    records = gateway.trace_collector.to_dicts()
    assert len(records) == 3
    assert records[-1]["model"] == "gemini-3.5-flash-lite"
    assert records[-1]["fallback_from"] == "gemini-4-hydrogen"
    assert records[-1]["status"] == "ok"


async def test_post_gaps_synthesizes_grounded_proposals_and_subgraph() -> None:
    """POST /gaps returns grounded proposals, holes, conflict clusters, subgraph, and trace."""
    mock_factory, _session = _make_mock_session_factory({"2306.00978", "2405.16406"})

    holes = [
        {
            "method": "SpinQuant",
            "dataset": "LongBench",
            "method_degree": 5,
            "dataset_degree": 4,
            "centrality_score": 20,
            "known_metrics": ["Perplexity", "Accuracy"],
            "method_claims": [
                {
                    "claim_id": "c-1",
                    "arxiv_id": "2405.16406",
                    "section_ref": "Section 4.1",
                    "statement": "SpinQuant reduces INT4 WikiText2 perplexity.",
                }
            ],
            "dataset_claims": [
                {
                    "claim_id": "c-2",
                    "arxiv_id": "2306.00978",
                    "section_ref": "Section 5",
                    "statement": "AWQ shows degradation at 32k context.",
                }
            ],
        }
    ]
    clusters = [
        {
            "method": "AWQ",
            "dataset": "WikiText2",
            "contradiction_count": 2,
            "limitation_count": 1,
            "total_claims": 5,
            "density_score": 5,
            "metrics": ["Perplexity"],
            "cluster_claims": [],
            "conflict_edges": [],
        }
    ]
    subgraph_rows = [
        {
            "p": {"arxiv_id": "2405.16406", "title": "SpinQuant", "year": 2024},
            "c": {"claim_id": "c-1", "statement": "SpinQuant claim", "section_ref": "Section 4.1"},
            "r": {"label": "CONDITIONAL_NUANCE", "condition_delta": "context=32k"},
            "rel_type": "CONTRADICTS",
            "rel_start": "c-1",
            "rel_end": "c-2",
            "other": {"claim_id": "c-2", "statement": "AWQ claim"},
            "op": {"arxiv_id": "2306.00978", "title": "AWQ", "year": 2023},
            "methods": ["SpinQuant"],
            "datasets": ["WikiText2"],
            "metrics": ["Perplexity"],
        }
    ]

    llm_output = GapSynthesisResult(
        proposals=[
            ThesisProposal(
                title="Long-Context Rotation Quantization",
                problem_statement=(
                    "SpinQuant improves short-context PPL [arXiv:2405.16406, Sec. 4.1]. "
                    "Fake paper claims magic gains [arXiv:9999.99999, Sec. 1]."
                ),
                untested_pair="SpinQuant x LongBench",
                target_dataset="LongBench",
                target_metrics=["Perplexity"],
                starter_baselines=["AWQ"],
                rationale=(
                    "Bridges rotation invariance with long context [arXiv:2306.00978, Sec. 5]."
                ),
                supporting_arxiv_ids=["2405.16406", "9999.99999"],
            )
        ]
    )

    mock_gateway = MagicMock()
    mock_gateway.generate_structured_synthesis = AsyncMock(return_value=llm_output)
    mock_gateway.trace_collector.summary.return_value = {"calls": 1, "total_tokens": 250}
    mock_gateway.trace_collector.to_dicts.return_value = [{"task": "structured_synthesis"}]

    async def _fake_cypher(cypher, params=None):
        del params
        if "NOT EXISTS" in cypher:
            return holes
        if "contradiction_count" in cypher:
            return clusters
        return subgraph_rows

    app = create_app()
    client = TestClient(app)
    with (
        patch("app.api.gaps.get_session_factory", return_value=mock_factory),
        patch("app.api.gaps.GeminiGateway", return_value=mock_gateway),
        patch("app.gaps.structural_holes.run_read_query", side_effect=_fake_cypher),
    ):
        resp = client.post("/gaps", json={"topic": "quantization", "limit": 5})

    assert resp.status_code == 200
    body = resp.json()
    assert len(body["proposals"]) == 1
    proposal = body["proposals"][0]
    assert "9999.99999" not in proposal["problem_statement"]
    assert "9999.99999" not in proposal["supporting_arxiv_ids"]
    assert "2405.16406" in proposal["supporting_arxiv_ids"]
    assert "2306.00978" in proposal["supporting_arxiv_ids"]
    assert body["grounding"]["dropped_sentences"] == 1
    assert body["subgraph"]["stats"]["node_count"] == 2
    assert body["subgraph"]["stats"]["edge_count"] == 1
    assert body["trace"]["summary"]["calls"] == 1

    # Also test generate_thesis_gaps empty branch directly
    with patch("app.gaps.structural_holes.run_read_query", new=AsyncMock(return_value=[])):
        empty_res = await generate_thesis_gaps(session=_session, gateway=mock_gateway)
        assert empty_res["proposals"] == []


def test_post_review_abstract_pdf_and_bibtex_grounding() -> None:
    """POST /review audits abstracts and PDFs, strips unverified claims, and generates BibTeX."""
    paper_awq = Paper(
        arxiv_id="2306.00978",
        title="AWQ: Activation-aware Weight Quantization for LLM Compression",
        authors=["Ji Lin", "Jiaming Tang"],
        published_date=date(2023, 6, 1),
        abstract="AWQ protects salient weights.",
        s3_pdf_key="papers/2306.00978.pdf",
        ingestion_status="completed",
        created_at=datetime.now(UTC),
    )
    mock_factory, _ = _make_mock_session_factory({"2306.00978"}, papers=[paper_awq])

    mock_gateway = MagicMock()
    mock_gateway.classify_fast = AsyncMock(
        return_value=DraftEntitiesExtraction(
            methods=["MyQuant"],
            datasets=["WikiText2"],
            metrics=["Perplexity"],
            hypotheses=["MyQuant achieves lossless W4A16 on WikiText2."],
        )
    )
    mock_gateway.extract_paper_pdf = AsyncMock(
        return_value=ExtractedPaper(
            title="Draft PDF Paper",
            core_contribution="Draft W4A16 quantization method on WikiText2.",
            claims=[
                ExtractedClaim(
                    statement="Draft method beats FP16 on WikiText2.",
                    section_ref="Section 1",
                    verbatim_span="Our method beats FP16.",
                    claim_type=ClaimType.EMPIRICAL_RESULT,
                    methods=["MyQuant"],
                    datasets=["WikiText2"],
                    metrics=["Perplexity"],
                    conditions=ClaimConditions(bit_width="W4A16"),
                )
            ],
        )
    )
    mock_gateway.generate_structured_synthesis = AsyncMock(
        return_value=ReviewerAuditResult(
            summary=(
                "Missing AWQ baseline on WikiText2 [arXiv:2306.00978, Sec. 4]. "
                "Bogus claim [arXiv:0000.00000, Sec. 2]."
            ),
            critique_items=[
                "Compare against AWQ under W4A16 [arXiv:2306.00978, Sec. 4].",
                "Bogus critique [arXiv:0000.00000, Sec. 3].",
            ],
            missing_baselines=[
                MissingBaseline(
                    method="AWQ",
                    dataset="WikiText2",
                    arxiv_id="2306.00978",
                    reported_metric="5.78 PPL",
                ),
                MissingBaseline(
                    method="FakeMethod",
                    dataset="WikiText2",
                    arxiv_id="0000.00000",
                ),
            ],
            counter_claims=[
                CounterClaimFinding(
                    arxiv_id="2306.00978",
                    statement=(
                        "W4A16 sensitivity depends on calibration set [arXiv:2306.00978, Sec. 4]."
                    ),
                    condition_delta="calibration=Pile",
                ),
                CounterClaimFinding(
                    arxiv_id="0000.00000",
                    statement="Fabricated counter-claim.",
                ),
            ],
        )
    )
    mock_gateway.trace_collector.summary.return_value = {"calls": 2, "total_tokens": 410}
    mock_gateway.trace_collector.to_dicts.return_value = [{"task": "classify_fast"}]

    baseline_rows = [
        {
            "method": "AWQ",
            "dataset": "WikiText2",
            "arxiv_id": "2306.00978",
            "claim_id": "c-awq",
            "statement": "AWQ achieves 5.78 PPL.",
            "section_ref": "Section 4",
            "quantitative_value": "5.78",
            "metrics": ["Perplexity"],
        }
    ]
    counter_rows = [
        {
            "arxiv_id": "2306.00978",
            "claim_id": "c-awq",
            "statement": "Calibration matters.",
            "claim_type": "limitation",
            "section_ref": "Section 4",
            "kind": "LIMITATION",
            "condition_delta": "calibration=Pile",
            "explanation": None,
            "opposing_arxiv_id": None,
            "opposing_statement": None,
        }
    ]

    async def _fake_neo4j(cypher, params=None):
        del params
        if "EVALUATED_ON]->(d:Dataset)" in cypher and "none(" in cypher:
            return baseline_rows
        return counter_rows

    app = create_app()
    client = TestClient(app)
    with (
        patch("app.api.review.get_session_factory", return_value=mock_factory),
        patch("app.api.review.GeminiGateway", return_value=mock_gateway),
        patch("app.api.review.run_read_query", side_effect=_fake_neo4j),
    ):
        # 1. JSON abstract path
        resp_json = client.post(
            "/review",
            json={"abstract": "We propose MyQuant for W4A16 quantization evaluated on WikiText2."},
        )
        assert resp_json.status_code == 200
        data = resp_json.json()
        assert "0000.00000" not in data["summary"]
        assert len(data["critique_items"]) == 1
        assert len(data["missing_baselines"]) == 1
        assert data["missing_baselines"][0]["method"] == "AWQ"
        assert len(data["counter_claims"]) == 1
        assert len(data["bibtex_entries"]) == 1
        assert "@article{claimgraph_2306_00978," in data["bibtex_entries"][0]
        assert data["grounding"]["dropped_sentences"] >= 2

        # 2. Multipart PDF upload path
        resp_pdf = client.post(
            "/review",
            files={"file": ("draft.pdf", b"%PDF-1.4\n%mock pdf bytes", "application/pdf")},
        )
        assert resp_pdf.status_code == 200
        assert mock_gateway.extract_paper_pdf.await_count == 1

        # 3. Invalid non-PDF upload rejected cleanly
        resp_bad = client.post(
            "/review",
            files={"file": ("bad.txt", b"NOT_A_PDF", "text/plain")},
        )
        assert resp_bad.status_code == 400


def test_export_markdown_and_bibtex_persist_to_local_s3(tmp_path, monkeypatch) -> None:
    """GET /export/{kind} generates Markdown or BibTeX, writes to local S3, and returns URL."""
    monkeypatch.setenv("ENVIRONMENT", "local")
    monkeypatch.setenv("LOCAL_S3_DIR", str(tmp_path / "local_s3"))

    from app.config import get_settings

    get_settings.cache_clear()

    paper = Paper(
        arxiv_id="2306.00978",
        title="AWQ: Activation-aware Weight Quantization",
        authors=["Ji Lin", "Song Han"],
        published_date=date(2023, 6, 1),
        abstract="Salient weight protection.",
        s3_pdf_key="papers/2306.00978.pdf",
        ingestion_status="completed",
        created_at=datetime.now(UTC),
    )
    mock_factory, _ = _make_mock_session_factory({"2306.00978"}, papers=[paper])

    app = create_app()
    client = TestClient(app)
    with (
        patch("app.api.gaps.get_session_factory", return_value=mock_factory),
        patch("app.api.gaps.find_unexplored_combinations", new=AsyncMock(return_value=[])),
        patch("app.api.gaps.find_high_conflict_clusters", new=AsyncMock(return_value=[])),
    ):
        bib_resp = client.get("/export/bibtex")
        md_resp = client.get("/export/markdown?arxiv_ids=2306.00978")
        bad_resp = client.get("/export/unknown")

    get_settings.cache_clear()

    assert bib_resp.status_code == 200
    bib_data = bib_resp.json()
    assert bib_data["kind"] == "bibtex"
    assert bib_data["s3_key"].startswith("exports/")
    assert "@article{claimgraph_2306_00978," in bib_data["content"]
    assert (tmp_path / "local_s3" / bib_data["s3_key"]).is_file()

    assert md_resp.status_code == 200
    md_data = md_resp.json()
    assert md_data["kind"] == "markdown"
    assert "# ClaimGraph Literature Briefing" in md_data["content"]
    assert "[2306.00978]" in md_data["content"]
    assert (tmp_path / "local_s3" / md_data["s3_key"]).is_file()

    assert bad_resp.status_code == 400
