"""Unit tests for GeminiGateway routing, schemas, retries, streaming, and telemetry."""

import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from google.genai import errors, types

from app.config import Settings
from app.gemini.gateway import GeminiGateway, GeminiKeyPool, TraceCollector
from app.gemini.schemas import (
    AliasResolutionDecision,
    ClaimType,
    ExtractedPaper,
    QueryIntent,
    QueryIntentType,
)


def _make_settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "gemini_api_key": "test-api-key",
        "gemini_model_extract": "gemini-4-hydrogen",
        "gemini_model_extract_fallback": "gemini-3.8-flash",
        "gemini_model_fast": "gemini-3.5-flash-lite",
        "gemini_model_agent": "gemini-4-hydrogen",
        "gemini_model_embed": "gemini-embedding-2",
        "gemini_embed_dims": 768,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _make_mock_client() -> MagicMock:
    client = MagicMock()
    client.aio = MagicMock()
    client.aio.models = MagicMock()
    client.aio.models.generate_content = AsyncMock()
    client.aio.models.generate_content_stream = AsyncMock()
    client.aio.models.embed_content = AsyncMock()
    client.aio.files = MagicMock()
    client.aio.files.upload = AsyncMock(
        return_value=SimpleNamespace(
            name="files/mock-pdf-123",
            uri="https://generativelanguage.googleapis.com/v1beta/files/mock-pdf-123",
        )
    )
    client.aio.files.delete = AsyncMock()
    return client


async def test_extract_paper_pdf_bytes_and_path(tmp_path: Path) -> None:
    """extract_paper_pdf should send PDF bytes, thinking MEDIUM, and parse ExtractedPaper."""
    sample_paper = ExtractedPaper(
        title="AWQ: Activation-aware Weight Quantization",
        authors=["Ji Lin"],
        year=2023,
        core_contribution="Protects 1% salient weights during INT4 quantization.",
        claims=[
            {
                "statement": "AWQ preserves WikiText-2 perplexity at 4-bit.",
                "claim_type": ClaimType.EMPIRICAL_RESULT,
                "methods": ["AWQ"],
                "datasets": ["WikiText-2"],
                "metrics": ["Perplexity"],
                "conditions": {"bits": "4"},
                "quantitative_value": "5.78",
                "section_ref": "Sec. 4.1",
                "verbatim_span": "AWQ achieves 5.78 perplexity on WikiText-2.",
            }
        ],
        sections=[{"section_ref": "Sec. 4.1", "content": "AWQ achieves 5.78 perplexity."}],
    )

    mock_client = _make_mock_client()
    mock_client.aio.models.generate_content.return_value = SimpleNamespace(
        text=sample_paper.model_dump_json(),
        usage_metadata=SimpleNamespace(
            prompt_token_count=1200,
            candidates_token_count=350,
            thoughts_token_count=90,
            total_token_count=1640,
        ),
    )

    trace = TraceCollector()
    gateway = GeminiGateway(
        settings=_make_settings(),
        client=mock_client,
        trace_collector=trace,
    )

    pdf_path = tmp_path / "awq.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 mock content")

    parsed = await gateway.extract_paper_pdf(pdf_path, prompt="Extract claims.")
    assert parsed.title == sample_paper.title
    assert len(parsed.claims) == 1
    assert parsed.claims[0].claim_type == ClaimType.EMPIRICAL_RESULT

    upload_kwargs = mock_client.aio.files.upload.call_args.kwargs
    assert isinstance(upload_kwargs["file"], io.BytesIO)
    assert upload_kwargs["file"].getvalue() == b"%PDF-1.4 mock content"
    assert upload_kwargs["config"] == {"mime_type": "application/pdf"}
    mock_client.aio.files.delete.assert_awaited_once_with(name="files/mock-pdf-123")

    call_kwargs = mock_client.aio.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-4-hydrogen"
    assert call_kwargs["contents"][0] == "Extract claims."
    assert call_kwargs["contents"][1].name == "files/mock-pdf-123"
    config = call_kwargs["config"]
    assert config.response_mime_type == "application/json"
    assert config.response_schema is ExtractedPaper
    assert config.thinking_config == types.ThinkingConfig(thinking_level="MEDIUM")
    assert config.automatic_function_calling == types.AutomaticFunctionCallingConfig(disable=True)

    assert len(trace.records) == 1
    rec = trace.records[0]
    assert rec.stage == "extract"
    assert rec.model == "gemini-4-hydrogen"
    assert rec.prompt_tokens == 1200
    assert rec.completion_tokens == 350
    assert rec.thoughts_tokens == 90
    assert rec.total_tokens == 1640
    assert rec.status == "ok"


async def test_classify_fast_uses_fast_model_from_config() -> None:
    """classify_fast should route to GEMINI_MODEL_FAST and validate schema output."""
    decision = AliasResolutionDecision(
        is_same_entity=True,
        canonical_name="ImageNet-1K",
        reason="ILSVRC-2012 is the standard alias for ImageNet-1K.",
    )
    intent = QueryIntent(intent=QueryIntentType.COMPARE, extracted_entities=["AWQ", "GPTQ"])

    mock_client = _make_mock_client()
    mock_client.aio.models.generate_content.side_effect = [
        SimpleNamespace(
            text=decision.model_dump_json(),
            usage_metadata=SimpleNamespace(prompt_token_count=40, candidates_token_count=20),
        ),
        SimpleNamespace(
            text=intent.model_dump_json(),
            usage_metadata=SimpleNamespace(prompt_token_count=35, candidates_token_count=15),
        ),
    ]

    gateway = GeminiGateway(
        settings=_make_settings(gemini_model_fast="custom-flash-lite"),
        client=mock_client,
    )

    alias_res = await gateway.classify_fast("Are these the same?", AliasResolutionDecision)
    intent_res = await gateway.classify_fast("Compare AWQ and GPTQ", QueryIntent)

    assert alias_res.is_same_entity is True
    assert alias_res.canonical_name == "ImageNet-1K"
    assert intent_res.intent == QueryIntentType.COMPARE
    for call in mock_client.aio.models.generate_content.call_args_list:
        assert call.kwargs["model"] == "custom-flash-lite"
        assert call.kwargs["config"].response_mime_type == "application/json"
        assert call.kwargs["config"].automatic_function_calling == (
            types.AutomaticFunctionCallingConfig(disable=True)
        )

    summary = gateway.trace_collector.summary()
    assert summary["calls"] == 2
    assert summary["prompt_tokens"] == 75
    assert summary["completion_tokens"] == 35


async def test_embed_texts_batches_and_returns_768_dim_vectors() -> None:
    """embed_texts should batch inputs and request 768-dim embeddings from GEMINI_MODEL_EMBED."""
    mock_client = _make_mock_client()
    vec_a = [0.1] * 768
    vec_b = [0.2] * 768
    vec_c = [0.3] * 768

    mock_client.aio.models.embed_content.side_effect = [
        SimpleNamespace(embeddings=[SimpleNamespace(values=vec_a), SimpleNamespace(values=vec_b)]),
        SimpleNamespace(embeddings=[SimpleNamespace(values=vec_c)]),
    ]

    gateway = GeminiGateway(settings=_make_settings(), client=mock_client)
    assert await gateway.embed_texts([]) == []

    vectors = await gateway.embed_texts(["c1", "c2", "c3"], batch_size=2)
    assert len(vectors) == 3
    assert all(len(v) == 768 for v in vectors)
    assert mock_client.aio.models.embed_content.call_count == 2
    first_call = mock_client.aio.models.embed_content.call_args_list[0].kwargs
    assert first_call["model"] == "gemini-embedding-2"
    assert first_call["contents"] == ["c1", "c2"]
    assert first_call["config"].output_dimensionality == 768


async def test_stream_agent_synthesis_streams_chunks_and_captures_telemetry() -> None:
    """stream_agent_synthesis should pass thinking HIGH, tools, and yield streamed chunks."""
    fn_call = SimpleNamespace(name="cypher_expand", args={"anchor_ids": ["c1"]})

    async def _mock_stream():
        yield SimpleNamespace(
            text="AWQ ",
            function_calls=[fn_call],
            usage_metadata=SimpleNamespace(prompt_token_count=200, candidates_token_count=5),
        )
        yield SimpleNamespace(
            text="outperforms GPTQ [arXiv:2306.00978, Sec. 4.1].",
            function_calls=[],
            usage_metadata=SimpleNamespace(
                prompt_token_count=200,
                candidates_token_count=25,
                thoughts_token_count=50,
                total_token_count=275,
            ),
        )

    mock_client = _make_mock_client()
    mock_client.aio.models.generate_content_stream.return_value = _mock_stream()

    tool = types.Tool(
        function_declarations=[
            types.FunctionDeclaration(name="cypher_expand", description="Expand")
        ]
    )
    gateway = GeminiGateway(settings=_make_settings(), client=mock_client)

    chunks = [
        chunk
        async for chunk in gateway.stream_agent_synthesis(
            "Compare AWQ and GPTQ",
            tools=[tool],
        )
    ]

    assert [c.text for c in chunks if not c.is_final] == [
        "AWQ ",
        "outperforms GPTQ [arXiv:2306.00978, Sec. 4.1].",
    ]
    assert chunks[0].function_calls == [fn_call]
    assert chunks[-1].is_final is True

    call_kwargs = mock_client.aio.models.generate_content_stream.call_args.kwargs
    assert call_kwargs["model"] == "gemini-4-hydrogen"
    assert call_kwargs["config"].thinking_config == types.ThinkingConfig(thinking_level="HIGH")
    assert call_kwargs["config"].tools == [tool]

    rec = gateway.trace_collector.records[0]
    assert rec.stage == "agent"
    assert rec.prompt_tokens == 200
    assert rec.completion_tokens == 25
    assert rec.thoughts_tokens == 50
    assert rec.total_tokens == 275
    assert rec.status == "ok"


async def test_retries_exponential_backoff_on_429_and_5xx() -> None:
    """Retryable 429 and 5xx errors should back off exponentially and succeed on retry."""
    intent = QueryIntent(intent=QueryIntentType.LOOKUP, extracted_entities=["GPTQ"])
    err_429 = errors.APIError(429, {"error": {"message": "Rate limit exceeded"}})
    err_503 = errors.APIError(503, {"error": {"message": "Service unavailable"}})

    mock_client = _make_mock_client()
    mock_client.aio.models.generate_content.side_effect = [
        err_429,
        err_503,
        SimpleNamespace(
            text=intent.model_dump_json(),
            usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=5),
        ),
    ]

    gateway = GeminiGateway(
        settings=_make_settings(),
        client=mock_client,
        max_retries=3,
        base_delay=0.5,
        max_delay=10.0,
    )

    with patch("app.gemini.gateway.asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
        result = await gateway.classify_fast("Find GPTQ claims", QueryIntent)

    assert result.intent == QueryIntentType.LOOKUP
    assert [call.args[0] for call in mock_sleep.await_args_list] == [0.5, 1.0]
    assert gateway.trace_collector.records[0].attempts == 3
    assert gateway.trace_collector.records[0].status == "ok"


async def test_non_retryable_4xx_fails_immediately_and_records_error() -> None:
    """400-level client errors (excluding 429) must not retry and should record error telemetry."""
    err_400 = errors.APIError(400, {"error": {"message": "Invalid schema"}})
    mock_client = _make_mock_client()
    mock_client.aio.models.generate_content.side_effect = err_400

    gateway = GeminiGateway(
        settings=_make_settings(),
        client=mock_client,
        max_retries=3,
        base_delay=0.5,
    )

    with patch("app.gemini.gateway.asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
        with pytest.raises(errors.APIError):
            await gateway.classify_fast("bad prompt", QueryIntent)

    mock_sleep.assert_not_awaited()
    rec = gateway.trace_collector.records[0]
    assert rec.attempts == 1
    assert rec.status == "error"
    assert rec.error is not None


async def test_extract_paper_pdf_falls_back_on_503_and_cleans_up_file() -> None:
    """When primary extract model exhausts retries with 503, retry with fallback model."""
    sample_paper = ExtractedPaper(
        title="GPTQ Paper",
        authors=["Elias Frantar"],
        year=2022,
        core_contribution="One-shot weight quantization using approximate Hessian.",
        claims=[],
        sections=[],
    )
    err_503 = errors.APIError(503, {"error": {"message": "Model overloaded"}})

    mock_client = _make_mock_client()
    # max_retries=1 -> 2 attempts on primary (both 503), then 1 success on fallback
    mock_client.aio.models.generate_content.side_effect = [
        err_503,
        err_503,
        SimpleNamespace(
            text=sample_paper.model_dump_json(),
            usage_metadata=SimpleNamespace(
                prompt_token_count=900,
                candidates_token_count=200,
                total_token_count=1100,
            ),
        ),
    ]

    trace = TraceCollector()
    gateway = GeminiGateway(
        settings=_make_settings(),
        client=mock_client,
        trace_collector=trace,
        max_retries=1,
        base_delay=0.25,
    )

    with patch("app.gemini.gateway.asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
        parsed = await gateway.extract_paper_pdf(b"%PDF-1.4 large payload")

    assert parsed.title == "GPTQ Paper"
    mock_sleep.assert_awaited_once_with(0.25)
    mock_client.aio.files.delete.assert_awaited_once_with(name="files/mock-pdf-123")

    calls = mock_client.aio.models.generate_content.call_args_list
    assert [c.kwargs["model"] for c in calls] == [
        "gemini-4-hydrogen",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
    ]

    assert len(trace.records) == 2
    assert trace.records[0].model == "gemini-4-hydrogen"
    assert trace.records[0].status == "error"
    assert trace.records[0].attempts == 2
    assert trace.records[1].model == "gemini-3.8-flash"
    assert trace.records[1].fallback_from == "gemini-4-hydrogen"
    assert trace.records[1].status == "ok"
    assert trace.records[1].prompt_tokens == 900
    assert trace.records[1].completion_tokens == 200


def test_settings_resolved_gemini_api_keys_and_key_pool_ordering() -> None:
    """GEMINI_API_KEYS parses uniquely with GEMINI_API_KEY fallback; pool iterates horizontally."""
    multi = _make_settings(
        gemini_api_key="fallback-only",
        gemini_api_keys=" key-alpha , key-beta , key-alpha ",
    )
    assert multi.resolved_gemini_api_keys() == ["key-alpha", "key-beta"]

    fallback = _make_settings(gemini_api_key="single-key", gemini_api_keys="  ")
    assert fallback.resolved_gemini_api_keys() == ["single-key"]

    now = [100.0]
    c1, c2 = _make_mock_client(), _make_mock_client()
    pool = GeminiKeyPool([c1, c2], clock=lambda: now[0], default_cooldown_seconds=600.0)
    models = ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.5-flash-lite"]

    initial = [(idx, m) for idx, m, _ in pool.iter_candidates(models)]
    assert initial == [
        (0, "gemini-4-hydrogen"),
        (1, "gemini-4-hydrogen"),
        (0, "gemini-3.8-flash"),
        (1, "gemini-3.8-flash"),
        (0, "gemini-3.5-flash-lite"),
        (1, "gemini-3.5-flash-lite"),
    ]

    pool.mark_cooldown(0, "gemini-4-hydrogen", duration_seconds=600.0)
    after_cd = [(idx, m) for idx, m, _ in pool.iter_candidates(models)]
    assert (0, "gemini-4-hydrogen") not in after_cd
    assert after_cd[0] == (1, "gemini-4-hydrogen")

    now[0] += 601.0
    assert not pool.is_in_cooldown(0, "gemini-4-hydrogen")


async def test_gateway_rotates_keys_on_perday_429_and_skips_cooled_slots() -> None:
    """PerDay 429 puts (key_index, model) in cooldown and rotates horizontally to next key."""
    per_day_429 = errors.APIError(
        429,
        {
            "error": {
                "message": "GenerateRequestsPerDayPerProjectPerModel-FreeTier exceeded",
                "details": [
                    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "3600s"}
                ],
            }
        },
    )
    intent_ok = QueryIntent(intent=QueryIntentType.COMPARE, extracted_entities=["AWQ", "GPTQ"])

    c1, c2 = _make_mock_client(), _make_mock_client()
    c1.aio.models.generate_content.side_effect = per_day_429
    c2.aio.models.generate_content.side_effect = [
        SimpleNamespace(
            text=intent_ok.model_dump_json(),
            usage_metadata=SimpleNamespace(prompt_token_count=20, candidates_token_count=10),
        ),
        SimpleNamespace(
            text=intent_ok.model_dump_json(),
            usage_metadata=SimpleNamespace(prompt_token_count=22, candidates_token_count=11),
        ),
    ]

    now = [1000.0]
    trace = TraceCollector()
    gateway = GeminiGateway(
        settings=_make_settings(),
        clients=[c1, c2],
        trace_collector=trace,
        max_retries=2,
        clock=lambda: now[0],
    )

    with patch("app.gemini.gateway.asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
        res1 = await gateway.generate_structured_synthesis("Compare AWQ and GPTQ", QueryIntent)
        res2 = await gateway.generate_structured_synthesis("Second query", QueryIntent)

    assert res1.intent == QueryIntentType.COMPARE
    assert res2.intent == QueryIntentType.COMPARE
    # PerDay 429 must skip retry sleep and rotate straight to key#2.
    mock_sleep.assert_not_awaited()
    # c1 called only once (then skipped on res2 because of cooldown); c2 called twice.
    assert c1.aio.models.generate_content.await_count == 1
    assert c2.aio.models.generate_content.await_count == 2
    assert c2.aio.models.generate_content.call_args_list[0].kwargs["model"] == "gemini-4-hydrogen"

    assert [r.key_slot for r in trace.records] == ["key#1", "key#2", "key#2"]
    assert trace.records[0].status == "error"
    assert trace.records[1].status == "ok"


async def test_extract_paper_pdf_enforces_single_key_files_api_affinity() -> None:
    """extract_paper_pdf must bind upload, generate, and delete to each attempt's own client."""
    sample_paper = ExtractedPaper(
        title="AWQ Multi-Key Test",
        authors=["Ji Lin"],
        year=2023,
        core_contribution="Salient weight channel protection.",
        claims=[],
        sections=[],
    )
    per_day_429 = errors.APIError(
        429,
        {"error": {"message": "Quota metric PerDay limit exceeded; retryDelay: 7200s"}},
    )

    c1, c2 = _make_mock_client(), _make_mock_client()
    c1.aio.files.upload.return_value = SimpleNamespace(name="files/key1-pdf-handle")
    c2.aio.files.upload.return_value = SimpleNamespace(name="files/key2-pdf-handle")
    c1.aio.models.generate_content.side_effect = per_day_429
    c2.aio.models.generate_content.return_value = SimpleNamespace(
        text=sample_paper.model_dump_json(),
        usage_metadata=SimpleNamespace(prompt_token_count=500, candidates_token_count=150),
    )

    trace = TraceCollector()
    gateway = GeminiGateway(
        settings=_make_settings(),
        clients=[c1, c2],
        trace_collector=trace,
        max_retries=1,
    )

    parsed = await gateway.extract_paper_pdf(b"%PDF-1.4 multi-key test payload")
    assert parsed.title == "AWQ Multi-Key Test"

    # Each client uploaded and deleted its own handle, never crossing key boundaries.
    c1.aio.files.upload.assert_awaited_once()
    c2.aio.files.upload.assert_awaited_once()
    c1.aio.files.delete.assert_awaited_once_with(name="files/key1-pdf-handle")
    c2.aio.files.delete.assert_awaited_once_with(name="files/key2-pdf-handle")

    c1_file_arg = c1.aio.models.generate_content.call_args.kwargs["contents"][1]
    c2_file_arg = c2.aio.models.generate_content.call_args.kwargs["contents"][1]
    assert c1_file_arg.name == "files/key1-pdf-handle"
    assert c2_file_arg.name == "files/key2-pdf-handle"

    assert [(r.key_slot, r.model, r.status) for r in trace.records] == [
        ("key#1", "gemini-4-hydrogen", "error"),
        ("key#2", "gemini-4-hydrogen", "ok"),
    ]
