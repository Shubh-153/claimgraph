"""Unit tests for cached PDF extraction, deterministic chunking, and pgvector upsert."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.gemini.schemas import (
    ClaimConditions,
    ClaimType,
    ExtractedClaim,
    ExtractedPaper,
    ExtractedSectionChunk,
)
from app.ingest.chunk_embed import (
    prepare_chunks_and_claims,
    process_paper_extraction,
)
from app.ingest.extract import artifact_cache_key, extract_paper, pdf_s3_key


def _sample_paper() -> ExtractedPaper:
    return ExtractedPaper(
        title="AWQ: Activation-aware Weight Quantization for LLM Compression",
        authors=["Ji Lin", "Jiaming Tang"],
        year=2023,
        venue="MLSys",
        core_contribution="Protects 1% salient weights to preserve 4-bit LLM accuracy.",
        sections=[
            ExtractedSectionChunk(
                section_ref="Section 4.1",
                content=(
                    "We evaluate AWQ on LLaMA-2-7B across WikiText-2 using C4 calibration. "
                    "AWQ achieves 5.78 perplexity on WikiText-2 under W4A16 quantization."
                ),
            ),
            ExtractedSectionChunk(
                section_ref=(
                    "Table 3: Latency Benchmarks on Edge and Cloud GPUs with Extended Context"
                ),
                content="On an A100-80GB GPU, AWQ delivers 3.2x token generation speedup.",
            ),
        ],
        claims=[
            ExtractedClaim(
                statement="AWQ achieves 5.78 WikiText-2 perplexity at W4A16 on LLaMA-2-7B.",
                claim_type=ClaimType.EMPIRICAL_RESULT,
                methods=["AWQ"],
                datasets=["WikiText-2"],
                metrics=["Perplexity"],
                conditions=ClaimConditions(
                    bit_width="W4A16",
                    model_size="LLaMA-2-7B",
                    context_length="2048",
                    calibration_dataset="C4",
                    hardware="A100-80GB",
                ),
                quantitative_value="5.78",
                section_ref="Section 4.1",
                verbatim_span=(
                    "AWQ achieves 5.78 perplexity on WikiText-2 under W4A16 quantization."
                ),
            ),
            ExtractedClaim(
                statement=(
                    "AWQ requires calibration data and may degrade under extreme domain shift."
                ),
                claim_type=ClaimType.LIMITATION,
                methods=["AWQ"],
                datasets=[],
                metrics=[],
                conditions=ClaimConditions(bit_width="W4A16"),
                quantitative_value=None,
                section_ref="Section 6",
                verbatim_span="Calibration-free robustness remains an open limitation.",
            ),
        ],
    )


def test_extracted_claim_enforces_non_blank_section_and_verbatim_span() -> None:
    """ExtractedClaim must reject blank section_ref or verbatim_span (Risk R1)."""
    with pytest.raises(ValidationError):
        ExtractedClaim(
            statement="Valid claim statement",
            claim_type=ClaimType.EMPIRICAL_RESULT,
            section_ref="   ",
            verbatim_span="Valid quote",
        )

    with pytest.raises(ValidationError):
        ExtractedClaim(
            statement="Valid claim statement",
            claim_type=ClaimType.EMPIRICAL_RESULT,
            section_ref="Section 4.1",
            verbatim_span="  ",
        )


async def test_extract_paper_uses_s3_artifact_cache_and_force_bypass(tmp_path: Path) -> None:
    """extract_paper caches extracted.json in S3/local_s3 and skips Gemini on cache hit."""
    arxiv_id = "2306.00978"
    cfg = Settings(environment="local", aws_s3_bucket="", local_s3_dir=str(tmp_path))
    pdf_path = tmp_path / pdf_s3_key(arxiv_id)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path.write_bytes(b"%PDF-1.4 mock awq bytes")

    sample = _sample_paper()
    mock_gateway = MagicMock()
    mock_gateway.extract_paper_pdf = AsyncMock(return_value=sample)

    with patch("app.db.s3.get_settings", return_value=cfg):
        # 1. Cache miss: calls Gemini and writes artifacts/<arxiv_id>/extracted.json
        paper1, cached1 = await extract_paper(arxiv_id, mock_gateway)
        assert cached1 is False
        assert paper1.title == sample.title
        assert mock_gateway.extract_paper_pdf.await_count == 1
        assert (tmp_path / artifact_cache_key(arxiv_id)).is_file()

        # 2. Cache hit: returns validated paper without calling Gemini again
        paper2, cached2 = await extract_paper(arxiv_id, mock_gateway)
        assert cached2 is True
        assert paper2.claims[0].verbatim_span == sample.claims[0].verbatim_span
        assert mock_gateway.extract_paper_pdf.await_count == 1

        # 3. Force=True: bypasses cache and re-extracts
        paper3, cached3 = await extract_paper(arxiv_id, mock_gateway, force=True)
        assert cached3 is False
        assert paper3.title == sample.title
        assert mock_gateway.extract_paper_pdf.await_count == 2


def test_prepare_chunks_and_claims_is_deterministic_and_preserves_spans() -> None:
    """Chunk/claim UUID5 IDs are deterministic and every verbatim_span exists in its chunk."""
    paper = _sample_paper()
    chunks_a, claims_a = prepare_chunks_and_claims("2306.00978", paper)
    chunks_b, claims_b = prepare_chunks_and_claims("2306.00978", paper)

    assert [c.chunk_id for c in chunks_a] == [c.chunk_id for c in chunks_b]
    assert [cl.claim_id for cl in claims_a] == [cl.claim_id for cl in claims_b]
    assert len(chunks_a) == 3  # 2 sections + 1 fallback chunk for Section 6 limitation span
    assert all(len(c.section_ref) <= 64 for c in chunks_a)

    chunk_by_id = {c.chunk_id: c for c in chunks_a}
    for orig_claim, prep_claim in zip(paper.claims, claims_a, strict=True):
        linked = chunk_by_id[prep_claim.chunk_id]
        assert orig_claim.verbatim_span in linked.content
        assert prep_claim.conditions["methods"] == orig_claim.methods
        assert prep_claim.conditions["datasets"] == orig_claim.datasets
        assert prep_claim.conditions["metrics"] == orig_claim.metrics
        assert prep_claim.conditions["section_ref"] == orig_claim.section_ref
        assert prep_claim.conditions["verbatim_span"] == orig_claim.verbatim_span
        assert prep_claim.conditions["settings"]["bit_width"] == "W4A16"


async def test_process_paper_extraction_runs_transactional_upsert(tmp_path: Path) -> None:
    """process_paper_extraction embeds chunks+claims and commits in a single Postgres tx."""
    arxiv_id = "2306.00978"
    cfg = Settings(environment="local", aws_s3_bucket="", local_s3_dir=str(tmp_path))
    cache_path = tmp_path / artifact_cache_key(arxiv_id)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(_sample_paper().model_dump_json(), encoding="utf-8")

    mock_gateway = MagicMock()
    mock_gateway.extract_paper_pdf = AsyncMock()
    # 3 chunks + 2 claims = 5 embeddings of dim 768
    mock_gateway.embed_texts = AsyncMock(return_value=[[0.05] * 768 for _ in range(5)])

    mock_session = MagicMock()
    tx_ctx = AsyncMock()
    mock_session.begin.return_value = tx_ctx
    mock_session.execute = AsyncMock()

    with patch("app.db.s3.get_settings", return_value=cfg):
        summary = await process_paper_extraction(
            arxiv_id,
            gateway=mock_gateway,
            session=mock_session,
        )

    assert summary == {
        "arxiv_id": arxiv_id,
        "from_cache": True,
        "chunks": 3,
        "claims": 2,
    }
    mock_gateway.extract_paper_pdf.assert_not_awaited()
    mock_gateway.embed_texts.assert_awaited_once()
    assert len(mock_gateway.embed_texts.await_args.args[0]) == 5
    tx_ctx.__aenter__.assert_awaited_once()
    tx_ctx.__aexit__.assert_awaited_once()
    # delete claims, delete chunks, insert chunks, insert claims, update paper status
    assert mock_session.execute.await_count == 5
