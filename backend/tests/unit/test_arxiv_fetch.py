"""Unit tests for seed discovery, polite arXiv fetching, and citation enrichment."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from app.config import Settings
from app.ingest.arxiv_fetch import (
    ArxivPaperRecord,
    PoliteRateLimiter,
    SeedEntry,
    enrich_citations_neo4j,
    extract_semantic_scholar_links,
    fetch_arxiv_pdf,
    ingest_seed_corpus,
    is_relevant_quantization_paper,
    normalize_arxiv_id,
    parse_arxiv_atom_feed,
    read_seed_list,
    write_seed_list,
)


def test_normalize_arxiv_id_strips_urls_and_versions() -> None:
    """Version suffixes and URL prefixes must normalize cleanly."""
    assert normalize_arxiv_id("2306.00978v2") == "2306.00978"
    assert normalize_arxiv_id("http://arxiv.org/abs/2210.17323v1") == "2210.17323"
    assert normalize_arxiv_id("https://arxiv.org/pdf/2404.14047v3.pdf") == "2404.14047"
    assert normalize_arxiv_id("arXiv:2211.10438v10") == "2211.10438"


def test_csv_roundtrip_and_deduplication(tmp_path: Path) -> None:
    """write_seed_list and read_seed_list should preserve schema and deduplicate IDs."""
    csv_path = tmp_path / "seed_list.csv"
    write_seed_list(
        [
            SeedEntry("2306.00978", "AWQ Paper", 2023, "awq"),
            SeedEntry("2210.17323", "GPTQ Paper", 2022, "gptq"),
        ],
        csv_path,
    )
    # Append a duplicate with version suffix to test deduplication
    with csv_path.open("a", encoding="utf-8") as handle:
        handle.write("2306.00978v2,AWQ Duplicate,2023,awq\n")

    parsed = read_seed_list(csv_path)
    assert len(parsed) == 2
    assert [e.arxiv_id for e in parsed] == ["2306.00978", "2210.17323"]
    assert parsed[0].topic_tag == "awq"


def test_parse_arxiv_atom_feed_and_relevance_filter() -> None:
    """Atom parser should extract normalized metadata and filter irrelevant papers."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2306.00978v1</id>
        <published>2023-06-01T12:00:00Z</published>
        <title>AWQ: Activation-aware Weight Quantization for LLM Compression</title>
        <summary>We propose post-training weight quantization for large language models.</summary>
        <author><name>Ji Lin</name></author>
        <category term="cs.CL"/>
      </entry>
      <entry>
        <id>http://arxiv.org/abs/2401.00001v1</id>
        <published>2024-01-01T00:00:00Z</published>
        <title>Urban Traffic Flow Prediction</title>
        <summary>Graph neural networks for road sensors.</summary>
        <author><name>Jane Doe</name></author>
        <category term="cs.LG"/>
      </entry>
    </feed>"""

    records = parse_arxiv_atom_feed(xml)
    assert len(records) == 2
    assert records[0].arxiv_id == "2306.00978"
    assert records[0].authors == ["Ji Lin"]
    assert records[0].year == 2023
    assert records[0].topic_tag == "awq"
    assert is_relevant_quantization_paper(records[0].title, records[0].abstract) is True
    assert is_relevant_quantization_paper(records[1].title, records[1].abstract) is False


async def test_polite_rate_limiter_enforces_delay() -> None:
    """Consecutive calls within min_delay_seconds must sleep for the remaining interval."""
    limiter = PoliteRateLimiter(min_delay_seconds=3.0)
    with (
        patch("app.ingest.arxiv_fetch.time.monotonic", side_effect=[10.0, 10.0, 10.5, 13.0]),
        patch("app.ingest.arxiv_fetch.asyncio.sleep", new_callable=AsyncMock) as mock_sleep,
    ):
        await limiter.wait()
        await limiter.wait()

    mock_sleep.assert_awaited_once()
    assert mock_sleep.await_args.args[0] == pytest.approx(2.5)


async def test_fetch_arxiv_pdf_validates_magic_bytes_and_retries_429() -> None:
    """fetch_arxiv_pdf should retry 429 responses and reject non-PDF payloads."""
    limiter = PoliteRateLimiter(min_delay_seconds=0.0)
    req = httpx.Request("GET", "https://arxiv.org/pdf/2306.00978.pdf")
    resp_429 = httpx.Response(429, request=req)
    resp_ok = httpx.Response(200, content=b"%PDF-1.5 valid", request=req)

    mock_client = MagicMock(spec=httpx.AsyncClient)
    mock_client.get = AsyncMock(side_effect=[resp_429, resp_ok])

    with patch("app.ingest.arxiv_fetch.asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
        data = await fetch_arxiv_pdf("2306.00978", rate_limiter=limiter, client=mock_client)

    assert data == b"%PDF-1.5 valid"
    mock_sleep.assert_awaited_once_with(3.0)

    mock_client.get = AsyncMock(
        return_value=httpx.Response(200, content=b"<html>captcha</html>", request=req)
    )
    with pytest.raises(ValueError, match="not a valid PDF"):
        await fetch_arxiv_pdf("2306.00978", rate_limiter=limiter, client=mock_client)


async def test_ingest_seed_corpus_skips_existing_pdfs_idempotently(tmp_path: Path) -> None:
    """Existing PDFs in S3/local_s3 must not be re-downloaded."""
    csv_path = tmp_path / "seed_list.csv"
    write_seed_list(
        [
            SeedEntry("2306.00978", "AWQ", 2023, "awq"),
            SeedEntry("2210.17323", "GPTQ", 2022, "gptq"),
        ],
        csv_path,
    )

    metadata = {
        "2306.00978": ArxivPaperRecord("2306.00978", "AWQ", ["Ji Lin"], year=2023),
        "2210.17323": ArxivPaperRecord("2210.17323", "GPTQ", ["Elias Frantar"], year=2022),
    }

    with (
        patch(
            "app.ingest.arxiv_fetch.fetch_arxiv_metadata_batch",
            new=AsyncMock(return_value=metadata),
        ),
        patch(
            "app.ingest.arxiv_fetch.object_exists",
            side_effect=lambda key: key == "papers/2306.00978.pdf",
        ),
        patch(
            "app.ingest.arxiv_fetch.fetch_arxiv_pdf",
            new=AsyncMock(return_value=b"%PDF-1.4 gptq"),
        ) as mock_fetch_pdf,
        patch("app.ingest.arxiv_fetch.upload_bytes") as mock_upload,
        patch("app.ingest.arxiv_fetch.upsert_paper_postgres", new=AsyncMock()) as mock_pg,
        patch("app.ingest.arxiv_fetch.merge_paper_neo4j", new=AsyncMock()) as mock_neo,
    ):
        summary = await ingest_seed_corpus(
            limit=2,
            seed_path=csv_path,
            include_citations=False,
        )

    assert summary == {"processed": 2, "downloaded": 1, "skipped": 1, "citation_edges": 0}
    mock_fetch_pdf.assert_awaited_once()
    assert mock_fetch_pdf.await_args.args[0] == "2210.17323"
    mock_upload.assert_called_once_with(
        "papers/2210.17323.pdf",
        b"%PDF-1.4 gptq",
        content_type="application/pdf",
    )
    assert mock_pg.await_count == 2
    assert mock_neo.await_count == 2


def test_extract_semantic_scholar_links_filters_to_corpus() -> None:
    """Citation link extractor should keep only normalized IDs inside allowed_ids."""
    payload = {
        "references": [
            {"externalIds": {"ArXiv": "2210.17323v1"}},
            {"externalIds": {"ArXiv": "9999.99999"}},
            {"externalIds": {"DOI": "10.1000/xyz"}},
        ],
        "citations": [
            {"externalIds": {"ArXiv": "2404.14047"}},
            {"externalIds": {"ArXiv": "2306.00978"}},  # self-link must be dropped
        ],
    }
    refs, cits = extract_semantic_scholar_links(
        payload,
        allowed_ids={"2210.17323", "2306.00978", "2404.14047"},
        self_arxiv_id="2306.00978",
    )
    assert refs == ["2210.17323"]
    assert cits == ["2404.14047"]


async def test_enrich_citations_neo4j_merges_only_existing_edges() -> None:
    """Semantic Scholar enrichment should merge CITES edges for papers present in Neo4j."""
    s2_payload = {
        "references": [{"externalIds": {"ArXiv": "2210.17323"}}],
        "citations": [{"externalIds": {"ArXiv": "2404.14047"}}],
    }
    with (
        patch(
            "app.ingest.arxiv_fetch.run_read_query",
            new=AsyncMock(return_value=[{"arxiv_id": "2306.00978"}, {"arxiv_id": "2210.17323"}]),
        ),
        patch(
            "app.ingest.arxiv_fetch.fetch_semantic_scholar_payload",
            new=AsyncMock(return_value=s2_payload),
        ),
        patch("app.ingest.arxiv_fetch.run_write_query", new=AsyncMock()) as mock_write,
    ):
        edges = await enrich_citations_neo4j(
            ["2306.00978"],
            seed_ids={"2306.00978", "2210.17323", "2404.14047"},
            settings=Settings(semantic_scholar_api_key="test-key"),
        )

    assert edges == 1
    mock_write.assert_awaited_once()
    assert mock_write.await_args.args[1] == {"src_id": "2306.00978", "dst_id": "2210.17323"}
