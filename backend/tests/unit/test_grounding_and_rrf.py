"""Unit tests for citation grounding guard and Reciprocal Rank Fusion."""

from app.retrieval.grounding import extract_citations, filter_grounded_sentences
from app.retrieval.hybrid import reciprocal_rank_fusion


def test_extract_citations_parses_arxiv_and_section() -> None:
    """Inline [arXiv:ID, Sec. X] references should parse cleanly."""
    text = "GPTQ reduces perplexity degradation [arXiv:2210.17323, Sec. 4.1]."
    refs = extract_citations(text)
    assert len(refs) == 1
    assert refs[0].arxiv_id == "2210.17323"
    assert refs[0].section_ref == "4.1"


def test_filter_grounded_sentences_drops_unverified_citations() -> None:
    """Sentences containing unknown arXiv IDs must be dropped by the grounding guard."""
    text = (
        "AWQ preserves salient weights [arXiv:2306.00978, Sec. 3]. "
        "Fake paper reports 99% speedup [arXiv:9999.99999, Sec. 2]."
    )
    result = filter_grounded_sentences(text, valid_arxiv_ids={"2306.00978"})
    assert result.dropped_sentences == 1
    assert "2306.00978" in result.grounded_text
    assert "9999.99999" not in result.grounded_text
    assert len(result.verified_citations) == 1


def test_reciprocal_rank_fusion_orders_shared_top_hits_first() -> None:
    """Items ranked highly in both dense and lexical lists should surface first."""
    dense = ["c1", "c2", "c3"]
    lexical = ["c2", "c4", "c1"]
    fused = reciprocal_rank_fusion([dense, lexical], k=60, top_n=3)
    top_ids = [item_id for item_id, _ in fused]
    assert set(top_ids[:2]) == {"c1", "c2"}
