"""Unit tests for alias resolution thresholds and bucketed pair generation."""

from app.ingest.contradictions import build_new_vs_existing_pairs
from app.ingest.resolve import ResolutionAction, classify_similarity_band


def test_alias_similarity_bands() -> None:
    """Verify 0.90 auto-merge and 0.82-0.90 LLM check thresholds."""
    assert classify_similarity_band(0.95) == ResolutionAction.AUTO_MERGE
    assert classify_similarity_band(0.85) == ResolutionAction.LLM_CHECK
    assert classify_similarity_band(0.75) == ResolutionAction.NEW_ENTITY


def test_build_new_vs_existing_pairs_avoids_self_pairs() -> None:
    """Bucketed pairing should produce only new x existing non-identical pairs."""
    pairs = build_new_vs_existing_pairs(["c1", "c2"], ["c2", "c3"])
    assert pairs == [("c1", "c2"), ("c1", "c3"), ("c2", "c3")]
