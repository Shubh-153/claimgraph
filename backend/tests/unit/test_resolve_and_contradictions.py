"""Unit tests for entity resolution guardrails, contradiction bucketing, and Neo4j MERGE."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

from app.config import Settings
from app.db.neo4j import (
    GraphClaimEdgeInput,
    GraphClaimInput,
    build_paper_graph_payload,
    upsert_paper_graph,
)
from app.gemini.schemas import (
    AliasResolutionDecision,
    ContradictionClassification,
    EdgeLabel,
)
from app.ingest.contradictions import (
    BucketClaimItem,
    build_comparison_buckets,
    classify_claim_pair,
    generate_candidate_pairs,
)
from app.ingest.resolve import (
    CachedAliasEntry,
    passes_merge_guard,
    resolve_entity_name,
)


def test_merge_guard_blocks_parameter_bitwidth_and_version_mismatches() -> None:
    """Risk R6 guardrail must block differing parameter counts, bit-widths, and versions."""
    assert passes_merge_guard("Llama-2-7B", "Llama-2-70B") is False
    assert passes_merge_guard("W4A16", "W2A16") is False
    assert passes_merge_guard("GPTQ-4bit", "GPTQ-3bit") is False
    assert passes_merge_guard("GPTQ", "GPTQ-4bit") is False
    assert passes_merge_guard("Llama-2-7B", "Llama-3-7B") is False
    assert passes_merge_guard("WikiText-2", "WikiText-103") is False

    # Valid syntactic aliases pass the guard
    assert passes_merge_guard("ILSVRC-2012", "ImageNet-1K") is True
    assert passes_merge_guard("WikiText-2", "WikiText2") is True
    assert passes_merge_guard("LLaMA2-7B", "Llama-2-7B") is True


async def test_resolve_entity_cosine_threshold_routing_and_guard() -> None:
    """Verify >=0.90 auto-merge, 0.82-0.90 LLM check, <0.82 new entity, and guard override."""
    cfg = Settings(alias_auto_merge_threshold=0.90, alias_llm_check_threshold=0.82)
    mock_session = MagicMock()
    mock_session.execute = AsyncMock()
    mock_gateway = MagicMock()
    mock_gateway.embed_texts = AsyncMock()
    mock_gateway.classify_fast = AsyncMock(
        return_value=AliasResolutionDecision(
            is_same_entity=True,
            canonical_name="ImageNet-1K",
            reason="Equivalent standard benchmark name.",
        )
    )

    known = [
        CachedAliasEntry(
            alias="ImageNet-1K",
            kind="dataset",
            canonical_name="ImageNet-1K",
            embedding=[1.0, 0.0, 0.0],
            resolved_by="auto",
        ),
        CachedAliasEntry(
            alias="Llama-2-7B",
            kind="method",
            canonical_name="Llama-2-7B",
            embedding=[0.0, 1.0, 0.0],
            resolved_by="auto",
        ),
    ]

    # 1. Cosine >= 0.90 (0.95) -> auto-merge without calling LLM
    res_auto = await resolve_entity_name(
        "ImageNet1K",
        kind="dataset",
        session=mock_session,
        gateway=mock_gateway,
        known_entries=known,
        precomputed_embedding=[0.95, 0.31225, 0.0],
        settings=cfg,
    )
    assert res_auto == "ImageNet-1K"
    assert known[-1].resolved_by == "auto"
    mock_gateway.classify_fast.assert_not_awaited()

    # 2. Cosine 0.82..0.90 (~0.85) -> routes to classify_fast (LLM)
    res_llm = await resolve_entity_name(
        "ILSVRC-2012",
        kind="dataset",
        session=mock_session,
        gateway=mock_gateway,
        known_entries=known,
        precomputed_embedding=[0.85, 0.0, 0.52678],
        settings=cfg,
    )
    assert res_llm == "ImageNet-1K"
    assert known[-1].resolved_by == "llm"
    mock_gateway.classify_fast.assert_awaited_once()

    # 3. Cosine < 0.82 (0.50) -> new canonical without calling LLM
    res_new = await resolve_entity_name(
        "WikiText-2",
        kind="dataset",
        session=mock_session,
        gateway=mock_gateway,
        known_entries=known,
        precomputed_embedding=[0.50, 0.0, 0.8660],
        settings=cfg,
    )
    assert res_new == "WikiText-2"
    assert known[-1].resolved_by == "auto"
    assert mock_gateway.classify_fast.await_count == 1

    # 4. Cosine >= 0.90 (0.99) BUT guard blocks Llama-2-70B merging with Llama-2-7B
    res_blocked = await resolve_entity_name(
        "Llama-2-70B",
        kind="method",
        session=mock_session,
        gateway=mock_gateway,
        known_entries=known,
        precomputed_embedding=[0.0, 0.99, 0.14107],
        settings=cfg,
    )
    assert res_blocked == "Llama-2-70B"
    assert known[-1].resolved_by == "auto"
    assert mock_gateway.classify_fast.await_count == 1


def test_generate_candidate_pairs_skips_same_paper_and_existing_pairs() -> None:
    """Bucket pairing skips same-paper, existing x existing, and already-classified pairs."""
    claims = [
        BucketClaimItem(
            claim_id="c1",
            arxiv_id="2210.17323",
            statement="GPTQ achieves 5.63 ppl",
            claim_type="empirical_result",
            conditions={},
            methods=["GPTQ"],
            datasets=["WikiText-2"],
            metrics=["Perplexity"],
        ),
        BucketClaimItem(
            claim_id="c2",
            arxiv_id="2210.17323",  # same paper as c1
            statement="GPTQ achieves 8.68 ppl at 3-bit",
            claim_type="empirical_result",
            conditions={},
            methods=["GPTQ"],
            datasets=["WikiText-2"],
            metrics=["Perplexity"],
        ),
        BucketClaimItem(
            claim_id="c3",
            arxiv_id="2306.00978",
            statement="AWQ outperforms GPTQ on WikiText-2",
            claim_type="empirical_result",
            conditions={},
            methods=["GPTQ"],
            datasets=["WikiText-2"],
            metrics=["Perplexity"],
        ),
        BucketClaimItem(
            claim_id="c4",
            arxiv_id="2404.14047",
            statement="GPTQ loses accuracy below 4 bits on LLaMA3",
            claim_type="empirical_result",
            conditions={},
            methods=["GPTQ"],
            datasets=["WikiText-2"],
            metrics=["Perplexity"],
        ),
    ]

    buckets = build_comparison_buckets(claims)
    assert ("GPTQ", "WikiText-2", "Perplexity") in buckets

    # Suppose c4 is newly added, while c1, c2, c3 are existing and (c1, c4) was already done
    pairs = generate_candidate_pairs(
        buckets,
        new_claim_ids={"c4"},
        existing_pairs={("c1", "c4")},
    )
    pair_ids = [(a.claim_id, b.claim_id) for a, b, _ in pairs]
    assert pair_ids == [("c2", "c4"), ("c3", "c4")]


async def test_classify_claim_pair_enforces_condition_delta_on_nuance() -> None:
    """CONDITIONAL_NUANCE classifications always carry a non-empty condition_delta."""
    mock_gateway = MagicMock()
    mock_gateway.classify_fast = AsyncMock(
        return_value=ContradictionClassification(
            label=EdgeLabel.CONDITIONAL_NUANCE,
            confidence=0.88,
            condition_delta="",
            explanation="Paper A uses 4-bit weights while Paper B uses 2-bit weights.",
        )
    )
    res = await classify_claim_pair("Claim A", "Claim B", mock_gateway)
    assert res.label == EdgeLabel.CONDITIONAL_NUANCE
    assert res.condition_delta == "Paper A uses 4-bit weights while Paper B uses 2-bit weights."


async def test_neo4j_merge_payload_and_transaction() -> None:
    """Verify build_paper_graph_payload and single-tx upsert_paper_graph execution."""
    claims = [
        GraphClaimInput(
            claim_id="uuid-1",
            statement="GPTQ achieves 5.63 perplexity",
            claim_type="empirical_result",
            conditions={"settings": {"bit_width": "4-bit"}},
            quantitative_value="5.63",
            section_ref="Section 4.1",
            chunk_id="chunk-1",
            methods=["GPTQ"],
            datasets=["WikiText-2"],
            metrics=["Perplexity"],
        )
    ]
    edges = [
        GraphClaimEdgeInput(
            source_claim_id="uuid-1",
            target_claim_id="uuid-2",
            label="CONDITIONAL_NUANCE",
            confidence=0.91,
            explanation="Different bit-widths",
            condition_delta="W4A16 vs W2A16",
        )
    ]

    payload = build_paper_graph_payload(
        arxiv_id="2210.17323",
        title="GPTQ",
        year=2022,
        s3_key="papers/2210.17323.pdf",
        claims=claims,
    )
    assert payload["paper"]["arxiv_url"] == "https://arxiv.org/abs/2210.17323"
    assert json.loads(payload["claims"][0]["conditions"]) == {"settings": {"bit_width": "4-bit"}}

    mock_tx = AsyncMock()
    mock_tx.__aenter__.return_value = mock_tx
    mock_session = MagicMock()
    mock_session.begin_transaction = AsyncMock(return_value=mock_tx)
    mock_session_ctx = AsyncMock()
    mock_session_ctx.__aenter__.return_value = mock_session
    mock_driver = MagicMock()
    mock_driver.session.return_value = mock_session_ctx

    with patch("app.db.neo4j.get_neo4j_driver", return_value=mock_driver):
        await upsert_paper_graph(
            arxiv_id="2210.17323",
            title="GPTQ",
            year=2022,
            s3_key="papers/2210.17323.pdf",
            claims=claims,
            claim_edges=edges,
        )

    # Paper MERGE + Claims/Entities MERGE + CONTRADICTS/CONDITIONAL_NUANCE edge MERGE
    assert mock_tx.run.await_count == 3
    mock_tx.commit.assert_awaited_once()
