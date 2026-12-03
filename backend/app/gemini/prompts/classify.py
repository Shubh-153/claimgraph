"""Prompts for entity alias resolution, intent routing, and contradiction classification."""

ALIAS_CHECK_PROMPT = """Determine whether the two scientific entity names refer to the exact
same method, dataset, or metric.
Rules:
- Merge syntactic or naming aliases (e.g. 'ILSVRC-2012' and 'ImageNet-1K').
- NEVER merge distinct model sizes, bit-widths, or versions (e.g. Llama-7B vs Llama-13B,
  GPTQ-3bit vs GPTQ-4bit, or v1 vs v2)."""

QUERY_INTENT_PROMPT = """Classify the user's scientific literature query into one of:
- lookup: asks for specific claims, metrics, or details about a paper/method/dataset.
- compare: compares two or more methods or models on shared benchmarks.
- contradictions: asks where papers disagree, fail to replicate, or diverge.
- gap: asks for unexplored combinations, limitations, or thesis ideas.
- out_of_scope: unrelated to the scientific corpus.
Extract any mentioned method, dataset, or metric names into extracted_entities."""

CONTRADICTION_CLASSIFY_PROMPT = """Compare two scientific claims from the research literature
and classify their relationship as one of:
- SUPPORTS: replicates, confirms, or mutually reinforces the same empirical mechanism or trend.
- CONTRADICTS: makes opposing claims, critiques/refutes a performance guarantee, or reports
  conflicting efficiency/accuracy outcomes on overlapping tasks or baselines.
- CONDITIONAL_NUANCE: empirical numbers, degradation rates, or trade-offs diverge because of
  experimental setting differences (bit-width, model family/scale, quantization mechanism,
  data type, hardware regime, or calibration dataset). Whenever setting differences explain
  why Claim A and Claim B obtain different outcomes, choose CONDITIONAL_NUANCE.
- UNRELATED: claims address completely disjoint topics with no shared metric, benchmark, or
  methodological trade-off. Do NOT label differing quantization trade-offs as UNRELATED.

Guardrails:
- Whenever experimental settings differ between Claim A and Claim B, you MUST provide a
  non-empty `condition_delta` describing the exact setting difference.
- Provide a concise `explanation` grounded strictly in the two claims and a `confidence`
  score in [0.0, 1.0]."""


def build_contradiction_prompt(claim_a_summary: str, claim_b_summary: str) -> str:
    """Build a structured fast-model prompt for pairwise claim classification."""
    return (
        f"{CONTRADICTION_CLASSIFY_PROMPT}\n\n"
        f"Claim A:\n{claim_a_summary}\n\n"
        f"Claim B:\n{claim_b_summary}"
    )


def build_alias_prompt(candidate_name: str, existing_canonical: str, kind: str) -> str:
    """Build a structured fast-model prompt for borderline alias equivalence."""
    return (
        f"{ALIAS_CHECK_PROMPT}\n\n"
        f"Entity kind: {kind}\n"
        f"Candidate: {candidate_name}\n"
        f"Existing canonical: {existing_canonical}"
    )


def build_intent_prompt(query: str) -> str:
    """Build a fast-model prompt for query intent routing."""
    return f"{QUERY_INTENT_PROMPT}\n\nQuery: {query}"
