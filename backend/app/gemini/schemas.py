"""Pydantic response schemas for Gemini structured outputs."""

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


class ClaimType(StrEnum):
    """Supported atomic claim classifications."""

    EMPIRICAL_RESULT = "empirical_result"
    THEORETICAL_BOUND = "theoretical_bound"
    LIMITATION = "limitation"
    HYPOTHESIS = "hypothesis"


class EdgeLabel(StrEnum):
    """Cross-paper claim relationship types."""

    SUPPORTS = "SUPPORTS"
    CONTRADICTS = "CONTRADICTS"
    CONDITIONAL_NUANCE = "CONDITIONAL_NUANCE"
    UNRELATED = "UNRELATED"


class QueryIntentType(StrEnum):
    """Classified user query intent for GraphRAG routing."""

    LOOKUP = "lookup"
    COMPARE = "compare"
    CONTRADICTIONS = "contradictions"
    GAP = "gap"
    OUT_OF_SCOPE = "out_of_scope"


class ClaimConditions(BaseModel):
    """Structured experimental settings associated with an extracted claim."""

    bit_width: str | None = Field(
        default=None,
        description="Weight/activation bit-width (e.g., W4A16, INT4, INT8, 1.58-bit).",
    )
    model_size: str | None = Field(
        default=None,
        description="Evaluated model family and parameter count (e.g., LLaMA-2-7B, LLaMA-3-70B).",
    )
    context_length: str | None = Field(
        default=None,
        description="Sequence/context window length used during evaluation (e.g., 2048, 4096).",
    )
    calibration_dataset: str | None = Field(
        default=None,
        description="Calibration dataset and sample count if applicable (e.g., C4 128 samples).",
    )
    hardware: str | None = Field(
        default=None,
        description="Hardware accelerator used for latency/memory claims (e.g., A100-80GB).",
    )
    extra_settings: list[str] = Field(
        default_factory=list,
        description="Any additional experimental settings formatted as key=value.",
    )

    @model_validator(mode="before")
    @classmethod
    def _fold_unknown_keys(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        known = set(cls.model_fields)
        normalized = {k: v for k, v in data.items() if k in known}
        extras = [f"{k}={v}" for k, v in data.items() if k not in known and v is not None]
        if extras:
            existing = list(normalized.get("extra_settings") or [])
            normalized["extra_settings"] = existing + extras
        return normalized


class ExtractedClaim(BaseModel):
    """Atomic falsifiable claim extracted from an academic PDF."""

    statement: str = Field(
        ..., min_length=1, description="Atomic, self-contained falsifiable claim."
    )
    claim_type: ClaimType
    methods: list[str] = Field(default_factory=list)
    datasets: list[str] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=list)
    conditions: ClaimConditions = Field(
        default_factory=ClaimConditions,
        description="Experimental conditions (bit-width, model size, context, calibration, GPU).",
    )
    quantitative_value: str | None = None
    section_ref: str = Field(
        ...,
        min_length=1,
        description="Concrete section or table reference, e.g. 'Section 4.2' or 'Table 3'.",
    )
    verbatim_span: str = Field(
        ...,
        min_length=1,
        description="Exact verbatim quote/passage from the paper backing the claim.",
    )

    @field_validator("statement", "section_ref", "verbatim_span")
    @classmethod
    def _require_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned


class ExtractedSectionChunk(BaseModel):
    """Section-level verbatim passage extracted for BM25 grounding and evidence viewing."""

    section_ref: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)

    @field_validator("section_ref", "content")
    @classmethod
    def _require_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Section field must not be blank.")
        return cleaned


class ExtractedPaper(BaseModel):
    """Structured extraction output for a single research PDF."""

    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str | None = None
    core_contribution: str
    claims: list[ExtractedClaim] = Field(default_factory=list)
    sections: list[ExtractedSectionChunk] = Field(default_factory=list)


class AliasResolutionDecision(BaseModel):
    """Fast-model decision on whether two entity names refer to the same entity."""

    is_same_entity: bool
    canonical_name: str
    reason: str


class ContradictionClassification(BaseModel):
    """Pairwise claim relationship classification within a (Method, Dataset, Metric) bucket."""

    label: EdgeLabel
    confidence: float = Field(ge=0.0, le=1.0)
    condition_delta: str = Field(
        default="",
        description="Experimental setting differences explaining divergence if applicable.",
    )
    explanation: str


class QueryIntent(BaseModel):
    """Intent classification result for incoming natural-language queries."""

    intent: QueryIntentType
    extracted_entities: list[str] = Field(default_factory=list)


class ThesisProposal(BaseModel):
    """Concrete thesis topic synthesized from a graph structural hole."""

    title: str
    problem_statement: str
    untested_pair: str
    target_dataset: str = ""
    target_metrics: list[str] = Field(default_factory=list)
    starter_baselines: list[str] = Field(default_factory=list)
    rationale: str = ""
    supporting_arxiv_ids: list[str] = Field(default_factory=list)


class GapSynthesisResult(BaseModel):
    """3-5 thesis hypotheses generated from structural holes."""

    proposals: list[ThesisProposal] = Field(default_factory=list)


class DraftEntitiesExtraction(BaseModel):
    """Structured entities and hypotheses extracted from a draft abstract."""

    methods: list[str] = Field(default_factory=list)
    datasets: list[str] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=list)
    hypotheses: list[str] = Field(default_factory=list)


class MissingBaseline(BaseModel):
    """Competing method evaluated on the same dataset that a draft omitted."""

    method: str
    dataset: str
    arxiv_id: str
    reported_metric: str | None = None


class CounterClaimFinding(BaseModel):
    """Opposing or conditional claim from the literature relevant to a draft."""

    arxiv_id: str
    statement: str
    condition_delta: str = ""


class ReviewerAuditResult(BaseModel):
    """Structured Reviewer #2 pre-submission audit output."""

    summary: str = ""
    critique_items: list[str] = Field(default_factory=list)
    missing_baselines: list[MissingBaseline] = Field(default_factory=list)
    counter_claims: list[CounterClaimFinding] = Field(default_factory=list)
    bibtex_entries: list[str] = Field(default_factory=list)
