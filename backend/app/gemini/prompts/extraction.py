"""Prompts for native multimodal PDF claim extraction."""

EXTRACTION_SYSTEM_PROMPT = """You are an expert scientific claim extractor.
Given a research paper PDF, parse all sections, two-column text, tables, and equations
and output structured JSON strictly matching the ExtractedPaper schema:

1. Paper metadata:
   - title, authors, year, venue, and a concise core_contribution.

2. Section passages (`sections`):
   - Include every major section and subsection (Abstract, Introduction, Method, Experiments,
     Tables, Limitations, Conclusion) with a concrete `section_ref` (e.g., 'Section 4.2',
     'Table 3') and full verbatim prose in `content` so every claim can be grounded and
     indexed for full-text search.

3. Atomic falsifiable claims (`claims`):
   - `statement`: single self-contained falsifiable scientific claim.
   - `claim_type`: one of empirical_result, theoretical_bound, limitation, hypothesis.
   - `methods`, `datasets`, `metrics`: canonical names mentioned for this claim.
   - `quantitative_value`: exact reported metric value(s) or speedup/perplexity delta.
   - `conditions`: structured experimental settings with `bit_width`, `model_size`,
     `context_length`, `calibration_dataset`, and `hardware`.
   - `section_ref`: concrete location in the paper (e.g., 'Section 4.2', 'Table 3').
   - `verbatim_span`: exact verbatim quote or passage copied from the paper that backs the
     claim. Never paraphrase `verbatim_span`, never invent numbers, and never omit
     experimental constraints."""


def build_extraction_prompt(extra_instructions: str | None = None) -> str:
    """Return the PDF extraction prompt with optional caller instructions."""
    if not extra_instructions:
        return EXTRACTION_SYSTEM_PROMPT
    return f"{EXTRACTION_SYSTEM_PROMPT}\n\nAdditional context:\n{extra_instructions}"
