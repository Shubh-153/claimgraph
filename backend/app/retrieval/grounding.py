"""Sentence-level citation verification guard backed by PostgreSQL grounding records."""

from __future__ import annotations

import re
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.postgres import ClaimRecord, DocumentChunk, Paper

CITATION_PATTERN = re.compile(
    r"\[arXiv:([^\],\s]+)(?:,\s*(?:Sec(?:tion)?\.?\s*)?([^\]]+))?\]",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class CitationRef:
    """Parsed inline arXiv citation reference."""

    arxiv_id: str
    section_ref: str | None = None


@dataclass(slots=True)
class GroundingResult:
    """Result of filtering sentences through the citation guard."""

    grounded_text: str
    dropped_sentences: int
    verified_citations: list[CitationRef]


def extract_citations(text: str) -> list[CitationRef]:
    """Extract all [arXiv:ID, Sec. X] or [arXiv:ID] citations from generated text."""
    refs: list[CitationRef] = []
    for match in CITATION_PATTERN.finditer(text):
        arxiv_id = match.group(1).strip()
        section = match.group(2).strip() if match.group(2) else None
        refs.append(CitationRef(arxiv_id=arxiv_id, section_ref=section))
    return refs


def split_sentences(text: str) -> list[str]:
    """Split text into sentences without breaking inside bracketed [arXiv:...] citations."""
    sentences: list[str] = []
    start = 0
    bracket_depth = 0
    length = len(text)
    for i, ch in enumerate(text):
        if ch == "[":
            bracket_depth += 1
        elif ch == "]" and bracket_depth > 0:
            bracket_depth -= 1
        elif ch in ".!?" and bracket_depth == 0:
            next_is_space = i + 1 < length and text[i + 1].isspace()
            if next_is_space or i + 1 == length:
                piece = text[start : i + 1].strip()
                if piece:
                    sentences.append(piece)
                start = i + 1
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def verify_sentence_grounding(
    sentence: str,
    valid_arxiv_ids: set[str],
) -> tuple[bool, list[CitationRef]]:
    """Verify every citation in a single sentence resolves to valid_arxiv_ids."""
    refs = extract_citations(sentence)
    if any(ref.arxiv_id not in valid_arxiv_ids for ref in refs):
        return False, []
    return True, refs


def filter_grounded_sentences(
    text: str,
    valid_arxiv_ids: set[str],
) -> GroundingResult:
    """Drop any sentence containing an unresolved citation reference."""
    sentences = split_sentences(text.strip())
    kept: list[str] = []
    verified: list[CitationRef] = []
    dropped = 0

    for sentence in sentences:
        is_valid, refs = verify_sentence_grounding(sentence, valid_arxiv_ids)
        if not is_valid:
            dropped += 1
            continue
        kept.append(sentence)
        verified.extend(refs)

    return GroundingResult(
        grounded_text=" ".join(kept),
        dropped_sentences=dropped,
        verified_citations=verified,
    )


async def load_grounded_arxiv_ids(session: AsyncSession) -> set[str]:
    """Load arxiv_ids that exist in papers and resolve to at least one stored document_chunk."""
    stmt = (
        select(Paper.arxiv_id)
        .join(DocumentChunk, DocumentChunk.arxiv_id == Paper.arxiv_id)
        .outerjoin(ClaimRecord, ClaimRecord.chunk_id == DocumentChunk.chunk_id)
        .distinct()
    )
    return set((await session.execute(stmt)).scalars().all())


async def verify_and_filter_text(
    text: str,
    *,
    session: AsyncSession,
) -> GroundingResult:
    """Verify inline citations against PostgreSQL papers/document_chunks/claims."""
    valid_ids = await load_grounded_arxiv_ids(session)
    return filter_grounded_sentences(text, valid_ids)
