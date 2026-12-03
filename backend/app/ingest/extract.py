"""Native multimodal PDF-to-claims extraction with S3/local artifact caching."""

from __future__ import annotations

import logging
from pathlib import Path

from app.db.s3 import download_bytes, object_exists, upload_bytes
from app.gemini.gateway import GeminiGateway
from app.gemini.prompts.extraction import EXTRACTION_SYSTEM_PROMPT
from app.gemini.schemas import ExtractedPaper

logger = logging.getLogger(__name__)


def pdf_s3_key(arxiv_id: str) -> str:
    """Return the canonical S3/local key for a paper PDF."""
    return f"papers/{arxiv_id}.pdf"


def artifact_cache_key(arxiv_id: str) -> str:
    """Return the canonical S3/local key for a cached ExtractedPaper JSON artifact."""
    return f"artifacts/{arxiv_id}/extracted.json"


async def extract_paper_claims(
    pdf_bytes_or_path: bytes | str | Path,
    gateway: GeminiGateway,
    prompt: str = EXTRACTION_SYSTEM_PROMPT,
) -> ExtractedPaper:
    """Send raw PDF bytes or path to Gemini and return validated structured claims."""
    return await gateway.extract_paper_pdf(pdf_bytes_or_path, prompt=prompt)


async def extract_paper(
    arxiv_id: str,
    gateway: GeminiGateway,
    *,
    force: bool = False,
    prompt: str = EXTRACTION_SYSTEM_PROMPT,
) -> tuple[ExtractedPaper, bool]:
    """Load cached ExtractedPaper from S3/local storage or extract via Gemini and cache it.

    Returns (ExtractedPaper, from_cache).
    """
    cache_key = artifact_cache_key(arxiv_id)
    if not force and object_exists(cache_key):
        raw = download_bytes(cache_key)
        paper = ExtractedPaper.model_validate_json(raw.decode("utf-8"))
        logger.info("Loaded cached extraction artifact for %s from %s", arxiv_id, cache_key)
        return paper, True

    pdf_bytes = download_bytes(pdf_s3_key(arxiv_id))
    paper = await gateway.extract_paper_pdf(pdf_bytes, prompt=prompt)
    payload = paper.model_dump_json(indent=2).encode("utf-8")
    upload_bytes(cache_key, payload, content_type="application/json")
    logger.info("Extracted and cached artifact for %s at %s", arxiv_id, cache_key)
    return paper, False
