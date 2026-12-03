"""Centralized Google Gemini API gateway with routing, retries, and telemetry."""

from __future__ import annotations

import asyncio
import io
import logging
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

import httpx
from google import genai
from google.genai import errors, types
from pydantic import BaseModel

from app.config import Settings, get_settings
from app.gemini.prompts.extraction import EXTRACTION_SYSTEM_PROMPT
from app.gemini.schemas import ExtractedPaper

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)
R = TypeVar("R")


@dataclass(slots=True)
class GatewayTraceRecord:
    """Structured telemetry record for a single Gemini API call."""

    stage: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    thoughts_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    attempts: int = 1
    status: str = "ok"
    error: str | None = None
    fallback_from: str | None = None
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_dict(self) -> dict[str, Any]:
        """Serialize record into a JSON-compatible dictionary."""
        return asdict(self)


class TraceCollector:
    """In-memory structured collector for Gemini API call telemetry."""

    def __init__(self) -> None:
        self._records: list[GatewayTraceRecord] = []

    @property
    def records(self) -> list[GatewayTraceRecord]:
        """Return all collected trace records in chronological order."""
        return list(self._records)

    def add(self, record: GatewayTraceRecord) -> None:
        """Append a completed call trace record."""
        self._records.append(record)

    def clear(self) -> None:
        """Reset collected trace records."""
        self._records.clear()

    def to_dicts(self) -> list[dict[str, Any]]:
        """Serialize all trace records for persistence or SSE streaming."""
        return [record.to_dict() for record in self._records]

    def summary(self) -> dict[str, Any]:
        """Return aggregate call counts, token usage, and latency totals."""
        return {
            "calls": len(self._records),
            "prompt_tokens": sum(r.prompt_tokens for r in self._records),
            "completion_tokens": sum(r.completion_tokens for r in self._records),
            "thoughts_tokens": sum(r.thoughts_tokens for r in self._records),
            "total_tokens": sum(r.total_tokens for r in self._records),
            "total_latency_ms": round(sum(r.latency_ms for r in self._records), 3),
        }


@dataclass(slots=True)
class AgentStreamChunk:
    """Streamed delta emitted by stream_agent_synthesis."""

    text: str = ""
    function_calls: list[Any] = field(default_factory=list)
    parts: list[Any] = field(default_factory=list)
    model: str = ""
    is_final: bool = False


def _extract_usage_counts(usage_metadata: Any) -> tuple[int, int, int, int]:
    """Safely extract prompt, completion, thoughts, and total token counts."""
    if usage_metadata is None:
        return 0, 0, 0, 0
    if isinstance(usage_metadata, dict):
        prompt = int(usage_metadata.get("prompt_token_count") or 0)
        completion = int(usage_metadata.get("candidates_token_count") or 0)
        thoughts = int(usage_metadata.get("thoughts_token_count") or 0)
        total = int(usage_metadata.get("total_token_count") or (prompt + completion + thoughts))
        return prompt, completion, thoughts, total

    prompt = int(getattr(usage_metadata, "prompt_token_count", 0) or 0)
    completion = int(getattr(usage_metadata, "candidates_token_count", 0) or 0)
    thoughts = int(getattr(usage_metadata, "thoughts_token_count", 0) or 0)
    total = int(getattr(usage_metadata, "total_token_count", 0) or (prompt + completion + thoughts))
    return prompt, completion, thoughts, total


def _extract_status_code(exc: Exception) -> int | None:
    """Extract HTTP status code from google-genai APIError or compatible exceptions."""
    if isinstance(exc, errors.APIError):
        return exc.code
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return status_code
    return None


def is_retryable_error(exc: Exception) -> bool:
    """Return True for 429 rate-limit, transient 5xx server errors, and request timeouts."""
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        return True
    code = _extract_status_code(exc)
    if code is None:
        return False
    return code == 429 or 500 <= code < 600


_RETRY_IN_RE = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)
_RETRY_DELAY_RE = re.compile(r"'retryDelay':\s*'(\d+(?:\.\d+)?)s'")


def _is_daily_quota_exhausted(exc: Exception, retry_hint: float | None) -> bool:
    """Return True when a 429 indicates a daily quota exhaustion rather than RPM throttling."""
    text = str(exc)
    return "PerDay" in text or (retry_hint is not None and retry_hint > 120.0)


def _extract_retry_delay_seconds(exc: Exception) -> float | None:
    """Parse server-suggested retry delay from Gemini 429 error details."""
    text = str(exc)
    match = _RETRY_IN_RE.search(text) or _RETRY_DELAY_RE.search(text)
    if not match:
        return None
    return float(match.group(1)) + 1.0


class GeminiGateway:
    """Single entry point for all Google Gemini API interactions."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: genai.Client | None = None,
        trace_collector: TraceCollector | None = None,
        max_retries: int = 4,
        base_delay: float = 1.0,
        max_delay: float = 65.0,
        request_timeout_seconds: float = 120.0,
    ) -> None:
        self.settings = settings or get_settings()
        self._client = client
        self.trace_collector = trace_collector or TraceCollector()
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.request_timeout_seconds = request_timeout_seconds

    @property
    def client(self) -> genai.Client:
        """Lazily construct the google-genai client."""
        if self._client is None:
            if not self.settings.gemini_api_key:
                raise RuntimeError("GEMINI_API_KEY is not configured.")
            self._client = genai.Client(
                api_key=self.settings.gemini_api_key,
                http_options=types.HttpOptions(timeout=int(self.request_timeout_seconds * 1000)),
            )
        return self._client

    def model_for_stage(self, stage: str) -> str:
        """Resolve configured Gemini model ID for a pipeline stage."""
        mapping = {
            "extract": self.settings.gemini_model_extract,
            "extract_fallback": self.settings.gemini_model_extract_fallback,
            "fast": self.settings.gemini_model_fast,
            "agent": self.settings.gemini_model_agent,
            "embed": self.settings.gemini_model_embed,
        }
        if stage not in mapping:
            raise ValueError(f"Unknown Gemini pipeline stage: {stage}")
        return mapping[stage]

    async def _execute_with_retry(
        self,
        *,
        stage: str,
        model: str,
        operation: Callable[[], Awaitable[tuple[R, Any]]],
        fallback_from: str | None = None,
    ) -> R:
        """Execute an async Gemini operation with exponential backoff and telemetry."""
        started = time.perf_counter()
        attempts = 0
        last_exc: Exception | None = None

        for attempt in range(self.max_retries + 1):
            attempts = attempt + 1
            try:
                result, usage_metadata = await asyncio.wait_for(
                    operation(),
                    timeout=self.request_timeout_seconds,
                )
                latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
                prompt_tok, comp_tok, thoughts_tok, total_tok = _extract_usage_counts(
                    usage_metadata
                )
                self.trace_collector.add(
                    GatewayTraceRecord(
                        stage=stage,
                        model=model,
                        prompt_tokens=prompt_tok,
                        completion_tokens=comp_tok,
                        thoughts_tokens=thoughts_tok,
                        total_tokens=total_tok,
                        latency_ms=latency_ms,
                        attempts=attempts,
                        status="ok",
                        fallback_from=fallback_from,
                    )
                )
                return result
            except Exception as exc:
                last_exc = exc
                retry_hint = _extract_retry_delay_seconds(exc)
                if (
                    attempt < self.max_retries
                    and is_retryable_error(exc)
                    and not _is_daily_quota_exhausted(exc, retry_hint)
                ):
                    delay = min(self.base_delay * (2**attempt), self.max_delay)
                    if retry_hint is not None:
                        delay = max(delay, min(retry_hint, self.max_delay))
                    await asyncio.sleep(delay)
                    continue
                latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
                self.trace_collector.add(
                    GatewayTraceRecord(
                        stage=stage,
                        model=model,
                        latency_ms=latency_ms,
                        attempts=attempts,
                        status="error",
                        error=str(exc),
                        fallback_from=fallback_from,
                    )
                )
                raise

        assert last_exc is not None
        raise last_exc

    async def generate_structured(
        self,
        *,
        stage: str,
        contents: Any,
        response_schema: type[T],
        thinking_level: str | None = None,
        disable_afc: bool = False,
        model_override: str | None = None,
        fallback_from: str | None = None,
    ) -> T:
        """Call Gemini and validate JSON output against a Pydantic schema."""
        model = model_override or self.model_for_stage(stage)
        config_kwargs: dict[str, Any] = {
            "response_mime_type": "application/json",
            "response_schema": response_schema,
        }
        if thinking_level:
            config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=thinking_level)
        if disable_afc:
            config_kwargs["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(
                disable=True
            )
        config = types.GenerateContentConfig(**config_kwargs)

        async def _call() -> tuple[T, Any]:
            response = await self.client.aio.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
            parsed = response_schema.model_validate_json(response.text)
            return parsed, getattr(response, "usage_metadata", None)

        return await self._execute_with_retry(
            stage=stage,
            model=model,
            operation=_call,
            fallback_from=fallback_from,
        )

    async def _upload_pdf_file(self, pdf_bytes: bytes) -> Any:
        """Upload PDF bytes via the Gemini Files API with retry on transient errors."""
        for attempt in range(self.max_retries + 1):
            try:
                return await self.client.aio.files.upload(
                    file=io.BytesIO(pdf_bytes),
                    config={"mime_type": "application/pdf"},
                )
            except Exception as exc:
                if attempt < self.max_retries and is_retryable_error(exc):
                    delay = min(self.base_delay * (2**attempt), self.max_delay)
                    await asyncio.sleep(delay)
                    continue
                raise

    async def _delete_remote_file(self, uploaded_file: Any) -> None:
        """Best-effort cleanup of a remote Gemini File API resource."""
        file_name = getattr(uploaded_file, "name", None)
        if not file_name:
            return
        try:
            await self.client.aio.files.delete(name=file_name)
        except Exception:
            logger.warning("Failed to delete remote Gemini file %s", file_name, exc_info=True)

    def _agent_candidate_models(self, primary_model: str) -> list[str]:
        """Return ordered primary + fallback model chain for heavy extraction/synthesis."""
        candidates: list[str] = []
        for candidate in (
            primary_model,
            self.settings.gemini_model_extract_fallback,
            self.settings.gemini_model_fast,
        ):
            if candidate and candidate not in candidates:
                candidates.append(candidate)
        return candidates

    async def generate_structured_synthesis(
        self,
        prompt: Any,
        schema: type[T],
        *,
        thinking_level: str = "HIGH",
    ) -> T:
        """Run structured synthesis on GEMINI_MODEL_AGENT with 429/503 fallback cascade."""
        primary_model = self.model_for_stage("agent")
        candidate_models = self._agent_candidate_models(primary_model)
        last_exc: Exception | None = None

        for idx, model_name in enumerate(candidate_models):
            try:
                return await self.generate_structured(
                    stage="agent",
                    contents=prompt,
                    response_schema=schema,
                    thinking_level=thinking_level,
                    disable_afc=True,
                    model_override=None if idx == 0 else model_name,
                    fallback_from=None if idx == 0 else primary_model,
                )
            except Exception as exc:
                last_exc = exc
                if is_retryable_error(exc) and idx + 1 < len(candidate_models):
                    logger.warning(
                        "Synthesis model %s exhausted retries (%s); falling back to %s",
                        model_name,
                        exc,
                        candidate_models[idx + 1],
                    )
                    continue
                raise

        assert last_exc is not None
        raise last_exc

    async def extract_paper_pdf(
        self,
        pdf_bytes_or_path: bytes | str | Path,
        prompt: str | None = None,
    ) -> ExtractedPaper:
        """Upload a PDF via Gemini Files API and extract structured claims with fallback."""
        if isinstance(pdf_bytes_or_path, (str, Path)):
            pdf_bytes = Path(pdf_bytes_or_path).read_bytes()
        else:
            pdf_bytes = pdf_bytes_or_path

        extraction_prompt = prompt or EXTRACTION_SYSTEM_PROMPT
        uploaded_file = await self._upload_pdf_file(pdf_bytes)
        primary_model = self.model_for_stage("extract")
        candidate_models = self._agent_candidate_models(primary_model)

        try:
            last_exc: Exception | None = None
            for idx, model_name in enumerate(candidate_models):
                try:
                    return await self.generate_structured(
                        stage="extract",
                        contents=[extraction_prompt, uploaded_file],
                        response_schema=ExtractedPaper,
                        thinking_level="MEDIUM",
                        disable_afc=True,
                        model_override=None if idx == 0 else model_name,
                        fallback_from=None if idx == 0 else primary_model,
                    )
                except Exception as exc:
                    last_exc = exc
                    if is_retryable_error(exc) and idx + 1 < len(candidate_models):
                        next_model = candidate_models[idx + 1]
                        logger.warning(
                            "Extraction model %s exhausted retries (%s); "
                            "retrying with fallback model %s",
                            model_name,
                            exc,
                            next_model,
                        )
                        continue
                    raise
            assert last_exc is not None
            raise last_exc
        finally:
            await self._delete_remote_file(uploaded_file)

    async def classify_fast(
        self,
        prompt: Any,
        schema: type[T],
    ) -> T:
        """Run low-latency structured classification via GEMINI_MODEL_FAST with AFC disabled."""
        return await self.generate_structured(
            stage="fast",
            contents=prompt,
            response_schema=schema,
            disable_afc=True,
        )

    async def embed_texts(
        self,
        texts: list[str],
        *,
        batch_size: int = 100,
    ) -> list[list[float]]:
        """Generate 768-dimensional float vectors in batches via GEMINI_MODEL_EMBED."""
        if not texts:
            return []
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")

        model = self.model_for_stage("embed")
        config = types.EmbedContentConfig(output_dimensionality=self.settings.gemini_embed_dims)
        vectors: list[list[float]] = []

        for idx in range(0, len(texts), batch_size):
            batch = texts[idx : idx + batch_size]

            async def _call(batch_items: list[str] = batch) -> tuple[list[list[float]], Any]:
                response = await self.client.aio.models.embed_content(
                    model=model,
                    contents=batch_items,
                    config=config,
                )
                batch_vectors = [list(emb.values) for emb in response.embeddings]
                return batch_vectors, getattr(response, "usage_metadata", None)

            vectors.extend(
                await self._execute_with_retry(stage="embed", model=model, operation=_call)
            )

        return vectors

    async def stream_agent_synthesis(
        self,
        messages: Any,
        tools: list[Any] | None = None,
    ) -> AsyncIterator[AgentStreamChunk]:
        """Stream agent reasoning, function calls, and tokens via GEMINI_MODEL_AGENT."""
        primary_model = self.model_for_stage("agent")
        candidate_models = self._agent_candidate_models(primary_model)

        config_kwargs: dict[str, Any] = {
            "thinking_config": types.ThinkingConfig(thinking_level="HIGH"),
        }
        if tools:
            config_kwargs["tools"] = tools
        config = types.GenerateContentConfig(**config_kwargs)

        for model_idx, model in enumerate(candidate_models):
            started = time.perf_counter()
            attempts = 0
            last_usage: Any = None
            yielded_any = False
            fallback_from = None if model_idx == 0 else primary_model

            for attempt in range(self.max_retries + 1):
                attempts = attempt + 1
                try:
                    stream = await asyncio.wait_for(
                        self.client.aio.models.generate_content_stream(
                            model=model,
                            contents=messages,
                            config=config,
                        ),
                        timeout=self.request_timeout_seconds,
                    )
                    async for chunk in stream:
                        yielded_any = True
                        usage = getattr(chunk, "usage_metadata", None)
                        if usage is not None:
                            last_usage = usage
                        chunk_text = getattr(chunk, "text", None) or ""
                        fn_calls = list(getattr(chunk, "function_calls", None) or [])
                        candidates = getattr(chunk, "candidates", None) or []
                        chunk_parts: list[Any] = []
                        if candidates:
                            content_obj = getattr(candidates[0], "content", None)
                            if content_obj is not None:
                                chunk_parts = list(getattr(content_obj, "parts", None) or [])
                        if chunk_text or fn_calls or chunk_parts:
                            yield AgentStreamChunk(
                                text=chunk_text,
                                function_calls=fn_calls,
                                parts=chunk_parts,
                                model=model,
                                is_final=False,
                            )

                    latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
                    prompt_tok, comp_tok, thoughts_tok, total_tok = _extract_usage_counts(
                        last_usage
                    )
                    self.trace_collector.add(
                        GatewayTraceRecord(
                            stage="agent",
                            model=model,
                            prompt_tokens=prompt_tok,
                            completion_tokens=comp_tok,
                            thoughts_tokens=thoughts_tok,
                            total_tokens=total_tok,
                            latency_ms=latency_ms,
                            attempts=attempts,
                            status="ok",
                            fallback_from=fallback_from,
                        )
                    )
                    yield AgentStreamChunk(model=model, is_final=True)
                    return
                except Exception as exc:
                    retry_hint = _extract_retry_delay_seconds(exc)
                    if (
                        not yielded_any
                        and attempt < self.max_retries
                        and is_retryable_error(exc)
                        and not _is_daily_quota_exhausted(exc, retry_hint)
                    ):
                        delay = min(self.base_delay * (2**attempt), self.max_delay)
                        if retry_hint is not None:
                            delay = max(delay, min(retry_hint, self.max_delay))
                        await asyncio.sleep(delay)
                        continue
                    latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
                    self.trace_collector.add(
                        GatewayTraceRecord(
                            stage="agent",
                            model=model,
                            latency_ms=latency_ms,
                            attempts=attempts,
                            status="error",
                            error=str(exc),
                            fallback_from=fallback_from,
                        )
                    )
                    if (
                        not yielded_any
                        and is_retryable_error(exc)
                        and model_idx + 1 < len(candidate_models)
                    ):
                        logger.warning(
                            "Agent model %s exhausted retries (%s); falling back to %s",
                            model,
                            exc,
                            candidate_models[model_idx + 1],
                        )
                        break
                    raise
