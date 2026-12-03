"""Centralized Google Gemini API gateway with multi-key rotation, retries, and telemetry."""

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

DEFAULT_DAILY_COOLDOWN_SECONDS = 3600.0


@dataclass(slots=True)
class GatewayTraceRecord:
    """Structured telemetry record for a single Gemini API call."""

    stage: str
    model: str
    key_slot: str = "key#1"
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


class GeminiKeyPool:
    """Manages one genai.Client per API key with per-(key, model) quota cooldowns."""

    def __init__(
        self,
        clients: list[genai.Client],
        *,
        clock: Callable[[], float] = time.monotonic,
        default_cooldown_seconds: float = DEFAULT_DAILY_COOLDOWN_SECONDS,
    ) -> None:
        if not clients:
            raise ValueError("GeminiKeyPool requires at least one client.")
        self._clients = list(clients)
        self._clock = clock
        self._default_cooldown_seconds = default_cooldown_seconds
        self._cooldowns: dict[tuple[int, str], float] = {}

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        request_timeout_seconds: float = 120.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> GeminiKeyPool:
        """Build one genai.Client per configured key in GEMINI_API_KEYS or GEMINI_API_KEY."""
        api_keys = settings.resolved_gemini_api_keys()
        if not api_keys:
            raise RuntimeError("GEMINI_API_KEY is not configured.")
        http_opts = types.HttpOptions(timeout=int(request_timeout_seconds * 1000))
        clients = [genai.Client(api_key=key, http_options=http_opts) for key in api_keys]
        return cls(clients, clock=clock)

    @staticmethod
    def slot_label(key_index: int) -> str:
        """Return safe non-secret slot identifier (e.g., key#1, key#2)."""
        return f"key#{key_index + 1}"

    def __len__(self) -> int:
        return len(self._clients)

    def client_for(self, key_index: int) -> genai.Client:
        """Return the client bound to key_index."""
        return self._clients[key_index]

    def is_in_cooldown(self, key_index: int, model_name: str) -> bool:
        """Return True while (key_index, model_name) is cooled down for daily quota exhaustion."""
        until = self._cooldowns.get((key_index, model_name))
        if until is None:
            return False
        if self._clock() >= until:
            del self._cooldowns[(key_index, model_name)]
            return False
        return True

    def mark_cooldown(
        self,
        key_index: int,
        model_name: str,
        duration_seconds: float | None = None,
    ) -> float:
        """Mark (key_index, model_name) in cooldown and return expiration timestamp."""
        duration = (
            duration_seconds
            if duration_seconds is not None and duration_seconds > 0
            else self._default_cooldown_seconds
        )
        until = self._clock() + duration
        self._cooldowns[(key_index, model_name)] = until
        return until

    def iter_candidates(self, models: list[str]) -> list[tuple[int, str, genai.Client]]:
        """Return (key_index, model_name, client) ordered horizontally by key then vertically."""
        candidates: list[tuple[int, str, genai.Client]] = []
        for model_name in models:
            for key_index, client in enumerate(self._clients):
                if not self.is_in_cooldown(key_index, model_name):
                    candidates.append((key_index, model_name, client))
        return candidates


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
    """Return True when a 429 indicates PerDay quota exhaustion rather than transient RPM."""
    if _extract_status_code(exc) != 429:
        return False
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
        clients: list[genai.Client] | None = None,
        key_pool: GeminiKeyPool | None = None,
        trace_collector: TraceCollector | None = None,
        max_retries: int = 4,
        base_delay: float = 1.0,
        max_delay: float = 65.0,
        request_timeout_seconds: float = 120.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.settings = settings or get_settings()
        self.trace_collector = trace_collector or TraceCollector()
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.request_timeout_seconds = request_timeout_seconds
        self._clock = clock

        if key_pool is not None:
            self._key_pool: GeminiKeyPool | None = key_pool
        elif clients is not None:
            self._key_pool = GeminiKeyPool(clients, clock=clock)
        elif client is not None:
            self._key_pool = GeminiKeyPool([client], clock=clock)
        else:
            self._key_pool = None

    @property
    def key_pool(self) -> GeminiKeyPool:
        """Lazily construct the multi-key Gemini client pool from settings."""
        if self._key_pool is None:
            self._key_pool = GeminiKeyPool.from_settings(
                self.settings,
                request_timeout_seconds=self.request_timeout_seconds,
                clock=self._clock,
            )
        return self._key_pool

    @property
    def client(self) -> genai.Client:
        """Return primary client (slot 0) from the active key pool."""
        return self.key_pool.client_for(0)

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

    def _record_daily_cooldown(self, key_index: int, model: str, exc: Exception) -> None:
        """Put (key_index, model) into cooldown when a PerDay 429 quota error occurs."""
        retry_hint = _extract_retry_delay_seconds(exc)
        if _is_daily_quota_exhausted(exc, retry_hint):
            self.key_pool.mark_cooldown(key_index, model, duration_seconds=retry_hint)
            logger.warning(
                "Gemini %s hit PerDay quota on %s; placed in cooldown.",
                GeminiKeyPool.slot_label(key_index),
                model,
            )

    def _active_candidates(self, models: list[str]) -> list[tuple[int, str, genai.Client]]:
        """Resolve non-cooldown (key_index, model, client) candidates or raise clearly."""
        candidates = self.key_pool.iter_candidates(models)
        if not candidates:
            raise RuntimeError("All Gemini API keys and fallback models are currently in cooldown.")
        return candidates

    async def _execute_with_retry(
        self,
        *,
        stage: str,
        model: str,
        operation: Callable[[], Awaitable[tuple[R, Any]]],
        key_index: int = 0,
        fallback_from: str | None = None,
    ) -> R:
        """Execute an async Gemini operation with exponential backoff and telemetry."""
        started = time.perf_counter()
        attempts = 0
        last_exc: Exception | None = None
        key_slot = GeminiKeyPool.slot_label(key_index)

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
                        key_slot=key_slot,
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
                self._record_daily_cooldown(key_index, model, exc)
                latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
                self.trace_collector.add(
                    GatewayTraceRecord(
                        stage=stage,
                        model=model,
                        key_slot=key_slot,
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

    def _build_structured_config(
        self,
        response_schema: type[BaseModel],
        *,
        thinking_level: str | None = None,
        disable_afc: bool = False,
    ) -> types.GenerateContentConfig:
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
        return types.GenerateContentConfig(**config_kwargs)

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
        """Call Gemini across active keys for a model and validate structured JSON output."""
        model = model_override or self.model_for_stage(stage)
        config = self._build_structured_config(
            response_schema,
            thinking_level=thinking_level,
            disable_afc=disable_afc,
        )
        candidates = self._active_candidates([model])
        last_exc: Exception | None = None

        for cand_idx, (key_index, model_name, active_client) in enumerate(candidates):
            if self.key_pool.is_in_cooldown(key_index, model_name):
                continue

            async def _call(
                bound_client: genai.Client = active_client,
                bound_model: str = model_name,
            ) -> tuple[T, Any]:
                response = await bound_client.aio.models.generate_content(
                    model=bound_model,
                    contents=contents,
                    config=config,
                )
                parsed = response_schema.model_validate_json(response.text)
                return parsed, getattr(response, "usage_metadata", None)

            try:
                return await self._execute_with_retry(
                    stage=stage,
                    model=model_name,
                    operation=_call,
                    key_index=key_index,
                    fallback_from=fallback_from,
                )
            except Exception as exc:
                last_exc = exc
                if is_retryable_error(exc) and cand_idx + 1 < len(candidates):
                    continue
                raise

        assert last_exc is not None
        raise last_exc

    async def _upload_pdf_file(self, active_client: genai.Client, pdf_bytes: bytes) -> Any:
        """Upload PDF bytes to the specific client's Gemini Files API project."""
        for attempt in range(self.max_retries + 1):
            try:
                return await active_client.aio.files.upload(
                    file=io.BytesIO(pdf_bytes),
                    config={"mime_type": "application/pdf"},
                )
            except Exception as exc:
                retry_hint = _extract_retry_delay_seconds(exc)
                if (
                    attempt < self.max_retries
                    and is_retryable_error(exc)
                    and not _is_daily_quota_exhausted(exc, retry_hint)
                ):
                    delay = min(self.base_delay * (2**attempt), self.max_delay)
                    await asyncio.sleep(delay)
                    continue
                raise

    async def _delete_remote_file(self, active_client: genai.Client, uploaded_file: Any) -> None:
        """Best-effort cleanup using the exact client that uploaded the file."""
        file_name = getattr(uploaded_file, "name", None)
        if not file_name:
            return
        try:
            await active_client.aio.files.delete(name=file_name)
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

    async def _run_candidate_cascade(
        self,
        *,
        stage: str,
        models: list[str],
        thinking_level: str,
        disable_afc: bool,
        response_schema: type[T],
        build_contents: Callable[[int, genai.Client, str], Awaitable[Any]],
    ) -> T:
        """Run horizontal-key then vertical-model cascade for structured generation."""
        primary_model = models[0]
        candidates = self._active_candidates(models)
        config = self._build_structured_config(
            response_schema,
            thinking_level=thinking_level,
            disable_afc=disable_afc,
        )
        last_exc: Exception | None = None

        for cand_idx, (key_index, model_name, active_client) in enumerate(candidates):
            if self.key_pool.is_in_cooldown(key_index, model_name):
                continue

            fallback_from = None if model_name == primary_model else primary_model
            try:
                contents = await build_contents(key_index, active_client, model_name)

                async def _call(
                    bound_client: genai.Client = active_client,
                    bound_model: str = model_name,
                    bound_contents: Any = contents,
                ) -> tuple[T, Any]:
                    response = await bound_client.aio.models.generate_content(
                        model=bound_model,
                        contents=bound_contents,
                        config=config,
                    )
                    parsed = response_schema.model_validate_json(response.text)
                    return parsed, getattr(response, "usage_metadata", None)

                return await self._execute_with_retry(
                    stage=stage,
                    model=model_name,
                    operation=_call,
                    key_index=key_index,
                    fallback_from=fallback_from,
                )
            except Exception as exc:
                last_exc = exc
                self._record_daily_cooldown(key_index, model_name, exc)
                if is_retryable_error(exc) and cand_idx + 1 < len(candidates):
                    next_key, next_model, _ = candidates[cand_idx + 1]
                    logger.warning(
                        "%s on %s (%s) exhausted retries (%s); rotating to %s / %s",
                        stage,
                        GeminiKeyPool.slot_label(key_index),
                        model_name,
                        exc,
                        GeminiKeyPool.slot_label(next_key),
                        next_model,
                    )
                    continue
                raise

        assert last_exc is not None
        raise last_exc

    async def generate_structured_synthesis(
        self,
        prompt: Any,
        schema: type[T],
        *,
        thinking_level: str = "HIGH",
    ) -> T:
        """Run structured synthesis with horizontal key rotation and vertical model fallback."""
        primary_model = self.model_for_stage("agent")
        models = self._agent_candidate_models(primary_model)

        async def _contents(_key_idx: int, _client: genai.Client, _model: str) -> Any:
            return prompt

        return await self._run_candidate_cascade(
            stage="agent",
            models=models,
            thinking_level=thinking_level,
            disable_afc=True,
            response_schema=schema,
            build_contents=_contents,
        )

    async def extract_paper_pdf(
        self,
        pdf_bytes_or_path: bytes | str | Path,
        prompt: str | None = None,
    ) -> ExtractedPaper:
        """Extract claims with strict per-key Files API affinity (upload, generate, delete)."""
        if isinstance(pdf_bytes_or_path, (str, Path)):
            pdf_bytes = Path(pdf_bytes_or_path).read_bytes()
        else:
            pdf_bytes = pdf_bytes_or_path

        extraction_prompt = prompt or EXTRACTION_SYSTEM_PROMPT
        primary_model = self.model_for_stage("extract")
        models = self._agent_candidate_models(primary_model)
        # Keep uploaded Files API handles strictly isolated per key_index (project).
        uploaded_by_key: dict[int, tuple[genai.Client, Any]] = {}

        async def _contents_for_key(
            key_index: int,
            active_client: genai.Client,
            _model: str,
        ) -> list[Any]:
            if key_index not in uploaded_by_key:
                uploaded_file = await self._upload_pdf_file(active_client, pdf_bytes)
                uploaded_by_key[key_index] = (active_client, uploaded_file)
            return [extraction_prompt, uploaded_by_key[key_index][1]]

        try:
            return await self._run_candidate_cascade(
                stage="extract",
                models=models,
                thinking_level="MEDIUM",
                disable_afc=True,
                response_schema=ExtractedPaper,
                build_contents=_contents_for_key,
            )
        finally:
            for bound_client, uploaded_file in uploaded_by_key.values():
                await self._delete_remote_file(bound_client, uploaded_file)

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
            candidates = self._active_candidates([model])
            last_exc: Exception | None = None

            for cand_idx, (key_index, model_name, active_client) in enumerate(candidates):
                if self.key_pool.is_in_cooldown(key_index, model_name):
                    continue

                async def _call(
                    bound_client: genai.Client = active_client,
                    bound_model: str = model_name,
                    batch_items: list[str] = batch,
                ) -> tuple[list[list[float]], Any]:
                    response = await bound_client.aio.models.embed_content(
                        model=bound_model,
                        contents=batch_items,
                        config=config,
                    )
                    batch_vectors = [list(emb.values) for emb in response.embeddings]
                    return batch_vectors, getattr(response, "usage_metadata", None)

                try:
                    vectors.extend(
                        await self._execute_with_retry(
                            stage="embed",
                            model=model_name,
                            operation=_call,
                            key_index=key_index,
                        )
                    )
                    last_exc = None
                    break
                except Exception as exc:
                    last_exc = exc
                    if is_retryable_error(exc) and cand_idx + 1 < len(candidates):
                        continue
                    raise

            if last_exc is not None:
                raise last_exc

        return vectors

    async def stream_agent_synthesis(
        self,
        messages: Any,
        tools: list[Any] | None = None,
    ) -> AsyncIterator[AgentStreamChunk]:
        """Stream agent synthesis rotating horizontally across keys and vertically across models."""
        primary_model = self.model_for_stage("agent")
        candidate_models = self._agent_candidate_models(primary_model)
        candidates = self._active_candidates(candidate_models)

        config_kwargs: dict[str, Any] = {
            "thinking_config": types.ThinkingConfig(thinking_level="HIGH"),
        }
        if tools:
            config_kwargs["tools"] = tools
        config = types.GenerateContentConfig(**config_kwargs)

        for cand_idx, (key_index, model, active_client) in enumerate(candidates):
            if self.key_pool.is_in_cooldown(key_index, model):
                continue

            started = time.perf_counter()
            attempts = 0
            last_usage: Any = None
            yielded_any = False
            fallback_from = None if model == primary_model else primary_model
            key_slot = GeminiKeyPool.slot_label(key_index)

            for attempt in range(self.max_retries + 1):
                attempts = attempt + 1
                try:
                    stream = await asyncio.wait_for(
                        active_client.aio.models.generate_content_stream(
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
                        candidates_list = getattr(chunk, "candidates", None) or []
                        chunk_parts: list[Any] = []
                        if candidates_list:
                            content_obj = getattr(candidates_list[0], "content", None)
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
                            key_slot=key_slot,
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
                    self._record_daily_cooldown(key_index, model, exc)
                    latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
                    self.trace_collector.add(
                        GatewayTraceRecord(
                            stage="agent",
                            model=model,
                            key_slot=key_slot,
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
                        and cand_idx + 1 < len(candidates)
                    ):
                        next_key, next_model, _ = candidates[cand_idx + 1]
                        logger.warning(
                            "Agent on %s (%s) exhausted retries (%s); rotating to %s / %s",
                            key_slot,
                            model,
                            exc,
                            GeminiKeyPool.slot_label(next_key),
                            next_model,
                        )
                        break
                    raise
