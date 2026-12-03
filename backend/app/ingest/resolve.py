"""Canonical entity alias resolution across Method, Dataset, and Metric nodes."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.db.postgres import ClaimRecord, EntityAlias
from app.gemini.gateway import GeminiGateway
from app.gemini.prompts.classify import build_alias_prompt
from app.gemini.schemas import AliasResolutionDecision

PARAM_COUNT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*([bm])\b", re.IGNORECASE)
WEIGHT_ACT_BIT_RE = re.compile(r"\bw(\d+)(?:a(\d+))?\b", re.IGNORECASE)
DASH_BIT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*-?\s*bits?\b", re.IGNORECASE)
DTYPE_BIT_RE = re.compile(r"\b(int|fp|nf|bf)(\d+)\b", re.IGNORECASE)
V_VERSION_RE = re.compile(r"\bv(\d+(?:\.\d+)?)\b", re.IGNORECASE)
ATTACHED_VERSION_RE = re.compile(r"(?<=[a-z])[-_]?(\d+(?:\.\d+)?)(?=\b)", re.IGNORECASE)
YEAR_RE = re.compile(r"^(?:19|20)\d{2}$")


class ResolutionAction(StrEnum):
    """Decision band based on cosine similarity thresholds."""

    AUTO_MERGE = "auto_merge"
    LLM_CHECK = "llm_check"
    NEW_ENTITY = "new_entity"


@dataclass(frozen=True, slots=True)
class EntitySpecifiers:
    """Explicit numeric specifiers that must match before merging two entities."""

    params: frozenset[str]
    bits: frozenset[str]
    versions: frozenset[str]


@dataclass(slots=True)
class CachedAliasEntry:
    """In-memory alias record loaded from or persisted to entity_aliases."""

    alias: str
    kind: str
    canonical_name: str
    embedding: list[float] | None
    resolved_by: str | None


@dataclass(slots=True)
class ResolvedClaimEntities:
    """Canonical entity lists resolved for a single ClaimRecord."""

    methods: list[str]
    datasets: list[str]
    metrics: list[str]


def classify_similarity_band(
    cosine_similarity: float,
    settings: Settings | None = None,
) -> ResolutionAction:
    """Route candidate alias pairs according to the documented thresholds (0.90 / 0.82)."""
    cfg = settings or get_settings()
    if cosine_similarity >= cfg.alias_auto_merge_threshold:
        return ResolutionAction.AUTO_MERGE
    if cosine_similarity >= cfg.alias_llm_check_threshold:
        return ResolutionAction.LLM_CHECK
    return ResolutionAction.NEW_ENTITY


def extract_entity_specifiers(name: str) -> EntitySpecifiers:
    """Extract parameter counts, bit-widths, and version numbers from an entity string."""
    params = frozenset(f"{num}{unit.lower()}" for num, unit in PARAM_COUNT_RE.findall(name))

    bits: set[str] = set()
    for w_bits, a_bits in WEIGHT_ACT_BIT_RE.findall(name):
        bits.add(f"w{w_bits}a{a_bits}" if a_bits else f"w{w_bits}")
    for num in DASH_BIT_RE.findall(name):
        bits.add(f"{num}bit")
    for prefix, num in DTYPE_BIT_RE.findall(name):
        bits.add(f"{prefix.lower()}{num}")

    # Strip matched param/bit tokens before extracting standalone version/variant numbers.
    scrubbed = PARAM_COUNT_RE.sub(" ", name)
    scrubbed = WEIGHT_ACT_BIT_RE.sub(" ", scrubbed)
    scrubbed = DASH_BIT_RE.sub(" ", scrubbed)
    scrubbed = DTYPE_BIT_RE.sub(" ", scrubbed)

    versions: set[str] = set()
    for ver in V_VERSION_RE.findall(scrubbed):
        versions.add(ver)
    scrubbed_no_v = V_VERSION_RE.sub(" ", scrubbed)
    for num in ATTACHED_VERSION_RE.findall(scrubbed_no_v):
        if not YEAR_RE.match(num):
            versions.add(num)

    return EntitySpecifiers(
        params=params,
        bits=frozenset(bits),
        versions=frozenset(versions),
    )


def passes_merge_guard(candidate: str, existing: str) -> bool:
    """Block merging entities that differ in parameter count, bit-width, or version."""
    return extract_entity_specifiers(candidate) == extract_entity_specifiers(existing)


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two dense float vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _normalize_key(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().lower()


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


async def load_existing_aliases(
    session: AsyncSession,
    *,
    kind: str | None = None,
) -> list[CachedAliasEntry]:
    """Load stored entity_aliases rows from PostgreSQL."""
    stmt = select(EntityAlias)
    if kind is not None:
        stmt = stmt.where(EntityAlias.kind == kind)
    rows = list((await session.execute(stmt)).scalars().all())
    return [
        CachedAliasEntry(
            alias=row.alias,
            kind=row.kind,
            canonical_name=row.canonical_name,
            embedding=list(row.embedding) if row.embedding is not None else None,
            resolved_by=row.resolved_by,
        )
        for row in rows
    ]


async def persist_entity_alias(
    session: AsyncSession,
    entry: CachedAliasEntry,
) -> None:
    """Insert a resolved alias into entity_aliases idempotently."""
    stmt = (
        pg_insert(EntityAlias)
        .values(
            alias=entry.alias,
            kind=entry.kind,
            canonical_name=entry.canonical_name,
            embedding=entry.embedding,
            resolved_by=entry.resolved_by,
        )
        .on_conflict_do_nothing(index_elements=[EntityAlias.alias])
    )
    await session.execute(stmt)


async def resolve_entity_name(
    raw_name: str,
    *,
    kind: str,
    session: AsyncSession,
    gateway: GeminiGateway,
    known_entries: list[CachedAliasEntry],
    precomputed_embedding: list[float] | None = None,
    settings: Settings | None = None,
) -> str:
    """Resolve a single raw entity name to its canonical name using cache, guard, and Gemini."""
    cleaned = re.sub(r"\s+", " ", raw_name).strip()
    if not cleaned:
        return ""

    cfg = settings or get_settings()
    norm = _normalize_key(cleaned)

    same_kind = [e for e in known_entries if e.kind == kind]
    for entry in same_kind:
        if _normalize_key(entry.alias) == norm or _normalize_key(entry.canonical_name) == norm:
            return entry.canonical_name

    vec = precomputed_embedding
    if vec is None:
        embedded = await gateway.embed_texts([cleaned])
        vec = embedded[0] if embedded else []

    best_entry: CachedAliasEntry | None = None
    best_sim = -1.0
    for entry in same_kind:
        if entry.embedding is None:
            continue
        sim = cosine_similarity(vec, entry.embedding)
        if sim > best_sim:
            best_sim = sim
            best_entry = entry

    canonical_name = cleaned
    resolved_by = "auto"

    if best_entry is not None and passes_merge_guard(cleaned, best_entry.canonical_name):
        band = classify_similarity_band(best_sim, cfg)
        if band == ResolutionAction.AUTO_MERGE:
            canonical_name = best_entry.canonical_name
            resolved_by = "auto"
        elif band == ResolutionAction.LLM_CHECK:
            decision = await gateway.classify_fast(
                build_alias_prompt(cleaned, best_entry.canonical_name, kind),
                AliasResolutionDecision,
            )
            resolved_by = "llm"
            if decision.is_same_entity:
                canonical_name = best_entry.canonical_name

    new_entry = CachedAliasEntry(
        alias=cleaned,
        kind=kind,
        canonical_name=canonical_name,
        embedding=vec or None,
        resolved_by=resolved_by,
    )
    await persist_entity_alias(session, new_entry)
    known_entries.append(new_entry)
    return canonical_name


async def resolve_claims_entities(
    claims: list[ClaimRecord],
    *,
    session: AsyncSession,
    gateway: GeminiGateway,
    settings: Settings | None = None,
) -> dict[UUID, ResolvedClaimEntities]:
    """Resolve all methods, datasets, and metrics across a batch of ClaimRecords."""
    cfg = settings or get_settings()
    known_entries = await load_existing_aliases(session)
    known_norms = {(e.kind, _normalize_key(e.alias)) for e in known_entries} | {
        (e.kind, _normalize_key(e.canonical_name)) for e in known_entries
    }

    kind_fields = (
        ("method", "methods"),
        ("dataset", "datasets"),
        ("metric", "metrics"),
    )

    unseen: list[tuple[str, str]] = []
    seen_unseen: set[tuple[str, str]] = set()
    for claim in claims:
        cond = claim.conditions or {}
        for kind, field_name in kind_fields:
            for raw in cond.get(field_name) or []:
                cleaned = re.sub(r"\s+", " ", str(raw)).strip()
                if not cleaned:
                    continue
                pair = (kind, _normalize_key(cleaned))
                if pair not in known_norms and pair not in seen_unseen:
                    seen_unseen.add(pair)
                    unseen.append((kind, cleaned))

    embedding_map: dict[tuple[str, str], list[float]] = {}
    if unseen:
        # Batch in chunks of 50 so free-tier 100/min embed quotas are respected smoothly.
        vectors = await gateway.embed_texts([name for _, name in unseen], batch_size=50)
        for (kind, name), vec in zip(unseen, vectors, strict=True):
            embedding_map[(kind, _normalize_key(name))] = vec

    resolved_by_claim: dict[UUID, ResolvedClaimEntities] = {}
    for claim in claims:
        cond = claim.conditions or {}
        resolved_lists: dict[str, list[str]] = {"methods": [], "datasets": [], "metrics": []}
        for kind, field_name in kind_fields:
            for raw in cond.get(field_name) or []:
                cleaned = re.sub(r"\s+", " ", str(raw)).strip()
                if not cleaned:
                    continue
                canonical = await resolve_entity_name(
                    cleaned,
                    kind=kind,
                    session=session,
                    gateway=gateway,
                    known_entries=known_entries,
                    precomputed_embedding=embedding_map.get((kind, _normalize_key(cleaned))),
                    settings=cfg,
                )
                if canonical:
                    resolved_lists[field_name].append(canonical)

        resolved_by_claim[claim.claim_id] = ResolvedClaimEntities(
            methods=_dedupe_preserve_order(resolved_lists["methods"]),
            datasets=_dedupe_preserve_order(resolved_lists["datasets"]),
            metrics=_dedupe_preserve_order(resolved_lists["metrics"]),
        )

    await session.commit()
    return resolved_by_claim
