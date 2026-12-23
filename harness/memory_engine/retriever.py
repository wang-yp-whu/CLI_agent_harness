"""Hybrid lexical + semantic memory retriever with recency decay, confidence, and privacy isolation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Callable, Literal

from ..context import RetrievedReference
from ..embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingError, EmbeddingProvider
from ..retrieval import lexical_terms
from .index import MemoryVectorIndex, cosine_similarity
from .schema import MemoryKind, MemoryRecord, MemoryStoreV3, _recency_factor

MemoryMatchingMode = Literal["hybrid", "semantic", "lexical"]

MEMORY_QUERY_PREFIX = (
    "Instruct: Given a user coding request, retrieve the relevant long-term project memories, "
    "preferences, constraints, or debugging experiences.\nQuery:"
)


@dataclass(frozen=True, slots=True)
class MemoryHit:
    """Scored memory candidate with full factor breakdown for observability."""

    record: MemoryRecord
    score: float
    semantic_score: float
    lexical_score: float
    recency_factor: float
    confidence_factor: float
    importance_factor: float
    scope_boost: float


@dataclass(frozen=True, slots=True)
class HybridMemoryResult:
    """Retrieval output preserving privacy counters and reference formatting."""

    hits: tuple[MemoryHit, ...]
    references: tuple[RetrievedReference, ...]
    conflicts: int
    withheld: int
    local_only: bool
    used_mode: str
    fallback_reason: str | None = None


def _compute_idf(records: list[MemoryRecord]) -> dict[str, float]:
    n = max(1, len(records))
    df: dict[str, int] = {}
    for rec in records:
        terms = lexical_terms(rec.key) | lexical_terms(rec.value) | lexical_terms(" ".join(rec.tags))
        for term in terms:
            df[term] = df.get(term, 0) + 1
    return {term: math.log((n + 1.0) / (count + 0.5)) + 1.0 for term, count in df.items()}


def _lexical_score(query_terms: set[str], raw_query: str, rec: MemoryRecord, idf: dict[str, float]) -> float:
    if not query_terms:
        return 0.0
    key_terms = lexical_terms(rec.key)
    tag_terms = lexical_terms(" ".join(rec.tags))
    val_terms = lexical_terms(rec.value)

    q_weight_sum = sum(idf.get(t, 1.0) for t in query_terms)
    if q_weight_sum <= 0:
        return 0.0

    matched = 0.0
    for term in query_terms:
        w = idf.get(term, 1.0)
        if term in key_terms:
            matched += 1.6 * w
        elif term in tag_terms:
            matched += 1.3 * w
        elif term in val_terms:
            matched += 1.0 * w

    score = min(1.0, matched / (1.25 * q_weight_sum))
    # Exact key substring boost (critical for technical identifiers/env vars).
    if len(rec.key) >= 3 and rec.key.casefold() in raw_query.casefold():
        score = min(1.0, score + 0.35)
    return round(score, 4)


class HybridMemoryRetriever:
    """Retrieve active memories with hybrid scoring, decay, MMR-like dedup, and fallback."""

    def __init__(
        self,
        *,
        provider: EmbeddingProvider | None = None,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        index: MemoryVectorIndex | None = None,
        mode: MemoryMatchingMode = "hybrid",
        semantic_weight: float = 0.68,
        lexical_weight: float = 0.32,
        min_semantic_score: float = 0.42,
        min_combined_score: float = 0.22,
        query_prefix: str = MEMORY_QUERY_PREFIX,
        on_fallback: Callable[[str], None] | None = None,
    ) -> None:
        self.provider = provider
        self.model_name = model_name
        self.index = index
        self.mode = mode
        self.semantic_weight = semantic_weight
        self.lexical_weight = lexical_weight
        self.min_semantic_score = min_semantic_score
        self.min_combined_score = min_combined_score
        self.query_prefix = query_prefix
        self.on_fallback = on_fallback

    def retrieve(
        self,
        prompt: str,
        project: MemoryStoreV3,
        global_store: MemoryStoreV3 | None = None,
        *,
        allow_local: bool,
        limit: int = 4,
        kinds: frozenset[MemoryKind] | None = None,
        now: datetime | None = None,
        update_access: bool = True,
    ) -> HybridMemoryResult:
        current_time = now or datetime.now(UTC)
        stores = (project,) if global_store is None else (project, global_store)
        query_terms = lexical_terms(prompt)

        # Collect active records with scope conflict and local_only privacy tracking.
        project_keys: set[str] = set()
        candidates: list[MemoryRecord] = []
        conflicts = 0
        withheld = 0

        for store in stores:
            for rec in store.active_records(now=current_time):
                if kinds is not None and rec.kind not in kinds:
                    continue
                low_key = rec.key.casefold()
                if rec.scope == "project":
                    project_keys.add(low_key)
                if rec.local_only and not allow_local:
                    # Privacy rule: count withheld only by key lexical hit; never inspect private value.
                    if query_terms & lexical_terms(rec.key):
                        withheld += 1
                    continue
                if rec.scope == "global" and low_key in project_keys:
                    conflicts += 1
                    continue
                candidates.append(rec)

        if not candidates or not prompt.strip():
            return HybridMemoryResult((), (), conflicts, withheld, False, self.mode)

        used_mode: str = self.mode
        fallback_reason: str | None = None
        semantic_scores: dict[tuple[str, str], float] = {}
        record_vectors: dict[tuple[str, str], tuple[float, ...]] = {}

        want_semantic = self.mode in {"hybrid", "semantic"} and self.provider is not None
        if want_semantic:
            assert self.provider is not None
            try:
                if self.index is not None:
                    record_vectors = self.index.ensure_vectors(
                        candidates, provider=self.provider, model_name=self.model_name,
                    )
                    by_scope: dict[str, set[str]] = {}
                    for rec in candidates:
                        by_scope.setdefault(rec.scope, set()).add(rec.id)
                    self.index.prune_stale(by_scope, model_name=self.model_name)
                else:
                    vecs = self.provider.embed(tuple(rec.embedding_text() for rec in candidates))
                    for rec, vec in zip(candidates, vecs, strict=True):
                        record_vectors[(rec.scope, rec.id)] = tuple(float(v) for v in vec)

                q_vecs = self.provider.embed((self.query_prefix + prompt.strip(),))
                q_vec = tuple(float(v) for v in q_vecs[0])
                for rec in candidates:
                    vec = record_vectors[(rec.scope, rec.id)]
                    semantic_scores[(rec.scope, rec.id)] = round(max(0.0, cosine_similarity(q_vec, vec)), 4)
            except EmbeddingError as exc:
                if self.mode == "semantic":
                    raise
                used_mode = "lexical_fallback"
                fallback_reason = str(exc)
                if self.on_fallback is not None:
                    self.on_fallback(fallback_reason)
        elif self.mode == "hybrid" and self.provider is None:
            used_mode = "lexical"

        idf = _compute_idf(candidates)
        scored: list[MemoryHit] = []
        for rec in candidates:
            sim_lex = _lexical_score(query_terms, prompt, rec, idf)
            sim_sem = semantic_scores.get((rec.scope, rec.id), 0.0)

            if used_mode == "semantic":
                if sim_sem < self.min_semantic_score:
                    continue
                raw_rel = sim_sem
            elif used_mode == "hybrid":
                # Keep if either semantic clears threshold or lexical is a solid hit.
                if sim_sem < self.min_semantic_score and sim_lex < 0.25:
                    continue
                raw_rel = self.semantic_weight * sim_sem + self.lexical_weight * sim_lex
            else:
                if sim_lex <= 0.0:
                    continue
                raw_rel = sim_lex

            recency = _recency_factor(rec, current_time)
            conf_factor = 0.5 + 0.5 * rec.confidence
            imp_factor = 0.7 + 0.3 * rec.importance
            scope_boost = 1.15 if rec.scope == "project" else 1.0
            final_score = round(raw_rel * recency * conf_factor * imp_factor * scope_boost, 4)

            threshold = self.min_combined_score if used_mode != "lexical" else 0.12
            if final_score < threshold:
                continue
            scored.append(
                MemoryHit(
                    record=rec,
                    score=final_score,
                    semantic_score=sim_sem,
                    lexical_score=sim_lex,
                    recency_factor=round(recency, 4),
                    confidence_factor=round(conf_factor, 4),
                    importance_factor=round(imp_factor, 4),
                    scope_boost=scope_boost,
                )
            )

        scored.sort(key=lambda h: (-h.score, h.record.scope != "project", h.record.id))

        # MMR-style diversity / duplicate suppression when vectors are available.
        selected: list[MemoryHit] = []
        for hit in scored:
            if len(selected) >= limit:
                break
            vec = record_vectors.get((hit.record.scope, hit.record.id))
            if vec is not None and any(
                cosine_similarity(vec, record_vectors[(prev.record.scope, prev.record.id)]) > 0.92
                for prev in selected
                if (prev.record.scope, prev.record.id) in record_vectors
            ):
                continue
            selected.append(hit)

        if update_access and selected:
            proj_ids = tuple(h.record.id for h in selected if h.record.scope == "project")
            glob_ids = tuple(h.record.id for h in selected if h.record.scope == "global")
            if proj_ids:
                project.record_access(proj_ids, now=current_time)
            if glob_ids and global_store is not None:
                global_store.record_access(glob_ids, now=current_time)

        references = tuple(
            RetrievedReference(
                source=f"{h.record.scope}:{h.record.kind} ({h.record.source})",
                excerpt=f"{h.record.key}：{h.record.value}",
                kind="memory",
            )
            for h in selected
        )
        used_local = any(h.record.local_only for h in selected)
        return HybridMemoryResult(
            hits=tuple(selected),
            references=references,
            conflicts=conflicts,
            withheld=withheld,
            local_only=used_local,
            used_mode=used_mode,
            fallback_reason=fallback_reason,
        )
