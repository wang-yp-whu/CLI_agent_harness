"""Pluggable lexical, semantic, and hybrid Skill selection policies."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from .embeddings import EmbeddingError, EmbeddingProvider
from .skills import Skill, SkillCatalog


DEFAULT_SEMANTIC_THRESHOLD = 0.55
QWEN3_EMBEDDING_THRESHOLD = 0.58
QWEN3_QUERY_PREFIX = (
    "Instruct: Given a user task, retrieve the skill descriptions that are relevant and needed to complete it."
    "\nQuery:"
)


@dataclass(frozen=True, slots=True)
class SkillDecision:
    name: str
    score: float | int
    reason: str


@dataclass(frozen=True, slots=True)
class SkillMatchReport:
    method: str
    threshold: float | None
    candidates: tuple[SkillDecision, ...]


@dataclass(frozen=True, slots=True)
class SkillMatch:
    skill: Skill
    score: float


class SkillSelector(Protocol):
    def select(self, catalog: SkillCatalog, prompt: str) -> tuple[Skill, ...]:
        """Select the Skills whose descriptions match the current user input."""
        ...


@dataclass(frozen=True, slots=True)
class LexicalSkillSelector:
    max_skills: int = 3
    on_report: Callable[[SkillMatchReport], None] | None = None

    def __post_init__(self) -> None:
        if self.max_skills < 1:
            raise ValueError("自动选择的技能数量上限必须为正整数。")

    def select(self, catalog: SkillCatalog, prompt: str) -> tuple[Skill, ...]:
        if self.on_report is None:
            return catalog.select_relevant(prompt, max_skills=self.max_skills)
        ranked = catalog.rank_relevance(prompt)
        selected = tuple(match.skill for match in ranked if match.eligible)[:self.max_skills]
        selected_names = {skill.name for skill in selected}
        decisions = tuple(SkillDecision(
            match.skill.name, match.overlap,
            "selected" if match.skill.name in selected_names else "limit" if match.eligible else "insufficient_overlap",
        ) for match in ranked)
        self.on_report(SkillMatchReport("lexical", None, decisions))
        return selected


@dataclass(slots=True)
class SemanticSkillSelector:
    provider: EmbeddingProvider
    threshold: float = DEFAULT_SEMANTIC_THRESHOLD
    max_skills: int = 3
    query_prefix: str = ""
    on_report: Callable[[SkillMatchReport], None] | None = None
    _description_vectors: dict[str, tuple[float, ...]] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if not math.isfinite(self.threshold) or not 0.0 <= self.threshold <= 1.0:
            raise ValueError("Skill 语义相似度阈值必须在 0 到 1 之间。")
        if self.max_skills < 1:
            raise ValueError("自动选择的技能数量上限必须为正整数。")

    def clear_cache(self) -> None:
        """Invalidate cached description embeddings after skill updates."""
        self._description_vectors.clear()

    def rank(self, catalog: SkillCatalog, prompt: str) -> tuple[SkillMatch, ...]:
        """Return all description matches from highest to lowest cosine similarity."""
        if not prompt.strip() or not catalog.skills:
            return ()
        descriptions = tuple(dict.fromkeys(skill.description.strip() for skill in catalog.skills))
        missing = tuple(description for description in descriptions if description not in self._description_vectors)
        for start in range(0, len(missing), 64):
            batch = missing[start:start + 64]
            vectors = self.provider.embed(batch)
            if len(vectors) != len(batch):
                raise EmbeddingError("Embedding 服务返回的技能描述向量数量不匹配。")
            for description, vector in zip(batch, vectors, strict=True):
                self._description_vectors[description] = _validate_vector(vector)

        query_vectors = self.provider.embed((self.query_prefix + prompt,))
        if len(query_vectors) != 1:
            raise EmbeddingError("Embedding 服务没有返回用户输入的向量。")
        query_vector = _validate_vector(query_vectors[0])

        matches: list[tuple[int, SkillMatch]] = []
        for index, skill in enumerate(catalog.skills):
            description_vector = self._description_vectors[skill.description.strip()]
            score = _cosine_similarity(query_vector, description_vector)
            matches.append((index, SkillMatch(skill, score)))
        matches.sort(key=lambda row: (-row[1].score, row[0]))
        return tuple(match for _, match in matches)

    def select(self, catalog: SkillCatalog, prompt: str) -> tuple[Skill, ...]:
        ranked = self.rank(catalog, prompt)
        selected = tuple(match.skill for match in ranked if match.score >= self.threshold)[:self.max_skills]
        if self.on_report is not None:
            selected_names = {skill.name for skill in selected}
            decisions = tuple(SkillDecision(
                match.skill.name, round(match.score, 6),
                "selected" if match.skill.name in selected_names else
                "limit" if match.score >= self.threshold else "below_threshold",
            ) for match in ranked)
            self.on_report(SkillMatchReport("semantic", self.threshold, decisions))
        return selected


@dataclass(frozen=True, slots=True)
class HybridSkillSelector:
    """Prefer semantic matches; visibly fall back to lexical selection on service errors."""

    semantic: SemanticSkillSelector
    lexical: LexicalSkillSelector
    on_fallback: Callable[[EmbeddingError], None]

    def select(self, catalog: SkillCatalog, prompt: str) -> tuple[Skill, ...]:
        try:
            return self.semantic.select(catalog, prompt)
        except EmbeddingError as exc:
            self.on_fallback(exc)
            return self.lexical.select(catalog, prompt)


def _validate_vector(vector: tuple[float, ...]) -> tuple[float, ...]:
    try:
        values = tuple(vector)
    except TypeError:
        raise EmbeddingError("Embedding 服务返回的向量格式无效。") from None
    if not values:
        raise EmbeddingError("Embedding 服务返回了空向量。")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
        raise EmbeddingError("Embedding 向量必须只包含有限数值。")
    try:
        converted = tuple(float(value) for value in values)
    except (OverflowError, ValueError):
        raise EmbeddingError("Embedding 服务返回了非有限数值。") from None
    if any(not math.isfinite(value) for value in converted):
        raise EmbeddingError("Embedding 服务返回了非有限数值。")
    return converted


def _cosine_similarity(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    if len(left) != len(right):
        raise EmbeddingError("Embedding 服务返回的向量维度不一致。")
    left_scale = max(abs(value) for value in left)
    right_scale = max(abs(value) for value in right)
    if left_scale == 0.0 or right_scale == 0.0:
        raise EmbeddingError("Embedding 服务返回了零向量，无法计算相似度。")
    left_unit = tuple(value / left_scale for value in left)
    right_unit = tuple(value / right_scale for value in right)
    dot = sum(a * b for a, b in zip(left_unit, right_unit, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left_unit))
    right_norm = math.sqrt(sum(value * value for value in right_unit))
    return max(-1.0, min(1.0, dot / (left_norm * right_norm)))
