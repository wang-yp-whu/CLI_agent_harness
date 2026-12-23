"""Semantic deduplication, conflict resolution (ADD/UPDATE/MERGE/NOOP/INVALIDATE), and consolidation."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Literal

from ..agent_loop import Model
from ..context import ModelContext
from ..embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingError, EmbeddingProvider
from ..retrieval import lexical_terms
from ..session import UserMessage
from .extractor import MemoryCandidate
from .index import MemoryVectorIndex, cosine_similarity
from .schema import MemoryRecord, MemoryStatus, MemoryStoreV3, contains_secret

ConsolidationAction = Literal["ADD", "UPDATE", "MERGE", "NOOP", "INVALIDATE"]

_INVALIDATE_CUES = (
    "不再使用", "已弃用", "废弃", "移除", "取消", "禁用", "停止使用",
    "deprecated", "no longer", "removed", "replaced by", "stop using", "disabled",
)
_CONFLICT_ARBITER_PROMPT = """你是长期记忆冲突消解器。给定一条已有记忆（OLD）和一条新候选记忆（NEW），请判断它们的关系并输出合法 JSON 对象：
- ADD：两者说的是不同主题/事实，应各自保留。
- UPDATE：同一主题的新版本或矛盾更新（例如版本升级、路径迁移、偏好变更），应以 NEW 取代 OLD。
- MERGE：同一主题的互补信息，应合并为一条更完整的精炼记忆。
- NOOP：NEW 已被 OLD 完全涵盖，无需写入。
- INVALIDATE：NEW 明确否定/废弃了 OLD。

仅输出 JSON：
{"action": "ADD|UPDATE|MERGE|NOOP|INVALIDATE", "merged_value": "若为 MERGE 给出合并后正文，否则留空", "reason": "简短原因"}
"""


@dataclass(frozen=True, slots=True)
class ConsolidationResult:
    """Auditable decision produced when writing a candidate into MemoryStoreV3."""

    action: ConsolidationAction
    record: MemoryRecord | None
    superseded_id: str | None
    similarity: float
    reason: str


def _lexical_jaccard(left: str, right: str) -> float:
    lt, rt = lexical_terms(left), lexical_terms(right)
    if not lt or not rt:
        return 0.0
    return len(lt & rt) / len(lt | rt)


def _has_invalidation_cue(text: str) -> bool:
    low = text.casefold()
    return any(cue in low for cue in _INVALIDATE_CUES)


def _extract_tokens_numeric_or_version(text: str) -> set[str]:
    return set(re.findall(r"\b\d+(?:\.\d+)*\b", text))


def _parse_arbiter_json(text: str) -> dict[str, str] | None:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(cleaned[start : end + 1])
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    action = str(data.get("action", "")).strip().upper()
    if action not in {"ADD", "UPDATE", "MERGE", "NOOP", "INVALIDATE"}:
        return None
    return {
        "action": action,
        "merged_value": str(data.get("merged_value", "")).strip(),
        "reason": str(data.get("reason", "")).strip(),
    }


class MemoryConsolidator:
    """Prevent contradictory or duplicate facts from coexisting in long-term memory."""

    def __init__(
        self,
        *,
        provider: EmbeddingProvider | None = None,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        index: MemoryVectorIndex | None = None,
        arbiter_model: Model | None = None,
        conflict_threshold: float = 0.68,
        duplicate_threshold: float = 0.92,
    ) -> None:
        self.provider = provider
        self.model_name = model_name
        self.index = index
        self.arbiter_model = arbiter_model
        self.conflict_threshold = conflict_threshold
        self.duplicate_threshold = duplicate_threshold

    def consolidate(
        self,
        store: MemoryStoreV3,
        candidate: MemoryCandidate,
        *,
        target_status: MemoryStatus = "active",
        ttl_days: int | None = None,
        now: datetime | None = None,
    ) -> ConsolidationResult:
        if contains_secret(candidate.key) or contains_secret(candidate.value):
            raise ValueError("候选记忆包含疑似敏感凭据，已拦截。")

        current_time = now or datetime.now(UTC)
        active = store.active_records(now=current_time)
        match, sim = self._find_nearest(active, candidate)

        if match is None:
            if candidate.action_hint == "INVALIDATE":
                return ConsolidationResult("NOOP", None, None, 0.0, "未找到待废弃的旧记忆。")
            created = store.upsert(
                candidate.key,
                value=candidate.value,
                source=candidate.source,
                kind=candidate.kind,
                status=target_status,
                tags=candidate.tags,
                importance=candidate.importance,
                confidence=candidate.confidence,
                ttl_days=ttl_days,
                local_only=candidate.local_only,
                now=current_time,
            )
            return ConsolidationResult("ADD", created, None, sim, "新增独立长期记忆。")

        action, merged_value, reason = self._decide_action(match, candidate, sim)

        if action == "NOOP":
            store.record_access((match.id,), now=current_time)
            return ConsolidationResult("NOOP", match, None, sim, reason)

        if action == "INVALIDATE":
            archived = store.set_status(match.id, status="archived", now=current_time)
            return ConsolidationResult("INVALIDATE", archived, match.id, sim, reason)

        if action == "ADD":
            created = store.upsert(
                candidate.key,
                value=candidate.value,
                source=candidate.source,
                kind=candidate.kind,
                status=target_status,
                tags=candidate.tags,
                importance=candidate.importance,
                confidence=candidate.confidence,
                ttl_days=ttl_days,
                local_only=candidate.local_only,
                now=current_time,
            )
            return ConsolidationResult("ADD", created, None, sim, reason)

        if action == "MERGE":
            final_val = merged_value or self._deterministic_merge(match.value, candidate.value)
            merged_tags = tuple(dict.fromkeys((*match.tags, *candidate.tags)))[:8]
            updated = store.upsert(
                match.key,
                value=final_val[:800],
                source=candidate.source,
                kind=match.kind,
                status=target_status,
                tags=merged_tags,
                importance=max(match.importance, candidate.importance),
                confidence=max(match.confidence, candidate.confidence),
                ttl_days=ttl_days,
                local_only=match.local_only or candidate.local_only,
                now=current_time,
            )
            return ConsolidationResult("MERGE", updated, None, sim, reason)

        # UPDATE: mark old record superseded (even if key changed!), then persist new record with supersedes link.
        if match.key.casefold() != candidate.key.casefold():
            store.set_status(match.id, status="superseded", now=current_time)
        updated = store.upsert(
            candidate.key,
            value=candidate.value,
            source=candidate.source,
            kind=candidate.kind,
            status=target_status,
            tags=tuple(dict.fromkeys((*match.tags, *candidate.tags)))[:8],
            importance=max(match.importance, candidate.importance),
            confidence=candidate.confidence,
            ttl_days=ttl_days,
            local_only=match.local_only or candidate.local_only,
            supersedes=match.id,
            now=current_time,
        )
        return ConsolidationResult("UPDATE", updated, match.id, sim, reason)

    def _find_nearest(
        self, active: list[MemoryRecord], candidate: MemoryCandidate,
    ) -> tuple[MemoryRecord | None, float]:
        if not active:
            return None, 0.0
        # 1. Exact key match takes top priority.
        for rec in active:
            if rec.key.casefold() == candidate.key.casefold():
                return rec, 1.0

        # 2. Semantic nearest neighbor via local Embedding provider.
        cand_text = f"{candidate.key}: {candidate.value}"
        best_rec: MemoryRecord | None = None
        best_sim = 0.0
        if self.provider is not None:
            try:
                if self.index is not None:
                    vecs = self.index.ensure_vectors(active, provider=self.provider, model_name=self.model_name)
                else:
                    raw_vecs = self.provider.embed(tuple(r.embedding_text() for r in active))
                    vecs = {(r.scope, r.id): tuple(float(v) for v in vec) for r, vec in zip(active, raw_vecs, strict=True)}
                cand_vec = tuple(float(v) for v in self.provider.embed((cand_text,))[0])
                for rec in active:
                    if rec.kind != candidate.kind and candidate.action_hint != "INVALIDATE":
                        continue
                    sim = cosine_similarity(cand_vec, vecs[(rec.scope, rec.id)])
                    if sim > best_sim:
                        best_sim = sim
                        best_rec = rec
                if best_rec is not None and best_sim >= self.conflict_threshold:
                    return best_rec, round(best_sim, 4)
            except EmbeddingError:
                pass

        # 3. Deterministic lexical fallback for renamed keys / offline mode.
        for rec in active:
            sim_val = _lexical_jaccard(rec.embedding_text(), cand_text)
            if sim_val > best_sim:
                best_sim = sim_val
                best_rec = rec
        if best_rec is not None and best_sim >= 0.45:
            return best_rec, round(best_sim, 4)
        return None, round(best_sim, 4)

    def _decide_action(
        self, old: MemoryRecord, cand: MemoryCandidate, sim: float,
    ) -> tuple[ConsolidationAction, str, str]:
        # Exact identical content -> NOOP
        if old.value.strip().casefold() == cand.value.strip().casefold():
            return "NOOP", "", "内容完全一致，跳过重复写入。"

        # Explicit invalidation cue -> INVALIDATE
        if cand.action_hint == "INVALIDATE" or _has_invalidation_cue(cand.value):
            return "INVALIDATE", "", f"检测到废弃/否定语义（sim={sim:.2f}），归档旧记忆 {old.key}。"

        # Optional LLM conflict arbiter when available
        if self.arbiter_model is not None:
            prompt = (
                f"OLD (key={old.key}, kind={old.kind}): {old.value}\n"
                f"NEW (key={cand.key}, kind={cand.kind}): {cand.value}\n"
                f"相似度={sim:.2f}"
            )
            ctx = ModelContext(
                strategy="single_shot",
                system_prompt=_CONFLICT_ARBITER_PROMPT,
                tools=(),
                history_summary=None,
                recent_turns=(),
                current_turn=(UserMessage(prompt),),
            )
            try:
                reply = self.arbiter_model(ctx)
                parsed = _parse_arbiter_json(reply.content)
                if parsed is not None:
                    return (
                        parsed["action"],  # type: ignore[return-value]
                        parsed["merged_value"],
                        parsed["reason"] or f"LLM 仲裁：{parsed['action']}",
                    )
            except Exception:
                pass

        # Deterministic conflict resolution heuristics (zero extra model cost)
        if old.key.casefold() == cand.key.casefold():
            return "UPDATE", "", f"同键记忆更新（{old.key}）。"
        old_nums = _extract_tokens_numeric_or_version(old.value)
        new_nums = _extract_tokens_numeric_or_version(cand.value)
        if old_nums and new_nums and old_nums != new_nums:
            return "UPDATE", "", f"检测到版本/数值冲突（{old_nums} -> {new_nums}, sim={sim:.2f}），覆盖旧记忆 {old.key}。"
        if cand.action_hint == "MERGE":
            return "MERGE", "", f"按互补语义合并到 {old.key}（sim={sim:.2f}）。"
        if sim >= self.duplicate_threshold:
            if _lexical_jaccard(old.value, cand.value) >= 0.75 or len(cand.value) <= len(old.value) + 8:
                return "NOOP", "", f"高度语义重复（sim={sim:.2f}），复用既有记忆 {old.key}。"
            return "UPDATE", "", f"高相似记忆补充更新（sim={sim:.2f}），替代 {old.key}。"
        return "UPDATE", "", f"检测到跨键同主题冲突（sim={sim:.2f}），用 {cand.key} 取代 {old.key}。"

    @staticmethod
    def _deterministic_merge(old_value: str, new_value: str) -> str:
        if new_value.casefold() in old_value.casefold():
            return old_value
        if old_value.casefold() in new_value.casefold():
            return new_value
        return f"{old_value.rstrip('。;；')}；{new_value}"
