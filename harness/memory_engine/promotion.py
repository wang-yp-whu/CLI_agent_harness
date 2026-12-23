"""Bridge high-frequency episodic memories into procedural SKILL.md candidates."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from ..evolution.failure_analysis import FailureCluster, FailureEvidence
from ..evolution.reviser import RevisionProposal, SkillReviser
from .schema import MemoryRecord, MemoryStoreV3


@dataclass(frozen=True, slots=True)
class PromotionCandidate:
    """Cluster of recurring episodic lessons ready to be distilled into a SKILL.md."""

    category: str
    skill_name: str
    records: tuple[MemoryRecord, ...]
    total_accesses: int


def find_promotable_clusters(
    store: MemoryStoreV3,
    *,
    min_records: int = 2,
    min_confidence: float = 0.7,
) -> tuple[PromotionCandidate, ...]:
    """Identify recurring episodic memories grouped by primary task tag."""
    groups: dict[str, list[MemoryRecord]] = defaultdict(list)
    for rec in store.active_records():
        if rec.kind != "episodic" or rec.confidence < min_confidence:
            continue
        category = rec.tags[0] if rec.tags else "general_debug"
        groups[category].append(rec)

    promotable: list[PromotionCandidate] = []
    for category, items in sorted(groups.items()):
        if len(items) < min_records:
            continue
        items.sort(key=lambda r: (-r.access_count, -r.importance, r.id))
        skill_name = f"mem-{category.replace('_', '-')}-skill"
        promotable.append(
            PromotionCandidate(
                category=category,
                skill_name=skill_name,
                records=tuple(items[:5]),
                total_accesses=sum(r.access_count for r in items),
            )
        )
    promotable.sort(key=lambda c: (-c.total_accesses, -len(c.records), c.category))
    return tuple(promotable)


def draft_skill_from_episodic(
    candidate: PromotionCandidate,
    reviser: SkillReviser,
) -> RevisionProposal:
    """Distill recurring episodic memories into a candidate SKILL.md via SkillReviser."""
    evidences = tuple(
        FailureEvidence(
            task_id=rec.id,
            difficulty="medium",
            failure_category="episodic_pattern",
            stop_reason="final_answer",
            agent_completed=True,
            public_verified=True,
            model_calls=0,
            tool_calls=0,
            tool_errors=0,
            repeated_blocks=0,
            verifier_excerpt=f"[{rec.key}] {rec.value}",
        )
        for rec in candidate.records
    )
    cluster = FailureCluster(
        category=candidate.category,
        total_evaluated=len(candidate.records),
        failed_count=len(candidate.records),
        pass_rate=0.0,
        failure_counts={"episodic_pattern": len(candidate.records)},
        dominant_failure="episodic_pattern",
        evidences=evidences,
        failed_task_ids=tuple(rec.id for rec in candidate.records),
    )
    return reviser.propose(skill_name=candidate.skill_name, cluster=cluster)
