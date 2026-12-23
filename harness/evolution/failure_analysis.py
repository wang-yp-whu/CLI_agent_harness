"""Aggregate verifier failures and runtime telemetry into actionable failure clusters."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from ..eval.schema import TaskEvalResult


@dataclass(frozen=True, slots=True)
class FailureEvidence:
    """Compact, task-grounded failure summary for skill diagnosis."""

    task_id: str
    difficulty: str
    failure_category: str
    stop_reason: str
    agent_completed: bool
    public_verified: bool
    model_calls: int
    tool_calls: int
    tool_errors: int
    repeated_blocks: int
    verifier_excerpt: str
    tool_trace: str = ""


def _summarize_tool_trace(session_path: str | None, *, max_steps: int = 10) -> str:
    """Extract compact anonymized tool-call sequence (names + ok/err) from a saved session."""
    if not session_path:
        return ""
    path = Path(session_path)
    if not path.is_file():
        return ""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        messages = doc.get("messages", [])
    except (OSError, ValueError):
        return ""
    id_to_name: dict[str, str] = {}
    steps: list[str] = []
    for msg in messages:
        role = msg.get("role")
        if role == "assistant":
            for call in msg.get("tool_calls", ()):
                cid = str(call.get("id", ""))
                name = str(call.get("name", "?"))
                id_to_name[cid] = name
        elif role == "tool":
            cid = str(msg.get("tool_call_id", ""))
            name = id_to_name.get(cid, "tool")
            is_err = bool(msg.get("is_error"))
            receipt = msg.get("receipt") or {}
            status = receipt.get("status", "err" if is_err else "ok")
            if is_err:
                snippet = str(msg.get("content", ""))[:40].replace("\n", " ")
                steps.append(f"{name}({status}: {snippet})")
            else:
                steps.append(f"{name}(ok)")
    if not steps:
        return "(no tool calls)"
    if len(steps) > max_steps:
        return " -> ".join(steps[:max_steps]) + f" -> ...({len(steps)} total)"
    return " -> ".join(steps)


@dataclass(frozen=True, slots=True)
class FailureCluster:
    """Failures grouped by task category with dominant error signals."""

    category: str
    total_evaluated: int
    failed_count: int
    pass_rate: float
    failure_counts: dict[str, int]
    dominant_failure: str
    evidences: tuple[FailureEvidence, ...]
    failed_task_ids: tuple[str, ...]


def cluster_failures(
    results: tuple[TaskEvalResult, ...],
    *,
    max_evidences: int = 5,
    excerpt_chars: int = 420,
) -> tuple[FailureCluster, ...]:
    """Group evaluation results by category and rank categories with failures first."""
    by_cat: dict[str, list[TaskEvalResult]] = defaultdict(list)
    for item in results:
        by_cat[item.category].append(item)

    clusters: list[FailureCluster] = []
    for category, items in sorted(by_cat.items()):
        failed = [item for item in items if not item.verifier_passed]
        if not failed:
            continue
        counts = Counter(item.failure_category for item in failed)
        dominant = counts.most_common(1)[0][0]
        # Prioritize informative failures: hidden_edge_case_fail and public_test_fail first.
        priority = {
            "hidden_edge_case_fail": 0,
            "public_test_fail": 1,
            "syntax_or_import_error": 2,
            "edit_conflict_or_tool_error": 3,
            "loop_stalled": 4,
            "max_rounds": 5,
        }
        failed.sort(key=lambda item: (priority.get(item.failure_category, 9), item.task_id))
        evidences = tuple(
            FailureEvidence(
                task_id=item.task_id,
                difficulty=item.difficulty,
                failure_category=item.failure_category,
                stop_reason=item.stop_reason,
                agent_completed=item.agent_completed,
                public_verified=item.public_verified,
                model_calls=item.model_calls,
                tool_calls=item.tool_calls,
                tool_errors=item.tool_errors,
                repeated_blocks=item.repeated_blocks,
                verifier_excerpt=(item.verifier_summary or item.public_summary or "")[:excerpt_chars],
                tool_trace=_summarize_tool_trace(item.session_path),
            )
            for item in failed[:max_evidences]
        )
        clusters.append(
            FailureCluster(
                category=category,
                total_evaluated=len(items),
                failed_count=len(failed),
                pass_rate=round((len(items) - len(failed)) / len(items), 4),
                failure_counts=dict(counts),
                dominant_failure=dominant,
                evidences=evidences,
                failed_task_ids=tuple(item.task_id for item in failed),
            )
        )

    clusters.sort(key=lambda cluster: (cluster.pass_rate, -cluster.failed_count, cluster.category))
    return tuple(clusters)
