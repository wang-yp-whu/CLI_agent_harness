"""Parse JsonlRunLog events into structured per-task telemetry."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class RunTelemetry:
    """Aggregated runtime signals extracted from one task's JsonlRunLog."""

    input_tokens: int
    output_tokens: int
    model_requests: int
    model_errors: int
    tool_calls: int
    tool_errors: int
    repeated_blocks: int
    context_trimmed: bool
    dropped_turns: int
    clipped_results: int
    summary_clipped: bool
    active_skills: tuple[str, ...]
    duration_ms: int
    tool_error_reasons: dict[str, int]


def analyze_run_log(path: str | Path) -> RunTelemetry:
    """Read a JSONL run log and extract token, context-budget, and tool telemetry."""
    target = Path(path)
    if not target.exists():
        return RunTelemetry(0, 0, 0, 0, 0, 0, 0, False, 0, 0, False, (), 0, {})

    input_tokens = 0
    output_tokens = 0
    model_requests = 0
    model_errors = 0
    tool_calls = 0
    tool_errors = 0
    repeated_blocks = 0
    dropped_turns = 0
    clipped_results = 0
    summary_clipped = False
    active_skills: list[str] = []
    duration_ms = 0
    tool_error_reasons: dict[str, int] = {}

    for line in target.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        event = record.get("event")
        if event == "model_request":
            model_requests += 1
            if isinstance(record.get("actual_input"), int):
                input_tokens += record["actual_input"]
            if isinstance(record.get("actual_output"), int):
                output_tokens += record["actual_output"]
            if record.get("failure_reason"):
                model_errors += 1
        elif event == "context":
            for skill in record.get("skills", ()):
                if isinstance(skill, str) and skill not in active_skills:
                    active_skills.append(skill)
        elif event == "context_budget":
            dropped_turns += int(record.get("dropped_turns", 0))
            clipped_results += int(record.get("clipped_results", 0))
            if record.get("summary_clipped"):
                summary_clipped = True
        elif event == "tool_end":
            tool_calls += 1
            status = str(record.get("status", ""))
            if status == "repeated_blocked":
                repeated_blocks += 1
            if record.get("is_error"):
                tool_errors += 1
                reason = str(record.get("failure_reason") or status or "error")
                tool_error_reasons[reason] = tool_error_reasons.get(reason, 0) + 1
        elif event == "run_end":
            if isinstance(record.get("duration_ms"), int):
                duration_ms += record["duration_ms"]

    context_trimmed = dropped_turns > 0 or clipped_results > 0 or summary_clipped
    return RunTelemetry(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        model_requests=model_requests,
        model_errors=model_errors,
        tool_calls=tool_calls,
        tool_errors=tool_errors,
        repeated_blocks=repeated_blocks,
        context_trimmed=context_trimmed,
        dropped_turns=dropped_turns,
        clipped_results=clipped_results,
        summary_clipped=summary_clipped,
        active_skills=tuple(active_skills),
        duration_ms=duration_ms,
        tool_error_reasons=tool_error_reasons,
    )
