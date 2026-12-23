"""Data models, failure classification, and benchmark manifest IO."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

FailureCategory = Literal[
    "ok",
    "loop_stalled",
    "max_rounds",
    "context_budget_exceeded",
    "edit_conflict_or_tool_error",
    "syntax_or_import_error",
    "public_test_fail",
    "hidden_edge_case_fail",
    "timeout_or_oom",
    "model_error",
    "unknown_error",
]

SplitName = Literal["evolution", "probe", "regression", "held_out"]


@dataclass(frozen=True, slots=True)
class BenchmarkTask:
    """One self-contained coding engineering task with public/hidden tests."""

    task_id: str
    source: str
    category: str
    difficulty: str
    split: str
    prompt: str
    files: dict[str, str]
    public_tests: dict[str, str]
    hidden_tests: dict[str, str]
    max_rounds: int = 8
    timeout_seconds: int = 15
    project_rules: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> "BenchmarkTask":
        return cls(
            task_id=str(raw["task_id"]),
            source=str(raw.get("source", "open_source")),
            category=str(raw["category"]),
            difficulty=str(raw["difficulty"]),
            split=str(raw["split"]),
            prompt=str(raw["prompt"]),
            files={str(k): str(v) for k, v in dict(raw["files"]).items()},
            public_tests={str(k): str(v) for k, v in dict(raw.get("public_tests", {})).items()},
            hidden_tests={str(k): str(v) for k, v in dict(raw["hidden_tests"]).items()},
            max_rounds=int(raw.get("max_rounds", 8)),
            timeout_seconds=int(raw.get("timeout_seconds", 15)),
            project_rules=str(raw["project_rules"]) if raw.get("project_rules") is not None else None,
            metadata=dict(raw.get("metadata", {})),
        )


@dataclass(frozen=True, slots=True)
class VerifierResult:
    """Outcome of running a test suite in an isolated verifier backend."""

    passed: bool
    exit_code: int | None
    status: str
    backend: str
    duration_ms: int
    summary: str
    raw_output: str
    passed_count: int = 0
    failed_count: int = 0


@dataclass(frozen=True, slots=True)
class TaskEvalResult:
    """Complete per-task evaluation record separating three completion states."""

    task_id: str
    source: str
    category: str
    difficulty: str
    split: str
    agent_completed: bool
    public_verified: bool
    verifier_passed: bool
    failure_category: FailureCategory
    stop_reason: str
    model_calls: int
    tool_calls: int
    tool_errors: int
    repeated_blocks: int
    input_tokens: int
    output_tokens: int
    duration_ms: int
    modified_files: tuple[str, ...]
    active_skills: tuple[str, ...]
    context_trimmed: bool
    dropped_turns: int
    clipped_results: int
    verifier_backend: str
    verifier_summary: str
    public_summary: str
    error_message: str | None = None
    run_log_path: str | None = None
    session_path: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> "TaskEvalResult":
        return cls(
            task_id=str(raw["task_id"]),
            source=str(raw.get("source", "")),
            category=str(raw["category"]),
            difficulty=str(raw["difficulty"]),
            split=str(raw["split"]),
            agent_completed=bool(raw["agent_completed"]),
            public_verified=bool(raw["public_verified"]),
            verifier_passed=bool(raw["verifier_passed"]),
            failure_category=raw["failure_category"],  # type: ignore[arg-type]
            stop_reason=str(raw["stop_reason"]),
            model_calls=int(raw["model_calls"]),
            tool_calls=int(raw["tool_calls"]),
            tool_errors=int(raw.get("tool_errors", 0)),
            repeated_blocks=int(raw.get("repeated_blocks", 0)),
            input_tokens=int(raw.get("input_tokens", 0)),
            output_tokens=int(raw.get("output_tokens", 0)),
            duration_ms=int(raw.get("duration_ms", 0)),
            modified_files=tuple(raw.get("modified_files", ())),  # type: ignore[arg-type]
            active_skills=tuple(raw.get("active_skills", ())),  # type: ignore[arg-type]
            context_trimmed=bool(raw.get("context_trimmed", False)),
            dropped_turns=int(raw.get("dropped_turns", 0)),
            clipped_results=int(raw.get("clipped_results", 0)),
            verifier_backend=str(raw.get("verifier_backend", "unknown")),
            verifier_summary=str(raw.get("verifier_summary", "")),
            public_summary=str(raw.get("public_summary", "")),
            error_message=str(raw["error_message"]) if raw.get("error_message") is not None else None,
            run_log_path=str(raw["run_log_path"]) if raw.get("run_log_path") is not None else None,
            session_path=str(raw["session_path"]) if raw.get("session_path") is not None else None,
        )


@dataclass(frozen=True, slots=True)
class RunManifest:
    """Frozen configuration snapshot for reproducible evaluation runs."""

    run_name: str
    created_at: str
    provider: str
    model: str
    base_url: str | None
    context_strategy: str
    context_window: int | None
    reserve_output_tokens: int | None
    context_budget_bytes: int | None
    skill_mode: str
    skills_dir: str | None
    skill_snapshot_hash: str | None
    verifier_backend: str
    benchmark_path: str
    split: str | None
    max_rounds: int
    max_repeated_calls: int
    temperature: float | None
    reasoning_effort: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class EvalSummary:
    """Aggregated evaluation metrics across a set of benchmark tasks."""

    total_tasks: int
    agent_completed_count: int
    public_verified_count: int
    verifier_passed_count: int
    agent_completion_rate: float
    public_pass_rate: float
    verifier_pass_rate: float
    false_completion_rate: float
    avg_model_calls: float
    avg_tool_calls: float
    avg_input_tokens: float
    avg_output_tokens: float
    avg_duration_ms: float
    context_trimmed_count: int
    total_repeated_blocks: int
    failure_breakdown: dict[str, int]
    by_category: dict[str, dict[str, float | int]]
    by_difficulty: dict[str, dict[str, float | int]]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def classify_failure(
    *,
    stop_reason: str,
    public_result: VerifierResult | None,
    hidden_result: VerifierResult | None,
    error_type: str | None = None,
    tool_errors: int = 0,
    modified_files: tuple[str, ...] = (),
) -> FailureCategory:
    """Deterministically categorize a task outcome for telemetry and skill revision."""
    if hidden_result is not None and hidden_result.passed:
        return "ok"
    if error_type in {"TokenBudgetError", "ContextBudgetError"}:
        return "context_budget_exceeded"
    if error_type == "ModelAdapterError":
        return "model_error"
    if stop_reason == "loop_stalled":
        return "loop_stalled"
    if hidden_result is not None and hidden_result.status in {"timeout", "output_limit"}:
        return "timeout_or_oom"
    if public_result is not None and public_result.status in {"timeout", "output_limit"}:
        return "timeout_or_oom"

    combined_output = "\n".join(
        part for part in (
            hidden_result.raw_output if hidden_result is not None else "",
            public_result.raw_output if public_result is not None else "",
        ) if part
    )
    if any(token in combined_output for token in (
        "SyntaxError", "IndentationError", "TabError", "ImportError", "ModuleNotFoundError",
    )):
        return "syntax_or_import_error"

    if stop_reason == "max_rounds":
        return "max_rounds"
    if not modified_files and tool_errors > 0:
        return "edit_conflict_or_tool_error"
    if public_result is not None and public_result.passed and (hidden_result is None or not hidden_result.passed):
        return "hidden_edge_case_fail"
    if public_result is not None and not public_result.passed:
        return "public_test_fail"
    if hidden_result is not None and not hidden_result.passed:
        return "hidden_edge_case_fail"
    if error_type is not None:
        return "unknown_error"
    return "hidden_edge_case_fail"


def load_benchmark_tasks(
    manifest_path: str | Path,
    *,
    split: str | None = None,
    categories: tuple[str, ...] | None = None,
    difficulties: tuple[str, ...] | None = None,
    task_ids: tuple[str, ...] | None = None,
    limit: int | None = None,
) -> tuple[BenchmarkTask, ...]:
    """Load benchmark tasks from a manifest JSON or JSONL file with optional filters."""
    path = Path(manifest_path).expanduser().resolve()
    raw_tasks: list[dict[str, object]] = []
    if path.suffix == ".jsonl":
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                raw_tasks.append(json.loads(line))
    else:
        document = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(document, dict) and "tasks" in document:
            entries = document["tasks"]
            for entry in entries:
                if isinstance(entry, str):
                    task_file = (path.parent / entry).resolve()
                    raw_tasks.append(json.loads(task_file.read_text(encoding="utf-8")))
                elif isinstance(entry, dict) and "path" in entry and "files" not in entry:
                    task_file = (path.parent / str(entry["path"])).resolve()
                    task_data = json.loads(task_file.read_text(encoding="utf-8"))
                    merged = {**task_data, **{k: v for k, v in entry.items() if k != "path"}}
                    raw_tasks.append(merged)
                else:
                    raw_tasks.append(dict(entry))
        elif isinstance(document, list):
            raw_tasks.extend(dict(item) for item in document)
        else:
            raise ValueError(f"无法识别 Benchmark 清单格式：{path}")

    tasks = [BenchmarkTask.from_dict(item) for item in raw_tasks]
    if split is not None:
        tasks = [task for task in tasks if task.split == split]
    if categories:
        allowed = set(categories)
        tasks = [task for task in tasks if task.category in allowed]
    if difficulties:
        allowed_diff = set(difficulties)
        tasks = [task for task in tasks if task.difficulty in allowed_diff]
    if task_ids:
        wanted = set(task_ids)
        tasks = [task for task in tasks if task.task_id in wanted]
    if limit is not None:
        tasks = tasks[:limit]
    return tuple(tasks)


def load_eval_results(path: str | Path) -> tuple[TaskEvalResult, ...]:
    """Load saved per-task evaluation records from a JSONL file."""
    target = Path(path).expanduser()
    if not target.exists():
        return ()
    records: list[TaskEvalResult] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(TaskEvalResult.from_dict(json.loads(line)))
    return tuple(records)


def summarize_results(results: tuple[TaskEvalResult, ...]) -> EvalSummary:
    """Compute three-state pass rates, token usage, and bucketed breakdowns."""
    total = len(results)
    if total == 0:
        return EvalSummary(
            0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, {}, {}, {},
        )

    agent_completed = sum(item.agent_completed for item in results)
    public_verified = sum(item.public_verified for item in results)
    verifier_passed = sum(item.verifier_passed for item in results)
    false_completed = sum(item.agent_completed and not item.verifier_passed for item in results)

    failures: dict[str, int] = {}
    for item in results:
        failures[item.failure_category] = failures.get(item.failure_category, 0) + 1

    def bucket(key_fn) -> dict[str, dict[str, float | int]]:
        groups: dict[str, list[TaskEvalResult]] = {}
        for item in results:
            groups.setdefault(key_fn(item), []).append(item)
        summary: dict[str, dict[str, float | int]] = {}
        for name, items in sorted(groups.items()):
            passed = sum(x.verifier_passed for x in items)
            pub = sum(x.public_verified for x in items)
            summary[name] = {
                "total": len(items),
                "verifier_passed": passed,
                "verifier_pass_rate": round(passed / len(items), 4),
                "public_pass_rate": round(pub / len(items), 4),
                "avg_tokens": round(sum(x.input_tokens + x.output_tokens for x in items) / len(items), 1),
                "avg_duration_ms": round(sum(x.duration_ms for x in items) / len(items), 1),
            }
        return summary

    return EvalSummary(
        total_tasks=total,
        agent_completed_count=agent_completed,
        public_verified_count=public_verified,
        verifier_passed_count=verifier_passed,
        agent_completion_rate=round(agent_completed / total, 4),
        public_pass_rate=round(public_verified / total, 4),
        verifier_pass_rate=round(verifier_passed / total, 4),
        false_completion_rate=round(false_completed / total, 4),
        avg_model_calls=round(sum(x.model_calls for x in results) / total, 2),
        avg_tool_calls=round(sum(x.tool_calls for x in results) / total, 2),
        avg_input_tokens=round(sum(x.input_tokens for x in results) / total, 1),
        avg_output_tokens=round(sum(x.output_tokens for x in results) / total, 1),
        avg_duration_ms=round(sum(x.duration_ms for x in results) / total, 1),
        context_trimmed_count=sum(x.context_trimmed for x in results),
        total_repeated_blocks=sum(x.repeated_blocks for x in results),
        failure_breakdown=dict(sorted(failures.items())),
        by_category=bucket(lambda item: item.category),
        by_difficulty=bucket(lambda item: item.difficulty),
    )
