"""Phase 1 tests: loop guards, isolated verifier, EvalRunner, resume, and three-state metrics."""

from __future__ import annotations

import json
from pathlib import Path

from harness.agent_loop import AgentLoop
from harness.context import ModelContext
from harness.context_strategies import ExtractiveHistorySummarizer, RecentTurnsStrategy
from harness.eval.runner import EvalConfig, EvalRunner
from harness.eval.schema import BenchmarkTask, load_eval_results
from harness.eval.verifier import compress_verifier_output, verify_workspace
from harness.session import AssistantMessage, Session, ToolCall, UserMessage
from harness.tools import build_default_tool_registry


def test_repeated_tool_call_suppression_and_stall_breaker() -> None:
    """Loop guard must block identical repeated calls and break stalled error loops."""
    counter = 0

    def stubborn_model(_ctx: ModelContext) -> AssistantMessage:
        nonlocal counter
        counter += 1
        return AssistantMessage("", (ToolCall(f"c{counter}", "add", {"a": 1, "b": 2}),))

    session = Session()
    session.append(UserMessage("重复调用测试"))
    result = AgentLoop(
        model=stubborn_model,
        tools=build_default_tool_registry(),
        strategy=RecentTurnsStrategy(ExtractiveHistorySummarizer()),
        max_rounds=10,
        max_repeated_calls=2,
        max_consecutive_tool_errors=2,
    ).run(session)

    assert result.stop_reason == "loop_stalled"
    assert not result.completed
    assert result.repeated_blocks == 2
    assert result.model_calls == 4  # 2 normal executions + 2 blocked calls -> stall


def test_verifier_passes_fails_and_kills_timeout(tmp_path: Path) -> None:
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    tests = {"test_calc.py": "from calc import add\ndef test_add():\n    assert add(2, 3) == 5\n"}

    fail_res = verify_workspace(tmp_path, tests, backend="subprocess", timeout_seconds=5)
    assert not fail_res.passed
    assert fail_res.failed_count >= 1
    assert "assert" in fail_res.summary.lower() or "failed" in fail_res.summary.lower()

    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    pass_res = verify_workspace(tmp_path, tests, backend="subprocess", timeout_seconds=5)
    assert pass_res.passed
    assert pass_res.passed_count >= 1

    # Timeout kill test
    hang_tests = {"test_hang.py": "import time\ndef test_hang():\n    time.sleep(10)\n"}
    timeout_res = verify_workspace(tmp_path, hang_tests, backend="subprocess", timeout_seconds=1)
    assert not timeout_res.passed
    assert timeout_res.status == "timeout"


def test_compress_verifier_output_bounds_length() -> None:
    noisy = "\n".join(f"E   AssertionError: line {i} " + "x" * 80 for i in range(100))
    compressed = compress_verifier_output(noisy, max_chars=500)
    assert len(compressed) <= 500
    assert "已压缩" in compressed


def test_eval_runner_three_states_and_resume(tmp_path: Path) -> None:
    """Verify full EvalRunner loop, hidden test isolation, false completion detection, and resume."""
    tasks = [
        BenchmarkTask(
            task_id="t_pass",
            source="unit_test",
            category="bugfix",
            difficulty="easy",
            split="held_out",
            prompt="Fix add(a, b) in math_util.py so it returns a + b.",
            files={"math_util.py": "def add(a, b):\n    return a - b\n"},
            public_tests={"test_public.py": "from math_util import add\ndef test_pub():\n    assert add(1, 2) == 3\n"},
            hidden_tests={
                "test_hidden.py": (
                    "from math_util import add\n"
                    "def test_neg():\n    assert add(-5, 3) == -2\n"
                    "def test_zero():\n    assert add(0, 0) == 0\n"
                )
            },
        ),
        BenchmarkTask(
            task_id="t_false_complete",
            source="unit_test",
            category="bugfix",
            difficulty="medium",
            split="held_out",
            prompt="Fix safe_div(a, b) in div_util.py to return None when b == 0.",
            files={"div_util.py": "def safe_div(a, b):\n    return a / b\n"},
            public_tests={"test_public.py": "from div_util import safe_div\ndef test_pub():\n    assert safe_div(6, 2) == 3\n"},
            hidden_tests={"test_hidden.py": "from div_util import safe_div\ndef test_zero():\n    assert safe_div(6, 0) is None\n"},
        ),
    ]
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({"tasks": [
            {
                "task_id": t.task_id, "source": t.source, "category": t.category,
                "difficulty": t.difficulty, "split": t.split, "prompt": t.prompt,
                "files": t.files, "public_tests": t.public_tests, "hidden_tests": t.hidden_tests,
            }
            for t in tasks
        ]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    invoked_tasks: list[str] = []

    def scripted_model_factory(_cfg: EvalConfig):
        step = {"count": 0}

        def model(ctx: ModelContext) -> AssistantMessage:
            prompt = ctx.current_turn[0].content
            step["count"] += 1
            if "math_util.py" in prompt:
                if len(ctx.current_turn) == 1:
                    invoked_tasks.append("t_pass")
                    return AssistantMessage("", (ToolCall(
                        "e1", "edit_file",
                        {"path": "math_util.py", "old_text": "return a - b", "new_text": "return a + b"},
                    ),))
                if len(ctx.current_turn) == 3:
                    return AssistantMessage("", (ToolCall("r1", "run_tests", {}),))
                return AssistantMessage("已修复 math_util.py 并通过测试。")
            # Second task: model claims completion without fixing edge case -> public passes, hidden fails!
            invoked_tasks.append("t_false_complete")
            return AssistantMessage("代码看起来已经正常，无需修改。")

        return model

    out_dir = tmp_path / "eval_out"
    config = EvalConfig(
        benchmark_path=str(manifest_path),
        output_dir=str(out_dir),
        run_name="phase1_test",
        provider="fake",
        model="scripted",
        verifier_backend="subprocess",
        context_window=None,
    )
    summary, results = EvalRunner(config, model_factory=scripted_model_factory).run()

    assert summary.total_tasks == 2
    assert summary.agent_completed_count == 2
    assert summary.public_verified_count == 2
    assert summary.verifier_passed_count == 1
    assert summary.false_completion_rate == 0.5

    by_id = {r.task_id: r for r in results}
    assert by_id["t_pass"].verifier_passed is True
    assert by_id["t_pass"].failure_category == "ok"
    assert by_id["t_pass"].modified_files == ("math_util.py",)
    assert by_id["t_false_complete"].agent_completed is True
    assert by_id["t_false_complete"].public_verified is True
    assert by_id["t_false_complete"].verifier_passed is False
    assert by_id["t_false_complete"].failure_category == "hidden_edge_case_fail"

    assert (out_dir / "run_manifest.json").is_file()
    assert (out_dir / "summary.json").is_file()
    assert len(load_eval_results(out_dir / "results.jsonl")) == 2

    # Resume check: re-running with resume=True must skip both already completed tasks.
    invoked_tasks.clear()
    summary2, _ = EvalRunner(config, model_factory=scripted_model_factory).run()
    assert invoked_tasks == []
    assert summary2.verifier_passed_count == 1
