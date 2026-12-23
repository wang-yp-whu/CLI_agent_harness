"""Tests for Skill registry store, failure analysis, revision guards, regression gate, and curriculum."""

from __future__ import annotations

import json
from pathlib import Path

from harness.context import ModelContext
from harness.eval.runner import EvalConfig, EvalRunner
from harness.eval.schema import BenchmarkTask
from harness.evolution.curriculum import AdaptiveCurriculum
from harness.evolution.failure_analysis import cluster_failures
from harness.evolution.loop import EvolutionConfig, EvolutionEngine
from harness.evolution.reviser import SkillReviser
from harness.evolution.store import SkillRegistryStore
from harness.session import AssistantMessage, ToolCall


def test_skill_store_versioning_publish_reject_and_rollback(tmp_path: Path) -> None:
    store = SkillRegistryStore(tmp_path / "store")
    s1 = store.seed_skill(
        name="bugfix-skill",
        description="Fix python bugs.",
        instructions="Step 1: read code.",
        task_types=("operator_and_boundary",),
    )
    assert s1.version == "1.0.0"

    cand = store.stage_candidate(
        skill_name="bugfix-skill",
        description="Fix python operator and boundary bugs.",
        instructions="Step 1: read code.\nStep 2: verify loop bounds.",
        task_types=("operator_and_boundary",),
        motivation="Fix boundary failures",
        source_task_ids=("t1",),
    )
    assert cand.version == "1.1.0"
    published = store.publish_candidate(cand, metrics={"target_gain": 0.5})
    assert published.version == "1.1.0"
    assert store.get_active("bugfix-skill").version == "1.1.0"

    bad_cand = store.stage_candidate(
        skill_name="bugfix-skill",
        description="Bad skill.",
        instructions="Guess blindly.",
        task_types=("operator_and_boundary",),
        motivation="Bad revision",
        source_task_ids=("t2",),
    )
    assert bad_cand.version == "1.2.0"
    store.reject_candidate(bad_cand, reason="regression drop", metrics={"regression_drop": 0.25})
    assert store.get_active("bugfix-skill").version == "1.1.0"

    rolled = store.rollback("bugfix-skill", "1.0.0", reason="verify rollback")
    assert rolled.version == "1.0.0"
    actions = [entry["action"] for entry in store.audit_entries()]
    assert actions == ["seeded", "published", "rejected", "rolled_back"]


def test_adaptive_curriculum_shifts_probability_by_gain_and_cost() -> None:
    curr = AdaptiveCurriculum(("cat_high_gain", "cat_solved", "cat_costly"), mode="adaptive", seed=7)
    curr.update_from_probe({
        "cat_high_gain": {"verifier_pass_rate": 0.3, "avg_tokens": 2000},
        "cat_solved": {"verifier_pass_rate": 1.0, "avg_tokens": 2000},
        "cat_costly": {"verifier_pass_rate": 0.3, "avg_tokens": 8000},
    })
    # Simulate a second round where cat_high_gain actually improves on probe!
    curr.update_from_probe({
        "cat_high_gain": {"verifier_pass_rate": 0.6, "avg_tokens": 2000},
        "cat_solved": {"verifier_pass_rate": 1.0, "avg_tokens": 2000},
        "cat_costly": {"verifier_pass_rate": 0.3, "avg_tokens": 8000},
    }, published_buckets={"cat_high_gain"})
    probs = curr.probabilities()
    assert abs(sum(probs.values()) - 1.0) < 0.01
    assert probs["cat_high_gain"] > probs["cat_solved"]
    assert probs["cat_high_gain"] > probs["cat_costly"]

    uniform = AdaptiveCurriculum(("a", "b"), mode="uniform")
    assert uniform.probabilities() == {"a": 0.5, "b": 0.5}


def test_reviser_strips_task_id_and_bounds_length(tmp_path: Path) -> None:
    def mock_reviser_model(_ctx: ModelContext) -> AssistantMessage:
        payload = {
            "description": "Fix boundary errors in Python functions.",
            "instructions": "For hef_py_001 check bounds.\n" + ("通用检查步骤。" * 400),
            "rationale": "Prevent off-by-one bugs",
        }
        return AssistantMessage(f"<think>internal</think>\n```json\n{json.dumps(payload, ensure_ascii=False)}\n```")

    from harness.eval.schema import TaskEvalResult

    dummy_res = TaskEvalResult(
        task_id="hef_py_001", source="test", category="operator_and_boundary",
        difficulty="easy", split="evolution", agent_completed=True, public_verified=False,
        verifier_passed=False, failure_category="public_test_fail", stop_reason="final_answer",
        model_calls=2, tool_calls=2, tool_errors=0, repeated_blocks=0,
        input_tokens=100, output_tokens=50, duration_ms=100, modified_files=(),
        active_skills=(), context_trimmed=False, dropped_turns=0, clipped_results=0,
        verifier_backend="subprocess", verifier_summary="AssertionError", public_summary="AssertionError",
    )
    clusters = cluster_failures((dummy_res,))
    proposal = SkillReviser(mock_reviser_model).propose(skill_name="boundary-operator-debug", cluster=clusters[0])
    assert "hef_py_001" not in proposal.instructions
    assert len(proposal.instructions) <= 650


def test_evolution_engine_gate_accepts_beneficial_skill_and_rejects_regression(tmp_path: Path) -> None:
    """End-to-end evolution test: skill carrying MAGIC_HINT fixes target without regressing regression split."""
    def make_task(tid: str, cat: str, split: str) -> dict[str, object]:
        return {
            "task_id": tid,
            "source": "unit_test",
            "category": cat,
            "difficulty": "easy",
            "split": split,
            "prompt": f"Fix {cat} bug in solution.py ({tid}).",
            "files": {"solution.py": "def solve(x):\n    return x - 1\n"},
            "public_tests": {"test_public.py": "from solution import solve\ndef test_p():\n    assert solve(2) == 3\n"},
            "hidden_tests": {"test_hidden.py": "from solution import solve\ndef test_h():\n    assert solve(5) == 6\n"},
        }

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({"tasks": [
            make_task("ev_1", "operator_and_boundary", "evolution"),
            make_task("pr_1", "operator_and_boundary", "probe"),
            make_task("rg_1", "operator_and_boundary", "regression"),
        ]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    def scripted_agent_factory(_cfg: EvalConfig):
        def agent(ctx: ModelContext) -> AssistantMessage:
            # Agent fixes bug ONLY when the evolved skill instruction includes 'CHECK_ADD_ONE'.
            if "CHECK_ADD_ONE" in ctx.system_prompt:
                if len(ctx.current_turn) == 1:
                    return AssistantMessage("", (ToolCall(
                        "e1", "edit_file",
                        {"path": "solution.py", "old_text": "return x - 1", "new_text": "return x + 1"},
                    ),))
                return AssistantMessage("已按技能检查清单修复完成。")
            return AssistantMessage("未发现问题。")

        return agent

    def scripted_reviser(_ctx: ModelContext) -> AssistantMessage:
        return AssistantMessage(json.dumps({
            "description": "Fix operator_and_boundary bugs in solution.py functions.",
            "instructions": "始终执行 CHECK_ADD_ONE 核对运算符正负号并运行 run_tests。",
            "rationale": "补充运算符核对清单",
        }, ensure_ascii=False))

    out_dir = tmp_path / "evo_run"
    cfg = EvolutionConfig(
        benchmark_path=str(manifest_path),
        output_dir=str(out_dir),
        provider="fake",
        model="scripted",
        skill_mode="lexical",
        verifier_backend="subprocess",
        sampling_mode="adaptive",
        rounds=1,
        batch_size=1,
        context_window=None,
    )
    report = EvolutionEngine(
        cfg,
        runner_factory=lambda eval_cfg: EvalRunner(eval_cfg, model_factory=scripted_agent_factory),
        reviser_model=scripted_reviser,
    ).run()

    assert report["final_probe_pass_rate"] == 1.0
    assert report["final_regression_pass_rate"] == 1.0
    assert "boundary-operator-debug@1.1.0" in report["round_reports"][0]["published_skills"]
    assert (out_dir / "evolution_report.json").is_file()
    assert (out_dir / "curriculum_state.json").is_file()
