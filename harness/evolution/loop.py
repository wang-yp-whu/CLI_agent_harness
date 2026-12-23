"""End-to-end Skill evolution & adaptive curriculum orchestration loop."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Literal

from ..agent_loop import Model
from ..config import DEFAULT_DEEPSEEK_MODEL, DEFAULT_MODEL_BASE_URL
from ..eval.runner import EvalConfig, EvalRunner, _build_model
from ..eval.schema import BenchmarkTask, EvalSummary, TaskEvalResult, load_benchmark_tasks
from .curriculum import AdaptiveCurriculum, CurriculumRoundRecord
from .failure_analysis import cluster_failures
from .gate import GateConfig, GateDecision, RegressionGate
from .reviser import SkillReviser
from .store import SkillRegistryStore

CATEGORY_TO_SKILL_NAME: dict[str, str] = {
    "missing_or_excess_logic": "logic-branch-debug",
    "operator_and_boundary": "boundary-operator-debug",
    "variable_and_call_fix": "variable-call-debug",
    "algorithm_debug": "algorithm-state-debug",
}

INITIAL_BASELINE_SKILLS: dict[str, dict[str, object]] = {
    "logic-branch-debug": {
        "description": (
            "Diagnose and fix missing logic, excess conditions, edge cases, and branch errors "
            "in Python functions (修复缺失逻辑、多余分支与边界条件缺陷)."
        ),
        "task_types": ("missing_or_excess_logic",),
        "instructions": (
            "1. 先完整阅读源码 docstring 与公开测试，逐条核对规格中的隐含前置条件与返回值约定。\n"
            "2. 检查是否存在漏掉的分支处理（如空输入、负数、重复元素）或多余的短路条件。\n"
            "3. 修复后必须运行 `run_tests`，再自主检查是否还有未覆盖的边界分支。"
        ),
    },
    "boundary-operator-debug": {
        "description": (
            "Fix operator misuse, off-by-one indexing, comparison mistakes, and wrong constant values "
            "in Python code (修复运算符误用、越界索引与常量值错误)."
        ),
        "task_types": ("operator_and_boundary",),
        "instructions": (
            "1. 重点核对算术运算符（`/` vs `//`、`-` vs `abs`）、比较符号（`<` vs `<=`）及初始化常量。\n"
            "2. 对循环起止边界和数组切片逐一手动代入最小边界样本验证。\n"
            "3. 使用 `edit_file` 做最小精确修改，随后调用 `run_tests` 确认通过。"
        ),
    },
    "variable-call-debug": {
        "description": (
            "Fix wrong variable references, swapped arguments, shadowing, and incorrect function calls "
            "in Python modules (修复变量引用错误、参数顺序与函数调用错误)."
        ),
        "task_types": ("variable_and_call_fix",),
        "instructions": (
            "1. 逐行追踪每个变量的赋值来源与作用域，排查变量名混用、循环变量覆盖或返回值写错。\n"
            "2. 核对内置函数与递归/辅助函数调用的参数顺序和返回类型。\n"
            "3. 修复后调用 `run_tests` 验证，并重新通读修改后的函数确认无残留误引用。"
        ),
    },
    "algorithm-state-debug": {
        "description": (
            "Debug classic Python algorithms including DP, sorting, recursion, search, and loop invariants "
            "(修复算法状态转移、递归终止条件与循环不变量缺陷)."
        ),
        "task_types": ("algorithm_debug",),
        "instructions": (
            "1. 先识别算法核心不变量、递归基准情形（base case）以及循环收敛性，防止死循环或超时。\n"
            "2. 用公开测试中的小规模输入手工推演状态更新（尤其是 DP 表初始化、指针移动与原地修改）。\n"
            "3. 保持算法复杂度合理，修复后用 `run_tests` 验证并通过边界推演复核。"
        ),
    },
}


@dataclass(frozen=True, slots=True)
class EvolutionConfig:
    """Configuration for running the multi-round skill evolution loop."""

    benchmark_path: str
    output_dir: str
    provider: Literal["fake", "openai-compatible", "deepseek"] = "openai-compatible"
    model: str = "qwen3:8b"
    base_url: str | None = DEFAULT_MODEL_BASE_URL
    reviser_provider: Literal["fake", "openai-compatible", "deepseek"] | None = None
    reviser_model: str | None = None
    reviser_base_url: str | None = None
    context_strategy: str = "budget"
    context_window: int | None = 16384
    reserve_output_tokens: int = 2048
    skill_mode: Literal["lexical", "semantic", "hybrid", "task_type"] = "task_type"
    skill_threshold: float | None = 0.58
    max_skills: int = 1
    verifier_backend: Literal["auto", "docker", "subprocess"] = "auto"
    sampling_mode: Literal["adaptive", "uniform"] = "adaptive"
    rounds: int = 3
    batch_size: int = 8
    max_revisions_per_round: int = 2
    min_target_gain: float = 0.05
    max_regression_drop: float = 0.0
    max_token_overhead_ratio: float = 1.35
    max_rounds_per_task: int = 8
    temperature: float | None = 0.0
    reasoning_effort: str | None = None
    reviser_reasoning_effort: str | None = None
    bytes_per_token: float = 3.5
    start_empty: bool = False
    seed: int = 42


def seed_baseline_skills(store: SkillRegistryStore) -> None:
    """Ensure the 4 initial category skills exist as v1.0.0 in the registry store."""
    for name, spec in INITIAL_BASELINE_SKILLS.items():
        store.seed_skill(
            name=name,
            description=str(spec["description"]),
            instructions=str(spec["instructions"]),
            task_types=tuple(spec["task_types"]),  # type: ignore[arg-type]
            version="1.0.0",
        )


class EvolutionEngine:
    """Coordinate sampling, evaluation, failure clustering, skill revision, and regression gating."""

    def __init__(
        self,
        config: EvolutionConfig,
        *,
        runner_factory: Callable[[EvalConfig], EvalRunner] | None = None,
        reviser_model: Model | None = None,
    ) -> None:
        self.config = config
        self._runner_factory = runner_factory or (lambda cfg: EvalRunner(cfg))
        self._explicit_reviser_model = reviser_model

    def _base_eval_config(self, skills_dir: Path, run_name: str, output_dir: Path) -> EvalConfig:
        return EvalConfig(
            benchmark_path=self.config.benchmark_path,
            output_dir=str(output_dir),
            run_name=run_name,
            provider=self.config.provider,
            model=self.config.model,
            base_url=self.config.base_url,
            context_strategy=self.config.context_strategy,
            context_window=self.config.context_window,
            reserve_output_tokens=self.config.reserve_output_tokens,
            bytes_per_token=self.config.bytes_per_token,
            skill_mode=self.config.skill_mode,
            skills_dir=str(skills_dir),
            skill_threshold=self.config.skill_threshold,
            max_skills=self.config.max_skills,
            verifier_backend=self.config.verifier_backend,
            max_rounds=self.config.max_rounds_per_task,
            temperature=self.config.temperature,
            reasoning_effort=self.config.reasoning_effort,
            resume=True,
        )

    def _build_reviser(self) -> SkillReviser:
        if self._explicit_reviser_model is not None:
            return SkillReviser(self._explicit_reviser_model)
        rev_provider = self.config.reviser_provider or self.config.provider
        rev_model = self.config.reviser_model or (
            DEFAULT_DEEPSEEK_MODEL if rev_provider == "deepseek" else self.config.model
        )
        rev_base_url = self.config.reviser_base_url or (
            os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
            if rev_provider == "deepseek"
            else self.config.base_url
        )
        dummy_cfg = EvalConfig(
            benchmark_path=self.config.benchmark_path,
            output_dir=self.config.output_dir,
            provider=rev_provider,
            model=rev_model,
            base_url=rev_base_url,
            context_window=self.config.context_window,
            reserve_output_tokens=max(self.config.reserve_output_tokens, 2048),
            temperature=0.2,
            reasoning_effort=None if rev_provider == "deepseek" else (self.config.reviser_reasoning_effort or self.config.reasoning_effort),
        )
        return SkillReviser(_build_model(dummy_cfg))

    def run(self) -> dict[str, object]:
        out_root = Path(self.config.output_dir).expanduser().resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        store = SkillRegistryStore(out_root / "skill_store")
        if not self.config.start_empty:
            seed_baseline_skills(store)

        evolution_pool = load_benchmark_tasks(self.config.benchmark_path, split="evolution")
        probe_tasks = load_benchmark_tasks(self.config.benchmark_path, split="probe")
        regression_tasks = load_benchmark_tasks(self.config.benchmark_path, split="regression")
        if not evolution_pool or not probe_tasks or not regression_tasks:
            raise ValueError("Benchmark 必须包含非空的 evolution、probe 和 regression 分集。")

        bucket_ids = tuple(sorted({task.category for task in evolution_pool}))
        curriculum = AdaptiveCurriculum(
            bucket_ids,
            mode=self.config.sampling_mode,
            seed=self.config.seed,
        )
        reviser = self._build_reviser()

        # Round 0: establish baseline probe and regression scores with initial static skills.
        print("[Evolution] 评估初始基线（probe & regression）...", file=sys.stderr, flush=True)
        probe_summary, _ = self._runner_factory(
            self._base_eval_config(store.active_dir, "round0_probe", out_root / "round_00" / "probe")
        ).run(probe_tasks)
        reg_summary, _ = self._runner_factory(
            self._base_eval_config(store.active_dir, "round0_regression", out_root / "round_00" / "regression")
        ).run(regression_tasks)

        curriculum.update_from_probe(probe_summary.by_category)
        curriculum.save(out_root / "curriculum_state.json")

        round_reports: list[dict[str, object]] = []
        task_by_id = {task.task_id: task for task in evolution_pool}

        for r in range(1, self.config.rounds + 1):
            round_dir = out_root / f"round_{r:02d}"
            probs = curriculum.probabilities()
            sampled_tasks, bucket_counts = curriculum.sample_tasks(
                evolution_pool, batch_size=min(self.config.batch_size, len(evolution_pool)),
            )
            print(
                f"[Evolution] Round {r}/{self.config.rounds} ({self.config.sampling_mode}) "
                f"probs={probs} sampled={bucket_counts}",
                file=sys.stderr,
                flush=True,
            )

            batch_summary, batch_results = self._runner_factory(
                self._base_eval_config(store.active_dir, f"round{r}_batch", round_dir / "batch")
            ).run(sampled_tasks)

            clusters = cluster_failures(batch_results)
            gate = RegressionGate(
                self._base_eval_config(store.active_dir, f"round{r}_gate", round_dir / "gate"),
                GateConfig(
                    min_target_gain=self.config.min_target_gain,
                    max_regression_drop=self.config.max_regression_drop,
                    max_token_overhead_ratio=self.config.max_token_overhead_ratio,
                ),
                runner_factory=self._runner_factory,
            )

            published_skills: list[str] = []
            published_buckets: set[str] = set()
            gate_logs: list[dict[str, object]] = []

            for cluster in clusters[: self.config.max_revisions_per_round]:
                skill_name = CATEGORY_TO_SKILL_NAME.get(cluster.category, f"{cluster.category}-debug")
                current_skill = store.get_active(skill_name)
                try:
                    proposal = reviser.propose(
                        skill_name=skill_name,
                        cluster=cluster,
                        current_skill=current_skill,
                    )
                except ValueError as exc:
                    gate_logs.append({"skill_name": skill_name, "category": cluster.category, "error": str(exc)})
                    continue

                candidate = store.stage_candidate(
                    skill_name=skill_name,
                    description=proposal.description,
                    instructions=proposal.instructions,
                    task_types=proposal.task_types,
                    motivation=proposal.rationale,
                    source_task_ids=cluster.failed_task_ids,
                )
                target_tasks = tuple(task_by_id[tid] for tid in cluster.failed_task_ids if tid in task_by_id)
                decision, _cand_target, cand_reg = gate.evaluate(
                    candidate=candidate,
                    target_tasks=target_tasks,
                    regression_tasks=regression_tasks,
                    base_target_pass_rate=0.0,  # All tasks in target_tasks failed in this batch!
                    base_regression_summary=reg_summary,
                    gate_output_dir=round_dir / "gate" / f"{skill_name}_{candidate.version}",
                )

                if decision.accepted:
                    store.publish_candidate(candidate, metrics=decision.to_dict())
                    reg_summary = cand_reg
                    published_skills.append(f"{skill_name}@{candidate.version}")
                    published_buckets.add(cluster.category)
                    print(
                        f"  [Gate PASS] {skill_name}@{candidate.version}: {decision.reason}",
                        file=sys.stderr,
                        flush=True,
                    )
                else:
                    store.reject_candidate(candidate, reason=decision.reason, metrics=decision.to_dict())
                    print(
                        f"  [Gate REJECT] {skill_name}@{candidate.version}: {decision.reason}",
                        file=sys.stderr,
                        flush=True,
                    )
                gate_logs.append({
                    "skill_name": skill_name,
                    "version": candidate.version,
                    "category": cluster.category,
                    "rationale": proposal.rationale,
                    "decision": decision.to_dict(),
                })

            probe_before = probe_summary.verifier_pass_rate
            if published_skills:
                probe_summary, _ = self._runner_factory(
                    self._base_eval_config(store.active_dir, f"round{r}_probe", round_dir / "probe")
                ).run(probe_tasks)
            probe_after = probe_summary.verifier_pass_rate

            curriculum.update_from_probe(probe_summary.by_category, published_buckets=published_buckets)
            record = CurriculumRoundRecord(
                round_index=r,
                mode=self.config.sampling_mode,
                probabilities=probs,
                sampled_task_ids=tuple(t.task_id for t in sampled_tasks),
                bucket_counts=bucket_counts,
                probe_pass_before=probe_before,
                probe_pass_after=probe_after,
                published_skills=tuple(published_skills),
            )
            curriculum.history.append(record)
            curriculum.save(out_root / "curriculum_state.json")

            round_reports.append({
                "round": r,
                "batch_pass_rate": batch_summary.verifier_pass_rate,
                "probe_pass_before": probe_before,
                "probe_pass_after": probe_after,
                "regression_pass_rate": reg_summary.verifier_pass_rate,
                "probabilities": probs,
                "bucket_counts": bucket_counts,
                "published_skills": published_skills,
                "gate_decisions": gate_logs,
            })

        report: dict[str, object] = {
            "sampling_mode": self.config.sampling_mode,
            "rounds": self.config.rounds,
            "active_skills_dir": str(store.active_dir),
            "active_skills": [
                {"name": s.name, "version": s.version, "task_types": list(s.task_types)}
                for s in store.active_catalog().skills
            ],
            "final_probe_pass_rate": probe_summary.verifier_pass_rate,
            "final_regression_pass_rate": reg_summary.verifier_pass_rate,
            "round_reports": round_reports,
        }
        (out_root / "evolution_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python3 -m harness.evolution.loop", description="Skill 自演化与自适应课程引擎")
    parser.add_argument("--benchmark", required=True, help="Benchmark manifest JSON 路径。")
    parser.add_argument("--output-dir", required=True, help="演化产物与报告输出目录。")
    parser.add_argument("--provider", choices=("fake", "openai-compatible", "deepseek"), default="openai-compatible")
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--base-url", default=DEFAULT_MODEL_BASE_URL)
    parser.add_argument("--reviser-provider", choices=("fake", "openai-compatible", "deepseek"), default=None)
    parser.add_argument("--reviser-model", default=None)
    parser.add_argument("--reviser-base-url", default=None)
    parser.add_argument("--context-strategy", choices=("budget", "recent5", "full"), default="budget")
    parser.add_argument("--context-window", type=int, default=16384)
    parser.add_argument("--skill-mode", choices=("lexical", "semantic", "hybrid", "task_type"), default="task_type")
    parser.add_argument("--skill-threshold", type=float, default=0.58)
    parser.add_argument("--max-skills", type=int, default=1)
    parser.add_argument("--verifier-backend", choices=("auto", "docker", "subprocess"), default="auto")
    parser.add_argument("--sampling", choices=("adaptive", "uniform"), default="adaptive")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-revisions-per-round", type=int, default=2)
    parser.add_argument("--min-target-gain", type=float, default=0.05)
    parser.add_argument("--max-regression-drop", type=float, default=0.0)
    parser.add_argument("--max-rounds-per-task", type=int, default=8)
    parser.add_argument("--reasoning-effort", choices=("none", "low", "medium", "high"), default=None)
    parser.add_argument("--reviser-reasoning-effort", choices=("none", "low", "medium", "high"), default=None)
    parser.add_argument("--bytes-per-token", type=float, default=3.5)
    parser.add_argument("--start-empty", action="store_true", help="从空技能库（无 Skill 基线）起步演化，严苛验证正收益。")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    config = EvolutionConfig(
        benchmark_path=args.benchmark,
        output_dir=args.output_dir,
        provider=args.provider,
        model=args.model,
        base_url=args.base_url if args.provider != "deepseek" else os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        reviser_provider=args.reviser_provider,
        reviser_model=args.reviser_model,
        reviser_base_url=args.reviser_base_url,
        context_strategy=args.context_strategy,
        context_window=args.context_window if args.context_window > 0 else None,
        skill_mode=args.skill_mode,
        skill_threshold=args.skill_threshold,
        max_skills=args.max_skills,
        verifier_backend=args.verifier_backend,
        sampling_mode=args.sampling,
        rounds=args.rounds,
        batch_size=args.batch_size,
        max_revisions_per_round=args.max_revisions_per_round,
        min_target_gain=args.min_target_gain,
        max_regression_drop=args.max_regression_drop,
        max_rounds_per_task=args.max_rounds_per_task,
        reasoning_effort=args.reasoning_effort,
        reviser_reasoning_effort=args.reviser_reasoning_effort,
        bytes_per_token=args.bytes_per_token,
        start_empty=args.start_empty,
        seed=args.seed,
    )
    report = EvolutionEngine(config).run()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
