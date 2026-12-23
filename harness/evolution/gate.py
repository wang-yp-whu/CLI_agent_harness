"""Regression evaluation gate controlling Skill promotion to active registry."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable

from ..eval.runner import EvalConfig, EvalRunner
from ..eval.schema import BenchmarkTask, EvalSummary, TaskEvalResult
from .store import StagedCandidate


@dataclass(frozen=True, slots=True)
class GateConfig:
    """Thresholds governing whether a candidate skill may be published."""

    min_target_gain: float = 0.05
    max_regression_drop: float = 0.0
    max_token_overhead_ratio: float = 1.35


@dataclass(frozen=True, slots=True)
class GateDecision:
    """Auditable outcome of evaluating a staged skill candidate."""

    accepted: bool
    reason: str
    target_pass_before: float
    target_pass_after: float
    target_gain: float
    regression_pass_before: float
    regression_pass_after: float
    regression_drop: float
    token_overhead_ratio: float
    target_passed_count: int
    target_total_count: int
    regression_passed_count: int
    regression_total_count: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class RegressionGate:
    """Verify candidate skills on target failed tasks and frozen regression suite."""

    def __init__(
        self,
        base_eval_config: EvalConfig,
        gate_config: GateConfig = GateConfig(),
        *,
        runner_factory: Callable[[EvalConfig], EvalRunner] | None = None,
    ) -> None:
        self.base_eval_config = base_eval_config
        self.gate_config = gate_config
        self._runner_factory = runner_factory or (lambda cfg: EvalRunner(cfg))

    def evaluate(
        self,
        *,
        candidate: StagedCandidate,
        target_tasks: tuple[BenchmarkTask, ...],
        regression_tasks: tuple[BenchmarkTask, ...],
        base_target_pass_rate: float,
        base_regression_summary: EvalSummary,
        gate_output_dir: Path,
    ) -> tuple[GateDecision, EvalSummary, EvalSummary]:
        gate_output_dir.mkdir(parents=True, exist_ok=True)
        cand_target_cfg = replace(
            self.base_eval_config,
            output_dir=str(gate_output_dir / "target"),
            run_name=f"gate_target_{candidate.skill_name}_{candidate.version}",
            skills_dir=str(candidate.staging_skills_dir),
            resume=False,
        )
        target_summary, target_results = self._runner_factory(cand_target_cfg).run(target_tasks)
        activated_on_target = sum(candidate.skill_name in r.active_skills for r in target_results)

        target_gain = round(target_summary.verifier_pass_rate - base_target_pass_rate, 4)
        if activated_on_target == 0:
            decision = GateDecision(
                accepted=False,
                reason=f"候选技能 {candidate.skill_name} 未在任何目标失败题上激活（activated=0/{len(target_results)}）",
                target_pass_before=base_target_pass_rate,
                target_pass_after=target_summary.verifier_pass_rate,
                target_gain=0.0,
                regression_pass_before=base_regression_summary.verifier_pass_rate,
                regression_pass_after=base_regression_summary.verifier_pass_rate,
                regression_drop=0.0,
                token_overhead_ratio=1.0,
                target_passed_count=target_summary.verifier_passed_count,
                target_total_count=target_summary.total_tasks,
                regression_passed_count=base_regression_summary.verifier_passed_count,
                regression_total_count=base_regression_summary.total_tasks,
            )
            return decision, target_summary, base_regression_summary

        if target_gain < self.gate_config.min_target_gain:
            # Fast reject: no need to spend regression budget if target didn't improve.
            decision = GateDecision(
                accepted=False,
                reason=(
                    f"目标失败集收益不足（{base_target_pass_rate:.1%} -> {target_summary.verifier_pass_rate:.1%}, "
                    f"gain={target_gain:+.1%} < {self.gate_config.min_target_gain:.1%}）"
                ),
                target_pass_before=base_target_pass_rate,
                target_pass_after=target_summary.verifier_pass_rate,
                target_gain=target_gain,
                regression_pass_before=base_regression_summary.verifier_pass_rate,
                regression_pass_after=base_regression_summary.verifier_pass_rate,
                regression_drop=0.0,
                token_overhead_ratio=1.0,
                target_passed_count=target_summary.verifier_passed_count,
                target_total_count=target_summary.total_tasks,
                regression_passed_count=base_regression_summary.verifier_passed_count,
                regression_total_count=base_regression_summary.total_tasks,
            )
            return decision, target_summary, base_regression_summary

        cand_reg_cfg = replace(
            self.base_eval_config,
            output_dir=str(gate_output_dir / "regression"),
            run_name=f"gate_reg_{candidate.skill_name}_{candidate.version}",
            skills_dir=str(candidate.staging_skills_dir),
            resume=False,
        )
        reg_summary, _ = self._runner_factory(cand_reg_cfg).run(regression_tasks)

        reg_drop = round(base_regression_summary.verifier_pass_rate - reg_summary.verifier_pass_rate, 4)
        base_tokens = base_regression_summary.avg_input_tokens + base_regression_summary.avg_output_tokens
        cand_tokens = reg_summary.avg_input_tokens + reg_summary.avg_output_tokens
        token_ratio = round(cand_tokens / base_tokens, 4) if base_tokens > 0 else 1.0

        reasons: list[str] = []
        if reg_drop > self.gate_config.max_regression_drop:
            reasons.append(
                f"回归集退化（{base_regression_summary.verifier_pass_rate:.1%} -> "
                f"{reg_summary.verifier_pass_rate:.1%}, drop={reg_drop:.1%}）"
            )
        if token_ratio > self.gate_config.max_token_overhead_ratio:
            reasons.append(
                f"Token 成本涨幅超限（ratio={token_ratio:.2f} > {self.gate_config.max_token_overhead_ratio:.2f}）"
            )

        accepted = not reasons
        reason = "通过目标集提升、回归零退化与成本门禁" if accepted else "；".join(reasons)
        decision = GateDecision(
            accepted=accepted,
            reason=reason,
            target_pass_before=base_target_pass_rate,
            target_pass_after=target_summary.verifier_pass_rate,
            target_gain=target_gain,
            regression_pass_before=base_regression_summary.verifier_pass_rate,
            regression_pass_after=reg_summary.verifier_pass_rate,
            regression_drop=reg_drop,
            token_overhead_ratio=token_ratio,
            target_passed_count=target_summary.verifier_passed_count,
            target_total_count=target_summary.total_tasks,
            regression_passed_count=reg_summary.verifier_passed_count,
            regression_total_count=reg_summary.total_tasks,
        )
        return decision, target_summary, reg_summary
