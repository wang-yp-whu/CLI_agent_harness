"""Batch headless evaluation runner with frozen manifests and checkpoint resume."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Callable, Literal

from ..agent_loop import AgentLoop, Model, RunFields
from ..config import DEFAULT_DEEPSEEK_MODEL, DEFAULT_MODEL_BASE_URL
from ..context import DEFAULT_SYSTEM_PROMPT, ContextStrategy, ModelContext
from ..context_pipeline import ModularContextStrategy, build_context_strategy
from ..context_strategies import (
    DEFAULT_CONTEXT_BUDGET,
    ContextBudgetError,
    ExtractiveHistorySummarizer,
    context_strategies,
    with_retrieved_references,
    with_turn_skills,
)
from ..embeddings import DEFAULT_EMBEDDING_BASE_URL, DEFAULT_EMBEDDING_MODEL, OllamaEmbeddingProvider
from ..fake_model import respond as fake_respond
from ..file_tools import register_file_tools
from ..model_adapter import DeepSeekModel, ModelAdapterError, OpenAICompatibleModel
from ..run_log import JsonlRunLog, describe_context
from ..session import AssistantMessage, Session, ToolCall, UserMessage
from ..session_persistence import save_session
from ..skill_matching import (
    DEFAULT_SEMANTIC_THRESHOLD,
    QWEN3_EMBEDDING_THRESHOLD,
    QWEN3_QUERY_PREFIX,
    HybridSkillSelector,
    LexicalSkillSelector,
    SemanticSkillSelector,
    SkillSelector,
)
from ..skills import Skill, SkillCatalog
from ..task_state import task_state
from ..token_budget import BudgetReport, BudgetedContext, TokenBudget, TokenBudgetError
from ..tools import ToolRegistry
from ..workspace import Workspace
from .schema import (
    BenchmarkTask,
    EvalSummary,
    RunManifest,
    TaskEvalResult,
    classify_failure,
    load_benchmark_tasks,
    load_eval_results,
    summarize_results,
)
from .telemetry import analyze_run_log
from .verifier import VerifierBackend, detect_verifier_backend, register_test_tool, verify_workspace

SkillMode = Literal["none", "lexical", "semantic", "hybrid", "task_type", "all"]

_EVAL_SYSTEM_APPENDIX = (
    "\n\n你正在一个代码工程评测工作区中完成编程任务。"
    "工作流程：先用 list_dir/read_file/search_text 查看代码与公开测试，"
    "再用 edit_file/create_file 修改源码，然后调用 run_tests 验证修改结果。"
    "不要修改公开测试文件来绕过检查；只有当公开测试通过或你确认已完成所有修复时，再输出简洁的最终总结。"
)


@dataclass(frozen=True, slots=True)
class EvalConfig:
    """Configuration for a reproducible batch evaluation run."""

    benchmark_path: str
    output_dir: str
    run_name: str = "eval"
    provider: Literal["fake", "openai-compatible", "deepseek"] = "openai-compatible"
    model: str = "qwen3:8b"
    base_url: str | None = DEFAULT_MODEL_BASE_URL
    context_strategy: str = "recent5"
    context_window: int | None = 16384
    reserve_output_tokens: int = 2048
    context_budget_bytes: int = DEFAULT_CONTEXT_BUDGET
    bytes_per_token: float = 1.0
    history_turns: int | None = None
    no_history_summary: bool = False
    keep_recent_tools: int | None = None
    skill_mode: SkillMode = "none"
    skills_dir: str | None = None
    skill_embedding_model: str = DEFAULT_EMBEDDING_MODEL
    skill_embedding_url: str = DEFAULT_EMBEDDING_BASE_URL
    skill_threshold: float | None = None
    max_skills: int = 1
    verifier_backend: VerifierBackend = "auto"
    split: str | None = None
    categories: tuple[str, ...] | None = None
    difficulties: tuple[str, ...] | None = None
    task_ids: tuple[str, ...] | None = None
    limit: int | None = None
    max_rounds: int | None = None
    max_repeated_calls: int = 2
    max_consecutive_tool_errors: int = 5
    max_empty_retries: int = 2
    temperature: float | None = 0.0
    reasoning_effort: str | None = None
    memory_store_path: str | None = None
    memory_matching: Literal["hybrid", "semantic", "lexical"] = "hybrid"
    memory_limit: int = 4
    enable_memory_tools: bool = False
    request_timeout: int = 180
    resume: bool = True


def _hash_skills(catalog: SkillCatalog | None) -> str | None:
    if catalog is None or not catalog.skills:
        return None
    digest = hashlib.sha256()
    for skill in sorted(catalog.skills, key=lambda item: item.name):
        digest.update(f"{skill.name}:{skill.version}:{skill.status}\0{skill.description}\0{skill.instructions}\n".encode("utf-8"))
    return digest.hexdigest()[:16]


def _build_strategy(config: EvalConfig, project_rules: str | None) -> ContextStrategy:
    summarizer = ExtractiveHistorySummarizer()
    watermark_bytes = (
        int((config.context_window - config.reserve_output_tokens) * config.bytes_per_token * 0.75)
        if config.context_window is not None and config.context_window > config.reserve_output_tokens
        else None
    )
    return build_context_strategy(
        config.context_strategy,
        summarizer=summarizer,
        max_bytes=config.context_budget_bytes,
        project_rules=project_rules,
        history_turns=config.history_turns,
        no_history_summary=config.no_history_summary,
        keep_recent_tools=config.keep_recent_tools,
        watermark_bytes=watermark_bytes,
    )


def _build_model(config: EvalConfig) -> Model:
    if config.provider == "fake":
        return fake_respond
    if config.provider == "deepseek":
        api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        if not api_key:
            raise ValueError("DeepSeek 模式需要设置环境变量 DEEPSEEK_API_KEY。")
        return DeepSeekModel(
            model=config.model or DEFAULT_DEEPSEEK_MODEL,
            api_key=api_key,
            timeout=config.request_timeout,
            max_output_tokens=config.reserve_output_tokens if config.context_window else None,
            temperature=config.temperature,
        )
    return OpenAICompatibleModel(
        model=config.model,
        base_url=config.base_url or DEFAULT_MODEL_BASE_URL,
        timeout=config.request_timeout,
        max_output_tokens=config.reserve_output_tokens if config.context_window else None,
        temperature=config.temperature,
        reasoning_effort=config.reasoning_effort,
    )


def _build_skill_selector(config: EvalConfig) -> SkillSelector | None:
    if config.skill_mode in {"none", "all", "task_type"}:
        return None
    if config.skill_mode == "lexical":
        return LexicalSkillSelector(max_skills=config.max_skills)
    threshold = config.skill_threshold
    if threshold is None:
        threshold = (
            QWEN3_EMBEDDING_THRESHOLD
            if config.skill_embedding_model == DEFAULT_EMBEDDING_MODEL
            else DEFAULT_SEMANTIC_THRESHOLD
        )
    provider = OllamaEmbeddingProvider(
        model=config.skill_embedding_model,
        base_url=config.skill_embedding_url,
    )
    query_prefix = QWEN3_QUERY_PREFIX if config.skill_embedding_model == DEFAULT_EMBEDDING_MODEL else ""
    semantic = SemanticSkillSelector(
        provider=provider, threshold=threshold, max_skills=config.max_skills, query_prefix=query_prefix,
    )
    if config.skill_mode == "semantic":
        return semantic
    return HybridSkillSelector(semantic, LexicalSkillSelector(max_skills=config.max_skills), on_fallback=lambda _exc: None)


def _headless_approve(allowed_tools: frozenset[str]) -> Callable[[ToolCall, str | None], bool]:
    def approve(call: ToolCall, _preview: str | None) -> bool:
        return call.name in allowed_tools

    return approve


class EvalRunner:
    """Execute benchmark tasks inside isolated workspaces and produce frozen reports."""

    def __init__(
        self,
        config: EvalConfig,
        *,
        model_factory: Callable[[EvalConfig], Model] | None = None,
        skill_selector: SkillSelector | None = None,
        on_task_complete: Callable[[TaskEvalResult, int, int], None] | None = None,
    ) -> None:
        self.config = config
        self._model_factory = model_factory or _build_model
        self._explicit_selector = skill_selector
        self._on_task_complete = on_task_complete

    def run(self, tasks: tuple[BenchmarkTask, ...] | None = None) -> tuple[EvalSummary, tuple[TaskEvalResult, ...]]:
        selected_tasks = tasks if tasks is not None else load_benchmark_tasks(
            self.config.benchmark_path,
            split=self.config.split,
            categories=self.config.categories,
            difficulties=self.config.difficulties,
            task_ids=self.config.task_ids,
            limit=self.config.limit,
        )
        out_dir = Path(self.config.output_dir).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "logs").mkdir(exist_ok=True)
        (out_dir / "sessions").mkdir(exist_ok=True)

        catalog = (
            SkillCatalog.discover((self.config.skills_dir,))
            if self.config.skills_dir and self.config.skill_mode != "none"
            else None
        )
        selector = self._explicit_selector if self._explicit_selector is not None else _build_skill_selector(self.config)
        resolved_backend = (
            detect_verifier_backend() if self.config.verifier_backend == "auto" else self.config.verifier_backend
        )

        manifest = RunManifest(
            run_name=self.config.run_name,
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
            provider=self.config.provider,
            model=self.config.model,
            base_url=self.config.base_url,
            context_strategy=self.config.context_strategy,
            context_window=self.config.context_window,
            reserve_output_tokens=self.config.reserve_output_tokens if self.config.context_window else None,
            context_budget_bytes=self.config.context_budget_bytes if self.config.context_strategy == "budget" else None,
            skill_mode=self.config.skill_mode,
            skills_dir=str(Path(self.config.skills_dir).resolve()) if self.config.skills_dir else None,
            skill_snapshot_hash=_hash_skills(catalog),
            verifier_backend=resolved_backend,
            benchmark_path=str(Path(self.config.benchmark_path).resolve()),
            split=self.config.split,
            max_rounds=self.config.max_rounds or 0,
            max_repeated_calls=self.config.max_repeated_calls,
            temperature=self.config.temperature,
            reasoning_effort=self.config.reasoning_effort,
        )
        (out_dir / "run_manifest.json").write_text(
            json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )

        results_path = out_dir / "results.jsonl"
        existing = load_eval_results(results_path) if self.config.resume else ()
        done_by_id = {item.task_id: item for item in existing}
        if not self.config.resume and results_path.exists():
            results_path.unlink()

        model = self._model_factory(self.config)
        ordered_results: list[TaskEvalResult] = []
        total = len(selected_tasks)

        for idx, task in enumerate(selected_tasks, start=1):
            if task.task_id in done_by_id:
                result = done_by_id[task.task_id]
                ordered_results.append(result)
                if self._on_task_complete is not None:
                    self._on_task_complete(result, idx, total)
                continue

            result = self._run_one_task(
                task,
                out_dir=out_dir,
                model=model,
                catalog=catalog,
                selector=selector,
                verifier_backend=resolved_backend,
            )
            with results_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")
            ordered_results.append(result)
            if self._on_task_complete is not None:
                self._on_task_complete(result, idx, total)

        final_results = tuple(ordered_results)
        summary = summarize_results(final_results)
        (out_dir / "summary.json").write_text(
            json.dumps(summary.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        return summary, final_results

    def _run_one_task(
        self,
        task: BenchmarkTask,
        *,
        out_dir: Path,
        model: Model,
        catalog: SkillCatalog | None,
        selector: SkillSelector | None,
        verifier_backend: VerifierBackend,
    ) -> TaskEvalResult:
        started = perf_counter()
        log_path = out_dir / "logs" / f"{task.task_id}.jsonl"
        session_path = out_dir / "sessions" / f"{task.task_id}.json"

        with tempfile.TemporaryDirectory(prefix=f"harness-eval-{task.task_id}-") as temp_root:
            ws_root = Path(temp_root) / "repo"
            workspace = Workspace.open(str(ws_root), create=True)
            workspace.initialize()

            # Materialize task source files and public tests only (never hidden tests).
            for rel_path, content in {**task.files, **task.public_tests}.items():
                target = (workspace.root / rel_path).resolve()
                if not target.is_relative_to(workspace.root):
                    raise ValueError(f"任务文件路径越界：{rel_path}")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")

            registry = ToolRegistry()
            register_file_tools(registry, workspace)
            if task.public_tests:
                register_test_tool(
                    registry,
                    workspace,
                    task.public_tests,
                    backend=verifier_backend,
                    timeout_seconds=task.timeout_seconds,
                    requires_approval=False,
                )

            active_skills: tuple[Skill, ...] = ()
            if catalog is not None and self.config.skill_mode != "none":
                if self.config.skill_mode == "all":
                    active_skills = catalog.skills
                elif self.config.skill_mode == "task_type":
                    active_skills = tuple(
                        skill for skill in catalog.skills if task.category in skill.task_types
                    )[: self.config.max_skills]
                elif selector is not None:
                    active_skills = selector.select(catalog, task.prompt)

            base_prompt = (
                f"{DEFAULT_SYSTEM_PROMPT}\n\n当前工作区的绝对路径：{workspace.root}。{_EVAL_SYSTEM_APPENDIX}"
            )
            strategy = _build_strategy(self.config, task.project_rules)
            if isinstance(strategy, ModularContextStrategy) and strategy.policy.stable_system_prompt:
                system_prompt = base_prompt
                skill_blocks = tuple(
                    f'<skill name="{skill.name}">\n{skill.instructions}\n</skill>'
                    for skill in active_skills
                )
                strategy = with_turn_skills(strategy, skill_blocks)
            else:
                system_prompt = SkillCatalog.system_prompt(active_skills, base=base_prompt)

            if self.config.memory_store_path:
                from ..memory_engine import (
                    HybridMemoryRetriever,
                    MemoryConsolidator,
                    MemoryStoreV3,
                    MemoryVectorIndex,
                    register_memory_tools,
                )

                mem_path = Path(self.config.memory_store_path).expanduser().resolve()
                mem_store = MemoryStoreV3(mem_path, "project")
                mem_index = MemoryVectorIndex(mem_path.with_name("memory_index.sqlite3"))
                mem_provider = (
                    OllamaEmbeddingProvider(
                        model=self.config.skill_embedding_model,
                        base_url=self.config.skill_embedding_url,
                    )
                    if self.config.memory_matching in {"hybrid", "semantic"}
                    else None
                )
                mem_retriever = HybridMemoryRetriever(
                    provider=mem_provider,
                    model_name=self.config.skill_embedding_model,
                    index=mem_index,
                    mode=self.config.memory_matching,
                )
                allow_local = self.config.provider in {"fake", "openai-compatible"}
                mem_res = mem_retriever.retrieve(
                    task.prompt,
                    mem_store,
                    allow_local=allow_local,
                    limit=self.config.memory_limit,
                )
                if mem_res.references:
                    strategy = with_retrieved_references(strategy, mem_res.references)
                if self.config.enable_memory_tools:
                    register_memory_tools(
                        registry,
                        project_store=mem_store,
                        global_store=None,
                        retriever=mem_retriever,
                        consolidator=MemoryConsolidator(
                            provider=mem_provider,
                            model_name=self.config.skill_embedding_model,
                            index=mem_index,
                        ),
                        allow_local=allow_local,
                    )

            session = Session()
            session.append(UserMessage(task.prompt))

            round_number = 0
            budget_stats: BudgetReport | None = None
            stop_reason = "error"
            agent_completed = False
            model_calls = 0
            tool_calls = 0
            repeated_blocks = 0
            tool_errors = 0
            error_type: str | None = None
            error_message: str | None = None

            with log_path.open("w", encoding="utf-8", buffering=1) as log_stream:
                run_log = JsonlRunLog(log_stream, warn=lambda _msg: None)
                log_event = run_log.for_turn(
                    session_id=session.id,
                    turn_id=1,
                    provider=self.config.provider,
                    strategy=strategy.name,
                )

                if self.config.context_window is not None:
                    budget = TokenBudget(
                        self.config.context_window,
                        self.config.reserve_output_tokens,
                        bytes_per_token=self.config.bytes_per_token,
                    )

                    def report_budget(stats: BudgetReport) -> None:
                        nonlocal budget_stats
                        budget_stats = stats
                        log_event("context_budget", {**stats, "round": round_number + 1})

                    strategy = BudgetedContext(strategy, budget, report_budget)

                def observe_context(context: ModelContext, current_round: int) -> None:
                    nonlocal round_number
                    round_number = current_round
                    metadata: RunFields = {
                        "round": current_round,
                        **describe_context(context, session.messages),
                        "skills": [skill.name for skill in active_skills],
                    }
                    log_event("context", metadata)

                def measured_model(context: ModelContext) -> AssistantMessage:
                    outcome: RunFields = {}
                    original_temp = model.temperature if isinstance(model, OpenAICompatibleModel) else None
                    retries = 0
                    try:
                        while True:
                            try:
                                reply = model(context)
                                if isinstance(model, OpenAICompatibleModel):
                                    outcome["validated_tool_calls"] = len(reply.tool_calls)
                                if retries:
                                    outcome["recovery_retries"] = retries
                                return reply
                            except ModelAdapterError as exc:
                                transient = exc.reason in {"invalid_response", "invalid_tool_call", "transport_error"}
                                if not transient or retries >= self.config.max_empty_retries:
                                    outcome.update(
                                        failure_reason=exc.reason,
                                        http_status=exc.http_status,
                                        recovery_retries=retries,
                                    )
                                    raise
                                retries += 1
                                if isinstance(model, OpenAICompatibleModel):
                                    base_t = original_temp if original_temp is not None else 0.0
                                    model.temperature = min(0.6, round(base_t + 0.2 * retries, 2))
                    finally:
                        if isinstance(model, OpenAICompatibleModel):
                            model.temperature = original_temp
                            actual_input, actual_output = model.last_usage
                            outcome.update(
                                actual_input=actual_input,
                                actual_output=actual_output,
                                response_bytes=model.last_response_bytes,
                                attempts=model.last_attempts,
                            )
                            if budget_stats is not None:
                                estimate = budget_stats["estimated_input"]
                                assert type(estimate) is int
                                outcome.update(
                                    estimated_input=estimate,
                                    estimate_minus_actual=(
                                        estimate - actual_input if actual_input is not None else None
                                    ),
                                )
                        if outcome:
                            log_event("model_request", {**outcome, "round": round_number})

                loop = AgentLoop(
                    model=measured_model,
                    tools=registry,
                    strategy=strategy,
                    max_rounds=self.config.max_rounds or task.max_rounds,
                    approve_tool=_headless_approve(frozenset({"create_file", "edit_file", "run_tests"})),
                    system_prompt=system_prompt,
                    max_repeated_calls=self.config.max_repeated_calls,
                    max_consecutive_tool_errors=self.config.max_consecutive_tool_errors,
                )
                try:
                    run_result = loop.run(
                        session,
                        on_context=observe_context,
                        on_event=log_event,
                        on_checkpoint=lambda current: save_session(current, session_path),
                    )
                    stop_reason = run_result.stop_reason
                    agent_completed = run_result.completed
                    model_calls = run_result.model_calls
                    tool_calls = run_result.tool_calls
                    repeated_blocks = run_result.repeated_blocks
                    tool_errors = run_result.tool_errors
                except (TokenBudgetError, ContextBudgetError, ModelAdapterError, Exception) as exc:
                    error_type = type(exc).__name__
                    error_message = str(exc)
                    save_session(session, session_path)

            # Independent post-run verification: restore pristine public tests before public check,
            # then run hidden tests in an isolated sandbox copy.
            public_result = (
                verify_workspace(
                    workspace.root,
                    task.public_tests,
                    backend=verifier_backend,
                    timeout_seconds=task.timeout_seconds,
                )
                if task.public_tests
                else None
            )
            hidden_result = verify_workspace(
                workspace.root,
                task.hidden_tests,
                backend=verifier_backend,
                timeout_seconds=task.timeout_seconds,
            )

            state = task_state(session)
            modified_rel = tuple(
                str(Path(path).resolve().relative_to(workspace.root))
                if Path(path).resolve().is_relative_to(workspace.root)
                else path
                for path in state.modified_files
            )
            telemetry = analyze_run_log(log_path)
            failure_category = classify_failure(
                stop_reason=stop_reason,
                public_result=public_result,
                hidden_result=hidden_result,
                error_type=error_type,
                tool_errors=max(tool_errors, telemetry.tool_errors),
                modified_files=modified_rel,
            )
            duration_ms = round((perf_counter() - started) * 1000)

            return TaskEvalResult(
                task_id=task.task_id,
                source=task.source,
                category=task.category,
                difficulty=task.difficulty,
                split=task.split,
                agent_completed=agent_completed,
                public_verified=bool(public_result.passed) if public_result is not None else False,
                verifier_passed=hidden_result.passed,
                failure_category=failure_category,
                stop_reason=stop_reason,
                model_calls=model_calls,
                tool_calls=max(tool_calls, telemetry.tool_calls),
                tool_errors=max(tool_errors, telemetry.tool_errors),
                repeated_blocks=max(repeated_blocks, telemetry.repeated_blocks),
                input_tokens=telemetry.input_tokens,
                output_tokens=telemetry.output_tokens,
                duration_ms=duration_ms,
                modified_files=modified_rel,
                active_skills=tuple(skill.name for skill in active_skills),
                context_trimmed=telemetry.context_trimmed,
                dropped_turns=telemetry.dropped_turns,
                clipped_results=telemetry.clipped_results,
                verifier_backend=hidden_result.backend,
                verifier_summary=hidden_result.summary,
                public_summary=public_result.summary if public_result is not None else "",
                error_message=error_message,
                run_log_path=str(log_path),
                session_path=str(session_path),
            )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python3 -m harness.eval.runner", description="批量代码智能体 Verifier 评测器")
    parser.add_argument("--benchmark", required=True, help="Benchmark manifest JSON/JSONL 路径。")
    parser.add_argument("--output-dir", required=True, help="评测结果与日志输出目录。")
    parser.add_argument("--run-name", default="eval", help="本次评测名称。")
    parser.add_argument("--provider", choices=("fake", "openai-compatible", "deepseek"), default="openai-compatible")
    parser.add_argument("--model", default="qwen3:8b", help="模型名称。")
    parser.add_argument("--base-url", default=DEFAULT_MODEL_BASE_URL, help="模型 API 基地址。")
    parser.add_argument("--context-strategy", choices=context_strategies.names, default="recent5")
    parser.add_argument("--context-window", type=int, default=16384, help="Token 上下文窗口；0 表示不启用预算裁剪。")
    parser.add_argument("--reserve-output-tokens", type=int, default=2048)
    parser.add_argument("--context-budget", type=int, default=DEFAULT_CONTEXT_BUDGET)
    parser.add_argument("--bytes-per-token", type=float, default=1.0, help="TokenBudget 校准系数（1.0 为原始字节估算，3.5 为校准估算）。")
    parser.add_argument("--history-turns", type=int, default=None, help="覆盖保留的已完成历史回合数。")
    parser.add_argument("--no-history-summary", action="store_true", help="关闭旧历史摘要生成。")
    parser.add_argument("--keep-recent-tools", type=int, default=None, help="当轮仅保留最新 K 条完整工具结果（0 关闭衰减）。")
    parser.add_argument("--skill-mode", choices=("none", "lexical", "semantic", "hybrid", "task_type", "all"), default="none")
    parser.add_argument("--skills-dir", default=None)
    parser.add_argument("--skill-threshold", type=float, default=None)
    parser.add_argument("--max-skills", type=int, default=1, help="单轮最多激活的 Skill 数量（默认 1，避免小模型上下文膨胀）。")
    parser.add_argument("--verifier-backend", choices=("auto", "docker", "subprocess"), default="auto")
    parser.add_argument("--split", default=None, help="过滤数据分集（evolution/probe/regression/held_out）。")
    parser.add_argument("--category", action="append", dest="categories", help="过滤任务类型，可重复指定。")
    parser.add_argument("--difficulty", action="append", dest="difficulties", help="过滤难度档，可重复指定。")
    parser.add_argument("--limit", type=int, default=None, help="最多运行的题目数。")
    parser.add_argument("--max-rounds", type=int, default=None, help="覆盖单题最大轮次。")
    parser.add_argument("--max-repeated-calls", type=int, default=2, help="重复调用抑制阈值（0 关闭）。")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--reasoning-effort", choices=("none", "low", "medium", "high"), default=None)
    parser.add_argument("--no-resume", action="store_true", help="忽略已有 results.jsonl，从头重跑。")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    config = EvalConfig(
        benchmark_path=args.benchmark,
        output_dir=args.output_dir,
        run_name=args.run_name,
        provider=args.provider,
        model=args.model,
        base_url=args.base_url if args.provider != "deepseek" else os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        context_strategy=args.context_strategy,
        context_window=args.context_window if args.context_window > 0 else None,
        reserve_output_tokens=args.reserve_output_tokens,
        context_budget_bytes=args.context_budget,
        bytes_per_token=args.bytes_per_token,
        history_turns=args.history_turns,
        no_history_summary=args.no_history_summary,
        keep_recent_tools=args.keep_recent_tools,
        skill_mode=args.skill_mode,
        skills_dir=args.skills_dir,
        skill_threshold=args.skill_threshold,
        max_skills=args.max_skills,
        verifier_backend=args.verifier_backend,
        split=args.split,
        categories=tuple(args.categories) if args.categories else None,
        difficulties=tuple(args.difficulties) if args.difficulties else None,
        limit=args.limit,
        max_rounds=args.max_rounds,
        max_repeated_calls=args.max_repeated_calls,
        temperature=args.temperature,
        reasoning_effort=args.reasoning_effort,
        resume=not args.no_resume,
    )

    def log_progress(result: TaskEvalResult, idx: int, total: int) -> None:
        mark = "PASS" if result.verifier_passed else f"FAIL({result.failure_category})"
        print(
            f"[{idx}/{total}] {result.task_id} [{result.category}/{result.difficulty}] "
            f"{mark} | pub={int(result.public_verified)} agent={int(result.agent_completed)} "
            f"| rounds={result.model_calls} tools={result.tool_calls} "
            f"| tok={result.input_tokens}+{result.output_tokens} | {result.duration_ms / 1000:.1f}s",
            file=sys.stderr,
            flush=True,
        )

    summary, _ = EvalRunner(config, on_task_complete=log_progress).run()
    print(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
