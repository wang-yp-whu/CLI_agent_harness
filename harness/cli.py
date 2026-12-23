"""Command-line interface for the CLI Agent Harness."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from time import perf_counter

from .agent_loop import AgentLoop, AgentRunResult, Model, RunFields, has_resumable_turn
from .embeddings import (
    DEFAULT_EMBEDDING_BASE_URL, DEFAULT_EMBEDDING_MODEL, EmbeddingError, OllamaEmbeddingProvider,
)
from .config import DEFAULT_DEEPSEEK_MODEL, DEFAULT_MODEL_BASE_URL, RuntimeConfig, is_loopback_url
from .context import (
    DEFAULT_CONTEXT_STRATEGY, DEFAULT_SYSTEM_PROMPT, ContextStrategy, HistorySummarizer, ModelContext,
    RetrievedReference,
    context_input_json, context_json_fields,
)
from .context_pipeline import ModularContextStrategy, build_context_strategy
from .context_strategies import (
    DEFAULT_CONTEXT_BUDGET, BudgetHistoryStrategy, ContextBudgetError,
    ExtractiveHistorySummarizer, RecentTurnsStrategy, context_strategies,
    with_project_rules, with_retrieved_references, with_turn_skills,
)
from .chat_commands import ChatInspection, handle_chat_command
from .doctor import EMBEDDING_TIMEOUT, check_services
from .fake_model import respond
from .file_tools import register_file_tools
from .history_summarizer import HistorySummaryError, ModelHistorySummarizer
from .hooks import HookConfigError, HookEvent, Hooks
from .mcp_client import MCPError, MCPServerManager, MCPServiceStatus
from .memory import MemoryStore, retrieve_memory
from .model_adapter import DeepSeekModel, LocalSummaryModel, ModelAdapterError, OpenAICompatibleModel
from .permissions import ApprovalCallback, PermissionConfigError, PermissionPolicy
from .project_rules import ProjectRulesError, load_project_rules
from .python_tool import register_python_tool
from .retrieval import retrieve_references
from .run_log import JsonlRunLog, RunLogError, describe_context, open_run_log, replay_run_log
from .session import AssistantMessage, Session, ToolCall, ToolReceipt, ToolResultMessage, UserMessage
from .session_persistence import SessionPersistenceError, load_session, lock_session, save_session
from .settings import DEFAULTS as RUNTIME_DEFAULTS, apply_runtime_settings
from .shell_tool import register_shell_tool
from .skills import Skill, SkillCatalog, SkillError
from .skill_matching import (
    DEFAULT_SEMANTIC_THRESHOLD, QWEN3_EMBEDDING_THRESHOLD, QWEN3_QUERY_PREFIX,
    HybridSkillSelector, LexicalSkillSelector, SemanticSkillSelector, SkillMatchReport, SkillSelector,
)
from .tools import ToolRegistry, build_default_tool_registry
from .task_state import CheckpointError, pending_tools, task_state
from .token_budget import ESTIMATOR, BudgetReport, BudgetedContext, TokenBudget, TokenBudgetError
from .workspace import Workspace, WorkspaceError
from .web_search import register_web_search_tool


PROGRAM_DESCRIPTION = "由本地 LLM 驱动的 CLI Agent Harness"

type RetrieveReferences = Callable[[str], tuple[RetrievedReference, ...]]


class MemoryReadError(ValueError):
    pass


@dataclass
class TurnUsage:
    enabled: bool = True
    input_tokens: int = 0
    output_tokens: int = 0
    reported: int = 0
    missing: int = 0

    def record(self, input_tokens: int | None, output_tokens: int | None) -> None:
        if input_tokens is None or output_tokens is None:
            self.missing += 1
            return
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.reported += 1

    @contextmanager
    def report(self) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        self.input_tokens = self.output_tokens = self.reported = self.missing = 0
        start = perf_counter()
        try:
            yield
        finally:
            elapsed = perf_counter() - start
            detail = "Token 用量未报告"
            if self.reported:
                total = self.input_tokens + self.output_tokens
                detail = f"Token 输入 {self.input_tokens} · 输出 {self.output_tokens} · 合计 {total}"
            if self.missing:
                detail += f"（{self.missing} 次模型请求未报告完整用量）"
            print(f"[本轮] 耗时 {elapsed:.2f} 秒 · {detail}", file=sys.stderr, flush=True)


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser used by the command-line entry point."""
    parser = argparse.ArgumentParser(
        prog="python3 -m harness",
        description=PROGRAM_DESCRIPTION,
    )
    parser.add_argument("--config", metavar="PATH", help="读取运行设置 JSON；也可设置 HARNESS_CONFIG。")
    input_mode = parser.add_mutually_exclusive_group()
    input_mode.add_argument("--doctor", action="store_true", help="检查已配置的模型、摘要和本地 Embedding 服务。")
    input_mode.add_argument(
        "prompt",
        nargs="?",
        help="要发送给 Agent 的一条输入。省略时从标准输入读取。",
    )
    input_mode.add_argument(
        "--call-tool",
        metavar="NAME",
        help="直接执行一个内置工具。文件工具需要 --workspace 和 --file-tools。",
    )
    input_mode.add_argument(
        "--chat",
        action="store_true",
        help="开启多轮会话。输入 /help 查看交互命令，按 Ctrl+D 结束。也可逐行从标准输入读取。",
    )
    input_mode.add_argument(
        "--compare-context",
        metavar="PROMPT",
        help="用同一会话和输入对比所有上下文策略，以 JSON 输出。",
    )
    input_mode.add_argument(
        "--resume",
        action="store_true",
        help="从 --session 中恢复最近一个未完成的回合。",
    )
    input_mode.add_argument("--pending-tools", action="store_true", help="列出 --session 中状态未知的工具调用。")
    input_mode.add_argument("--task-status", action="store_true", help="以 JSON 查看 --session 最近一轮的任务状态。")
    input_mode.add_argument("--resolve-tool", metavar="CALL_ID", help="为首个待核对调用记录人工核对结果。")
    input_mode.add_argument("--memory-list", action="store_true", help="列出所选作用域的结构化记忆。")
    input_mode.add_argument("--memory-set", metavar="KEY", help="写入或更新所选作用域的记忆。")
    input_mode.add_argument("--memory-delete", metavar="KEY", help="删除一条工作区记忆。")
    parser.add_argument("--memory-value", metavar="TEXT", help="--memory-set 的记忆正文。")
    parser.add_argument("--memory-source", metavar="TEXT", help="--memory-set 的来源，默认用户显式设置。")
    parser.add_argument("--memory-scope", choices=("project", "global"), help="管理作用域，默认 project。")
    parser.add_argument("--memory-confidence", type=float, metavar="SCORE", help="记忆置信度，范围 0–1。")
    parser.add_argument("--memory-unconfirmed", action="store_true", help="保存待确认的条目，确认前不检索。")
    parser.add_argument("--memory-ttl-days", type=int, metavar="DAYS", help="从本次写入起生效的天数；0 清除有效期。")
    parser.add_argument("--memory-visibility", choices=("standard", "local-only"), help="设置记忆的模型可见范围。")
    parser.add_argument("--use-memory", action="store_true", help="将相关工作区记忆作为参考资料发送给所选模型。")
    parser.add_argument("--use-global-memory", action="store_true", help="与 --use-memory 一起检索全局记忆。")
    parser.add_argument(
        "--memory-matching",
        choices=("hybrid", "semantic", "lexical"),
        default="hybrid",
        help="长期记忆检索方式：hybrid（默认，向量+词法混合，失败显式回退词法）、semantic、lexical。",
    )
    parser.add_argument("--memory-tools", action="store_true", help="向 Agent 注册 memory_search 与 memory_propose 工具。")
    parser.add_argument("--memory-auto-extract", action="store_true", help="每轮回复后自动抽取候选长期记忆至待确认池。")
    parser.add_argument("--resolution-json", metavar="JSON",
                        help='人工核对结果，例如 {"content":"实际已创建","is_error":false}。')
    parser.add_argument("--python-tool", action="store_true",
                        help="启用 Docker 隔离的单文件 Python 验证，需要 --workspace。")
    parser.add_argument("--shell-tool", action="store_true",
                        help="启用离线容器的只读文件诊断，需要 --workspace 和本地 Docker。")
    parser.add_argument("--web-search", action="store_true",
                        help="启用 Brave 网页搜索工具；需要 BRAVE_SEARCH_API_KEY，查询将离开本机且每次调用都需确认。")
    parser.add_argument(
        "--provider",
        choices=("fake", "openai-compatible", "deepseek"),
        help="模型后端（默认 fake；本地兼容服务使用 openai-compatible；云端使用 deepseek）。",
    )
    parser.add_argument(
        "--model",
        type=str.strip,
        help=f"模型名称（openai-compatible 必填；deepseek 默认使用 {DEFAULT_DEEPSEEK_MODEL}）。",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help=f"openai-compatible 服务基地址（默认 {DEFAULT_MODEL_BASE_URL}）。",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        help=f"每次运行的模型调用轮数上限（默认 {RUNTIME_DEFAULTS['max_rounds']}）。",
    )
    parser.add_argument(
        "--session",
        metavar="PATH",
        help="从 PATH 恢复并保存检查点；--resume 继续最近未完成回合。工作区模式下，相对路径位于 sessions 目录。",
    )
    parser.add_argument(
        "--run-log",
        metavar="PATH",
        help="将运行元数据写入 JSONL；工作区模式下，相对路径位于 logs 目录。",
    )
    parser.add_argument("--replay", metavar="PATH", help="只读回放运行日志；输出 JSONL。")
    parser.add_argument(
        "--hooks-config",
        metavar="PATH",
        help="为单轮对话或 --chat 加载 Hook JSON 配置。",
    )
    parser.add_argument(
        "--permissions-config",
        metavar="PATH",
        help="为单轮对话或 --chat 加载工具权限 JSON 配置。",
    )
    parser.add_argument(
        "--mcp-config",
        metavar="PATH",
        help="启动或连接一个或多个可信的 MCP 服务（支持本地 stdio 与远程 Streamable HTTP）。未配置为只读的工具默认需要审批。",
    )
    parser.add_argument(
        "--skills-dir",
        action="append",
        metavar="PATH",
        help="技能目录，可重复指定；省略时工作区技能目录可供 --skill、--auto-skills 和 --list-skills 使用。",
    )
    parser.add_argument(
        "--skill",
        action="append",
        dest="skills",
        metavar="NAME",
        help="启用一个已发现的技能，可重复指定。",
    )
    parser.add_argument(
        "--auto-skills",
        action=argparse.BooleanOptionalAction,
        help="按每轮输入与 Skill description 的语义相似度选择并注入最多 3 个技能。",
    )
    parser.add_argument(
        "--skill-matching",
        choices=("semantic", "lexical", "hybrid"),
        default=None,
        help="自动技能匹配方法：semantic（默认，本地 Embedding）、lexical（纯本地词法）、hybrid（语义失败时显式回退）。",
    )
    parser.add_argument(
        "--skill-embedding-model",
        metavar="NAME",
        default=None,
        help=f"本地 Ollama Embedding 模型（默认 {DEFAULT_EMBEDDING_MODEL}；不会自动下载）。",
    )
    parser.add_argument(
        "--skill-embedding-url",
        metavar="URL",
        default=None,
        help=f"本机 Ollama 原生 API 地址（默认 {DEFAULT_EMBEDDING_BASE_URL}；仅允许 loopback）。",
    )
    parser.add_argument(
        "--skill-threshold",
        type=float,
        default=None,
        metavar="SCORE",
        help=f"语义相似度最低阈值，范围 0–1（默认模型 {QWEN3_EMBEDDING_THRESHOLD}，"
             f"其他模型 {DEFAULT_SEMANTIC_THRESHOLD}）。",
    )
    parser.add_argument(
        "--skill-debug",
        action="store_true",
        help="将自动匹配候选分数和选择理由以 JSON 输出到标准错误。",
    )
    parser.add_argument(
        "--list-skills",
        action="store_true",
        help="列出技能目录中发现的技能并退出。",
    )
    parser.add_argument(
        "--workspace",
        metavar="PATH",
        help="指定项目工作区根目录。",
    )
    parser.add_argument(
        "--file-tools",
        action="store_true",
        help="启用工作区内的文本文件工具。需要 --workspace，写入需要审批。",
    )
    parser.add_argument(
        "--retrieve-sessions",
        action="store_true",
        help="检索其他工作区会话的相关用户消息，并作为参考资料发给当前模型。需要 --workspace。",
    )
    input_mode.add_argument(
        "--workspace-init",
        action="store_true",
        help="创建工作区标准目录和配置后退出。",
    )
    input_mode.add_argument(
        "--workspace-info",
        action="store_true",
        help="以 JSON 显示工作区布局并退出。",
    )
    parser.add_argument(
        "--show-config",
        action="store_true",
        help="以 JSON 显示运行配置并退出。",
    )
    parser.add_argument(
        "--tool-args",
        default=None,
        metavar="JSON",
        help="工具参数 JSON（不传时默认为空对象）。",
    )
    parser.add_argument(
        "--context-strategy",
        choices=context_strategies.names,
        help=f"选择上下文组装策略（默认 {DEFAULT_CONTEXT_STRATEGY}）。",
    )
    parser.add_argument(
        "--context-budget",
        type=int,
        metavar="BYTES",
        help=f"budget 策略的输入 JSON 字节上限（默认 {DEFAULT_CONTEXT_BUDGET}）。",
    )
    parser.add_argument(
        "--history-turns",
        type=int,
        metavar="N",
        help="覆盖保留的已完成历史回合数（0 表示不带历史）。",
    )
    parser.add_argument(
        "--no-history-summary",
        action="store_true",
        default=None,
        help="关闭旧历史摘要生成。",
    )
    parser.add_argument(
        "--keep-recent-tools",
        type=int,
        metavar="K",
        help="当轮仅保留最新 K 条完整工具结果，更早结果折叠为单行元数据（0 关闭衰减）。",
    )
    parser.add_argument("--context-window", type=int, metavar="TOKENS",
                        help="启用请求预算；应与模型服务配置的窗口一致。")
    parser.add_argument("--reserve-output-tokens", type=int, metavar="TOKENS",
                        help="预留生成空间并限制生成长度，默认 1024；需要 --context-window。")
    parser.add_argument(
        "--summary-model",
        type=str.strip,
        metavar="NAME",
        help="使用指定的本地模型生成旧历史摘要。",
    )
    parser.add_argument(
        "--summary-base-url",
        metavar="URL",
        help=f"本地摘要服务地址（默认 {DEFAULT_MODEL_BASE_URL}）。",
    )
    parser.add_argument(
        "--show-context",
        action="store_true",
        help="对话时将上下文写入标准错误。对比模式下在 JSON 报告中包含完整上下文。",
    )
    parser.add_argument(
        "--no-turn-stats",
        action="store_true",
        help="关闭每轮耗时与 Token 统计，适用于需要单独解析 --show-context 输出的脚本。",
    )
    parser.add_argument(
        "--stream",
        action=argparse.BooleanOptionalAction,
        help="实时输出文本增量，并将工具进度写入标准错误。",
    )
    return parser


def read_prompt(prompt: str | None) -> str:
    """Return a prompt from the argument or one line of standard input."""
    if prompt is not None:
        return prompt.strip()

    if sys.stdin.isatty():
        print("请输入内容，按 Ctrl+C 退出：", end=" ", flush=True)
    return sys.stdin.readline().strip()


def _select_strategy(
    name: str,
    max_bytes: int,
    summarizer: HistorySummarizer,
    *,
    project_rules: str | None = None,
    history_turns: int | None = None,
    no_history_summary: bool = False,
    keep_recent_tools: int | None = None,
    watermark_bytes: int | None = None,
) -> ContextStrategy:
    return build_context_strategy(
        name,
        summarizer=summarizer,
        max_bytes=max_bytes,
        project_rules=project_rules,
        history_turns=history_turns,
        no_history_summary=no_history_summary,
        keep_recent_tools=keep_recent_tools,
        watermark_bytes=watermark_bytes,
    )


def _workspace_system_prompt(workspace: Workspace | None, *, file_tools: bool) -> str:
    if workspace is None:
        return DEFAULT_SYSTEM_PROMPT
    root = json.dumps(str(workspace.root), ensure_ascii=False).encode("utf-8", "backslashreplace").decode("utf-8")
    prompt = (
        f"{DEFAULT_SYSTEM_PROMPT}\n\n当前工作区的绝对路径（JSON 字符串）：{root}。"
        "用户询问工作区或工作区内文件的位置时，请给出绝对路径。"
    )
    if file_tools:
        prompt += "文件工具以此工作区为根目录。报告工具操作的文件位置时，请使用结果中的 absolute_path。"
    return prompt


def _compare_contexts(
    session: Session,
    prompt: str,
    *,
    tools: ToolRegistry,
    max_bytes: int,
    summarizer: HistorySummarizer,
    include_context: bool,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    project_rules: str | None = None,
    references: tuple[RetrievedReference, ...] = (),
    token_budget: TokenBudget | None = None,
) -> None:
    messages = (*session.messages, UserMessage(prompt))
    prior_turns = sum(isinstance(message, UserMessage) for message in session.messages)
    reports = []
    for name in context_strategies.names:
        strategy = _select_strategy(
            name, max_bytes, summarizer, project_rules=project_rules,
            watermark_bytes=(
                int(token_budget.input_limit * token_budget.bytes_per_token * 0.75)
                if token_budget is not None else None
            ),
        )
        strategy = with_retrieved_references(strategy, references)
        row: dict[str, object] = {"strategy": name}
        try:
            context = strategy.assemble(messages, system_prompt=system_prompt, tools=tools.definitions)
            if token_budget is not None:
                context, stats = token_budget.fit(context)
                row["token_budget"] = stats
        except ContextBudgetError as exc:
            row.update(error=str(exc), minimum_bytes=exc.required)
        except TokenBudgetError as exc:
            row.update(error=str(exc), token_budget=exc.report)
        else:
            retained = len(context.recent_turns)
            omitted = context.history_summary.omitted_turns if context.history_summary else prior_turns - retained
            if token_budget is not None:
                omitted += stats["dropped_turns"] if context.history_summary is not None else 0
            meta = describe_context(context, messages)
            row.update(
                input_bytes=len(context_input_json(context)),
                retained_turns=retained,
                summarized_turns=prior_turns - retained - omitted,
                omitted_turns=omitted,
                tool_results_folded=meta["tool_results_folded"],
                history_tools_stripped=meta["history_tools_stripped"],
            )
            if include_context:
                row["context"] = context
        reports.append(row)
    print(json.dumps(
        {"measurement": "context_json_utf8_bytes", "budget_bytes": max_bytes, "strategies": reports},
        ensure_ascii=False, indent=2, default=context_json_fields,
    ))


def _stream_to_stdout(model: Model) -> Model:
    """Render each model reply as it arrives while returning it to the loop."""
    def respond_with_output(context: ModelContext) -> AssistantMessage:
        last_text = ""

        def write(text: str) -> None:
            nonlocal last_text
            if text:
                print(text, end="", flush=True)
                last_text = text

        try:
            if isinstance(model, OpenAICompatibleModel):
                return model.stream(context, write)
            reply = model(context)
            write(reply.content)
            return reply
        finally:
            if last_text and not last_text.endswith("\n"):
                print(flush=True)

    return respond_with_output


def reply_to_user(
    session: Session,
    prompt: str | None,
    *,
    strategy: ContextStrategy,
    show_context: bool,
    tools: ToolRegistry,
    max_rounds: int,
    model: Model,
    provider: str = "fake",
    run_log: JsonlRunLog | None = None,
    stream: bool = False,
    hooks: Hooks | None = None,
    permissions: PermissionPolicy | None = None,
    approve_tool: ApprovalCallback | None = None,
    skill_catalog: SkillCatalog | None = None,
    skill_names: tuple[str, ...] = (),
    auto_skills: bool = False,
    skill_selector: SkillSelector | None = None,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    session_path: str | None = None,
    retrieve: RetrieveReferences | None = None,
    token_budget: TokenBudget | None = None,
    inspection: ChatInspection | None = None,
    before_context: Callable[[], None] | None = None,
) -> AgentRunResult:
    if prompt is not None and hooks is not None:
        hooks.emit(HookEvent.USER_INPUT)
    if prompt is not None:
        session.append(UserMessage(prompt))
    log_event = (
        run_log.for_turn(
            session_id=session.id, turn_id=sum(isinstance(message, UserMessage) for message in session.messages),
            provider=provider, strategy=strategy.name,
        ) if run_log else None
    )
    recovery = task_state(session) if prompt is None else None
    references = (recovery.reference(),) if recovery is not None else ()
    if log_event is not None and recovery is not None:
        log_event("recovery", {
            "action": "continue_from_checkpoint", "status": recovery.status,
            "completed_tools": len(recovery.completed), "verified_tools": len(recovery.verified),
            "last_checkpoint": recovery.last_checkpoint,
        })
    if retrieve is not None:
        query = prompt if prompt is not None else next(
            message.content for message in reversed(session.messages) if isinstance(message, UserMessage)
        )
        references += retrieve(query)
    strategy = with_retrieved_references(strategy, references)
    explicit_skills: tuple[Skill, ...] = ()
    active_skills: tuple[Skill, ...] = ()
    automatic_skills: tuple[Skill, ...] = ()
    if skill_catalog is not None:
        explicit_skills = skill_catalog.select(skill_names)
        active_skills = explicit_skills
        if auto_skills:
            query = prompt if prompt is not None else next(
                message.content for message in reversed(session.messages) if isinstance(message, UserMessage)
            )
            explicit_names = {skill.name for skill in explicit_skills}
            selector = skill_selector or LexicalSkillSelector()
            automatic_skills = tuple(
                skill for skill in selector.select(skill_catalog, query)
                if skill.name not in explicit_names
            )
            active_skills = explicit_skills + automatic_skills
    if skill_names:
        print(
            f"[Skill] 显式启用：{', '.join(skill.name for skill in explicit_skills)}",
            file=sys.stderr,
            flush=True,
        )
    if automatic_skills:
        method = "语义" if isinstance(skill_selector, SemanticSkillSelector) else (
            "自动" if isinstance(skill_selector, HybridSkillSelector) else "词法"
        )
        print(
            f"[Skill] {method}匹配：{', '.join(skill.name for skill in automatic_skills)}",
            file=sys.stderr,
            flush=True,
        )

    if isinstance(strategy, ModularContextStrategy) and strategy.policy.stable_system_prompt:
        effective_system_prompt = SkillCatalog.system_prompt(explicit_skills, base=system_prompt)
        auto_blocks = tuple(
            f'<skill name="{skill.name}">\n{skill.instructions}\n</skill>'
            for skill in automatic_skills
        )
        strategy = with_turn_skills(strategy, auto_blocks)
    else:
        effective_system_prompt = SkillCatalog.system_prompt(active_skills, base=system_prompt)

    round_number = 0
    budget_stats: BudgetReport | None = None

    def observe_context(context: ModelContext, current_round: int) -> None:
        nonlocal round_number
        round_number = current_round
        if show_context:
            print(json.dumps(context, ensure_ascii=False, default=context_json_fields), file=sys.stderr)
        if inspection is not None or log_event is not None:
            metadata: RunFields = {
                "round": current_round, **describe_context(context, session.messages),
                "skills": [skill.name for skill in active_skills],
            }
            if inspection is not None:
                inspection.latest_context = metadata
                inspection.active_skills = tuple(skill.name for skill in active_skills)
            if log_event is not None:
                log_event("context", metadata)

    def save_checkpoint(current: Session) -> None:
        if session_path is not None:
            save_session(current, session_path)

    if token_budget is not None:
        def report_budget(stats: BudgetReport) -> None:
            nonlocal budget_stats
            budget_stats = stats
            if inspection is not None:
                inspection.latest_budget = stats
            print(f"[预算] 输入估算 {stats['estimated_before']} → {stats['estimated_input']} / "
                  f"{stats['input_limit']} tokens · 生成预留 {stats['reserved_output']} · "
                  f"移除历史 {stats['dropped_turns']} 轮、参考 {stats['dropped_references']} 条 · "
                  f"摘要{'压缩' if stats['summary_clipped'] else '保留'}、"
                  f"裁剪工具结果 {stats['clipped_results']} 条",
                  file=sys.stderr)
            if log_event is not None:
                log_event("context_budget", {**stats, "round": round_number + 1})

        strategy = BudgetedContext(strategy, token_budget, report_budget)

    invoke_model = _stream_to_stdout(model) if stream else model

    def measured_model(context: ModelContext) -> AssistantMessage:
        outcome: RunFields = {}
        try:
            reply = invoke_model(context)
            if isinstance(model, OpenAICompatibleModel):
                outcome["validated_tool_calls"] = len(reply.tool_calls)
            return reply
        except ModelAdapterError as exc:
            outcome.update(failure_reason=exc.reason, http_status=exc.http_status)
            raise
        finally:
            if isinstance(model, OpenAICompatibleModel):
                actual_input, actual_output = model.last_usage
                if inspection is not None:
                    inspection.latest_usage = model.last_usage
                outcome.update(
                    actual_input=actual_input, actual_output=actual_output,
                    response_bytes=model.last_response_bytes, attempts=model.last_attempts,
                )
                if budget_stats is not None:
                    estimate = budget_stats["estimated_input"]
                    assert type(estimate) is int
                    outcome.update(
                        estimated_input=estimate,
                        estimate_minus_actual=estimate - actual_input if actual_input is not None else None,
                    )
                    if actual_input is not None and token_budget is not None and actual_input > token_budget.input_limit:
                        print("[预算] 服务实报输入超过本地输入预算；请核对服务窗口与估算误差。", file=sys.stderr)
            if log_event is not None and outcome:
                log_event("model_request", {**outcome, "round": round_number})

    def observe_event(event: str, fields: RunFields) -> None:
        if log_event is not None:
            log_event(event, fields)
        if stream and event in {"tool_start", "tool_end"}:
            name = fields["tool"] or "未知工具"
            status = "处理中" if event == "tool_start" else {
                "ok": "完成", "error": "失败", "cancelled": "已取消", "blocked": "已拦截",
                "denied": "权限拒绝", "approval_denied": "审批拒绝",
                "duplicate_skipped": "已跳过重复操作", "repeated_blocked": "已抑制重复调用",
            }.get(fields["status"], str(fields["status"]))
            print(f"[工具] {name} {status}", file=sys.stderr, flush=True)

    result = AgentLoop(
        model=measured_model,
        tools=tools,
        strategy=strategy,
        max_rounds=max_rounds,
        hooks=hooks,
        permissions=permissions,
        approve_tool=approve_tool,
        system_prompt=effective_system_prompt,
        before_context=before_context,
    ).run(
        session,
        on_context=observe_context,
        on_event=observe_event if stream or log_event is not None else None,
        on_checkpoint=save_checkpoint if session_path is not None else None,
        resume=prompt is None,
    )
    if inspection is not None:
        inspection.last_result = result
    if result.completed and not stream:
        assert result.final_message is not None
        print(result.final_message.content, flush=True)
    elif not result.completed:
        print(
            f"未完成：达到 --max-rounds={max_rounds}，尚未生成最终答复。",
            file=sys.stderr,
        )
        if session_path is not None:
            print("已保存检查点，可用 --session PATH --resume 继续。", file=sys.stderr)
    return result


def chat(
    session: Session,
    *,
    strategy: ContextStrategy,
    show_context: bool,
    tools: ToolRegistry,
    max_rounds: int,
    model: Model,
    turn_usage: TurnUsage,
    session_path: str | None = None,
    provider: str = "fake",
    run_log: JsonlRunLog | None = None,
    stream: bool = False,
    hooks: Hooks | None = None,
    permissions: PermissionPolicy | None = None,
    approve_tool: ApprovalCallback | None = None,
    skill_catalog: SkillCatalog | None = None,
    skill_names: tuple[str, ...] = (),
    auto_skills: bool = False,
    skill_selector: SkillSelector | None = None,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    retrieve: RetrieveReferences | None = None,
    token_budget: TokenBudget | None = None,
    inspection: ChatInspection | None = None,
    before_context: Callable[[], None] | None = None,
    get_strategy: Callable[[], ContextStrategy] | None = None,
) -> int:
    interactive = sys.stdin.isatty()
    all_turns_completed = True
    while True:
        if interactive:
            print("你> ", end="", file=sys.stderr, flush=True)
        line = sys.stdin.readline()
        if not line:
            return 0 if all_turns_completed else 1
        if prompt := line.strip():
            if inspection is not None and prompt.startswith("//"):
                prompt = prompt[1:]
            elif inspection is not None and prompt.startswith("/"):
                command_result = handle_chat_command(prompt, inspection, out=sys.stdout, err=sys.stderr)
                if command_result == "exit":
                    return 0 if all_turns_completed else 1
                continue
            current_strategy = get_strategy() if get_strategy is not None else strategy
            with turn_usage.report():
                result = reply_to_user(
                    session,
                    prompt,
                    strategy=current_strategy,
                    show_context=show_context,
                    tools=tools,
                    max_rounds=max_rounds,
                    model=model,
                    provider=provider,
                    run_log=run_log,
                    stream=stream,
                    hooks=hooks,
                    permissions=permissions,
                    approve_tool=approve_tool,
                    skill_catalog=skill_catalog,
                    skill_names=skill_names,
                    auto_skills=auto_skills,
                    skill_selector=skill_selector,
                    system_prompt=system_prompt,
                    session_path=session_path,
                    retrieve=retrieve,
                    token_budget=token_budget,
                    inspection=inspection,
                    before_context=before_context,
                )
            if session_path is not None and not result.completed:
                return 1
            all_turns_completed = all_turns_completed and result.completed


def approve_tool(call: ToolCall, preview: str | None = None) -> bool:
    if not sys.stdin.isatty():
        print(f"[审批] 工具 {call.name} 需要交互式终端确认。", file=sys.stderr, flush=True)
        return False
    if preview is None:
        arguments = json.dumps(call.arguments, ensure_ascii=False)
        arguments = "".join(char if char.isprintable() else ascii(char)[1:-1] for char in arguments)
        label = f"{call.name}({arguments})，允许？"
    else:
        print(f"[审批] {call.name}\n{preview}", file=sys.stderr)
        label = "运行以上只读命令？" if call.name == "run_shell" else "应用以上文件变更？"
    print(f"[审批] {label}[y/N] ", end="", file=sys.stderr, flush=True)
    try:
        answer = input()
    except EOFError:
        return False
    return answer.strip().lower() in {"y", "yes", "是", "允许"}


def call_tool(registry: ToolRegistry, name: str, raw_arguments: str) -> int:
    try:
        arguments = json.loads(raw_arguments)
    except json.JSONDecodeError as exc:
        print(f"错误：--tool-args 不是有效 JSON（{exc.msg}，第 {exc.lineno} 行第 {exc.colno} 列）。", file=sys.stderr)
        return 2

    call = ToolCall(id="cli-manual-call", name=name, arguments=arguments)
    result = registry.execute(call, approve=approve_tool)
    if result.is_error:
        print(f"工具错误：{result.content}", file=sys.stderr)
        return 2
    print(result.content)
    return 0


def _session_target(path: str) -> Path:
    target = Path(path).expanduser().resolve()
    if not path.strip() or target.is_dir() or target.name.casefold().endswith(".harness.lock"):
        raise SessionPersistenceError("--session 需要一个会话文件路径，且不能使用 .harness.lock 后缀。")
    return target


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    with ExitStack() as resources:
        return _main(argv, resources)


def _skill_threshold(explicit: float | None, model: str) -> float:
    if explicit is not None:
        return explicit
    return QWEN3_EMBEDDING_THRESHOLD if model == DEFAULT_EMBEDDING_MODEL else DEFAULT_SEMANTIC_THRESHOLD


def _main(argv: list[str] | None, resources: ExitStack) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.replay is not None:
        defaults = vars(parser.parse_args([]))
        if any(value != defaults[name] for name, value in vars(args).items() if name not in {"replay", "workspace"}):
            parser.error("--replay 只能额外指定 --workspace。")
        try:
            path = args.replay
            if args.workspace is not None:
                path = Workspace.open(args.workspace).resolve_run_log_path(path)
            replay_run_log(path, write=print, warn=lambda message: print(f"[回放] {message}", file=sys.stderr))
            return 0
        except KeyboardInterrupt:
            print("\n已取消。", file=sys.stderr)
            return 130
        except (RunLogError, WorkspaceError) as exc:
            print(f"运行日志回放失败：{exc}", file=sys.stderr)
            return 2

    if args.task_status:
        allowed = {"task_status", "session", "workspace"}
        defaults = vars(parser.parse_args([]))
        if args.session is None or any(value != defaults[name] for name, value in vars(args).items()
                                       if name not in allowed):
            parser.error("--task-status 需要 --session，只能额外指定 --workspace。")
        try:
            path = args.session
            if args.workspace is not None:
                path = Workspace.open(args.workspace).resolve_session_path(path)
            target = _session_target(path)
            print(task_state(load_session(target, missing_ok=False)).as_json())
            return 0
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"任务状态读取失败：{exc}", file=sys.stderr)
            return 2

    if args.doctor:
        allowed = RUNTIME_DEFAULTS.keys() | {"doctor", "config"}
        defaults = vars(parser.parse_args([]))
        if any(value != defaults[name] for name, value in vars(args).items() if name not in allowed):
            parser.error("--doctor 只能与运行设置一起使用，不读取会话、工作区或工具配置。")

    admin = any((args.call_tool is not None, args.workspace_init, args.workspace_info, args.list_skills,
                 args.pending_tools, args.resolve_tool is not None, args.memory_list,
                 args.memory_set is not None, args.memory_delete is not None))
    try:
        setting_sources = apply_runtime_settings(args, os.environ, enabled=not admin)
        config = RuntimeConfig(
            model=args.model,
            base_url=args.base_url,
            max_rounds=args.max_rounds,
            context_strategy=args.context_strategy,
            provider=args.provider,
        )
    except ValueError as exc:
        parser.error(str(exc))

    comparing = args.compare_context is not None
    resolving = args.pending_tools or args.resolve_tool is not None
    memory_admin = args.memory_list or args.memory_set is not None or args.memory_delete is not None
    if (args.use_memory or (memory_admin and args.memory_scope != "global")) and args.workspace is None:
        parser.error("项目记忆管理和对话检索需要 --workspace。")
    if args.memory_scope is not None and not memory_admin:
        parser.error("--memory-scope 适用于记忆管理。")
    if args.use_global_memory and not args.use_memory:
        parser.error("--use-global-memory 需要 --use-memory。")
    if (args.memory_tools or args.memory_auto_extract) and args.workspace is None:
        parser.error("--memory-tools 与 --memory-auto-extract 需要 --workspace。")
    if memory_admin and any((args.use_memory, args.retrieve_sessions, args.show_config, args.list_skills,
                             args.workspace_init, args.workspace_info, args.session is not None, args.stream,
                             args.auto_skills, args.skill_matching, args.skill_embedding_model,
                             args.skill_embedding_url, args.skill_threshold)):
        parser.error("请独立运行记忆管理命令。")
    if args.use_memory and (resolving or args.call_tool is not None or args.workspace_init
                            or args.workspace_info or args.list_skills):
        parser.error("--use-memory 适用于对话、恢复、上下文对比或 --show-config。")
    if (args.memory_value is not None) != (args.memory_set is not None):
        parser.error("--memory-set 需要 --memory-value。")
    if args.memory_set is None and any((args.memory_source is not None, args.memory_confidence is not None,
                                        args.memory_ttl_days is not None, args.memory_visibility is not None,
                                        args.memory_unconfirmed)):
        parser.error("记忆来源、置信度、确认状态、有效期和可见范围需要 --memory-set。")
    if resolving and (args.session is None or args.show_config or args.workspace_init or args.workspace_info):
        parser.error("--pending-tools/--resolve-tool 需要 --session，且应独立运行。")
    if (args.resolution_json is not None) != (args.resolve_tool is not None):
        parser.error("--resolve-tool 与 --resolution-json 必须一起使用。")
    if args.python_tool and (args.workspace is None or args.workspace_init or args.workspace_info or args.list_skills):
        parser.error("--python-tool 需要 --workspace，适用于对话和工具调用。")
    if args.shell_tool and (args.workspace is None or args.workspace_init or args.workspace_info
                            or args.list_skills or resolving or memory_admin):
        parser.error("--shell-tool 需要 --workspace，适用于对话、恢复、上下文对比或 --call-tool。")
    if args.web_search and (args.workspace_init or args.workspace_info or args.list_skills or resolving or memory_admin):
        parser.error("--web-search 适用于模型对话、恢复、上下文对比或 --call-tool。")
    token_budget = None
    if args.context_window is not None:
        if args.call_tool is not None or args.workspace_init or args.workspace_info or args.list_skills:
            parser.error("--context-window 适用于模型请求、上下文对比或 --show-config。")
        try:
            token_budget = TokenBudget(args.context_window, 1024 if args.reserve_output_tokens is None
                                       else args.reserve_output_tokens)
        except TokenBudgetError as exc:
            parser.error(str(exc))
    elif args.reserve_output_tokens is not None:
        parser.error("--reserve-output-tokens 需要 --context-window。")
    if args.resume and (args.session is None or args.show_config or args.list_skills):
        parser.error("--resume 需要 --session，且不能与 --show-config 或 --list-skills 一起使用。")
    if comparing and (args.show_config or not args.compare_context.strip()):
        parser.error("--compare-context 需要非空输入，且不能与 --show-config 一起使用。")
    if args.context_budget is not None and (
        args.context_budget < 1 or (not comparing and config.context_strategy != "budget")
    ):
        parser.error("--context-budget 必须是正整数，适用于 budget 策略或 --compare-context。")
    if args.summary_base_url is not None and args.summary_model is None:
        parser.error("--summary-base-url 需要 --summary-model。")
    if args.summary_model is not None and (
        args.call_tool is not None
        or (not comparing and (config.context_strategy in {"full", "dialogue_only", "tool_decay"} or args.no_history_summary))
    ):
        parser.error("--summary-model 适用于会生成摘要的策略或 --compare-context。")

    if args.run_log is not None and (args.call_tool is not None or args.show_config or comparing):
        parser.error("--run-log 适用于单轮对话和 --chat。")

    if args.hooks_config is not None and (args.call_tool is not None or args.show_config or comparing):
        parser.error("--hooks-config 适用于单轮对话和 --chat。")
    if args.permissions_config is not None and (args.call_tool is not None or args.show_config or comparing):
        parser.error("--permissions-config 适用于单轮对话和 --chat。")
    if args.mcp_config is not None and (args.call_tool is not None or args.show_config or comparing):
        parser.error("--mcp-config 适用于单轮对话和 --chat。")
    if args.list_skills and (args.prompt is not None or args.call_tool is not None or args.chat or comparing
                             or args.auto_skills):
        parser.error("--list-skills 不能与输入、--call-tool、--chat、--compare-context 或 --auto-skills 一起使用。")
    if args.show_config and (args.skills_dir is not None or args.skills or args.list_skills):
        parser.error("--show-config 不加载技能目录或具体技能。")
    needs_skill_dir = args.list_skills or args.skills or (args.auto_skills and not (args.show_config or args.doctor))
    if needs_skill_dir and args.skills_dir is None and args.workspace is None:
        parser.error("使用 --skill、--auto-skills 或 --list-skills 时需要 --skills-dir 或 --workspace。")
    if (args.skills_dir is not None or args.skills or args.auto_skills or args.list_skills
            or args.skill_matching is not None or args.skill_embedding_model is not None
            or args.skill_embedding_url is not None or args.skill_threshold is not None) and (
        args.call_tool is not None or comparing
    ):
        parser.error("技能参数适用于对话和 --list-skills。")
    if not args.auto_skills and any((
        args.skill_matching is not None, args.skill_embedding_model is not None,
        args.skill_embedding_url is not None, args.skill_threshold is not None, args.skill_debug,
    )):
        parser.error("--skill-matching、Embedding 参数、--skill-threshold 和 --skill-debug 需要 --auto-skills。")
    if args.auto_skills and (resolving or memory_admin):
        parser.error("--auto-skills 只适用于普通模型对话。")
    if args.skill_threshold is not None and not 0.0 <= args.skill_threshold <= 1.0:
        parser.error("--skill-threshold 必须在 0 到 1 之间。")
    if args.skill_matching == "lexical" and any((
        args.skill_embedding_model is not None, args.skill_embedding_url is not None,
        args.skill_threshold is not None,
    )):
        parser.error("词法匹配不使用 Embedding 参数或 --skill-threshold。")
    if args.file_tools and (
        args.workspace is None or args.workspace_init or args.workspace_info or args.list_skills
    ):
        parser.error("--file-tools 需要 --workspace，适用于对话、--resume、--compare-context 或 --call-tool。")
    if args.retrieve_sessions and (
        args.workspace is None or args.show_config or args.list_skills or args.call_tool is not None
        or args.workspace_init or args.workspace_info
    ):
        parser.error("--retrieve-sessions 需要 --workspace，适用于对话、--resume 或 --compare-context。")
    if args.workspace_init or args.workspace_info:
        if args.workspace is None:
            parser.error("--workspace-init/--workspace-info 需要 --workspace。")
        if args.show_config or any((
            args.list_skills, args.skills, args.skills_dir, args.auto_skills, args.skill_matching, args.skill_debug,
            args.skill_embedding_model, args.skill_embedding_url, args.skill_threshold,
            args.session is not None,
            args.run_log is not None, args.hooks_config is not None,
            args.permissions_config is not None, args.mcp_config is not None,
            args.stream, args.show_context,
        )):
            parser.error("--workspace-init/--workspace-info 不能与其他运行操作一起使用。")

    if args.session is not None and args.call_tool is not None:
        parser.error("--session 不能与 --call-tool 一起使用。")
    if args.tool_args is not None and args.call_tool is None:
        parser.error("--tool-args 只能与 --call-tool 一起使用。")

    if args.stream and (args.call_tool is not None or comparing):
        parser.error("--stream 适用于单轮对话和 --chat。")

    max_bytes = args.context_budget if args.context_budget is not None else DEFAULT_CONTEXT_BUDGET
    turn_usage = TurnUsage(enabled=not args.no_turn_stats)
    on_usage = turn_usage.record if turn_usage.enabled else None

    def report_request_usage(input_tokens: int | None, output_tokens: int | None) -> None:
        turn_usage.record(input_tokens, output_tokens)
        if token_budget is not None:
            print(f"[请求] 实报 Token 输入 {input_tokens if input_tokens is not None else '未知'} · "
                  f"输出 {output_tokens if output_tokens is not None else '未知'}", file=sys.stderr)

    request_usage = report_request_usage if turn_usage.enabled else None
    summarizer: HistorySummarizer = ExtractiveHistorySummarizer()
    summary_settings = None
    if args.summary_model is not None:
        summary_url = args.summary_base_url if args.summary_base_url is not None else DEFAULT_MODEL_BASE_URL
        summary_settings = (args.summary_model, summary_url)
        try:
            summarizer = ModelHistorySummarizer(LocalSummaryModel(
                model=args.summary_model, base_url=summary_url, on_usage=on_usage,
            ))
        except ValueError as exc:
            parser.error(str(exc))

    matching = (args.skill_matching or "semantic") if args.auto_skills else None
    embedding_provider = None
    embedding_model = args.skill_embedding_model or DEFAULT_EMBEDDING_MODEL
    embedding_url = args.skill_embedding_url or DEFAULT_EMBEDDING_BASE_URL
    if matching in {"semantic", "hybrid"}:
        try:
            probe_timeout = {"timeout": EMBEDDING_TIMEOUT} if args.doctor else {}
            embedding_provider = OllamaEmbeddingProvider(
                model=embedding_model, base_url=embedding_url,
                **probe_timeout,
            )
        except ValueError as exc:
            parser.error(str(exc))

    if args.doctor:
        try:
            checks = check_services(config, deepseek_api_key=os.getenv("DEEPSEEK_API_KEY", "").strip(),
                                    summary=summary_settings, embedding=embedding_provider)
        except KeyboardInterrupt:
            print("\n已取消诊断。", file=sys.stderr)
            return 130
        ok = all(check["status"] != "error" for check in checks)
        print(json.dumps({"ok": ok, "checks": checks}, ensure_ascii=False, indent=2))
        return 0 if ok else 1

    workspace = None
    if args.workspace is not None:
        try:
            workspace = Workspace.open(args.workspace, create=args.workspace_init)
            if args.workspace_init:
                workspace.initialize()
                workspace = Workspace.open(args.workspace)
            if args.workspace_init or args.workspace_info:
                print(json.dumps(workspace.info(), ensure_ascii=False, indent=2))
                return 0
        except WorkspaceError as exc:
            print(f"工作区错误：{exc}", file=sys.stderr)
            return 2

    if args.show_config:
        shown = asdict(config)
        shown.update(setting_sources=setting_sources, stream=args.stream, auto_skills=args.auto_skills)
        if matching is not None:
            shown["skill_matching"] = matching
        if embedding_provider is not None:
            shown.update(skill_embedding_model=embedding_model, skill_embedding_url=embedding_url,
                         skill_threshold=_skill_threshold(args.skill_threshold, embedding_model))
        if token_budget is not None:
            shown.update(context_window=token_budget.window, reserve_output_tokens=token_budget.output,
                         input_limit=token_budget.input_limit, token_estimator=ESTIMATOR)
        if config.context_strategy == "budget":
            shown["context_budget"] = max_bytes
        if args.summary_model is not None:
            shown.update(summary_model=args.summary_model, summary_base_url=summary_url)
        if workspace is not None:
            shown["workspace"] = workspace.info()
        if args.file_tools:
            shown["file_tools"] = True
        if args.python_tool:
            shown["python_tool"] = True
        if args.shell_tool:
            shown["shell_tool"] = True
        if args.web_search:
            shown["web_search"] = True
        if args.use_memory:
            shown["use_memory"] = True
        if args.use_global_memory:
            shown["use_global_memory"] = True
        print(json.dumps(shown, ensure_ascii=False, indent=2))
        return 0

    project_memory = MemoryStore.project(workspace.root) if workspace is not None else None
    global_memory = MemoryStore.global_store() if args.use_global_memory or args.memory_scope == "global" else None
    allow_local_memory = config.provider == "fake" or (
        config.provider == "openai-compatible" and is_loopback_url(config.base_url)
    )
    if memory_admin:
        memory = global_memory if args.memory_scope == "global" else project_memory
        assert memory is not None
        try:
            if args.memory_list:
                print(json.dumps([asdict(entry) for entry in memory.entries()], ensure_ascii=False, indent=2))
            elif args.memory_set is not None:
                memory.update(
                    args.memory_set, value=args.memory_value,
                    source=args.memory_source if args.memory_source is not None else "用户显式设置",
                    ttl_days=args.memory_ttl_days, confidence=args.memory_confidence,
                    confirmed=not args.memory_unconfirmed,
                    local_only=None if args.memory_visibility is None else args.memory_visibility == "local-only",
                )
                print("已保存记忆。")
            else:
                memory.update(args.memory_delete)
                print("已删除记忆。")
            return 0
        except (OSError, ValueError) as exc:
            print(f"记忆操作失败：{exc}", file=sys.stderr)
            return 2

    skill_catalog = None
    skill_names = tuple(args.skills or ())
    session_path, run_log_path = args.session, args.run_log
    hooks_config, permissions_config, mcp_config = args.hooks_config, args.permissions_config, args.mcp_config
    skills_dirs = tuple(args.skills_dir) if args.skills_dir is not None else None
    workspace_relative_log = False
    if workspace is not None:
        try:
            if session_path is not None:
                session_path = workspace.resolve_session_path(session_path)
            if run_log_path is not None:
                workspace_relative_log = not Path(run_log_path).expanduser().is_absolute()
                run_log_path = workspace.resolve_run_log_path(run_log_path)
            if hooks_config is not None:
                hooks_config = workspace.resolve_root_path(hooks_config, flag="--hooks-config")
            if permissions_config is not None:
                permissions_config = workspace.resolve_root_path(permissions_config, flag="--permissions-config")
            if mcp_config is not None:
                mcp_config = workspace.resolve_root_path(mcp_config, flag="--mcp-config")
            if skills_dirs is not None:
                skills_dirs = tuple(workspace.resolve_root_path(path, flag="--skills-dir") for path in skills_dirs)
            elif args.list_skills or skill_names or args.auto_skills:
                skills_dirs = (str(workspace.skills_dir),) if workspace.skills_dir.exists() else ()
        except (WorkspaceError, OSError, RuntimeError) as exc:
            print(f"工作区错误：{exc}", file=sys.stderr)
            return 2

    if skills_dirs is not None:
        try:
            skill_catalog = SkillCatalog.discover(skills_dirs)
            skill_catalog.select(skill_names)
        except SkillError as exc:
            print(f"技能加载失败：{exc}", file=sys.stderr)
            return 2
        if args.list_skills:
            print(json.dumps([
                {"name": skill.name, "description": skill.description, "path": str(skill.path)}
                for skill in skill_catalog.skills
            ], ensure_ascii=False, indent=2))
            return 0

    def report_skill_matches(report: SkillMatchReport) -> None:
        print("[Skill debug] " + json.dumps(asdict(report), ensure_ascii=False), file=sys.stderr, flush=True)

    run_log: JsonlRunLog | None = None
    skill_selector: SkillSelector | None = None
    embedding_config: RunFields | None = None
    if args.auto_skills:
        try:
            on_report = report_skill_matches if args.skill_debug else None
            lexical_selector = LexicalSkillSelector(on_report=on_report)
            if matching == "lexical":
                skill_selector = lexical_selector
            else:
                assert embedding_provider is not None
                use_qwen_profile = embedding_model == DEFAULT_EMBEDDING_MODEL
                semantic_selector = SemanticSkillSelector(
                    provider=embedding_provider,
                    threshold=_skill_threshold(args.skill_threshold, embedding_model),
                    query_prefix=QWEN3_QUERY_PREFIX if use_qwen_profile else "",
                    on_report=on_report,
                )
                embedding_config = {
                    "model": embedding_model, "threshold": semantic_selector.threshold,
                    "query_profile": "qwen" if use_qwen_profile else "plain", "endpoint": "loopback",
                }
                if matching == "hybrid":
                    def log_skill_fallback(exc: EmbeddingError) -> None:
                        print(f"[Skill] 本地语义匹配失败，显式回退到词法匹配：{exc}", file=sys.stderr, flush=True)
                        if run_log is not None:
                            run_log.session_event(session.id, "skill_fallback", status="lexical",
                                                  error_type=type(exc).__name__)

                    skill_selector = HybridSkillSelector(
                        semantic=semantic_selector,
                        lexical=lexical_selector,
                        on_fallback=log_skill_fallback,
                    )
                else:
                    skill_selector = semantic_selector
        except ValueError as exc:
            print(f"技能匹配配置错误：{exc}", file=sys.stderr)
            return 2

    system_prompt = _workspace_system_prompt(workspace, file_tools=args.file_tools)
    project_rules = None
    if workspace is not None and args.call_tool is None and not resolving:
        try:
            loaded_rules = load_project_rules(workspace.root)
        except ProjectRulesError as exc:
            print(f"项目规则加载失败：{exc}", file=sys.stderr)
            return 2
        if loaded_rules is not None:
            project_rules = loaded_rules.content
            print(f"[项目规则] 已加载 {str(loaded_rules.path)!r}（{loaded_rules.byte_size} 字节）",
                  file=sys.stderr, flush=True)
    registry = build_default_tool_registry()
    if args.file_tools:
        assert workspace is not None
        try:
            register_file_tools(registry, workspace)
        except OSError as exc:
            print(f"工作区文件工具初始化失败：{exc}", file=sys.stderr)
            return 2
    if args.python_tool:
        assert workspace is not None
        try:
            register_python_tool(registry, workspace)
        except OSError as exc:
            print(f"Python 工具初始化失败：{exc}", file=sys.stderr)
            return 2
    if args.shell_tool:
        assert workspace is not None
        try:
            register_shell_tool(registry, workspace)
        except (OSError, ValueError) as exc:
            print(f"只读容器工具初始化失败：{exc}", file=sys.stderr)
            return 2
    if args.web_search:
        api_key = os.environ.get("BRAVE_SEARCH_API_KEY", "")
        try:
            register_web_search_tool(registry, api_key=api_key)
        except ValueError as exc:
            print(f"网页搜索初始化失败：{exc}", file=sys.stderr)
            return 2
    if args.call_tool is not None:
        try:
            return call_tool(
                registry,
                args.call_tool,
                args.tool_args if args.tool_args is not None else "{}",
            )
        except KeyboardInterrupt:
            print("\n已取消。", file=sys.stderr)
            return 130
        except (OSError, UnicodeError) as exc:
            print(f"错误：标准输入或输出读写失败（{exc}）。", file=sys.stderr)
            return 1

    try:
        if session_path is not None and not comparing:
            target = _session_target(session_path)
            if (args.resume or resolving) and not target.exists():
                raise CheckpointError("没有可恢复的未完成回合。")
            session_path = str(target)
            resources.enter_context(lock_session(session_path))
        session = load_session(session_path) if session_path is not None else Session()
        if run_log_path is not None:
            if workspace_relative_log:
                try:
                    Path(run_log_path).parent.mkdir(parents=True, exist_ok=True)
                except OSError as exc:
                    raise RunLogError(f"无法创建工作区日志目录（{exc}）。") from exc
            run_log = resources.enter_context(open_run_log(
                run_log_path, session_path=session_path, warn=lambda message: print(message, file=sys.stderr),
            ))
            run_log.session_event(
                session.id, "runtime_config", provider=config.provider, model=config.model or "fake",
                endpoint="offline" if config.base_url is None else
                "loopback" if is_loopback_url(config.base_url) else "remote",
                stream=args.stream, context_strategy=config.context_strategy, summary_model=args.summary_model,
                context_window=args.context_window, reserved_output=token_budget.output if token_budget else None,
                skill_matching=(args.skill_matching or "semantic") if args.auto_skills else None,
                embedding=embedding_config,
            )
        if resolving:
            calls = pending_tools(session)
            if args.pending_tools:
                print(json.dumps([asdict(call) for call in calls], ensure_ascii=False, indent=2))
                return 0
            if not calls or calls[0].id != args.resolve_tool:
                raise CheckpointError("CALL_ID 必须是 --pending-tools 列出的第一个待核对调用。")
            resolution = json.loads(args.resolution_json)
            if (not isinstance(resolution, dict) or set(resolution) != {"content", "is_error"}
                    or not isinstance(resolution["content"], str) or type(resolution["is_error"]) is not bool
                    or not resolution["content"].strip() or len(resolution["content"]) > 8192):
                raise CheckpointError("核对结果需要非空 content（最多 8192 字符）和布尔值 is_error。")
            session.append(ToolResultMessage(calls[0].id, "[用户人工核对结果] " + resolution["content"],
                                             resolution["is_error"], ToolReceipt(
                                                 "human", "error" if resolution["is_error"] else "ok",
                                             )))
            save_session(session, session_path)
            print("已记录核对结果。全部调用核对后，可用 --session PATH --resume 继续。")
            return 0
        if session.local_only and not allow_local_memory:
            raise CheckpointError("此会话使用过仅本地记忆，请选择本地模型或新会话。")
        if session_path is not None and not comparing:
            resumable = has_resumable_turn(session)
            if args.resume and not resumable:
                raise CheckpointError("没有可恢复的未完成回合。")
            if not args.resume and resumable:
                raise CheckpointError("最近一轮尚未完成。请用 --session PATH --resume 继续，或指定新会话文件。")
    except CheckpointError as exc:
        if run_log is not None:
            run_log.session_event(session.id, "checkpoint_error", stage="resume_check", error_type=type(exc).__name__)
        print(f"检查点错误：{exc}", file=sys.stderr)
        return 2
    except RunLogError as exc:
        print(f"运行日志错误：{exc}", file=sys.stderr)
        return 2
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"会话加载失败：{exc}", file=sys.stderr)
        return 2

    retrieve: RetrieveReferences | None = None
    mem_store_v3 = None
    global_mem_store_v3 = None
    mem_retriever_v3 = None
    mem_consolidator_v3 = None
    mem_embed_provider = None
    if args.use_memory or args.memory_tools or args.memory_auto_extract or args.retrieve_sessions:
        from .memory_engine import (
            DualTrackMemoryRetriever,
            HybridMemoryRetriever,
            MemoryConsolidator,
            MemoryStoreV3,
            MemoryVectorIndex,
            SessionSummaryIndex,
            register_memory_tools,
        )

        if workspace is not None:
            mem_store_v3 = MemoryStoreV3.project(workspace.root)
            mem_index_v3 = MemoryVectorIndex(workspace.root / ".harness" / "memory_index.sqlite3")
        else:
            mem_index_v3 = None
        if args.use_global_memory:
            global_mem_store_v3 = MemoryStoreV3.global_store()
        if args.memory_matching in {"hybrid", "semantic"} and config.provider != "fake":
            try:
                mem_embed_provider = embedding_provider or OllamaEmbeddingProvider(
                    model=embedding_model, base_url=embedding_url,
                )
            except ValueError:
                mem_embed_provider = None
        mem_retriever_v3 = HybridMemoryRetriever(
            provider=mem_embed_provider,
            model_name=embedding_model,
            index=mem_index_v3,
            mode=args.memory_matching,
            on_fallback=lambda reason: print(f"[记忆] 本地语义检索不可用，已回退至词法模式：{reason}", file=sys.stderr),
        )
        mem_consolidator_v3 = MemoryConsolidator(
            provider=mem_embed_provider,
            model_name=embedding_model,
            index=mem_index_v3,
        )
        if args.memory_tools and mem_store_v3 is not None:
            register_memory_tools(
                registry,
                project_store=mem_store_v3,
                global_store=global_mem_store_v3,
                retriever=mem_retriever_v3,
                consolidator=mem_consolidator_v3,
                allow_local=allow_local_memory,
            )

    if args.retrieve_sessions or args.use_memory:
        session_idx = (
            SessionSummaryIndex(workspace.root / ".harness" / "session_index.sqlite3")
            if args.retrieve_sessions and workspace is not None
            else None
        )
        dual_retriever = DualTrackMemoryRetriever(
            memory_retriever=mem_retriever_v3 if args.use_memory else None,
            project_store=mem_store_v3 if args.use_memory else None,
            global_store=global_mem_store_v3 if args.use_memory else None,
            session_index=session_idx,
            session_dir=workspace.session_dir if args.retrieve_sessions and workspace is not None else None,
            embedding_provider=mem_embed_provider,
            embedding_model=embedding_model,
            relative_score_ratio=0.72,
            chronological_sessions=True,
        )

        def mark_local_reference() -> None:
            session.local_only = True

        def dual_retrieve(prompt: str) -> tuple[RetrievedReference, ...]:
            try:
                res = dual_retriever.retrieve(
                    prompt,
                    current_session=session_path,
                    allow_local=allow_local_memory,
                    on_local_reference=mark_local_reference,
                )
            except (OSError, ValueError) as exc:
                raise MemoryReadError(f"记忆读取失败：{exc}") from exc
            if res.memory_result is not None:
                if res.memory_result.conflicts:
                    print(
                        f"[记忆] {res.memory_result.conflicts} 条相关的全局记忆被同键项目记忆覆盖。",
                        file=sys.stderr,
                    )
                if res.memory_result.withheld:
                    print(
                        f"[记忆] 已过滤 {res.memory_result.withheld} 条匹配到键的仅本地记忆。",
                        file=sys.stderr,
                    )
            return res.references

        retrieve = dual_retrieve

    if comparing:
        try:
            prompt = args.compare_context.strip()
            _compare_contexts(
                session, prompt, tools=registry, max_bytes=max_bytes,
                summarizer=summarizer, include_context=args.show_context, system_prompt=system_prompt,
                project_rules=project_rules,
                references=retrieve(prompt) if retrieve is not None else (),
                token_budget=token_budget,
            )
        except KeyboardInterrupt:
            print("\n已取消。", file=sys.stderr)
            return 130
        except (HistorySummaryError, MemoryReadError, ModelAdapterError) as exc:
            print(f"上下文对比失败：{exc}", file=sys.stderr)
            return 1
        return 0

    watermark_bytes = (
        int(token_budget.input_limit * token_budget.bytes_per_token * 0.75)
        if token_budget is not None else None
    )
    strategy_holder: list[ContextStrategy] = [
        _select_strategy(
            config.context_strategy,
            max_bytes,
            summarizer,
            project_rules=project_rules,
            history_turns=args.history_turns,
            no_history_summary=bool(args.no_history_summary),
            keep_recent_tools=args.keep_recent_tools,
            watermark_bytes=watermark_bytes,
        )
    ]
    strategy = strategy_holder[0]
    output_limit = token_budget.output if token_budget is not None else None
    model: Model
    if config.provider == "deepseek":
        try:
            model = DeepSeekModel(
                model=config.model, api_key=os.getenv("DEEPSEEK_API_KEY", "").strip(),
                on_usage=request_usage, max_output_tokens=output_limit,
            )
        except ValueError as exc:
            parser.error(str(exc))
    elif config.provider == "openai-compatible":
        model = OpenAICompatibleModel(model=config.model, base_url=config.base_url,
                                      on_usage=request_usage, max_output_tokens=output_limit)
    else:
        model = respond

    mcp_manager = None
    if mcp_config is not None:
        try:
            def on_mcp_status(status: MCPServiceStatus) -> None:
                if run_log is not None:
                    run_log.session_event(
                        session.id, "mcp_status", service=status.name, transport=status.transport,
                        prefix=status.prefix, status=status.status, tool_count=status.tool_count,
                        capabilities=list(status.capabilities), stage=status.stage,
                        error_type=status.error_type, restart_count=status.restart_count,
                        health=status.health, latency_ms=status.latency_ms, restart_blocked=status.restart_blocked,
                    )

            mcp_manager = MCPServerManager.load(
                mcp_config, warn=lambda message: print(f"[MCP] {message}", file=sys.stderr),
            )
            if run_log is not None:
                run_log.add_secrets(mcp_manager.secret_values())
            resources.callback(mcp_manager.close)
            registered = mcp_manager.connect_and_register(registry, on_status=on_mcp_status,
                                                          allow_unavailable=args.chat)
            ready_count = sum(item.status == "ready" for item in mcp_manager.statuses())
            print(f"[MCP] 已加载 {ready_count} 个服务、{len(registered)} 个工具：{', '.join(registered) or '无'}", file=sys.stderr)
            if ready_count == 0:
                print("[MCP] 所有服务均未就绪；用 /mcp 查看，再用 /mcp restart 服务名 恢复。", file=sys.stderr)
        except KeyboardInterrupt:
            print("\n已取消。", file=sys.stderr)
            return 130
        except (MCPError, OSError, ValueError) as exc:
            if mcp_manager is None and run_log is not None:
                run_log.session_event(session.id, "mcp_status", status="error", stage="config",
                                      error_type=type(exc).__name__)
            print(f"MCP 加载失败：{exc}", file=sys.stderr)
            return 2

    accepts_mcp_name = mcp_manager.accepts_tool_name if mcp_manager is not None else None
    hooks = None
    if hooks_config is not None:
        try:
            hooks = Hooks.load(
                hooks_config,
                tool_names=set(registry.names),
                accepts_tool_name=accepts_mcp_name,
                write_trace=lambda record: print(record, file=sys.stderr, flush=True),
            )
        except HookConfigError as exc:
            print(f"Hook 配置错误：{exc}", file=sys.stderr)
            return 2

    permissions = None
    if permissions_config is not None:
        try:
            permissions = PermissionPolicy.load(
                permissions_config,
                tool_names=set(registry.names),
                accepts_tool_name=accepts_mcp_name,
            )
        except PermissionConfigError as exc:
            print(f"权限配置错误：{exc}", file=sys.stderr)
            return 2

    end_reason = None
    try:
        end_reason = "error"
        if args.chat:
            chat_inspection = ChatInspection(
                session=session, tools=registry, provider=config.provider, model=config.model or "fake",
                strategy=strategy_holder[0].name, max_rounds=config.max_rounds, token_budget=token_budget,
                context_budget_bytes=max_bytes if config.context_strategy == "budget" else None,
                workspace_root=workspace.root if workspace is not None else None,
                session_path=session_path, permissions=permissions, skill_catalog=skill_catalog,
                explicit_skills=skill_names,
                skill_matching=(args.skill_matching or "semantic") if args.auto_skills else None,
                mcp_statuses=mcp_manager.statuses if mcp_manager is not None else None,
                mcp_check=mcp_manager.check_health if mcp_manager is not None else None,
                mcp_restart=mcp_manager.restart if mcp_manager is not None else None,
                memory_store=mem_store_v3,
                global_memory_store=global_mem_store_v3,
                memory_retriever=mem_retriever_v3,
                memory_consolidator=mem_consolidator_v3,
                allow_local_memory=allow_local_memory,
            )

            def _switch_chat_strategy(target_name: str) -> str:
                if target_name not in context_strategies.names:
                    options = ", ".join(context_strategies.names)
                    raise ValueError(f"未知上下文策略 {target_name!r}；可用策略：{options}。")
                new_strategy = _select_strategy(
                    target_name,
                    max_bytes,
                    summarizer,
                    project_rules=project_rules,
                    history_turns=args.history_turns,
                    no_history_summary=bool(args.no_history_summary),
                    keep_recent_tools=args.keep_recent_tools,
                    watermark_bytes=watermark_bytes,
                )
                strategy_holder[0] = new_strategy
                chat_inspection.strategy = new_strategy.name
                return f"已切换上下文策略为：{new_strategy.name}（下一轮生效，原始会话历史保持无损）。"

            def _compact_chat_context() -> str:
                current = strategy_holder[0]
                if isinstance(current, ModularContextStrategy) and current.request_compact():
                    return "已安排在下一轮发送前执行一次冻结归档（cache_friendly checkpoint）。"
                return f"当前策略 {current.name!r} 不使用冻结归档锚点；可先执行 `/context mode cache_friendly`。"

            def _chat_cache_status() -> dict[str, int] | None:
                current = strategy_holder[0]
                if isinstance(current, ModularContextStrategy) and current.checkpoint_state is not None:
                    return {
                        "compacted_until_turn": current.checkpoint_state.compacted_until_turn,
                        "compaction_count": current.checkpoint_state.compaction_count,
                    }
                return None

            chat_inspection.switch_strategy = _switch_chat_strategy
            chat_inspection.compact_context = _compact_chat_context
            chat_inspection.cache_status = _chat_cache_status

            code = chat(
                session,
                strategy=strategy_holder[0],
                show_context=args.show_context,
                tools=registry,
                max_rounds=config.max_rounds,
                model=model,
                turn_usage=turn_usage,
                provider=config.provider,
                run_log=run_log,
                stream=args.stream,
                session_path=session_path,
                hooks=hooks,
                permissions=permissions,
                approve_tool=approve_tool,
                skill_catalog=skill_catalog,
                skill_names=skill_names,
                auto_skills=args.auto_skills,
                skill_selector=skill_selector,
                system_prompt=system_prompt,
                retrieve=retrieve,
                token_budget=token_budget,
                before_context=mcp_manager.refresh_tools if mcp_manager is not None else None,
                inspection=chat_inspection,
                get_strategy=lambda: strategy_holder[0],
            )
            end_reason = "max_rounds" if session_path is not None and code == 1 else "eof"
            return code
        prompt = None if args.resume else read_prompt(args.prompt)
        if prompt == "":
            print("错误：输入不能为空。", file=sys.stderr)
            end_reason = "empty_input"
            return 2
        with turn_usage.report():
            result = reply_to_user(
                session,
                prompt,
                strategy=strategy,
                show_context=args.show_context,
                tools=registry,
                max_rounds=config.max_rounds,
                model=model,
                provider=config.provider,
                run_log=run_log,
                stream=args.stream,
                hooks=hooks,
                permissions=permissions,
                approve_tool=approve_tool,
                skill_catalog=skill_catalog,
                skill_names=skill_names,
                auto_skills=args.auto_skills,
                skill_selector=skill_selector,
                system_prompt=system_prompt,
                session_path=session_path,
                retrieve=retrieve,
                token_budget=token_budget,
                before_context=mcp_manager.refresh_tools if mcp_manager is not None else None,
            )
        if args.memory_auto_extract and mem_store_v3 is not None and mem_consolidator_v3 is not None and result.completed and result.final_message is not None:
            from .memory_engine import MemoryExtractor

            extractor = MemoryExtractor(model)
            extracted = extractor.extract(
                user_prompt=prompt or "",
                assistant_reply=result.final_message.content,
                local_only=session.local_only,
            )
            saved = 0
            for cand in extracted:
                decision = mem_consolidator_v3.consolidate(mem_store_v3, cand, target_status="pending")
                if decision.action != "NOOP":
                    saved += 1
            if saved:
                print(f"[记忆] 已自动抽取 {saved} 条候选记忆至待确认池（可用 /memory pending 查看）。", file=sys.stderr)
        end_reason = result.stop_reason
        return 0 if result.completed else 1
    except KeyboardInterrupt:
        if end_reason is not None:
            end_reason = "cancelled"
        print("\n已取消。", file=sys.stderr)
        return 130
    except CheckpointError as exc:
        print(f"检查点错误：{exc}", file=sys.stderr)
        return 2
    except EmbeddingError as exc:
        if run_log is not None:
            run_log.session_event(session.id, "run_setup_error", stage="skill_matching", error_type=type(exc).__name__)
        model_name = args.skill_embedding_model or DEFAULT_EMBEDDING_MODEL
        print(
            f"技能语义匹配失败：{exc}。请检查本地 Ollama 服务并自行安装模型（如 ollama pull {model_name}）；"
            "本程序不会自动下载模型。也可显式使用 --skill-matching lexical 离线运行，"
            "或用 hybrid 启用并提示词法回退。",
            file=sys.stderr,
        )
        return 1
    except (ContextBudgetError, TokenBudgetError, HistorySummaryError, MemoryReadError) as exc:
        if run_log is not None and isinstance(exc, MemoryReadError):
            run_log.session_event(session.id, "run_setup_error", stage="retrieval", error_type=type(exc).__name__)
        print(f"上下文组装失败：{exc}", file=sys.stderr)
        return 1
    except ModelAdapterError as exc:
        print(f"模型调用失败：{exc}", file=sys.stderr)
        if session_path is not None and has_resumable_turn(session):
            print("已保存检查点，可用 --session PATH --resume 继续。", file=sys.stderr)
        return 1
    except (OSError, UnicodeError, SessionPersistenceError) as exc:
        print(f"错误：标准输入或输出或会话文件读写失败（{exc}）。", file=sys.stderr)
        return 1
    finally:
        if hooks is not None and end_reason is not None:
            hooks.emit(HookEvent.SESSION_END, reason=end_reason)

    return 0
