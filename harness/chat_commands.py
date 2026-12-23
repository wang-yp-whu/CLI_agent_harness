"""Inspection and service diagnostics available inside an interactive chat."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TextIO

from .agent_loop import AgentRunResult, RunFields
from .context import clip_text, split_turns
from .context_pipeline import BUILTIN_POLICIES
from .mcp_client import MCPServiceStatus
from .permissions import PermissionAction, PermissionPolicy
from .session import AssistantMessage, Session, ToolCall, ToolResultMessage, UserMessage
from .skills import SkillCatalog
from .task_state import CheckpointError, task_state
from .token_budget import BudgetReport, TokenBudget
from .tools import ToolRegistry


ChatCommandResult = Literal["handled", "exit"]


@dataclass(slots=True)
class ChatInspection:
    """Mutable, model-free state exposed by chat inspection commands."""

    session: Session
    tools: ToolRegistry
    provider: str
    model: str
    strategy: str
    max_rounds: int
    token_budget: TokenBudget | None
    context_budget_bytes: int | None
    workspace_root: Path | None
    session_path: str | None
    permissions: PermissionPolicy | None
    skill_catalog: SkillCatalog | None
    explicit_skills: tuple[str, ...]
    skill_matching: str | None
    mcp_statuses: Callable[[], tuple[MCPServiceStatus, ...]] | None = None
    mcp_check: Callable[[str | None], tuple[MCPServiceStatus, ...]] | None = None
    mcp_restart: Callable[[str], MCPServiceStatus] | None = None
    active_skills: tuple[str, ...] = ()
    latest_context: RunFields | None = None
    latest_budget: BudgetReport | None = None
    latest_usage: tuple[int | None, int | None] = (None, None)
    last_result: AgentRunResult | None = None
    memory_store: object | None = None
    global_memory_store: object | None = None
    memory_retriever: object | None = None
    memory_consolidator: object | None = None
    allow_local_memory: bool = True
    latest_memory_hits: tuple[dict[str, object], ...] = ()
    switch_strategy: Callable[[str], str] | None = None
    compact_context: Callable[[], str] | None = None
    cache_status: Callable[[], dict[str, int] | None] | None = None


_COMMAND_HELP = {
    "/help": "显示可用交互命令；`/help COMMAND` 显示单个命令说明。",
    "/status": "显示模型、上下文窗口、会话、工作区和最近一次运行状态。",
    "/context": "查看或切换上下文策略：`/context [list|mode <策略>|compact]`。",
    "/tools": "列出工具的用途、参数 schema 和有效权限。",
    "/skills": "列出已发现的技能、显式配置和最近一次激活情况。",
    "/memory": "管理与检索长期记忆：`/memory [list|index|pending|confirm|reject|add|forget|search|reindex|stats]`。",
    "/diff": "查看最近一次成功写入的文件差异摘要。",
    "/history": "显示当前会话最近几轮的消息摘要。",
    "/checkpoint": "显示当前任务检查点、工具状态和下一步建议。",
    "/mcp": "查看 MCP 服务；`/mcp check [服务名]` 探测，`/mcp restart 服务名` 恢复。",
    "/exit": "结束交互会话（也可使用 `/quit` 或 Ctrl+D）。",
    "/quit": "结束交互会话（也可使用 `/exit` 或 Ctrl+D）。",
}


def handle_chat_command(
    line: str,
    state: ChatInspection,
    *,
    out: TextIO,
    err: TextIO,
) -> ChatCommandResult:
    """Handle one slash command without invoking a model or a tool."""
    name, *args = line.split(maxsplit=2)
    command = name.casefold()
    if command in {"/exit", "/quit"}:
        if args:
            print(f"用法：{command}", file=err)
            return "handled"
        print("已结束交互会话。", file=out)
        return "exit"
    if command == "/help":
        _help(args, out=out, err=err)
    elif command == "/status":
        _status(state, args, out=out, err=err)
    elif command == "/context":
        _context(state, args, out=out, err=err)
    elif command == "/tools":
        _tools(state, args, out=out, err=err)
    elif command == "/skills":
        _skills(state, args, out=out, err=err)
    elif command == "/memory":
        _memory(state, args, out=out, err=err)
    elif command == "/diff":
        _diff(state, args, out=out, err=err)
    elif command == "/history":
        _history(state, args, out=out, err=err)
    elif command == "/checkpoint":
        _checkpoint(state, args, out=out, err=err)
    elif command == "/mcp":
        _mcp(state, args, out=out, err=err)
    else:
        print(f"未知命令：{_inline(name)}。输入 /help 查看可用命令。", file=err)
    return "handled"


def _expects_no_args(command: str, args: list[str], *, err: TextIO) -> bool:
    if args:
        print(f"用法：{command}", file=err)
        return False
    return True


def _inline(text: str, limit: int = 240) -> str:
    return "".join(char if char.isprintable() else ascii(char)[1:-1] for char in clip_text(text, limit))


def _help(args: list[str], *, out: TextIO, err: TextIO) -> None:
    if not args:
        print("可用交互命令（不调用模型）：", file=out)
        for command in ("/help", "/status", "/context", "/tools", "/skills", "/memory", "/diff",
                        "/history", "/checkpoint", "/mcp", "/exit"):
            print(f"  {command:<12} {_COMMAND_HELP[command]}", file=out)
        print("以 // 开头可将前导 / 作为普通消息发送。", file=out)
        return
    if len(args) != 1:
        print("用法：/help [COMMAND]", file=err)
        return
    command = args[0].casefold()
    if not command.startswith("/"):
        command = "/" + command
    description = _COMMAND_HELP.get(command)
    if description is None:
        print(f"未知命令：{_inline(args[0])}。输入 /help 查看可用命令。", file=err)
        return
    print(f"{command}：{description}", file=out)


def _status(state: ChatInspection, args: list[str], *, out: TextIO, err: TextIO) -> None:
    if not _expects_no_args("/status", args, err=err):
        return
    report = state.latest_budget
    result = state.last_result
    try:
        current_task = task_state(state.session).status
    except CheckpointError:
        current_task = "状态不可解析"
    print("Harness 状态", file=out)
    print(f"  provider: {state.provider}", file=out)
    print(f"  model: {_inline(state.model)}", file=out)
    print(f"  strategy: {state.strategy}", file=out)
    print(f"  max_rounds: {state.max_rounds}", file=out)
    if state.token_budget is None:
        print("  context_window: 未启用请求预算", file=out)
    else:
        print(f"  context_window: {state.token_budget.window} tokens", file=out)
        print(f"  input_limit: {state.token_budget.input_limit} tokens", file=out)
        print(f"  reserved_output: {state.token_budget.output} tokens", file=out)
    if state.context_budget_bytes is not None:
        print(f"  context_budget: {state.context_budget_bytes} bytes", file=out)
    print(f"  workspace: {_inline(str(state.workspace_root), 4096) if state.workspace_root else '未设置'}", file=out)
    print(f"  session: {_inline(state.session_path, 4096) if state.session_path else '内存会话'}", file=out)
    print(f"  session_id: {state.session.id}", file=out)
    print(f"  messages: {len(state.session.messages)}", file=out)
    print(f"  turns: {sum(isinstance(message, UserMessage) for message in state.session.messages)}", file=out)
    print(f"  tools: {len(state.tools.names)}", file=out)
    print(f"  active_skills: {', '.join(state.active_skills) or '无'}", file=out)
    print(f"  task_status: {current_task}", file=out)
    if report is not None:
        print(f"  latest_estimated_input: {report['estimated_input']} tokens", file=out)
    if result is not None:
        print(f"  latest_run: {result.stop_reason}, model_calls={result.model_calls}, "
              f"tool_calls={result.tool_calls}", file=out)
    else:
        print("  latest_run: 尚未运行模型", file=out)


def _context(state: ChatInspection, args: list[str], *, out: TextIO, err: TextIO) -> None:
    if args:
        sub = args[0].casefold()
        rest = args[1:]
        if sub == "list":
            if rest:
                print("用法：/context list", file=err)
                return
            print("可用上下文策略：", file=out)
            for name in ("default", "dialogue_only", "tool_decay", "cache_friendly", "recent5", "full", "budget"):
                policy = BUILTIN_POLICIES.get(name)
                if policy is None:
                    continue
                marker = "*" if state.strategy == name else "-"
                print(f"  {marker} {name:<15} {policy.description}", file=out)
            return
        if sub == "mode":
            if len(rest) != 1:
                print("用法：/context mode <策略名>（用 /context list 查看可用策略）", file=err)
                return
            if state.switch_strategy is None:
                print("当前会话不支持动态切换上下文策略。", file=err)
                return
            target = rest[0].strip()
            try:
                message = state.switch_strategy(target)
            except ValueError as exc:
                print(f"切换失败：{exc}", file=err)
                return
            print(message, file=out)
            return
        if sub == "compact":
            if rest:
                print("用法：/context compact", file=err)
                return
            if state.compact_context is None:
                print("当前会话不支持手动归档上下文。", file=err)
                return
            print(state.compact_context(), file=out)
            return
        print("用法：/context [list|mode <策略名>|compact]", file=err)
        return

    context = state.latest_context
    if context is None:
        print(f"当前策略：{state.strategy}。尚未组装过模型上下文，先输入一条消息后再使用 /context。", file=out)
        return
    parts = context["estimated_tokens_by_layer"]
    assert isinstance(parts, dict)
    estimated = sum(parts.values())
    limit = state.token_budget.input_limit if state.token_budget else None
    limit_text = f" / {limit}" if limit is not None else ""
    print("最近一次模型上下文", file=out)
    print(f"  strategy: {state.strategy}", file=out)
    print(f"  round: {context['round']}", file=out)
    print(f"  estimated_input: {estimated} tokens{limit_text}", file=out)
    for name, tokens in parts.items():
        if name == "turn_skills" and tokens == 0:
            continue
        print(f"  {name}: {tokens}", file=out)
    for name in ("summary_kind", "summary_excerpts", "summary_omitted_turns", "history_turns", "older_turns",
                 "tool_results_clipped", "tool_results_folded", "history_tools_stripped", "dynamic_layers_placement"):
        if name in context:
            print(f"  {name}: {context[name]}", file=out)
    cache_info = state.cache_status() if state.cache_status is not None else None
    if cache_info is not None:
        print(f"  cache_compacted_until_turn: {cache_info['compacted_until_turn']}", file=out)
        print(f"  cache_compaction_count: {cache_info['compaction_count']}", file=out)
    actual_input, actual_output = state.latest_usage
    if actual_input is not None or actual_output is not None:
        print(f"  actual_input: {actual_input} tokens  actual_output: {actual_output} tokens", file=out)
    if state.latest_budget is not None:
        report = state.latest_budget
        for name in ("dropped_turns", "dropped_references", "clipped_results", "folded_results", "summary_clipped"):
            if name in report:
                print(f"  budget_{name}: {report[name]}", file=out)


def _tools(state: ChatInspection, args: list[str], *, out: TextIO, err: TextIO) -> None:
    if not _expects_no_args("/tools", args, err=err):
        return
    definitions = state.tools.definitions
    print(f"当前工具（{len(definitions)} 个）：", file=out)
    if not definitions:
        print("  （无）", file=out)
        return
    for definition in definitions:
        policy = state.permissions.check(ToolCall("definition", definition.name, {})) if state.permissions else None
        if policy is not None and policy.action is PermissionAction.DENY:
            print(f"  - {_inline(definition.name)} [策略禁止] {policy.reason}", file=out)
            continue
        requires_approval = state.tools.requires_approval(definition.name) or (
            policy is not None and policy.action is PermissionAction.APPROVE
        )
        approval = "需要审批" if requires_approval else "无需额外审批"
        schema = json.dumps(definition.parameters, ensure_ascii=False, separators=(",", ":"))
        print(f"  - {_inline(definition.name)} [{approval}] {_inline(definition.description)}", file=out)
        safe_schema = "".join(char if char.isprintable() else json.dumps(char)[1:-1] for char in schema)
        print(f"    parameters: {safe_schema}", file=out)


def _skills(state: ChatInspection, args: list[str], *, out: TextIO, err: TextIO) -> None:
    if not _expects_no_args("/skills", args, err=err):
        return
    catalog = state.skill_catalog
    if catalog is None or not catalog.skills:
        print("当前没有发现 Skill。", file=out)
        return
    active = set(state.active_skills)
    explicit = set(state.explicit_skills)
    matching = state.skill_matching or "未启用自动匹配"
    print(f"Skill（{len(catalog.skills)} 个；匹配方式：{matching}）：", file=out)
    for skill in catalog.skills:
        modes = []
        if skill.name in explicit:
            modes.append("显式")
        if skill.name in active and skill.name not in explicit:
            modes.append("自动")
        marker = "*" if skill.name in active else "-"
        mode = f" [{', '.join(modes)}]" if modes else ""
        print(f"  {marker} {skill.name}{mode}: {_inline(skill.description)}", file=out)


def _diff(state: ChatInspection, args: list[str], *, out: TextIO, err: TextIO) -> None:
    if not _expects_no_args("/diff", args, err=err):
        return
    change = next((
        message for message in reversed(state.session.messages)
        if isinstance(message, ToolResultMessage) and not message.is_error
        and message.receipt is not None and message.receipt.source == "runtime"
        and message.receipt.status == "ok" and message.receipt.effect == "workspace_write"
    ), None)
    if change is None:
        print("当前会话没有已记录的工作区文件修改。", file=out)
        return
    assert change.receipt is not None
    print("最近一次成功的工作区文件修改", file=out)
    print(f"  path: {_inline(change.receipt.path or '路径未知', 4096)}", file=out)
    print(f"  tool_call: {_inline(change.tool_call_id)}", file=out)
    try:
        value = json.loads(change.content)
    except (ValueError, RecursionError):
        value = None
    summary = value.get("diff_summary") if isinstance(value, dict) else None
    if isinstance(summary, dict):
        for key in ("added_lines", "removed_lines", "preview_truncated"):
            item = summary.get(key)
            if type(item) in {int, bool}:
                print(f"  {key}: {item}", file=out)
    else:
        print("  无可用的差异统计。", file=out)


def _history(state: ChatInspection, args: list[str], *, out: TextIO, err: TextIO) -> None:
    if not _expects_no_args("/history", args, err=err):
        return
    turns = split_turns(state.session.messages) if state.session.messages else ()
    if not turns:
        print("当前会话还没有消息。", file=out)
        return
    start = max(0, len(turns) - 5)
    print(f"会话历史（显示最近 {len(turns[start:])} / {len(turns)} 轮）：", file=out)
    for index, turn in enumerate(turns[start:], start=start + 1):
        last = turn[-1]
        assistant = last.content if isinstance(last, AssistantMessage) and not last.tool_calls else "（尚无最终答复）"
        print(f"  {index}. 用户：{_inline(turn[0].content, 160)}", file=out)
        print(f"     助手：{_inline(assistant, 160)}", file=out)


def _mcp(state: ChatInspection, args: list[str], *, out: TextIO, err: TextIO) -> None:
    if args:
        action = args[0].casefold()
        service_name = args[1] if len(args) == 2 else None
        if (action not in {"check", "restart"} or (action == "restart" and service_name is None)
                or (service_name is not None and len(service_name.split()) != 1)):
            print("用法：/mcp、/mcp check [服务名] 或 /mcp restart 服务名", file=err)
            return
        try:
            if action == "restart":
                assert service_name is not None
                services = (state.mcp_restart(service_name),) if state.mcp_restart is not None else ()
            else:
                services = state.mcp_check(service_name) if state.mcp_check is not None else ()
        except ValueError as exc:
            print(str(exc), file=err)
            return
    else:
        services = state.mcp_statuses() if state.mcp_statuses is not None else ()
    if not services:
        print("当前没有启用 MCP 服务。", file=out)
        return
    print(f"MCP 服务（{len(services)} 个）：", file=out)
    for service in services:
        health = f" health={service.health}" if service.health is not None else ""
        latency = f" latency={service.latency_ms}ms" if service.latency_ms is not None else ""
        blocked = " restart_blocked=yes" if service.restart_blocked else ""
        print(f"  - {service.name} [{service.status}] transport={service.transport} prefix={service.prefix} "
              f"tools={service.tool_count} capabilities={','.join(service.capabilities)} "
              f"restarts={service.restart_count}{health}{latency}{blocked}", file=out)
        if service.error is not None:
            print(f"    {service.stage}: {_inline(service.error)}", file=out)


def _checkpoint(state: ChatInspection, args: list[str], *, out: TextIO, err: TextIO) -> None:
    if not _expects_no_args("/checkpoint", args, err=err):
        return
    try:
        current = task_state(state.session)
    except CheckpointError as exc:
        print(f"无法读取当前检查点：{exc}", file=err)
        return
    print(current.as_json(), file=out)


def _memory(state: ChatInspection, args: list[str], *, out: TextIO, err: TextIO) -> None:
    from .memory_engine import MemoryCandidate, MemoryConsolidator, MemoryStoreV3

    store = state.memory_store
    if not isinstance(store, MemoryStoreV3):
        print("当前未启用工作区长期记忆（请使用 --workspace 与 --use-memory）。", file=out)
        return

    action = args[0].casefold() if args else "list"
    rest = args[1] if len(args) > 1 else ""

    if action == "list":
        active = store.active_records()
        print(f"项目长期记忆（活跃 {len(active)} 条）：", file=out)
        if not active:
            print("  （无）", file=out)
            return
        for rec in active:
            priv = " [local-only]" if rec.local_only else ""
            print(
                f"  - {rec.id} [{rec.kind}]{priv} {rec.key} (hits={rec.access_count}, conf={rec.confidence:.2f}): "
                f"{_inline(rec.value, 140)}",
                file=out,
            )
        return

    if action == "pending":
        pending = store.pending_records()
        print(f"待确认候选记忆（{len(pending)} 条）：", file=out)
        if not pending:
            print("  （无）", file=out)
            return
        for rec in pending:
            print(f"  - {rec.id} [{rec.kind}] {rec.key}: {_inline(rec.value, 140)}", file=out)
        return

    if action == "confirm":
        if not rest.strip():
            print("用法：/memory confirm <ID|KEY|all>", file=err)
            return
        try:
            if rest.strip().casefold() == "all":
                items = store.confirm_all_pending()
                print(f"已确认 {len(items)} 条待审记忆。", file=out)
            else:
                rec = store.set_status(rest.strip(), status="active")
                print(f"已确认记忆：{rec.id} ({rec.key})", file=out)
        except ValueError as exc:
            print(str(exc), file=err)
        return

    if action in {"reject", "forget"}:
        if not rest.strip():
            print(f"用法：/memory {action} <ID|KEY>", file=err)
            return
        try:
            rec = store.forget(rest.strip())
            print(f"已归档移除记忆：{rec.id} ({rec.key})", file=out)
        except ValueError as exc:
            print(str(exc), file=err)
        return

    if action == "add":
        parts = rest.strip().split(maxsplit=1)
        if len(parts) != 2:
            print("用法：/memory add <KEY> <VALUE>", file=err)
            return
        consolidator = state.memory_consolidator if isinstance(state.memory_consolidator, MemoryConsolidator) else MemoryConsolidator()
        try:
            decision = consolidator.consolidate(
                store,
                MemoryCandidate(key=parts[0], value=parts[1], source="chat_command"),
                target_status="active",
            )
            print(f"记忆写入完成：action={decision.action} ({decision.reason})", file=out)
        except ValueError as exc:
            print(str(exc), file=err)
        return

    if action == "search":
        if not rest.strip():
            print("用法：/memory search <QUERY>", file=err)
            return
        retriever = state.memory_retriever
        if retriever is None:
            print("记忆检索器未初始化。", file=err)
            return
        res = retriever.retrieve(
            rest.strip(),
            store,
            state.global_memory_store,
            allow_local=state.allow_local_memory,
            limit=5,
            update_access=False,
        )
        print(f"检索结果（模式：{res.used_mode}，命中 {len(res.hits)} 条，隐藏本地 {res.withheld} 条）：", file=out)
        for h in res.hits:
            print(
                f"  - {h.record.id} [{h.record.scope}:{h.record.kind}] score={h.score:.3f} "
                f"(sem={h.semantic_score:.3f}, lex={h.lexical_score:.3f}, rec={h.recency_factor:.2f}) "
                f"{h.record.key}: {_inline(h.record.value, 120)}",
                file=out,
            )
        return

    if action == "index":
        print(store.render_index_markdown(allow_local=state.allow_local_memory).rstrip(), file=out)
        return

    if action == "reindex":
        retriever = state.memory_retriever
        if retriever is None or getattr(retriever, "index", None) is None or getattr(retriever, "provider", None) is None:
            print("当前未配置本地 Embedding 向量缓存，无需重建（Markdown 真源已实时生效）。", file=out)
            return
        active = store.active_records()
        try:
            vecs = retriever.index.rebuild(active, provider=retriever.provider, model_name=retriever.model_name)
            print(f"已从 Markdown 真源（{store.memory_dir}）重建 SQLite 向量缓存：{len(vecs)} 条。", file=out)
        except Exception as exc:
            print(f"向量索引重建失败：{exc}", file=err)
        return

    if action == "stats":
        all_recs = store.records()
        active = [r for r in all_recs if r.status == "active"]
        pending = [r for r in all_recs if r.status == "pending"]
        archived = store.archived_records()
        print("长期记忆统计（Markdown-First）", file=out)
        print(f"  markdown_dir: {store.memory_dir}", file=out)
        print(f"  index_file: {store.index_md_path} ({'存在' if store.index_md_path.is_file() else '尚未生成'})", file=out)
        print(f"  active: {len(active)} (semantic={sum(r.kind == 'semantic' for r in active)}, "
              f"episodic={sum(r.kind == 'episodic' for r in active)})", file=out)
        print(f"  pending: {len(pending)}  archived/superseded: {len(archived)}", file=out)
        retriever = state.memory_retriever
        if retriever is not None and getattr(retriever, "index", None) is not None:
            idx_stats = retriever.index.stats()
            print(f"  sqlite_cache_vectors: {idx_stats['cached_vectors']} (可删除重建)", file=out)
        print(f"  latest_hits: {len(state.latest_memory_hits)}", file=out)
        return

    print("用法：/memory [list|index|pending|confirm|reject|add|forget|search|reindex|stats]", file=err)
