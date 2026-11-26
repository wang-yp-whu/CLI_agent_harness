"""Inspection and service diagnostics available inside an interactive chat."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TextIO

from .agent_loop import AgentRunResult, RunFields
from .context import clip_text, split_turns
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


_COMMAND_HELP = {
    "/help": "显示可用交互命令；`/help COMMAND` 显示单个命令说明。",
    "/status": "显示模型、上下文窗口、会话、工作区和最近一次运行状态。",
    "/context": "显示最近一次交给模型的上下文分层、估算和裁剪统计。",
    "/tools": "列出工具的用途、参数 schema 和有效权限。",
    "/skills": "列出已发现的技能、显式配置和最近一次激活情况。",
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
        for command in ("/help", "/status", "/context", "/tools", "/skills", "/diff",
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
    if not _expects_no_args("/context", args, err=err):
        return
    context = state.latest_context
    if context is None:
        print("尚未组装过模型上下文。先输入一条消息，再使用 /context。", file=out)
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
        print(f"  {name}: {tokens}", file=out)
    for name in ("summary_kind", "summary_excerpts", "summary_omitted_turns", "history_turns", "older_turns",
                 "tool_results_clipped"):
        print(f"  {name}: {context[name]}", file=out)
    actual_input, actual_output = state.latest_usage
    if actual_input is not None or actual_output is not None:
        print(f"  actual_input: {actual_input} tokens  actual_output: {actual_output} tokens", file=out)
    if state.latest_budget is not None:
        report = state.latest_budget
        for name in ("dropped_turns", "dropped_references", "clipped_results", "summary_clipped"):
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
        print(f"  - {service.name} [{service.status}] prefix={service.prefix} "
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
