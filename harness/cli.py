"""Command-line interface for the CLI Agent Harness."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, fields, is_dataclass

from .agent_loop import AgentLoop, AgentRunResult
from .config import RuntimeConfig
from .context import DEFAULT_CONTEXT_STRATEGY, ContextStrategy, ModelContext
from .context_strategies import context_strategies
from .fake_model import respond
from .session import AssistantMessage, Session, ToolCall, ToolResultMessage, UserMessage
from .tools import ToolRegistry, build_default_tool_registry


PROGRAM_DESCRIPTION = "由本地 LLM 驱动的 CLI Agent Harness"


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser used by the command-line entry point."""
    parser = argparse.ArgumentParser(
        prog="python3 -m harness",
        description=PROGRAM_DESCRIPTION,
    )
    input_mode = parser.add_mutually_exclusive_group()
    input_mode.add_argument(
        "prompt",
        nargs="?",
        help="要发送给 Agent 的一条输入。省略时从标准输入读取。",
    )
    input_mode.add_argument(
        "--call-tool",
        metavar="NAME",
        help="直接执行一个已注册工具（本实验内置 add）。",
    )
    input_mode.add_argument(
        "--chat",
        action="store_true",
        help="开启多轮会话。交互时按 Ctrl+D 结束，也可逐行从标准输入读取。",
    )
    parser.add_argument("--model", type=str.strip, help="本地模型名称。")
    parser.add_argument("--base-url", help="本地模型服务地址，例如 http://localhost:8000/v1。")
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=8,
        help="每次运行的模型调用轮数上限（默认 %(default)s）。",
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
        default=DEFAULT_CONTEXT_STRATEGY,
        help="选择上下文组装策略（默认 %(default)s）。",
    )
    parser.add_argument(
        "--show-context",
        action="store_true",
        help="每次调用模型前，将含对话内容的上下文以单行 JSON 写入标准错误。",
    )
    return parser


def read_prompt(prompt: str | None) -> str:
    """Return a prompt from the argument or one line of standard input."""
    if prompt is not None:
        return prompt.strip()

    if sys.stdin.isatty():
        print("请输入内容，按 Ctrl+C 退出：", end=" ", flush=True)
    return sys.stdin.readline().strip()


def _context_json_fields(value: object) -> dict[str, object]:
    if not is_dataclass(value) or isinstance(value, type):
        raise TypeError(f"无法序列化上下文字段：{type(value).__name__}")
    values = {field.name: getattr(value, field.name) for field in fields(value)}
    if isinstance(value, (UserMessage, AssistantMessage, ToolResultMessage)):
        return {"role": value.role, **values}
    return values


def reply_to_user(
    session: Session,
    prompt: str,
    *,
    strategy: ContextStrategy,
    show_context: bool,
    tools: ToolRegistry,
    max_rounds: int,
) -> AgentRunResult:
    session.append(UserMessage(prompt))

    def observe_context(context: ModelContext, _round_number: int) -> None:
        if show_context:
            print(json.dumps(context, ensure_ascii=False, default=_context_json_fields), file=sys.stderr)

    result = AgentLoop(
        model=respond,
        tools=tools,
        strategy=strategy,
        max_rounds=max_rounds,
    ).run(session, on_context=observe_context)
    if result.completed:
        assert result.final_message is not None
        print(result.final_message.content, flush=True)
    else:
        print(
            f"未完成：达到 --max-rounds={max_rounds}，工具已执行但尚未生成最终答复。",
            file=sys.stderr,
        )
    return result


def chat(
    session: Session,
    *,
    strategy: ContextStrategy,
    show_context: bool,
    tools: ToolRegistry,
    max_rounds: int,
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
            result = reply_to_user(
                session,
                prompt,
                strategy=strategy,
                show_context=show_context,
                tools=tools,
                max_rounds=max_rounds,
            )
            all_turns_completed = all_turns_completed and result.completed


def call_tool(registry: ToolRegistry, name: str, raw_arguments: str) -> int:
    try:
        arguments = json.loads(raw_arguments)
    except json.JSONDecodeError as exc:
        print(f"错误：--tool-args 不是有效 JSON（{exc.msg}，第 {exc.lineno} 行第 {exc.colno} 列）。", file=sys.stderr)
        return 2

    result = registry.execute(ToolCall(id="cli-manual-call", name=name, arguments=arguments))
    if result.is_error:
        print(f"工具错误：{result.content}", file=sys.stderr)
        return 2
    print(result.content)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = RuntimeConfig(
            model=args.model,
            base_url=args.base_url,
            max_rounds=args.max_rounds,
            context_strategy=args.context_strategy,
        )
    except ValueError as exc:
        parser.error(str(exc))

    if args.show_config:
        print(json.dumps(asdict(config), ensure_ascii=False, indent=2))
        return 0

    if args.tool_args is not None and args.call_tool is None:
        parser.error("--tool-args 只能与 --call-tool 一起使用。")

    registry = build_default_tool_registry()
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
        strategy = context_strategies.create(config.context_strategy)
    except ValueError as exc:
        parser.error(str(exc))

    session = Session()
    try:
        if args.chat:
            return chat(
                session,
                strategy=strategy,
                show_context=args.show_context,
                tools=registry,
                max_rounds=config.max_rounds,
            )
        prompt = read_prompt(args.prompt)
        if not prompt:
            print("错误：输入不能为空。", file=sys.stderr)
            return 2
        result = reply_to_user(
            session,
            prompt,
            strategy=strategy,
            show_context=args.show_context,
            tools=registry,
            max_rounds=config.max_rounds,
        )
        return 0 if result.completed else 1
    except KeyboardInterrupt:
        print("\n已取消。", file=sys.stderr)
        return 130
    except (OSError, UnicodeError) as exc:
        print(f"错误：标准输入或输出读写失败（{exc}）。", file=sys.stderr)
        return 1

    return 0
