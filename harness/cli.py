"""Command-line interface for the CLI Agent Harness."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict, fields, is_dataclass

from .agent_loop import AgentLoop, AgentRunResult, Model, RunFields
from .config import DEFAULT_DEEPSEEK_MODEL, DEFAULT_MODEL_BASE_URL, RuntimeConfig
from .context import DEFAULT_CONTEXT_STRATEGY, ContextStrategy, ModelContext
from .context_strategies import context_strategies
from .fake_model import respond
from .model_adapter import DeepSeekModel, ModelAdapterError, OpenAICompatibleModel
from .run_log import JsonlRunLog, RunLogError, open_run_log
from .session import AssistantMessage, Session, ToolCall, ToolResultMessage, UserMessage
from .session_persistence import SessionPersistenceError, load_session, save_session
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
        help="直接执行一个内置工具（add、text_stats、sort_numbers）。",
    )
    input_mode.add_argument(
        "--chat",
        action="store_true",
        help="开启多轮会话。交互时按 Ctrl+D 结束，也可逐行从标准输入读取。",
    )
    parser.add_argument(
        "--provider",
        choices=("fake", "openai-compatible", "deepseek"),
        default="fake",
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
        default=8,
        help="每次运行的模型调用轮数上限（默认 %(default)s）。",
    )
    parser.add_argument(
        "--session",
        metavar="PATH",
        help="从 PATH 恢复会话，并在本次运行后保存更新后的消息。文件不存在时创建新会话。",
    )
    parser.add_argument(
        "--run-log",
        metavar="PATH",
        help="将模型与工具的运行元数据写入新的 JSONL 文件。",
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
    parser.add_argument(
        "--stream",
        action="store_true",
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


def _context_json_fields(value: object) -> dict[str, object]:
    if not is_dataclass(value) or isinstance(value, type):
        raise TypeError(f"无法序列化上下文字段：{type(value).__name__}")
    values = {field.name: getattr(value, field.name) for field in fields(value)}
    if isinstance(value, (UserMessage, AssistantMessage, ToolResultMessage)):
        return {"role": value.role, **values}
    return values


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
    prompt: str,
    *,
    strategy: ContextStrategy,
    show_context: bool,
    tools: ToolRegistry,
    max_rounds: int,
    model: Model,
    provider: str = "fake",
    run_log: JsonlRunLog | None = None,
    stream: bool = False,
) -> AgentRunResult:
    session.append(UserMessage(prompt))

    def observe_context(context: ModelContext, _round_number: int) -> None:
        if show_context:
            print(json.dumps(context, ensure_ascii=False, default=_context_json_fields), file=sys.stderr)

    log_event = run_log.for_turn(provider=provider, strategy=strategy.name) if run_log else None

    def observe_event(event: str, fields: RunFields) -> None:
        if log_event is not None:
            log_event(event, fields)
        if stream and event in {"tool_start", "tool_end"}:
            name = fields["tool"] or "未知工具"
            status = "执行中" if event == "tool_start" else {
                "ok": "完成", "error": "失败", "cancelled": "已取消",
            }[fields["status"]]
            print(f"[工具] {name} {status}", file=sys.stderr, flush=True)

    result = AgentLoop(
        model=_stream_to_stdout(model) if stream else model,
        tools=tools,
        strategy=strategy,
        max_rounds=max_rounds,
    ).run(
        session,
        on_context=observe_context,
        on_event=observe_event if stream or log_event is not None else None,
    )
    if result.completed and not stream:
        assert result.final_message is not None
        print(result.final_message.content, flush=True)
    elif not result.completed:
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
    model: Model,
    session_path: str | None = None,
    provider: str = "fake",
    run_log: JsonlRunLog | None = None,
    stream: bool = False,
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
            try:
                result = reply_to_user(
                    session,
                    prompt,
                    strategy=strategy,
                    show_context=show_context,
                    tools=tools,
                    max_rounds=max_rounds,
                    model=model,
                    provider=provider,
                    run_log=run_log,
                    stream=stream,
                )
            finally:
                if session_path is not None:
                    save_session(session, session_path)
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
            provider=args.provider,
        )
    except ValueError as exc:
        parser.error(str(exc))

    if args.run_log is not None and (args.call_tool is not None or args.show_config):
        parser.error("--run-log 适用于单轮对话和 --chat。")

    if args.stream and (args.call_tool is not None or args.show_config):
        parser.error("--stream 适用于单轮对话和 --chat。")

    if args.show_config:
        print(json.dumps(asdict(config), ensure_ascii=False, indent=2))
        return 0

    if args.session is not None and args.call_tool is not None:
        parser.error("--session 不能与 --call-tool 一起使用。")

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

    model: Model
    if config.provider == "deepseek":
        try:
            model = DeepSeekModel(model=config.model, api_key=os.getenv("DEEPSEEK_API_KEY", "").strip())
        except ValueError as exc:
            parser.error(str(exc))
    elif config.provider == "openai-compatible":
        model = OpenAICompatibleModel(model=config.model, base_url=config.base_url)
    else:
        model = respond

    try:
        session = load_session(args.session) if args.session is not None else Session()
    except SessionPersistenceError as exc:
        print(f"会话加载失败：{exc}", file=sys.stderr)
        return 2

    try:
        log_context = (
            open_run_log(
                args.run_log,
                session_path=args.session,
                warn=lambda message: print(message, file=sys.stderr),
            )
            if args.run_log is not None else nullcontext()
        )
        with log_context as run_log:
            if args.chat:
                return chat(
                    session,
                    strategy=strategy,
                    show_context=args.show_context,
                    tools=registry,
                    max_rounds=config.max_rounds,
                    model=model,
                    provider=config.provider,
                    run_log=run_log,
                    stream=args.stream,
                    session_path=args.session,
                )
            prompt = read_prompt(args.prompt)
            if not prompt:
                print("错误：输入不能为空。", file=sys.stderr)
                return 2
            try:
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
                )
            finally:
                if args.session is not None:
                    save_session(session, args.session)
            return 0 if result.completed else 1
    except KeyboardInterrupt:
        print("\n已取消。", file=sys.stderr)
        return 130
    except RunLogError as exc:
        print(f"运行日志错误：{exc}", file=sys.stderr)
        return 2
    except ModelAdapterError as exc:
        print(f"模型调用失败：{exc}", file=sys.stderr)
        return 1
    except (OSError, UnicodeError, SessionPersistenceError) as exc:
        print(f"错误：标准输入或输出或会话文件读写失败（{exc}）。", file=sys.stderr)
        return 1

    return 0
