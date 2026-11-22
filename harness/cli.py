"""Command-line interface for the CLI Agent Harness."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from .config import RuntimeConfig
from .fake_model import respond
from .session import Session, UserMessage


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
    return parser


def read_prompt(prompt: str | None) -> str:
    """Return a prompt from the argument or one line of standard input."""
    if prompt is not None:
        return prompt.strip()

    if sys.stdin.isatty():
        print("请输入内容，按 Ctrl+C 退出：", end=" ", flush=True)
    return sys.stdin.readline().strip()


def reply_to_user(session: Session, prompt: str) -> None:
    user_message = UserMessage(prompt)
    history = session.messages
    session.append(user_message)
    reply = respond(user_message, history)
    session.append(reply)
    print(reply.content, flush=True)


def chat(session: Session) -> int:
    interactive = sys.stdin.isatty()
    while True:
        if interactive:
            print("你> ", end="", file=sys.stderr, flush=True)
        line = sys.stdin.readline()
        if not line:
            return 0
        if prompt := line.strip():
            reply_to_user(session, prompt)


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = RuntimeConfig(
            model=args.model,
            base_url=args.base_url,
            max_rounds=args.max_rounds,
        )
    except ValueError as exc:
        parser.error(str(exc))

    if args.show_config:
        print(json.dumps(asdict(config), ensure_ascii=False, indent=2))
        return 0

    session = Session()
    try:
        if args.chat:
            return chat(session)
        prompt = read_prompt(args.prompt)
        if not prompt:
            print("错误：输入不能为空。", file=sys.stderr)
            return 2
        reply_to_user(session, prompt)
    except KeyboardInterrupt:
        print("\n已取消。", file=sys.stderr)
        return 130
    except (OSError, UnicodeError) as exc:
        print(f"错误：标准输入或输出读写失败（{exc}）。", file=sys.stderr)
        return 1

    return 0
