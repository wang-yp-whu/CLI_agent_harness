"""The first command-line interface for the CLI Agent Harness."""

from __future__ import annotations

import argparse
import sys


PROGRAM_DESCRIPTION = "由本地 LLM 驱动的 CLI Agent Harness"


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser used by the command-line entry point."""
    parser = argparse.ArgumentParser(
        prog="python3 -m harness",
        description=PROGRAM_DESCRIPTION,
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        help="要发送给 Agent 的一条输入。省略时从标准输入读取。",
    )
    return parser


def read_prompt(prompt: str | None) -> str:
    """Return a prompt from the argument or one line of standard input."""
    if prompt is not None:
        return prompt.strip()

    if sys.stdin.isatty():
        print("请输入内容，按 Ctrl+C 退出：", end=" ", flush=True)
    return sys.stdin.readline().strip()


def respond(prompt: str) -> str:
    """Return the fixed response used by the first CLI experiment."""
    return f"收到：{prompt}"


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        prompt = read_prompt(args.prompt)
    except KeyboardInterrupt:
        print("\n已取消。", file=sys.stderr)
        return 130
    except (OSError, UnicodeError) as exc:
        print(f"错误：无法读取输入（{exc}）。", file=sys.stderr)
        return 1

    if not prompt:
        print("错误：输入不能为空。", file=sys.stderr)
        return 2

    print(respond(prompt))
    return 0
