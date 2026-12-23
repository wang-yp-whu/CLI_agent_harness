"""Write private run metadata and replay the recorded events as JSON Lines."""

import hmac
import json
import os
import stat
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO
from uuid import uuid4

from .agent_loop import RunFields, RunObserver
from .context import ModelContext, split_turns
from .context_pipeline import FOLDED_TOOL_PREFIX
from .session import JSONValue, Message, ToolResultMessage
from .token_budget import TokenBudget


_LOG_VERSION = 1
_MAX_RECORD_BYTES = 1024 * 1024
_MODEL_EVENTS = {"context", "context_budget", "model_start", "model_request", "model_end"}
_PRIVATE_FIELDS = {
    "tool_call_id": "tool_call",
    "file_path": "file_path",
    "file_before": "file_version",
    "file_after": "file_version",
}


class RunLogError(ValueError):
    """The requested log file could not be created or replayed."""


class JsonlRunLog:
    def __init__(self, stream: TextIO, warn: Callable[[str], None]) -> None:
        self._stream = stream
        self._warn = warn
        self._failed = False
        self._key = os.urandom(32)
        self._secrets = tuple(sorted({
            value.strip() for name in ("DEEPSEEK_API_KEY", "BRAVE_SEARCH_API_KEY")
            if (value := os.getenv(name, "")).strip()
        }, key=len, reverse=True))

    def add_secrets(self, secrets: Iterable[str]) -> None:
        merged = set(self._secrets)
        for value in secrets:
            cleaned = value.strip()
            if cleaned:
                merged.add(cleaned)
        self._secrets = tuple(sorted(merged, key=len, reverse=True))

    def for_turn(self, *, session_id: str, turn_id: int, provider: str, strategy: str) -> RunObserver:
        run_id = uuid4().hex

        def emit(event: str, fields: RunFields) -> None:
            self._emit(event, {
                **fields,
                "session_id": session_id,
                "turn_id": turn_id,
                "run_id": run_id,
                "provider": provider,
                "strategy": strategy,
                **({"request_id": f"{run_id}:{fields['round']}"} if event in _MODEL_EVENTS else {}),
            })

        return emit

    def _emit(self, event: str, fields: RunFields) -> None:
        if self._failed:
            return
        record = {
            "version": _LOG_VERSION,
            "event": event,
            "timestamp": datetime.now(UTC).isoformat(timespec="milliseconds"),
            **{name: self._safe_value(value, _PRIVATE_FIELDS.get(name)) for name, value in fields.items()},
        }
        try:
            line = json.dumps(record, ensure_ascii=True, allow_nan=False)
            if len(line) + 1 > _MAX_RECORD_BYTES:
                self._warn(f"运行日志事件 {event} 超过单行大小限制，已省略。")
                return
            self._stream.write(line + "\n")
        except OSError as exc:
            self._report_failure(exc)

    def session_event(self, session_id: str, event: str, **fields: JSONValue) -> None:
        self._emit(event, {"session_id": session_id, **fields})

    def _safe_value(self, value: JSONValue, domain: str | None = None) -> JSONValue:
        if isinstance(value, str):
            if domain is not None:
                data = f"{domain}\0{value}".encode("utf-8", errors="surrogatepass")
                return hmac.digest(self._key, data, "sha256").hex()
            for secret in self._secrets:
                value = value.replace(secret, "[已脱敏]")
            return value
        if isinstance(value, list):
            return [self._safe_value(item) for item in value]
        if isinstance(value, dict):
            return {name: self._safe_value(item) for name, item in value.items()}
        return value

    def _report_failure(self, error: OSError) -> None:
        if not self._failed:
            self._failed = True
            self._warn(f"运行日志写入失败（{error}）。")

    def close(self) -> None:
        try:
            self._stream.close()
        except OSError as exc:
            self._report_failure(exc)


@contextmanager
def open_run_log(
    path: str,
    *,
    session_path: str | None,
    warn: Callable[[str], None],
) -> Iterator[JsonlRunLog]:
    """Create a fresh private log file, preserving any existing file at the path."""
    try:
        target = Path(path).expanduser()
        if session_path is not None and target.resolve() == Path(session_path).expanduser().resolve():
            raise RunLogError("--run-log 与 --session 必须使用不同路径。")
        stream = open(target, "x", encoding="utf-8", buffering=1, opener=_private_open)
    except FileExistsError as exc:
        raise RunLogError(f"日志文件 {target} 已存在，请指定一个新路径。") from exc
    except (OSError, RuntimeError) as exc:
        raise RunLogError(f"无法创建日志文件 {path}（{exc}）。") from exc

    log = JsonlRunLog(stream, warn)
    try:
        yield log
    finally:
        log.close()


def _private_open(path: str, flags: int) -> int:
    return os.open(path, flags, 0o600)


def describe_context(context: ModelContext, messages: tuple[Message, ...]) -> RunFields:
    turns = split_turns(messages)
    included = (*context.recent_turns, context.current_turn)
    saved_included = turns[-len(included):]
    saved_tool_contents = {
        msg.tool_call_id: msg.content
        for turn in saved_included
        for msg in turn
        if isinstance(msg, ToolResultMessage)
    }
    folded = 0
    clipped = 0
    for turn in included:
        for sent in turn:
            if not isinstance(sent, ToolResultMessage):
                continue
            orig_content = saved_tool_contents.get(sent.tool_call_id)
            if orig_content is None or sent.content == orig_content:
                continue
            if sent.content.startswith(FOLDED_TOOL_PREFIX):
                folded += 1
            else:
                clipped += 1
    history_tools_stripped = sum(
        max(0, len(saved_turn) - len(sent_turn))
        for sent_turn, saved_turn in zip(context.recent_turns, saved_included[:-1])
    )
    summary = context.history_summary
    return {
        "estimated_tokens_by_layer": TokenBudget.breakdown(context),
        "tools": [tool.name for tool in context.tools],
        "references": [reference.kind for reference in context.retrieved_references],
        "history_turns": len(context.recent_turns),
        "older_turns": len(turns) - len(included),
        "summary_kind": None if summary is None else "model" if summary.content is not None else "extractive",
        "summary_excerpts": len(summary.excerpts) if summary else 0,
        "summary_omitted_turns": summary.omitted_turns if summary else 0,
        "current_roles": [message.role for message in context.current_turn],
        "tool_results_clipped": clipped,
        "tool_results_folded": folded,
        "history_tools_stripped": history_tools_stripped,
        "dynamic_layers_placement": context.dynamic_layers_placement,
    }


def replay_run_log(path: str, *, write: Callable[[str], None], warn: Callable[[str], None]) -> None:
    """Read a regular log file without initializing the agent or following any logged references."""
    active_runs: set[str] = set()
    try:
        with open(Path(path).expanduser(), "rb", opener=_read_only_open) as stream:
            line_number = 0
            while line := stream.readline(_MAX_RECORD_BYTES + 1):
                line_number += 1
                if len(line) > _MAX_RECORD_BYTES:
                    raise RunLogError(f"第 {line_number} 行超过日志单行大小限制。")
                try:
                    record = json.loads(line.decode("utf-8"), parse_constant=_reject_constant)
                except (ValueError, RecursionError) as exc:
                    if not line.endswith(b"\n"):
                        warn(f"第 {line_number} 行未写完，已跳过。")
                        break
                    raise RunLogError(f"第 {line_number} 行的运行日志格式无效。") from exc
                try:
                    if not isinstance(record, dict) or not isinstance(record.get("event"), str):
                        raise ValueError
                    run_id = record.get("run_id")
                    if record["event"] in {"run_start", "run_end"} and not isinstance(run_id, str):
                        raise ValueError
                    rendered = json.dumps(record, ensure_ascii=True, allow_nan=False)
                except (ValueError, RecursionError) as exc:
                    raise RunLogError(f"第 {line_number} 行的运行日志格式无效。") from exc
                version = record.get("version", _LOG_VERSION)
                if type(version) is not int or version != _LOG_VERSION:
                    raise RunLogError(f"第 {line_number} 行使用不支持的运行日志版本。")
                if record["event"] == "run_start":
                    active_runs.add(run_id)
                elif record["event"] == "run_end":
                    active_runs.discard(run_id)
                write(rendered)
    except (OSError, RuntimeError) as exc:
        raise RunLogError(f"无法读取运行日志（{exc}）。") from exc
    if active_runs:
        warn(f"有 {len(active_runs)} 个运行缺少结束记录，日志可能在运行途中中断。")


def _read_only_open(path: str, flags: int) -> int:
    descriptor = os.open(path, flags | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise RunLogError("--replay 需要普通文件。")
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _reject_constant(_value: str) -> None:
    raise ValueError
