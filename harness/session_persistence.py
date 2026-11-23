"""Versioned, local persistence for provider-independent session messages."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .session import AssistantMessage, JSONValue, Message, Session, ToolCall, ToolResultMessage, UserMessage

SESSION_FORMAT_VERSION = 1


class SessionPersistenceError(ValueError):
    """A session file is missing, malformed, or uses an unsupported format."""


@contextmanager
def lock_session(path: str | os.PathLike[str]) -> Iterator[None]:
    """Keep a stable lock inode across atomic replacements of the session."""
    try:
        import fcntl
    except ImportError as exc:
        raise SessionPersistenceError("会话写入需要支持 fcntl 的系统（例如 macOS 或 Linux）。") from exc

    target = Path(path).expanduser()
    lock_path = target.with_name(f".{target.name}.harness.lock")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(lock_path, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    except OSError as exc:
        raise SessionPersistenceError(f"无法打开会话锁 {lock_path}：{_reason(exc)}") from exc

    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SessionPersistenceError(f"会话文件 {target} 正被另一个进程使用。") from exc
        except OSError as exc:
            raise SessionPersistenceError(f"无法锁定会话文件 {target}：{_reason(exc)}") from exc
        yield
    finally:
        # Closing releases the lock even if another writer immediately opens the file.
        os.close(descriptor)


def load_session(path: str | os.PathLike[str], *, max_bytes: int | None = None) -> Session:
    """Load a session from a versioned JSON document."""
    session_path = Path(path).expanduser()
    try:
        if max_bytes is None:
            with session_path.open("r", encoding="utf-8") as handle:
                value = json.load(handle, parse_constant=_reject_json_constant)
        else:
            with session_path.open("rb") as handle:
                raw = handle.read(max_bytes + 1)
            if len(raw) > max_bytes:
                raise ValueError(f"会话文件超过 {max_bytes} 字节。")
            value = json.loads(raw.decode("utf-8"), parse_constant=_reject_json_constant)
    except FileNotFoundError:
        return Session()
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise SessionPersistenceError(f"无法读取会话文件 {session_path}：{_reason(exc)}") from exc

    try:
        return _decode_session(value)
    except SessionPersistenceError as exc:
        raise SessionPersistenceError(f"会话文件 {session_path} 格式无效：{exc}") from exc


def save_session(session: Session, path: str | os.PathLike[str]) -> None:
    """Atomically save a session, using a private temporary file in the same directory."""
    session_path = Path(path).expanduser()
    if not session_path.name:
        raise SessionPersistenceError("会话路径不能为空。")

    parent = session_path.parent
    try:
        parent.mkdir(parents=True, exist_ok=True)
        encoded = _encode_session(session)
        temporary_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=parent,
                prefix=f".{session_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary_path = handle.name
                os.chmod(handle.name, 0o600)
                json.dump(encoded, handle, ensure_ascii=False, indent=2, allow_nan=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, session_path)
            temporary_path = None
        finally:
            if temporary_path is not None:
                try:
                    os.unlink(temporary_path)
                except FileNotFoundError:
                    pass
    except (OSError, TypeError, ValueError) as exc:
        raise SessionPersistenceError(f"无法保存会话文件 {session_path}：{_reason(exc)}") from exc


def _encode_session(session: Session) -> dict[str, JSONValue]:
    return {
        "version": SESSION_FORMAT_VERSION,
        "messages": [_encode_message(message) for message in session.messages],
    }


def _decode_session(value: object) -> Session:
    document = _object(value, "顶层")
    if set(document) != {"version", "messages"}:
        raise SessionPersistenceError("顶层必须只包含 version 和 messages。")
    if document["version"] != SESSION_FORMAT_VERSION:
        raise SessionPersistenceError(
            f"不支持的版本 {document['version']!r}，当前版本为 {SESSION_FORMAT_VERSION}。"
        )
    raw_messages = document["messages"]
    if not isinstance(raw_messages, list):
        raise SessionPersistenceError("messages 必须是数组。")

    session = Session()
    for index, raw_message in enumerate(raw_messages):
        try:
            session.append(_decode_message(raw_message))
        except SessionPersistenceError as exc:
            raise SessionPersistenceError(f"messages[{index}]：{exc}") from exc
    return session


def _encode_message(message: Message) -> dict[str, JSONValue]:
    if isinstance(message, UserMessage):
        return {"role": "user", "content": message.content}
    if isinstance(message, AssistantMessage):
        return {
            "role": "assistant",
            "content": message.content,
            "tool_calls": [
                {"id": call.id, "name": call.name, "arguments": call.arguments}
                for call in message.tool_calls
            ],
        }
    if isinstance(message, ToolResultMessage):
        return {
            "role": "tool",
            "tool_call_id": message.tool_call_id,
            "content": message.content,
            "is_error": message.is_error,
        }
    raise SessionPersistenceError(f"不支持的消息类型 {type(message).__name__}。")


def _decode_message(value: object) -> Message:
    message = _object(value, "消息")
    role = message.get("role")
    if role == "user":
        _require_keys(message, {"role", "content"})
        return UserMessage(_string(message["content"], "content"))
    if role == "assistant":
        _require_keys(message, {"role", "content", "tool_calls"})
        raw_calls = message["tool_calls"]
        if not isinstance(raw_calls, list):
            raise SessionPersistenceError("assistant.tool_calls 必须是数组。")
        calls = tuple(_decode_tool_call(raw_call, index) for index, raw_call in enumerate(raw_calls))
        return AssistantMessage(content=_string(message["content"], "content"), tool_calls=calls)
    if role == "tool":
        _require_keys(message, {"role", "tool_call_id", "content", "is_error"})
        if not isinstance(message["is_error"], bool):
            raise SessionPersistenceError("tool.is_error 必须是布尔值。")
        return ToolResultMessage(
            tool_call_id=_string(message["tool_call_id"], "tool_call_id"),
            content=_string(message["content"], "content"),
            is_error=message["is_error"],
        )
    raise SessionPersistenceError("role 必须是 user、assistant 或 tool。")


def _decode_tool_call(value: object, index: int) -> ToolCall:
    call = _object(value, f"tool_calls[{index}]")
    _require_keys(call, {"id", "name", "arguments"})
    arguments = call["arguments"]
    if not isinstance(arguments, dict) or not all(_is_json_value(item) for item in arguments.values()):
        raise SessionPersistenceError("tool call arguments 必须是 JSON object。")
    return ToolCall(
        id=_string(call["id"], "id"),
        name=_string(call["name"], "name"),
        arguments=arguments,
    )


def _object(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise SessionPersistenceError(f"{label}必须是 object。")
    return value


def _require_keys(value: dict[str, Any], expected: set[str]) -> None:
    if set(value) != expected:
        raise SessionPersistenceError(f"字段必须是 {sorted(expected)}。")


def _string(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise SessionPersistenceError(f"{label} 必须是字符串。")
    return value


def _is_json_value(value: object) -> bool:
    if value is None or isinstance(value, (str, bool, int, float)):
        return True
    if isinstance(value, list):
        return all(_is_json_value(item) for item in value)
    if isinstance(value, dict):
        return all(isinstance(key, str) and _is_json_value(item) for key, item in value.items())
    return False


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"JSON 不允许常量 {value}。")


def _reason(exc: BaseException) -> str:
    return str(exc) or type(exc).__name__
