"""Versioned, local persistence for provider-independent session messages."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from .session import AssistantMessage, JSONValue, Message, Session, ToolCall, ToolReceipt, ToolResultMessage, UserMessage

SESSION_FORMAT_VERSION = 3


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


def load_session(path: str | os.PathLike[str], *, max_bytes: int | None = None, missing_ok: bool = True) -> Session:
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
    except FileNotFoundError as exc:
        if missing_ok:
            return Session()
        raise SessionPersistenceError(f"会话文件不存在：{session_path}") from exc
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

    checkpoint = datetime.now(UTC).isoformat(timespec="milliseconds")
    if session.created_at is None:
        session.created_at = checkpoint[:19] + "Z"
    try:
        save_private_json(session_path, _encode_session(session, checkpoint))
    except (OSError, TypeError, ValueError) as exc:
        raise SessionPersistenceError(f"无法保存会话文件 {session_path}：{_reason(exc)}") from exc
    session.last_checkpoint = checkpoint


def save_private_json(path: Path, document: dict[str, JSONValue]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
            temporary_path = handle.name
            json.dump(document, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            Path(temporary_path).unlink(missing_ok=True)


def _encode_session(session: Session, checkpoint: str) -> dict[str, JSONValue]:
    return {
        "version": SESSION_FORMAT_VERSION,
        "session_id": session.id,
        "messages": [_encode_message(message) for message in session.messages],
        "last_checkpoint": checkpoint,
        **({"created_at": session.created_at} if session.created_at else {}),
        **({"local_only": True} if session.local_only else {}),
    }


def _decode_session(value: object) -> Session:
    document = _object(value, "顶层")
    version = document.get("version")
    if type(version) is not int or version not in {1, 2, SESSION_FORMAT_VERSION}:
        raise SessionPersistenceError(
            f"不支持的版本 {version!r}，当前版本为 {SESSION_FORMAT_VERSION}。"
        )
    keys = {"version", "messages"}
    if version == SESSION_FORMAT_VERSION:
        keys.add("session_id")
    if version != 1:
        keys.add("last_checkpoint")
        if "created_at" in document:
            _string(document["created_at"], "created_at")
            keys.add("created_at")
        if "local_only" in document:
            if document["local_only"] is not True:
                raise SessionPersistenceError("local_only 必须为 true。")
            keys.add("local_only")
    _require_keys(document, keys)
    raw_messages = document["messages"]
    if not isinstance(raw_messages, list):
        raise SessionPersistenceError("messages 必须是数组。")

    session = Session()
    if version != 1:
        session.last_checkpoint = _string(document["last_checkpoint"], "last_checkpoint")
        session.created_at = _string(document["created_at"], "created_at") if "created_at" in document else None
        session.local_only = document.get("local_only", False)
    if version == SESSION_FORMAT_VERSION:
        session_id = _string(document["session_id"], "session_id")
        try:
            canonical_id = UUID(session_id).hex
        except ValueError:
            canonical_id = None
        if canonical_id != session_id:
            raise SessionPersistenceError("session_id 必须是 32 位小写十六进制 UUID。")
        session.id = session_id
    for index, raw_message in enumerate(raw_messages):
        try:
            session.append(_decode_message(raw_message, version=version))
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
            "receipt": asdict(message.receipt) if message.receipt is not None else None,
        }
    raise SessionPersistenceError(f"不支持的消息类型 {type(message).__name__}。")


def _decode_message(value: object, *, version: int) -> Message:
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
        keys = {"role", "tool_call_id", "content", "is_error"}
        _require_keys(message, keys if version == 1 else keys | {"receipt"})
        if not isinstance(message["is_error"], bool):
            raise SessionPersistenceError("tool.is_error 必须是布尔值。")
        return ToolResultMessage(
            tool_call_id=_string(message["tool_call_id"], "tool_call_id"),
            content=_string(message["content"], "content"),
            is_error=message["is_error"],
            receipt=_decode_receipt(message.get("receipt")),
        )
    raise SessionPersistenceError("role 必须是 user、assistant 或 tool。")


def _decode_receipt(value: object) -> ToolReceipt | None:
    if value is None:
        return None
    receipt = _object(value, "receipt")
    _require_keys(receipt, {"source", "status", "effect", "path", "verified"})
    source = _string(receipt["source"], "receipt.source")
    status = _string(receipt["status"], "receipt.status")
    effect = _string(receipt["effect"], "receipt.effect")
    path, verified = receipt["path"], receipt["verified"]
    if (source not in {"runtime", "human"}
            or status not in {"ok", "error", "blocked", "denied", "approval_denied", "duplicate_skipped"}
            or effect not in {"none", "workspace_write", "external", "external_read", "unknown"}
            or (path is not None and not isinstance(path, str)) or type(verified) is not bool
            or (verified and (source != "runtime" or status != "ok" or not path))):
        raise SessionPersistenceError("工具执行记录格式无效。")
    return ToolReceipt(source, status, effect, path, verified)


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
