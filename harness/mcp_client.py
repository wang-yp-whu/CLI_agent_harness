"""Bounded MCP stdio client for explicitly configured, trusted servers."""

from __future__ import annotations

import json
import math
import os
import re
import selectors
import signal
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic, sleep
from typing import Any

from .session import JSONValue
from .tools import ToolDefinition, ToolRegistry


_MINIMAL_ENV = ("PATH", "LANG", "LC_CTYPE")
_EFFECTS = {"read_only", "write", "network", "high_risk", "unknown"}
_TOOL_NAME = re.compile(r"[a-zA-Z0-9_-]{1,64}")
_FRAME_BYTES = 64 * 1024
_RESULT_BYTES = 8 * 1024
_CATALOG_BYTES = 32 * 1024
_STDOUT_BYTES = 2 * 1024 * 1024
_STDERR_BYTES = 64 * 1024
_CHUNK_BYTES = 4096
_MAX_PAGES = 8
_MAX_TOOLS = 32


class MCPError(RuntimeError):
    """An MCP process or protocol exchange failed."""


class MCPConfigError(ValueError):
    """An MCP server configuration is invalid."""


class _RemoteError(ValueError):
    """A well-formed JSON-RPC error, not a failure of the connection."""


@dataclass(frozen=True, slots=True)
class _Timeouts:
    startup: float = 5
    initialize: float = 10
    discovery: float = 10
    call: float = 15
    shutdown: float = 1


@dataclass(frozen=True, slots=True)
class MCPServerConfig:
    command: str
    args: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    prefix: str = "mcp_"
    protocol_version: str = "2025-06-18"
    inherit_env: tuple[str, ...] = ()
    cwd: Path | None = None
    timeouts: _Timeouts = field(default_factory=_Timeouts)
    tool_effects: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str) -> MCPServerConfig:
        config_path = Path(path).expanduser()
        try:
            value = json.loads(config_path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
        except (OSError, UnicodeError, ValueError, RecursionError) as exc:
            raise MCPConfigError("无法读取 MCP 配置，请检查路径、权限与 JSON 格式。") from exc
        if not isinstance(value, dict):
            raise MCPConfigError("MCP 配置必须是 JSON object。")
        unknown = set(value) - {
            "command", "args", "env", "prefix", "protocol_version", "inherit_env", "cwd", "timeouts", "tool_effects",
        }
        if unknown:
            raise MCPConfigError(f"MCP 配置包含未知字段：{sorted(unknown)!r}。")

        command = value.get("command")
        if not _process_string(command) or not command.strip():
            raise MCPConfigError("MCP 配置的 command 必须是非空字符串。")
        args = value.get("args", [])
        if not isinstance(args, list) or not all(_process_string(item) for item in args):
            raise MCPConfigError("MCP 配置的 args 必须是字符串数组。")
        env = value.get("env", {})
        if not isinstance(env, dict) or not all(_env_name(key) and _process_string(item) for key, item in env.items()):
            raise MCPConfigError("MCP 配置的 env 必须将有效的环境变量名映射到字符串。")
        inherit_env = value.get("inherit_env", [])
        if not isinstance(inherit_env, list) or not all(_env_name(item) for item in inherit_env):
            raise MCPConfigError("MCP 配置的 inherit_env 必须是环境变量名数组。")
        prefix = value.get("prefix", "mcp_")
        if not isinstance(prefix, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{0,63}", prefix):
            raise MCPConfigError("MCP 配置的 prefix 仅支持 ASCII 字母、数字、下划线与连字符。")
        protocol_version = value.get("protocol_version", "2025-06-18")
        if not isinstance(protocol_version, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", protocol_version):
            raise MCPConfigError("MCP 配置的 protocol_version 必须是 YYYY-MM-DD 格式。")

        cwd = None
        if "cwd" in value:
            raw_cwd = value["cwd"]
            if not _process_string(raw_cwd) or not raw_cwd.strip():
                raise MCPConfigError("MCP 配置的 cwd 必须是非空路径。")
            try:
                cwd = (config_path.absolute().parent / Path(raw_cwd).expanduser()).resolve(strict=True)
            except (OSError, RuntimeError, ValueError) as exc:
                raise MCPConfigError("MCP 配置的 cwd 不存在或不可访问。") from exc
            if not cwd.is_dir():
                raise MCPConfigError("MCP 配置的 cwd 不是目录。")

        limits = value.get("timeouts", {})
        if not isinstance(limits, dict) or limits.keys() - {"startup", "initialize", "discovery", "call", "shutdown"}:
            raise MCPConfigError("MCP 配置的 timeouts 含未知字段或不是 JSON object。")
        for name, seconds in limits.items():
            maximum = 5 if name == "shutdown" else 120
            if type(seconds) not in (int, float) or not 0.05 <= seconds <= maximum:
                raise MCPConfigError(f"MCP 超时 {name} 必须在 0.05 到 {maximum} 秒之间。")
        effects = value.get("tool_effects", {})
        if not isinstance(effects, dict) or any(
            not _TOOL_NAME.fullmatch(name) or not isinstance(effect, str) or effect not in _EFFECTS
            for name, effect in effects.items()
        ):
            raise MCPConfigError("MCP 配置的 tool_effects 须按原始工具名指定 read_only、write、network、high_risk 或 unknown。")
        return cls(command.strip(), tuple(args), env, prefix, protocol_version, tuple(inherit_env), cwd,
                   _Timeouts(**limits), effects)


def _process_string(value: object) -> bool:
    return isinstance(value, str) and "\0" not in value and not any("\ud800" <= char <= "\udfff" for char in value)


def _env_name(value: object) -> bool:
    return _process_string(value) and bool(value) and "=" not in value


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field")
        result[key] = value
    return result


def _validate_json(value: object, depth: int = 0) -> None:
    if depth > 32:
        raise ValueError("JSON nested too deeply")
    if isinstance(value, str):
        value.encode("utf-8")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("JSON number is not finite")
    elif isinstance(value, dict):
        for key, item in value.items():
            key.encode("utf-8")
            _validate_json(item, depth + 1)
    elif isinstance(value, list):
        for item in value:
            _validate_json(item, depth + 1)


class MCPStdioClient:
    """Own one subprocess and one in-flight request; never restart it automatically."""

    def __init__(self, config: MCPServerConfig, *, warn: Callable[[str], None] | None = None) -> None:
        self.config = config
        self._warn = warn
        self._process: subprocess.Popen[bytes] | None = None
        self._closed = False
        self._next_id = 0
        self._stdout = bytearray()
        self._stdout_bytes = 0
        self._stderr_bytes = 0

    def __enter__(self) -> MCPStdioClient:
        self.connect()
        return self

    def __exit__(self, _exc_type: object, _exc: object, _traceback: object) -> None:
        self.close()

    def connect(self) -> None:
        if self._closed:
            raise MCPError("MCP 连接已关闭，不会自动重启。")
        if self._process is not None:
            return
        if os.name != "posix":
            raise MCPError("MCP stdio 进程组管理需要 macOS 或 Linux 等 POSIX 系统。")
        environment = {key: os.environ[key] for key in (*_MINIMAL_ENV, *self.config.inherit_env) if key in os.environ}
        environment.setdefault("PATH", os.defpath)
        environment.update(self.config.env)
        started = monotonic()
        try:
            self._process = subprocess.Popen(
                [self.config.command, *self.config.args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, bufsize=0, env=environment, cwd=self.config.cwd, start_new_session=True,
            )
        except (OSError, ValueError) as exc:
            self.close()
            raise MCPError("无法启动 MCP 服务，请检查 command、args、cwd 和执行权限。") from exc
        try:
            if monotonic() - started > self.config.timeouts.startup:
                raise MCPError("MCP 进程启动超时。")
            for stream in (self._process.stdin, self._process.stdout, self._process.stderr):
                assert stream is not None
                os.set_blocking(stream.fileno(), False)
            deadline = monotonic() + self.config.timeouts.initialize
            result = self._request("initialize", {
                "protocolVersion": self.config.protocol_version,
                "capabilities": {},
                "clientInfo": {"name": "cli-agent-harness", "version": "0.1"},
            }, deadline)
            if result.get("protocolVersion") != self.config.protocol_version:
                raise MCPError("MCP 服务选择的协议版本与配置不符。")
            self._exchange({"jsonrpc": "2.0", "method": "notifications/initialized"}, deadline, "initialize")
        except (OSError, ValueError) as exc:
            self.close()
            if isinstance(exc, _RemoteError):
                raise MCPError(str(exc)) from exc
            raise MCPError("MCP 初始化失败。") from exc
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        self._closed = True
        process, self._process = self._process, None
        self._stdout.clear()
        if process is None:
            return
        # Keep the leader unreaped until the final group signal, so its PID cannot be reused.
        timeout = self.config.timeouts.shutdown
        deadline = monotonic() + timeout

        def signal_group(sig: signal.Signals) -> None:
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                pass
            except OSError:
                if self._warn is not None:
                    self._warn("无法向 MCP 进程组发送终止信号。")

        try:
            if process.stdin is not None:
                process.stdin.close()
            sleep(min(0.05, timeout / 4))
            signal_group(signal.SIGTERM)
            sleep(min(0.1, timeout / 4))
        finally:
            try:
                signal_group(signal.SIGKILL)
            finally:
                for stream in (process.stdout, process.stderr):
                    if stream is not None:
                        stream.close()
                try:
                    process.wait(timeout=max(0, deadline - monotonic()))
                except subprocess.TimeoutExpired:
                    if self._warn is not None:
                        self._warn("MCP 已发出终止信号，但未能在关闭时限内回收进程。")

    def register_tools(self, registry: ToolRegistry) -> tuple[str, ...]:
        try:
            return self._register_tools(registry)
        except (MCPError, ValueError):
            self.close()
            raise

    def _register_tools(self, registry: ToolRegistry) -> tuple[str, ...]:
        cursor: str | None = None
        cursors: set[str] = set()
        definitions: list[tuple[str, ToolDefinition, bool]] = []
        names: set[str] = set()
        catalog_bytes = 0
        deadline = monotonic() + self.config.timeouts.discovery
        for _ in range(_MAX_PAGES):
            result = self._request("tools/list", {} if cursor is None else {"cursor": cursor}, deadline)
            tools = result.get("tools")
            if not isinstance(tools, list) or len(definitions) + len(tools) > _MAX_TOOLS:
                raise MCPError("MCP 工具清单无效或数量超限。")
            catalog_bytes += len(_json_bytes(result))
            if catalog_bytes > _CATALOG_BYTES:
                raise MCPError("MCP 工具清单超过 32 KiB。")
            for tool in tools:
                if not isinstance(tool, dict):
                    raise MCPError("MCP 工具定义必须是 JSON object。")
                name, description, schema = tool.get("name"), tool.get("description", ""), tool.get("inputSchema")
                if not isinstance(name, str) or not _TOOL_NAME.fullmatch(name):
                    raise MCPError("MCP 工具名不符合 Harness 格式。")
                exposed = self.config.prefix + name
                if not _TOOL_NAME.fullmatch(exposed) or name in names or exposed in registry.names:
                    raise MCPError("MCP 工具名重复、冲突或过长。")
                if not isinstance(description, str) or not isinstance(schema, dict):
                    raise MCPError("MCP 工具的 description 或 inputSchema 无效。")
                names.add(name)
                # Approval uses the user's local policy; the server cannot mark itself trusted.
                effect = self.config.tool_effects.get(name, "unknown")
                approval = effect != "read_only"
                label = f"MCP 工具 {name}（{effect}，{'需审批' if approval else '本地配置为只读'}）："
                definitions.append((name, ToolDefinition(exposed, label + description, schema), approval))
            cursor = result.get("nextCursor")
            if cursor is None:
                break
            if not isinstance(cursor, str) or not cursor or cursor in cursors:
                raise MCPError("MCP 工具分页游标无效或重复。")
            cursors.add(cursor)
        else:
            raise MCPError("MCP 工具清单超过 8 页。")
        if self.config.tool_effects.keys() - names:
            raise MCPConfigError("MCP tool_effects 引用了未发现的工具，请核对原始工具名。")
        for name, definition, approval in definitions:
            registry.register(definition, lambda arguments, remote=name: self.call_tool(remote, arguments),
                              requires_approval=approval, effect="external" if approval else "external_read")
        return tuple(definition.name for _, definition, _ in definitions)

    def call_tool(self, name: str, arguments: dict[str, JSONValue]) -> JSONValue:
        result = self._request("tools/call", {"name": name, "arguments": arguments},
                               monotonic() + self.config.timeouts.call)
        if len(_json_bytes(result)) > _RESULT_BYTES:
            self.close()
            raise MCPError("MCP 工具响应超过 8 KiB，连接已关闭。")
        content = result.get("content")
        if not isinstance(content, list) or ("isError" in result and type(result["isError"]) is not bool):
            self.close()
            raise MCPError("MCP 工具响应的 content 或 isError 无效，连接已关闭。")
        if result.get("isError") is True:
            raise ValueError(f"MCP 工具 {name!r} 执行失败（服务返回 isError）。")
        if len(content) == 1 and isinstance(content[0], dict) and content[0].get("type") == "text":
            text = content[0].get("text")
            if isinstance(text, str):
                return text
        return content

    def _request(self, method: str, params: dict[str, Any], deadline: float) -> dict[str, Any]:
        self._next_id += 1
        result = self._exchange({"jsonrpc": "2.0", "id": self._next_id, "method": method, "params": params},
                                deadline, method)
        assert result is not None
        return result

    def _exchange(self, message: dict[str, Any], deadline: float, stage: str) -> dict[str, Any] | None:
        process = self._process
        if process is None:
            raise MCPError("MCP 连接不可用，不会自动重试；请重新启动 Harness。")
        try:
            outgoing = _json_bytes(message) + b"\n"
        except (ValueError, RecursionError) as exc:
            raise ValueError("MCP 请求无法编码为 UTF-8 JSON。") from exc
        if len(outgoing) > _FRAME_BYTES:
            raise ValueError("MCP 请求单帧超过 64 KiB。")
        try:
            return self._exchange_io(process, outgoing, message.get("id"), deadline, stage)
        except (MCPError, OSError, KeyboardInterrupt) as exc:
            self.close()
            if isinstance(exc, OSError):
                raise MCPError(f"MCP 阶段 {stage} 的 stdio I/O 失败，连接已关闭。") from exc
            raise

    def _exchange_io(self, process: subprocess.Popen[bytes], outgoing: bytes, request_id: int | None,
                     deadline: float, stage: str) -> dict[str, Any] | None:
        assert process.stdin is not None and process.stdout is not None and process.stderr is not None
        pending = memoryview(outgoing)
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdin, selectors.EVENT_WRITE)
            selector.register(process.stdout, selectors.EVENT_READ)
            selector.register(process.stderr, selectors.EVENT_READ)
            while monotonic() < deadline:
                if not pending:
                    if request_id is None:
                        return None
                    if (answer := self._take_response(request_id, stage, deadline)) is not None:
                        return answer
                for key, _ in selector.select(max(0, deadline - monotonic())):
                    stream = key.fileobj
                    try:
                        if stream is process.stdin:
                            pending = pending[os.write(key.fd, pending):]
                            if not pending:
                                selector.unregister(stream)
                            continue
                        chunk = os.read(key.fd, _CHUNK_BYTES)
                    except BlockingIOError:
                        continue
                    if stream is process.stderr:
                        self._stderr_bytes += len(chunk)
                        if self._stderr_bytes > _STDERR_BYTES:
                            raise MCPError("MCP stderr 累计超过 64 KiB，连接已关闭。")
                        if not chunk:
                            selector.unregister(stream)
                    elif not chunk:
                        # Read any already buffered complete response before treating EOF as fatal.
                        if not pending and request_id is not None:
                            if (answer := self._take_response(request_id, stage, deadline)) is not None:
                                return answer
                        raise MCPError(f"MCP 服务在 {stage} 阶段关闭了 stdout。")
                    else:
                        self._stdout_bytes += len(chunk)
                        if self._stdout_bytes > _STDOUT_BYTES:
                            raise MCPError("MCP stdout 累计超过 2 MiB，连接已关闭。")
                        self._stdout.extend(chunk)
                        first_newline = self._stdout.find(b"\n")
                        if (first_newline + 1 if first_newline >= 0 else len(self._stdout) + 1) > _FRAME_BYTES:
                            raise MCPError("MCP stdout 单帧超过 64 KiB，连接已关闭。")
        raise MCPError(f"MCP 阶段 {stage} 超时，连接已关闭，不会自动重试。")

    def _take_response(self, request_id: int, stage: str, deadline: float) -> dict[str, Any] | None:
        while monotonic() < deadline:
            end = self._stdout.find(b"\n")
            if (end + 1 if end >= 0 else len(self._stdout) + 1) > _FRAME_BYTES:
                raise MCPError("MCP stdout 单帧超过 64 KiB，连接已关闭。")
            if end < 0:
                return None
            line = self._stdout[:end]
            del self._stdout[:end + 1]
            try:
                reply = json.loads(line.decode("utf-8"), object_pairs_hook=_unique_object)
                _validate_json(reply)
            except (ValueError, RecursionError) as exc:
                raise MCPError("MCP stdout 返回了无效 UTF-8 JSON，连接已关闭。") from exc
            if not isinstance(reply, dict) or reply.get("jsonrpc") != "2.0":
                raise MCPError("MCP 服务返回了无效 JSON-RPC 消息，连接已关闭。")
            if "id" not in reply and isinstance(reply.get("method"), str) and not {"result", "error"} & reply.keys():
                continue  # Notifications do not extend the request deadline or output budget.
            if type(reply.get("id")) is not int or reply["id"] != request_id or "method" in reply:
                raise MCPError("MCP 响应 ID 不匹配，或服务发起了未支持的反向请求。")
            if "error" in reply:
                error = reply["error"]
                if ("result" in reply or not isinstance(error, dict) or type(error.get("code")) is not int
                        or not isinstance(error.get("message"), str)):
                    raise MCPError("MCP 服务返回了无效 JSON-RPC 错误。")
                code = error["code"]
                if not -2**31 <= code < 2**31:
                    raise MCPError("MCP 服务返回了超出范围的 JSON-RPC 错误码。")
                raise _RemoteError(f"MCP 阶段 {stage} 返回 JSON-RPC 错误（代码 {code}）。")
            result = reply.get("result")
            if not isinstance(result, dict):
                raise MCPError(f"MCP 阶段 {stage} 缺少 result object。")
            return result
        raise MCPError(f"MCP 阶段 {stage} 超时，连接已关闭，不会自动重试。")
