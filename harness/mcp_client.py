"""Minimal MCP stdio client for discovering and invoking tools."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .session import JSONValue
from .tools import ToolDefinition, ToolRegistry


class MCPError(RuntimeError):
    """An MCP process or JSON-RPC exchange failed."""


class MCPConfigError(ValueError):
    """An MCP server configuration is invalid."""


@dataclass(frozen=True, slots=True)
class MCPServerConfig:
    command: str
    args: tuple[str, ...] = ()
    env: dict[str, str] | None = None
    prefix: str = "mcp_"
    protocol_version: str = "2025-06-18"

    @classmethod
    def load(cls, path: str) -> "MCPServerConfig":
        try:
            value = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise MCPConfigError(f"无法读取 MCP 配置（{exc}）。") from exc
        if not isinstance(value, dict):
            raise MCPConfigError("MCP 配置必须是 JSON object。")

        command = value.get("command")
        if not isinstance(command, str) or not command.strip():
            raise MCPConfigError("MCP 配置的 command 必须是非空字符串。")
        args = value.get("args", [])
        if not isinstance(args, list) or any(not isinstance(item, str) for item in args):
            raise MCPConfigError("MCP 配置的 args 必须是字符串数组。")
        raw_env = value.get("env", {})
        if not isinstance(raw_env, dict) or any(
            not isinstance(key, str) or not isinstance(item, str)
            for key, item in raw_env.items()
        ):
            raise MCPConfigError("MCP 配置的 env 必须是字符串到字符串的 object。")
        prefix = value.get("prefix", "mcp_")
        if not isinstance(prefix, str) or any(character.isspace() for character in prefix):
            raise MCPConfigError("MCP 配置的 prefix 必须是不含空白的字符串。")
        protocol_version = value.get("protocol_version", "2025-06-18")
        if not isinstance(protocol_version, str) or not protocol_version.strip():
            raise MCPConfigError("MCP 配置的 protocol_version 必须是非空字符串。")
        unknown = set(value) - {"command", "args", "env", "prefix", "protocol_version"}
        if unknown:
            raise MCPConfigError(f"MCP 配置包含未知字段：{sorted(unknown)!r}。")
        return cls(command.strip(), tuple(args), dict(raw_env), prefix, protocol_version)


@dataclass(frozen=True, slots=True)
class MCPTool:
    name: str
    description: str
    input_schema: dict[str, JSONValue]


class MCPStdioClient:
    """Own one MCP subprocess and speak newline-delimited JSON-RPC over stdio."""

    def __init__(self, config: MCPServerConfig) -> None:
        self.config = config
        self._process: subprocess.Popen[str] | None = None
        self._next_id = 0

    def __enter__(self) -> "MCPStdioClient":
        self.connect()
        return self

    def __exit__(self, _exc_type: object, _exc: object, _traceback: object) -> None:
        self.close()

    def connect(self) -> None:
        if self._process is not None:
            return
        environment = os.environ.copy()
        if self.config.env is not None:
            environment.update(self.config.env)
        try:
            process = subprocess.Popen(
                [self.config.command, *self.config.args],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=None,
                text=True,
                encoding="utf-8",
                bufsize=1,
                env=environment,
            )
        except OSError as exc:
            raise MCPError(f"无法启动 MCP 服务 {self.config.command!r}（{exc}）。") from exc
        self._process = process
        try:
            self._request(
                "initialize",
                {
                    "protocolVersion": self.config.protocol_version,
                    "capabilities": {},
                    "clientInfo": {"name": "cli-agent-harness", "version": "0.1"},
                },
            )
            self._notify("notifications/initialized")
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        if process.stdin is not None:
            process.stdin.close()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    def list_tools(self) -> tuple[MCPTool, ...]:
        tools: list[MCPTool] = []
        cursor: str | None = None
        while True:
            params: dict[str, JSONValue] = {} if cursor is None else {"cursor": cursor}
            result = self._request("tools/list", params)
            raw_tools = result.get("tools")
            if not isinstance(raw_tools, list):
                raise MCPError("MCP tools/list 响应缺少 tools 数组。")
            for index, raw_tool in enumerate(raw_tools):
                if not isinstance(raw_tool, dict):
                    raise MCPError(f"MCP tools/list tools[{index}] 必须是 JSON object。")
                name = raw_tool.get("name")
                description = raw_tool.get("description", "")
                input_schema = raw_tool.get("inputSchema")
                if not isinstance(name, str) or not name:
                    raise MCPError(f"MCP 工具 {index} 缺少有效 name。")
                if not isinstance(description, str):
                    raise MCPError(f"MCP 工具 {name!r} 的 description 必须是字符串。")
                if not isinstance(input_schema, dict):
                    raise MCPError(f"MCP 工具 {name!r} 缺少 inputSchema。")
                tools.append(MCPTool(name, description, input_schema))
            next_cursor = result.get("nextCursor")
            if next_cursor is None:
                return tuple(tools)
            if not isinstance(next_cursor, str):
                raise MCPError("MCP tools/list 的 nextCursor 必须是字符串或 null。")
            cursor = next_cursor

    def register_tools(self, registry: ToolRegistry) -> tuple[str, ...]:
        discovered = self.list_tools()
        registered: list[str] = []
        for tool in discovered:
            exposed_name = f"{self.config.prefix}{tool.name}"
            definition = ToolDefinition(
                name=exposed_name,
                description=f"MCP 工具 {tool.name}：{tool.description}".strip(),
                parameters=tool.input_schema,
            )
            registry.register(
                definition,
                lambda arguments, remote_name=tool.name: self.call_tool(remote_name, arguments),
            )
            registered.append(exposed_name)
        return tuple(registered)

    def call_tool(self, name: str, arguments: dict[str, JSONValue]) -> JSONValue:
        result = self._request("tools/call", {"name": name, "arguments": arguments})
        content = result.get("content", [])
        if not isinstance(content, list):
            raise MCPError("MCP tools/call 响应的 content 必须是数组。")
        if result.get("isError") is True:
            raise ValueError(f"MCP 工具 {name!r} 返回错误：{self._content_text(content)}")
        if len(content) == 1 and isinstance(content[0], dict) and content[0].get("type") == "text":
            text = content[0].get("text")
            if isinstance(text, str):
                return text
        return content

    @staticmethod
    def _content_text(content: list[object]) -> str:
        texts = [item.get("text", "") for item in content if isinstance(item, dict)]
        return " ".join(text for text in texts if isinstance(text, str)) or "无文本详情"

    def _notify(self, method: str, params: dict[str, JSONValue] | None = None) -> None:
        self._write({"jsonrpc": "2.0", "method": method, **({"params": params} if params else {})})

    def _request(self, method: str, params: dict[str, JSONValue]) -> dict[str, Any]:
        if self._process is None or self._process.stdin is None or self._process.stdout is None:
            raise MCPError("MCP 客户端尚未连接。")
        self._next_id += 1
        request_id = self._next_id
        self._write({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
        while True:
            line = self._process.stdout.readline()
            if not line:
                code = self._process.poll()
                raise MCPError(f"MCP 服务提前退出（退出码 {code}）。")
            try:
                message = json.loads(line)
            except json.JSONDecodeError as exc:
                raise MCPError(f"MCP 服务返回了无效 JSON（{exc.msg}）。") from exc
            if not isinstance(message, dict):
                raise MCPError("MCP 响应必须是 JSON object。")
            if message.get("id") != request_id:
                continue
            error = message.get("error")
            if error is not None:
                raise MCPError(f"MCP 请求 {method} 失败：{error}")
            result = message.get("result")
            if not isinstance(result, dict):
                raise MCPError(f"MCP 请求 {method} 缺少 result object。")
            return result

    def _write(self, message: dict[str, object]) -> None:
        assert self._process is not None and self._process.stdin is not None
        try:
            self._process.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
            self._process.stdin.flush()
        except OSError as exc:
            raise MCPError(f"写入 MCP 服务失败（{exc}）。") from exc
