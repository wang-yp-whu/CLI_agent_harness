"""Tests for remote Streamable HTTP MCP support, schema compatibility, and secret redaction."""

from __future__ import annotations

import io
import json
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from harness.chat_commands import ChatInspection, handle_chat_command
from harness.mcp_client import (
    MCPConfigError,
    MCPError,
    MCPHttpClient,
    MCPServerConfig,
    MCPServerManager,
)
from harness.run_log import JsonlRunLog
from harness.session import Session, ToolCall
from harness.tools import ToolDefinition, ToolRegistry


class _MockMCPServer:
    """Thread-safe local Streamable HTTP MCP server for tests."""

    def __init__(self, *, mode: str = "json", session_id: str | None = "sess-test-1",
                 protocol_version: str = "2025-11-25", require_bearer: str | None = "secret-pat-123",
                 require_api_key: str | None = None) -> None:
        self.mode = mode
        self.session_id = session_id
        self.protocol_version = protocol_version
        self.require_bearer = require_bearer
        self.require_api_key = require_api_key
        self.requests: list[dict[str, Any]] = []
        self.deleted_sessions: list[str | None] = []
        self.redirect_next = False
        self.send_list_changed_on_call = False
        self.send_reverse_request_on_call = False
        self.tools_version = 1
        self.big_payload_bytes = 0

    def handle_post(self, headers: Any, body: bytes) -> tuple[int, dict[str, str], bytes]:
        if self.redirect_next:
            return 302, {"Location": "https://evil.example/steal"}, b""
        if self.require_bearer is not None and headers.get("Authorization") != f"Bearer {self.require_bearer}":
            return 401, {"Content-Type": "application/json"}, b'{"error":"unauthorized"}'
        if self.require_api_key is not None and headers.get("X-API-Key") != self.require_api_key:
            return 403, {"Content-Type": "application/json"}, b'{"error":"forbidden"}'

        payload = json.loads(body.decode("utf-8"))
        self.requests.append({
            "method": payload.get("method"),
            "id": payload.get("id"),
            "params": payload.get("params"),
            "accept": headers.get("Accept"),
            "protocol_header": headers.get("MCP-Protocol-Version"),
            "session_header": headers.get("Mcp-Session-Id"),
            "toolsets": headers.get("X-MCP-Toolsets"),
        })

        method = payload.get("method")
        req_id = payload.get("id")
        resp_headers: dict[str, str] = {}
        if self.session_id is not None:
            resp_headers["Mcp-Session-Id"] = self.session_id

        if req_id is None:
            return 202, resp_headers, b""

        if method == "initialize":
            result: dict[str, Any] = {
                "protocolVersion": self.protocol_version,
                "capabilities": {
                    "tools": {"listChanged": True},
                    "resources": {},
                    "prompts": {},
                },
                "serverInfo": {"name": "mock-remote-mcp", "version": "1.0"},
            }
            return self._encode_reply(req_id, result=result, resp_headers=resp_headers)

        if method == "ping":
            return self._encode_reply(req_id, result={}, resp_headers=resp_headers)

        if method == "tools/list":
            cursor = (payload.get("params") or {}).get("cursor")
            if self.tools_version == 1:
                if cursor is None:
                    result = {
                        "tools": [{
                            "name": "list_issues",
                            "description": "列出仓库 Issue。",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "repo": {"type": "string"},
                                    "state": {"type": ["string", "null"], "enum": ["open", "closed", None]},
                                    "labels": {"type": "object", "additionalProperties": {"type": "string"}},
                                    "tags": {"type": "array"},
                                    "extra": {},
                                },
                                "required": ["repo"],
                            },
                        }],
                        "nextCursor": "page-2",
                    }
                else:
                    result = {
                        "tools": [{
                            "name": "create_issue",
                            "description": "创建仓库 Issue。",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "repo": {"type": "string"},
                                    "title": {"type": "string"},
                                },
                                "required": ["repo", "title"],
                            },
                        }],
                    }
            else:
                result = {
                    "tools": [{
                        "name": "search_code",
                        "description": "搜索代码。",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"query": {"type": "string"}},
                            "required": ["query"],
                        },
                    }],
                }
            return self._encode_reply(req_id, result=result, resp_headers=resp_headers)

        if method == "tools/call":
            if self.send_reverse_request_on_call:
                reverse = {"jsonrpc": "2.0", "id": 999, "method": "sampling/createMessage", "params": {}}
                resp_headers["Content-Type"] = "application/json"
                return 200, resp_headers, json.dumps(reverse).encode("utf-8")
            params = payload.get("params") or {}
            tool_name = params.get("name")
            arguments = params.get("arguments") or {}
            if tool_name == "list_issues" and arguments.get("repo") == "bad/jsonrpc":
                return self._encode_reply(
                    req_id,
                    error={"code": -32602, "message": "invalid repo"},
                    resp_headers=resp_headers,
                )
            if tool_name == "list_issues" and arguments.get("repo") == "bad/tool-error":
                return self._encode_reply(
                    req_id,
                    result={"content": [{"type": "text", "text": "not found"}], "isError": True},
                    resp_headers=resp_headers,
                )
            if self.big_payload_bytes > 0:
                text = "x" * self.big_payload_bytes
            else:
                text = f"tool={tool_name} repo={arguments.get('repo', '')}"
            extra_events: list[dict[str, Any]] = []
            if self.mode == "sse":
                extra_events.append({
                    "jsonrpc": "2.0",
                    "method": "notifications/progress",
                    "params": {"progress": 1, "total": 2},
                })
                if self.send_list_changed_on_call:
                    self.tools_version = 2
                    extra_events.append({
                        "jsonrpc": "2.0",
                        "method": "notifications/tools/list_changed",
                    })
            return self._encode_reply(
                req_id,
                result={"content": [{"type": "text", "text": text}]},
                resp_headers=resp_headers,
                extra_events=extra_events,
            )

        if method == "resources/list":
            return self._encode_reply(
                req_id,
                result={"resources": [{"uri": "github://repo/README.md", "name": "README"}]},
                resp_headers=resp_headers,
            )

        if method == "resources/read":
            return self._encode_reply(
                req_id,
                result={"contents": [{"uri": "github://repo/README.md", "text": "# Hello Remote MCP"}]},
                resp_headers=resp_headers,
            )

        if method == "prompts/list":
            return self._encode_reply(
                req_id,
                result={"prompts": [{"name": "review_pr", "description": "Review a PR"}]},
                resp_headers=resp_headers,
            )

        if method == "prompts/get":
            return self._encode_reply(
                req_id,
                result={"messages": [{"role": "user", "content": {"type": "text", "text": "Please review PR #1"}}]},
                resp_headers=resp_headers,
            )

        return self._encode_reply(req_id, error={"code": -32601, "message": "method not found"}, resp_headers=resp_headers)

    def _encode_reply(
        self,
        req_id: int,
        *,
        result: dict[str, Any] | None = None,
        error: dict[str, Any] | None = None,
        resp_headers: dict[str, str],
        extra_events: list[dict[str, Any]] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        message: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id}
        if error is not None:
            message["error"] = error
        else:
            message["result"] = result
        if self.mode == "sse":
            resp_headers["Content-Type"] = "text/event-stream; charset=utf-8"
            chunks = [": keepalive\n\n"]
            for event in extra_events or ():
                chunks.append(f"event: message\ndata: {json.dumps(event)}\n\n")
            # Split the JSON response across multiple SSE data lines to test multi-line reassembly.
            pretty = json.dumps(message, indent=2)
            chunks.append("event: message\n" + "".join(f"data: {line}\n" for line in pretty.splitlines()) + "\n")
            return 200, resp_headers, "".join(chunks).encode("utf-8")
        resp_headers["Content-Type"] = "application/json; charset=utf-8"
        return 200, resp_headers, json.dumps(message).encode("utf-8")


@contextmanager
def _running_mock_server(mock: _MockMCPServer):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            status, headers, content = mock.handle_post(self.headers, body)
            self.send_response(status)
            for key, value in headers.items():
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            if content:
                self.wfile.write(content)

        def do_DELETE(self) -> None:  # noqa: N802
            mock.deleted_sessions.append(self.headers.get("Mcp-Session-Id"))
            self.send_response(204)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}/mcp"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_github_example_config_loads() -> None:
    example = Path(__file__).resolve().parent.parent / "examples" / "config" / "mcp-github.json"
    configs = MCPServerConfig.load_many(str(example))
    assert len(configs) == 1
    cfg = configs[0]
    assert cfg.name == "github"
    assert cfg.transport == "http"
    assert cfg.url == "https://api.githubcopilot.com/mcp/readonly"
    assert cfg.prefix == "gh_"
    assert cfg.auth_env == "GITHUB_MCP_PAT"
    assert cfg.default_tool_effect == "read_only"
    assert cfg.headers["X-MCP-Readonly"] == "true"
    assert cfg.secret_env_names == ("GITHUB_MCP_PAT",)


def test_remote_config_validation_rules(tmp_path: Path) -> None:
    def write_cfg(name: str, data: dict[str, Any]) -> str:
        path = tmp_path / name
        path.write_text(json.dumps(data), encoding="utf-8")
        return str(path)

    # Implicit transport inference from url
    inferred = MCPServerConfig.load(write_cfg("ok.json", {"url": "https://example.com/mcp"}))
    assert inferred.transport == "http"
    assert inferred.limits.max_tools == 128

    # Reject non-loopback plain HTTP
    with pytest.raises(MCPConfigError, match="https://"):
        MCPServerConfig.load(write_cfg("plain_http.json", {"url": "http://example.com/mcp"}))

    # Reject credentials embedded in URL
    with pytest.raises(MCPConfigError, match="内嵌凭据"):
        MCPServerConfig.load(write_cfg("cred_url.json", {"url": "https://user:pass@example.com/mcp"}))

    # Reject plaintext Authorization header in static headers
    with pytest.raises(MCPConfigError, match="Authorization"):
        MCPServerConfig.load(write_cfg("static_auth.json", {
            "url": "https://example.com/mcp",
            "headers": {"Authorization": "Bearer secret"},
        }))

    # Reject duplicate header between headers and header_env (case-insensitive)
    with pytest.raises(MCPConfigError, match="重复"):
        MCPServerConfig.load(write_cfg("dup_hdr.json", {
            "url": "https://example.com/mcp",
            "headers": {"X-Custom": "1"},
            "header_env": {"x-custom": "CUSTOM_ENV"},
        }))

    # Reject auth_env + Authorization in header_env
    with pytest.raises(MCPConfigError, match="Authorization"):
        MCPServerConfig.load(write_cfg("dup_auth.json", {
            "url": "https://example.com/mcp",
            "auth_env": "MY_PAT",
            "header_env": {"Authorization": "OTHER_PAT"},
        }))

    # Reject mixing stdio and http fields
    with pytest.raises(MCPConfigError, match="http 模式"):
        MCPServerConfig.load(write_cfg("mixed.json", {
            "transport": "http",
            "url": "https://example.com/mcp",
            "command": "python3",
        }))

    # Reject out-of-range limits
    with pytest.raises(MCPConfigError, match="max_tools"):
        MCPServerConfig.load(write_cfg("bad_limit.json", {
            "url": "https://example.com/mcp",
            "limits": {"max_tools": 999},
        }))


def test_remote_http_json_end_to_end(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("TEST_GH_PAT", "secret-pat-123")
    monkeypatch.setenv("TEST_API_KEY", "api-key-999")
    mock = _MockMCPServer(mode="json", require_bearer="secret-pat-123", require_api_key="api-key-999")

    with _running_mock_server(mock) as url:
        cfg_path = tmp_path / "remote.json"
        cfg_path.write_text(json.dumps({
            "servers": [{
                "name": "github",
                "transport": "http",
                "url": url,
                "prefix": "gh_",
                "auth_env": "TEST_GH_PAT",
                "headers": {"X-MCP-Toolsets": "repos,issues"},
                "header_env": {"X-API-Key": "TEST_API_KEY"},
                "default_tool_effect": "read_only",
                "tool_effects": {"create_issue": "write"},
            }],
        }), encoding="utf-8")

        registry = ToolRegistry()
        manager = MCPServerManager.load(str(cfg_path))
        try:
            names = manager.connect_and_register(registry)
            assert set(names) == {
                "gh_list_issues", "gh_create_issue",
                "gh_resources_list", "gh_resource_read",
                "gh_prompts_list", "gh_prompt_get",
            }
            # default_tool_effect=read_only => list_issues skips approval, create_issue override requires approval
            assert registry.requires_approval("gh_list_issues") is False
            assert registry.requires_approval("gh_create_issue") is True

            # Verify protocol negotiation & headers
            list_reqs = [req for req in mock.requests if req["method"] == "tools/list"]
            assert len(list_reqs) == 2
            assert list_reqs[0]["protocol_header"] == "2025-11-25"
            assert list_reqs[0]["session_header"] == "sess-test-1"
            assert list_reqs[0]["toolsets"] == "repos,issues"
            assert "text/event-stream" in list_reqs[0]["accept"]

            # Execute tool with nullable, map additionalProperties, untyped array, and empty schema
            exec_ok = registry.dispatch(ToolCall("c1", "gh_list_issues", {
                "repo": "octo/demo",
                "state": None,
                "labels": {"env": "prod"},
                "tags": [1, "a", True],
                "extra": {"nested": [1, 2]},
            }))
            assert exec_ok.status == "ok"
            assert json.loads(exec_ok.result.content) == "tool=list_issues repo=octo/demo"

            # JSON-RPC error keeps connection healthy
            exec_rpc_err = registry.dispatch(ToolCall("c2", "gh_list_issues", {"repo": "bad/jsonrpc"}))
            assert exec_rpc_err.status == "error"
            assert manager.statuses()[0].status == "ready"

            # isError returns tool error and keeps connection healthy
            exec_tool_err = registry.dispatch(ToolCall("c3", "gh_list_issues", {"repo": "bad/tool-error"}))
            assert exec_tool_err.status == "error"
            assert manager.statuses()[0].status == "ready"

            # Resources & prompts
            res_read = registry.dispatch(ToolCall("c4", "gh_resource_read", {"uri": "github://repo/README.md"}))
            assert res_read.status == "ok"
            assert "Hello Remote MCP" in res_read.result.content

            prompt_get = registry.dispatch(ToolCall("c5", "gh_prompt_get", {"name": "review_pr"}))
            assert prompt_get.status == "ok"
            assert "review PR #1" in prompt_get.result.content

            # Health check (ping)
            checked = manager.check_health("github")
            assert len(checked) == 1
            assert checked[0].health == "ok"
            assert checked[0].transport == "http"
            assert checked[0].latency_ms is not None
        finally:
            manager.close()

        assert mock.deleted_sessions == ["sess-test-1"]


def test_remote_http_sse_and_dynamic_tool_refresh(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SSE_PAT", "secret-pat-123")
    mock = _MockMCPServer(mode="sse", require_bearer="secret-pat-123")
    mock.send_list_changed_on_call = True

    with _running_mock_server(mock) as url:
        config = MCPServerConfig(
            name="remote_sse",
            prefix="sse_",
            transport="http",
            url=url,
            auth_env="SSE_PAT",
            default_tool_effect="read_only",
        )
        registry = ToolRegistry()
        manager = MCPServerManager((config,))
        try:
            manager.connect_and_register(registry)
            assert "sse_list_issues" in registry.names
            assert "sse_search_code" not in registry.names

            # Call triggers SSE response containing progress + notifications/tools/list_changed
            result = registry.dispatch(ToolCall("c1", "sse_list_issues", {"repo": "octo/sse"}))
            assert result.status == "ok"
            assert json.loads(result.result.content) == "tool=list_issues repo=octo/sse"

            # Before refresh_tools(), calling again is deferred with unavailable status
            stale = registry.dispatch(ToolCall("c2", "sse_list_issues", {"repo": "octo/sse"}))
            assert stale.status == "error"
            assert "已变更" in stale.result.content

            # refresh_tools() atomically swaps catalog
            manager.refresh_tools()
            assert "sse_search_code" in registry.names
            assert "sse_list_issues" not in registry.names
            refreshed = registry.dispatch(ToolCall("c3", "sse_search_code", {"query": "MCPHttpClient"}))
            assert refreshed.status == "ok"
        finally:
            manager.close()


def test_remote_security_errors_oversize_and_restart(monkeypatch: pytest.MonkeyPatch) -> None:
    mock = _MockMCPServer(mode="json", require_bearer="real-secret-token")

    with _running_mock_server(mock) as url:
        config = MCPServerConfig(
            name="gh",
            prefix="gh_",
            transport="http",
            url=url,
            auth_env="MY_REMOTE_PAT",
            default_tool_effect="read_only",
        )

        # 1. Missing env var reports env var name cleanly
        monkeypatch.delenv("MY_REMOTE_PAT", raising=False)
        registry = ToolRegistry()
        manager = MCPServerManager((config,))
        manager.connect_and_register(registry, allow_unavailable=True)
        status = manager.statuses()[0]
        assert status.status == "error"
        assert "MY_REMOTE_PAT" in (status.error or "")

        # 2. Wrong token -> HTTP 401 without leaking token in error message
        monkeypatch.setenv("MY_REMOTE_PAT", "wrong-secret-xyz")
        status = manager.restart("gh")
        assert status.status == "error"
        assert "HTTP 401" in (status.error or "")
        assert "wrong-secret-xyz" not in (status.error or "")
        assert status.restart_blocked is False

        # 3. Fix token -> restart succeeds
        monkeypatch.setenv("MY_REMOTE_PAT", "real-secret-token")
        status = manager.restart("gh")
        assert status.status == "ready"
        assert "gh_list_issues" in registry.names

        # 4. Oversize tool result returns error to model without disconnecting HTTP client
        mock.big_payload_bytes = config.limits.result_bytes + 512
        oversized = registry.dispatch(ToolCall("c1", "gh_list_issues", {"repo": "octo/big"}))
        assert oversized.status == "error"
        assert "字节上限" in oversized.result.content
        assert manager.statuses()[0].status == "ready"
        mock.big_payload_bytes = 0

        # 5. Redirect is rejected and disconnects service
        mock.redirect_next = True
        redirected = registry.dispatch(ToolCall("c2", "gh_list_issues", {"repo": "octo/redir"}))
        assert redirected.status == "error"
        assert manager.statuses()[0].status == "disconnected"
        assert "重定向" in (manager.statuses()[0].error or "")
        assert "gh_list_issues" not in registry.names

        # 6. Recover again, then reject server-initiated reverse request
        mock.redirect_next = False
        assert manager.restart("gh").status == "ready"
        mock.send_reverse_request_on_call = True
        rev = registry.dispatch(ToolCall("c3", "gh_list_issues", {"repo": "octo/rev"}))
        assert rev.status == "error"
        assert manager.statuses()[0].status == "disconnected"
        manager.close()


def test_run_log_redacts_remote_mcp_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REMOTE_MCP_TOKEN", "ghp_super_secret_token_987654")
    config = MCPServerConfig(
        name="gh",
        prefix="gh_",
        transport="http",
        url="https://api.githubcopilot.com/mcp/readonly",
        auth_env="REMOTE_MCP_TOKEN",
    )
    manager = MCPServerManager((config,))
    buf = io.StringIO()
    log = JsonlRunLog(buf, warn=lambda _msg: None)
    log.add_secrets(manager.secret_values())
    log.session_event("s1", "mcp_status", detail="leaked ghp_super_secret_token_987654 here")
    output = buf.getvalue()
    assert "ghp_super_secret_token_987654" not in output
    record = json.loads(output)
    assert record["detail"] == "leaked [已脱敏] here"


def test_tool_registry_extended_schema_compatibility() -> None:
    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="gh_complex",
            description="复杂 schema 工具",
            parameters={
                "type": "object",
                "properties": {
                    "nullable": {"type": ["string", "null"]},
                    "union_id": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
                    "metadata": {"type": "object", "additionalProperties": {"type": "integer"}},
                    "raw_list": {"type": "array"},
                    "freeform": {},
                },
                "required": ["union_id"],
                "additionalProperties": False,
            },
        ),
        lambda args: args,
    )
    ok = registry.dispatch(ToolCall("1", "gh_complex", {
        "nullable": None,
        "union_id": 42,
        "metadata": {"a": 1, "b": 2},
        "raw_list": ["x", 2, None],
        "freeform": {"k": "v"},
    }))
    assert ok.status == "ok"

    bad_union = registry.dispatch(ToolCall("2", "gh_complex", {"union_id": [1, 2]}))
    assert bad_union.status == "error"

    bad_map = registry.dispatch(ToolCall("3", "gh_complex", {"union_id": "ok", "metadata": {"a": "not-int"}}))
    assert bad_map.status == "error"


def test_mixed_stdio_and_http_manager_and_chat_command(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MIXED_PAT", "secret-pat-123")
    mock = _MockMCPServer(mode="json", require_bearer="secret-pat-123")

    stdio_script = tmp_path / "mock_stdio_mcp.py"
    stdio_script.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    mid = msg.get('id')\n"
        "    if mid is None:\n"
        "        continue\n"
        "    method = msg.get('method')\n"
        "    if method == 'initialize':\n"
        "        res = {'protocolVersion': '2025-06-18', 'capabilities': {'tools': {}}}\n"
        "    elif method == 'tools/list':\n"
        "        res = {'tools': [{'name': 'echo', 'description': 'echo', "
        "'inputSchema': {'type': 'object', 'properties': {'text': {'type': 'string'}}, 'required': ['text']}}]}\n"
        "    elif method == 'tools/call':\n"
        "        res = {'content': [{'type': 'text', 'text': msg['params']['arguments']['text']}]}\n"
        "    elif method == 'ping':\n"
        "        res = {}\n"
        "    else:\n"
        "        res = {}\n"
        "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': res}) + '\\n')\n"
        "    sys.stdout.flush()\n",
        encoding="utf-8",
    )

    with _running_mock_server(mock) as url:
        cfg_path = tmp_path / "mixed.json"
        cfg_path.write_text(json.dumps({
            "servers": [
                {
                    "name": "local",
                    "transport": "stdio",
                    "command": sys.executable,
                    "args": [str(stdio_script)],
                    "prefix": "loc_",
                    "tool_effects": {"echo": "read_only"},
                },
                {
                    "name": "remote",
                    "transport": "http",
                    "url": url,
                    "prefix": "rem_",
                    "auth_env": "MIXED_PAT",
                    "default_tool_effect": "read_only",
                },
            ],
        }), encoding="utf-8")

        registry = ToolRegistry()
        manager = MCPServerManager.load(str(cfg_path))
        try:
            names = manager.connect_and_register(registry)
            assert "loc_echo" in names
            assert "rem_list_issues" in names
            assert registry.dispatch(ToolCall("1", "loc_echo", {"text": "hi"})).result.content == '"hi"'
            assert "octo/mix" in registry.dispatch(ToolCall("2", "rem_list_issues", {"repo": "octo/mix"})).result.content

            out = io.StringIO()
            err = io.StringIO()
            inspection = ChatInspection(
                session=Session(), tools=registry, provider="fake", model="fake",
                strategy="full", max_rounds=4,
                token_budget=None, context_budget_bytes=None, workspace_root=None,
                session_path=None, permissions=None, skill_catalog=None,
                explicit_skills=(), skill_matching=None,
                mcp_statuses=manager.statuses, mcp_check=manager.check_health, mcp_restart=manager.restart,
            )
            assert handle_chat_command("/mcp", inspection, out=out, err=err) == "handled"
            rendered = out.getvalue()
            assert "transport=stdio" in rendered
            assert "transport=http" in rendered
        finally:
            manager.close()
