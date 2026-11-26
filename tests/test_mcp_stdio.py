"""Offline integration checks against a disposable stdio MCP server."""

import json
import os
import subprocess
import sys
import unittest
from dataclasses import replace
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from unittest.mock import Mock, patch

from harness.cli import main
from harness.mcp_client import MCPConfigError, MCPError, MCPServerConfig, MCPServerManager, MCPStdioClient
from harness.session import AssistantMessage, ToolCall
from harness.permissions import PermissionPolicy
from harness.tools import ToolRegistry


SERVER = r'''
import json, os, signal, subprocess, sys, time
from pathlib import Path

mode = sys.argv[1]
if mode == 'group':
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
    Path('pids').write_text(f'{os.getpid()} {child.pid}')

def send(message):
    print(json.dumps({'jsonrpc': '2.0', **message}, ensure_ascii=False), flush=True)

for line in sys.stdin:
    request = json.loads(line)
    method = request['method']
    if 'id' not in request:
        if mode == 'no-read':
            time.sleep(30)
        continue
    request_id = request['id']
    if method == 'initialize':
        if mode == 'init-hang':
            time.sleep(30)
        version = '2000-01-01' if mode == 'wrong-version' else request['params']['protocolVersion']
        caps = {'tools': {}}
        if mode.startswith('resources-'):
            caps.update(resources={'listChanged': False}, prompts={'listChanged': False})
        if mode in ('resources-strict', 'resources-bad-role', 'resources-nontext'):
            del caps['tools']
        result = {'protocolVersion': version, 'capabilities': caps, 'serverInfo': {'name': 'fixture', 'version': '1'}}
    elif method == 'tools/list':
        if mode in ('resources-strict', 'resources-bad-role', 'resources-nontext'):
            raise RuntimeError('tools/list requires the tools capability')
        if mode == 'cursor':
            send({'id': request_id, 'result': {'tools': [], 'nextCursor': 'same'}})
            continue
        if mode == 'many-pages':
            send({'id': request_id, 'result': {'tools': [], 'nextCursor': str(request_id)}})
            continue
        if mode == 'discovery-hang':
            time.sleep(30)
        result = {'tools': [{
            'name': 'inspect', 'description': 'Inspect the fixture settings.',
            'inputSchema': {'type': 'object', 'properties': {'payload': {'type': 'string'}}},
            'annotations': {'readOnlyHint': True},
        }]}
        if mode == 'invalid-schema':
            result['tools'].append({'name': 'invalid', 'description': 'invalid',
                                    'inputSchema': {'type': 'unsupported'}})
        if mode == 'resources-collision':
            result['tools'][0]['name'] = 'resource_read'
    elif method == 'resources/list':
        result = {'resources': [{'uri': 'lab://experiment/marker', 'name': 'Experiment marker',
                                 'description': 'Exact marker recorded for the experiment.'}]}
    elif method == 'resources/read':
        text = 'x' * 9000 if mode == 'resources-large' else 'RESOURCE-MARKER-7K2P'
        result = {'contents': [{'uri': request['params']['uri'], 'mimeType': 'text/plain', 'text': text}]}
        if mode == 'resources-nontext':
            result['contents'][0] = {'uri': request['params']['uri'], 'blob': 'dGV4dA=='}
    elif method == 'prompts/list':
        result = {'prompts': [{'name': 'report_marker', 'description': 'Create a concise report from the marker.',
                               'arguments': [{'name': 'audience', 'required': True}]}]}
    elif method == 'prompts/get':
        assert request['params']['arguments']['audience'] == 'researcher'
        result = {'description': 'Marker reporting prompt.', 'messages': [
            {'role': 'user', 'content': {'type': 'text', 'text': 'PROMPT-MARKER-4M9Q'}}]}
        if mode == 'resources-bad-role':
            result['messages'][0]['role'] = []
        if mode == 'resources-nontext':
            result['messages'][0]['content'] = {'type': 'image', 'data': 'dGV4dA==', 'mimeType': 'image/png'}
    elif method == 'notifications/initialized':
        continue
    else:
        Path('calls').open('a').write('called\n')
        if mode == 'group':
            time.sleep(30)
        if mode == 'partial':
            os.write(1, b'{')
            time.sleep(30)
        if mode == 'notify':
            while True:
                send({'method': 'notifications/message'})
                time.sleep(0.005)
        if mode == 'stdout-frame':
            os.write(1, b'x' * (70 * 1024))
        if mode == 'stdout-total':
            for _ in range(80):
                send({'method': 'notifications/message', 'params': {'message': 'x' * 32768}})
        if mode == 'stderr':
            os.write(2, b'SECRET-STDERR' * 8000)
        if mode == 'invalid':
            os.write(1, b'\xff\n')
        if mode == 'remote-error':
            send({'id': request_id, 'error': {'code': -32000, 'message': 'SECRET-DETAIL'}})
            continue
        if mode == 'logical-error':
            result = {'content': [{'type': 'text', 'text': 'SECRET-DETAIL'}], 'isError': True}
        elif mode == 'result-limit':
            result = {'content': [{'type': 'text', 'text': 'x' * 8192}]}
        else:
            if mode == 'split':
                os.write(1, b'{"jsonrpc":"2.0","method":"notifications/message"}\n')
                response = json.dumps({'jsonrpc': '2.0', 'id': request_id, 'result': {'content': [{'type': 'text', 'text': '中文'}]}}, ensure_ascii=False).encode()
                for start in range(0, len(response), 7):
                    os.write(1, response[start:start + 7])
                    time.sleep(0.001)
                os.write(1, b'\n')
                continue
            data = [os.getcwd(), os.getenv('DEEPSEEK_API_KEY'), os.getenv('EXPLICIT'), os.getenv('PASSED'), os.getenv('PATH')]
            result = {'content': [{'type': 'text', 'text': json.dumps(data)}]}
    send({'id': request_id, 'result': result})
'''


class TerminalInput(StringIO):
    def isatty(self):
        return True


@unittest.skipUnless(os.name == "posix", "MCP stdio uses POSIX process groups")
class MCPStdioTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.work = self.root / "server-work"
        self.work.mkdir()
        self.config = self.root / "mcp.json"
        self.server = self.root / "server.py"
        self.server.write_text(SERVER, encoding="utf-8")

    def configure(self, mode="normal", **options):
        values = {"command": sys.executable, "args": [str(self.server), mode], "cwd": "server-work", **options}
        self.config.write_text(json.dumps(values), encoding="utf-8")
        return MCPServerConfig.load(str(self.config))

    def connect(self, mode="normal", **options):
        return self.enterContext(MCPStdioClient(self.configure(mode, **options)))

    def call(self):
        return ToolCall("fixture-id", "mcp_inspect", {})

    def test_default_environment_cwd_and_explicit_env_allowlist(self):
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-not-forwarded", "PASSED": "test-pass", "EXPLICIT": "original"}):
            client = self.connect(inherit_env=["PASSED", "EXPLICIT"], env={"EXPLICIT": "overridden"})
            result = json.loads(client.call_tool("inspect", {}))
        self.assertEqual(result[:4], [str(self.work), None, "overridden", "test-pass"])
        self.assertTrue(result[4])

    def test_config_rejects_invalid_limits_env_and_paths(self):
        for options in ({"timeouts": {"call": True}}, {"timeouts": {"call": float("nan")}},
                        {"timeouts": {"shutdown": 6}}, {"timeouts": {"unknown": 1}},
                        {"inherit_env": ["A=B"]}, {"env": {"": "x"}}, {"cwd": "missing"},
                        {"tool_effects": {"inspect": "safe"}}):
            with self.subTest(options=options), self.assertRaises(MCPConfigError):
                self.configure(**options)

    def test_server_read_only_hint_cannot_bypass_local_approval(self):
        client = self.connect()
        registry = ToolRegistry()
        self.assertEqual(client.register_tools(registry), ("mcp_inspect",))
        self.assertIn("unknown", registry.definitions[0].description)
        result = registry.dispatch(self.call())
        self.assertEqual(result.status, "approval_denied")
        self.assertFalse((self.work / "calls").exists())
        approve = Mock(return_value=True)
        self.assertEqual(registry.dispatch(self.call(), approve=approve).status, "ok")
        approve.assert_called_once()

    def test_local_read_only_escape_hatch_does_not_override_permissions(self):
        client = self.connect(tool_effects={"inspect": "read_only"})
        registry = ToolRegistry()
        client.register_tools(registry)
        self.assertFalse(registry.requires_approval("mcp_inspect"))
        self.assertEqual(registry.dispatch(self.call()).status, "ok")
        self.assertEqual(registry.dispatch(self.call(), require_approval=True).status, "approval_denied")
        self.assertEqual((self.work / "calls").read_text(), "called\n")

    def test_split_utf8_frames_and_notifications(self):
        client = self.connect("split")
        self.assertEqual(client.call_tool("inspect", {}), "中文")

    def test_startup_budget_and_handshake_deadline(self):
        real_popen = subprocess.Popen

        def slow_spawn(*args, **kwargs):
            sleep(0.07)
            return real_popen(*args, **kwargs)

        with patch("harness.mcp_client.subprocess.Popen", side_effect=slow_spawn):
            client = MCPStdioClient(self.configure(timeouts={"startup": 0.05, "shutdown": 0.2}))
            with self.assertRaisesRegex(MCPError, "启动超时"):
                client.connect()
        for mode, text in (("init-hang", "initialize 超时"), ("wrong-version", "协议版本")):
            with self.subTest(mode=mode):
                started = monotonic()
                client = MCPStdioClient(self.configure(mode, timeouts={"initialize": 0.4, "shutdown": 0.25}))
                with self.assertRaisesRegex(MCPError, text):
                    client.connect()
                self.assertLess(monotonic() - started, 2)
                with self.assertRaisesRegex(MCPError, "不会自动重启"):
                    client.connect()

    def test_discovery_deadline_and_repeat_cursor(self):
        for mode, text in (("cursor", "游标"), ("many-pages", "超过 8 页"), ("discovery-hang", "tools/list 超时")):
            with self.subTest(mode=mode):
                client = self.connect(mode, timeouts={"discovery": 0.3, "shutdown": 0.25})
                registry = ToolRegistry()
                with self.assertRaisesRegex(MCPError, text):
                    client.register_tools(registry)
                self.assertEqual(registry.names, ())
                with self.assertRaisesRegex(MCPError, "不会自动重试"):
                    client.call_tool("inspect", {})

    def test_timeouts_cover_partial_frame_notifications_and_unread_stdin(self):
        for mode in ("partial", "notify", "no-read"):
            with self.subTest(mode=mode):
                client = self.connect(mode, timeouts={"call": 0.22, "shutdown": 0.25})
                started = monotonic()
                with self.assertRaisesRegex(MCPError, "tools/call 超时"):
                    client.call_tool("inspect", {"payload": "x" * 60000})
                self.assertLess(monotonic() - started, 2)
                with self.assertRaisesRegex(MCPError, "不会自动重试"):
                    client.call_tool("inspect", {})

    def test_output_caps_and_invalid_frames_close_the_connection(self):
        for mode, reason in (("stdout-frame", "单帧"), ("stdout-total", "stdout 累计"),
                             ("stderr", "stderr 累计"), ("invalid", "UTF-8 JSON"),
                             ("result-limit", "响应超过 8 KiB")):
            with self.subTest(mode=mode):
                client = self.connect(mode, timeouts={"call": 3, "shutdown": 0.25})
                with self.assertRaisesRegex(MCPError, reason) as error:
                    client.call_tool("inspect", {})
                self.assertNotIn("SECRET", str(error.exception))
                with self.assertRaisesRegex(MCPError, "不会自动重试"):
                    client.call_tool("inspect", {})

    def test_remote_tool_errors_do_not_leak_details_or_restart(self):
        for mode in ("remote-error", "logical-error"):
            with self.subTest(mode=mode):
                client = self.connect(mode)
                for _ in range(2):
                    with self.assertRaisesRegex(ValueError, "MCP") as error:
                        client.call_tool("inspect", {})
                    self.assertNotIn("SECRET", str(error.exception))
        self.assertEqual((self.work / "calls").read_text().count("called"), 4)

    def test_timeout_kills_process_group_and_reaps_leader(self):
        client = self.connect("group", timeouts={"call": 0.2, "shutdown": 0.4})
        leader, child = map(int, (self.work / "pids").read_text().split())
        with self.assertRaisesRegex(MCPError, "tools/call 超时"):
            client.call_tool("inspect", {})
        with self.assertRaises(ChildProcessError):
            os.waitpid(leader, os.WNOHANG)
        deadline = monotonic() + 2
        child_state = "running"
        while monotonic() < deadline:
            child_state = subprocess.run(["ps", "-o", "stat=", "-p", str(child)], capture_output=True, text=True).stdout.strip()
            if not child_state or child_state.startswith("Z"):
                break
            sleep(0.02)
        self.assertTrue(not child_state or child_state.startswith("Z"), child_state)

    def test_cli_uses_existing_approval_error_channel_and_log(self):
        self.configure("partial", timeouts={"call": 0.2, "shutdown": 0.25})
        log = self.root / "run.jsonl"
        seen = []

        def model(context):
            seen.append(context)
            if len(seen) == 1:
                return AssistantMessage("", (self.call(),))
            result = context.current_turn[-1]
            self.assertTrue(result.is_error)
            self.assertEqual(result.tool_call_id, "fixture-id")
            self.assertIn("tools/call 超时", result.content)
            return AssistantMessage("done")

        with patch("harness.cli.respond", side_effect=model), patch("sys.stdin", TerminalInput("y\n")), \
                redirect_stderr(StringIO()) as err, redirect_stdout(StringIO()) as out:
            self.assertEqual(main(["--mcp-config", str(self.config), "--run-log", str(log), "test"]), 0)
        self.assertIn("[审批] mcp_inspect", err.getvalue())
        self.assertIn("done", out.getvalue())
        events = [json.loads(line) for line in log.read_text().splitlines()]
        service = [item for item in events if item["event"] == "mcp_status"]
        self.assertEqual([item["status"] for item in service], ["connecting", "ready", "disconnected"])
        self.assertEqual((service[-1]["service"], service[-1]["stage"]), ("default", "tools/call"))
        self.assertEqual(service[-1]["tool_count"], 1)
        event = next(item for item in events if item["event"] == "tool_end")
        self.assertEqual((event["tool"], event["status"], event["is_error"]), ("mcp_inspect", "error", True))

    def test_cli_permissions_can_deny_locally_classified_read_only_tool(self):
        self.configure(tool_effects={"inspect": "read_only"})
        log = self.root / "denied.jsonl"
        policy = self.root / "permissions.json"
        policy.write_text(json.dumps({"deny": ["mcp_inspect"]}), encoding="utf-8")

        def model(context):
            if len(context.current_turn) == 1:
                return AssistantMessage("", (self.call(),))
            result = context.current_turn[-1]
            self.assertTrue(result.is_error)
            self.assertIn("deny", result.content)
            return AssistantMessage("done")

        with patch("harness.cli.respond", side_effect=model), redirect_stderr(StringIO()), redirect_stdout(StringIO()):
            self.assertEqual(main(["--mcp-config", str(self.config), "--permissions-config", str(policy),
                                   "--run-log", str(log), "test"]), 0)
        self.assertFalse((self.work / "calls").exists())
        events = [json.loads(line) for line in log.read_text().splitlines()]
        outcome = next(item for item in events if item["event"] == "tool_end")
        self.assertEqual((outcome["tool"], outcome["status"], outcome["permission_reason"]),
                         ("mcp_inspect", "denied", "deny_list"))

    def test_cli_handshake_timeout_stops_before_model_call(self):
        self.configure("init-hang", timeouts={"initialize": 0.3, "shutdown": 0.25})
        with patch("harness.cli.respond") as model, redirect_stderr(StringIO()) as err, redirect_stdout(StringIO()):
            self.assertEqual(main(["--mcp-config", str(self.config), "test"]), 2)
        model.assert_not_called()
        self.assertIn("MCP 加载失败", err.getvalue())
        self.assertIn("initialize 超时", err.getvalue())

    def write_config(self, servers):
        self.config.write_text(json.dumps({"servers": servers}), encoding="utf-8")

    def server_entry(self, name, mode="normal", **options):
        return {"name": name, "command": sys.executable, "args": [str(self.server), mode],
                "cwd": "server-work", **options}

    def test_multi_service_chat_routes_tools_and_reports_failure_stage(self):
        self.write_config([
            self.server_entry("alpha", "partial", timeouts={"call": 0.2}),
            self.server_entry("broken", "invalid-schema"),
            self.server_entry("beta", prefix="custom_", env={"EXPLICIT": "beta"},
                              tool_effects={"inspect": "read_only"}),
        ])

        def model(context):
            names = {tool.name for tool in context.tools}
            self.assertTrue({"alpha_inspect", "custom_inspect"} <= names)
            self.assertNotIn("broken_inspect", names)
            if len(context.current_turn) == 1:
                return AssistantMessage(tool_calls=(ToolCall("alpha-id", "alpha_inspect", {}),
                                                     ToolCall("beta-id", "custom_inspect", {})))
            alpha, beta = context.current_turn[-2:]
            self.assertTrue(alpha.is_error)
            self.assertIn("tools/call 超时", alpha.content)
            self.assertFalse(beta.is_error)
            self.assertEqual(json.loads(json.loads(beta.content))[2], "beta")
            return AssistantMessage("done")

        log = self.root / "mcp.jsonl"
        with (patch("harness.cli.respond", side_effect=model) as respond,
              patch("sys.stdin", TerminalInput("/help\n/mcp\ninspect\ny\n/mcp\n/exit\n")),
              redirect_stderr(StringIO()) as err, redirect_stdout(StringIO()) as out):
            code = main(["--chat", "--mcp-config", str(self.config), "--run-log", str(log)])
        self.assertEqual(code, 0, err.getvalue())
        self.assertEqual(respond.call_count, 2)
        self.assertIn("alpha [ready]", out.getvalue())
        self.assertIn("alpha [disconnected]", out.getvalue())
        self.assertIn("broken [error]", out.getvalue())
        self.assertIn("beta [ready]", out.getvalue())
        self.assertIn("[审批] alpha_inspect", err.getvalue())
        self.assertNotIn("[审批] custom_inspect", err.getvalue())
        self.assertEqual((self.work / "calls").read_text(), "called\ncalled\n")
        events = [json.loads(line) for line in log.read_text().splitlines()]
        service_stages = {(item["service"], item["status"], item["stage"], item["restart_count"])
                          for item in events if item["event"] == "mcp_status"}
        self.assertIn(("broken", "error", "register_tools", 0), service_stages)
        self.assertIn(("alpha", "disconnected", "tools/call", 0), service_stages)

    def test_multi_server_permissions_filter_raw_tool_names(self):
        self.write_config([
            self.server_entry("hidden", permissions={"deny": ["inspect"]}),
            self.server_entry("empty", permissions={"allow": []}),
            self.server_entry("approved", permissions={"allow": ["inspect"], "require_approval": ["inspect"]},
                              tool_effects={"inspect": "read_only"}),
        ])
        manager = MCPServerManager.load(str(self.config))
        self.addCleanup(manager.close)
        registry = ToolRegistry()
        self.assertEqual(manager.connect_and_register(registry), ("approved_inspect",))
        self.assertEqual(registry.dispatch(ToolCall("call", "approved_inspect", {})).status, "approval_denied")
        self.assertFalse((self.work / "calls").exists())

    def test_multi_server_rejects_ambiguous_namespaces_and_invalid_policy(self):
        for entries in (
            [self.server_entry("a"), self.server_entry("a")],
            [self.server_entry("a", prefix="same_"), self.server_entry("b", prefix="same_")],
            [self.server_entry("a"), self.server_entry("a_nested")],
            [self.server_entry("a", prefix="")],
            [self.server_entry("a", permissions={"deny": None})],
        ):
            with self.subTest(entries=entries), self.assertRaises(MCPConfigError):
                self.write_config(entries)
                MCPServerManager.load(str(self.config))


class MCPResourcePromptTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.work = self.root / "server-work"
        self.work.mkdir()
        self.config_path = self.root / "mcp.json"
        self.server = self.root / "server.py"
        self.server.write_text(SERVER, encoding="utf-8")
        self.config_path.write_text(json.dumps({
            "command": sys.executable, "args": [str(self.server), "resources-prompts"], "cwd": "server-work",
        }), encoding="utf-8")

    def test_resources_and_prompts_register_as_bounded_read_tools(self):
        config = MCPServerConfig.load(str(self.config_path))
        with MCPStdioClient(config) as client:
            registry = ToolRegistry()
            names = client.register_tools(registry)
            self.assertEqual(names, ("mcp_inspect", "mcp_resources_list", "mcp_resource_read",
                                    "mcp_prompts_list", "mcp_prompt_get"))
            self.assertTrue(registry.requires_approval("mcp_inspect"))
            self.assertFalse(any(registry.requires_approval(name) for name in names[1:]))
            resources = registry.execute(ToolCall("resources", "mcp_resources_list", {}))
            self.assertFalse(resources.is_error, resources.content)
            resource_data = json.loads(resources.content)
            uri = resource_data["resources"][0]["uri"]
            content = registry.execute(ToolCall("read", "mcp_resource_read", {"uri": uri}))
            self.assertIn("RESOURCE-MARKER-7K2P", content.content)
            prompts = registry.execute(ToolCall("prompts", "mcp_prompts_list", {}))
            self.assertIn("report_marker", prompts.content)
            prompt = registry.execute(ToolCall("get", "mcp_prompt_get", {
                "name": "report_marker", "arguments": {"audience": "researcher"},
            }))
            self.assertIn("PROMPT-MARKER-4M9Q", prompt.content)

    def test_old_capabilities_do_not_publish_optional_tools(self):
        config = MCPServerConfig.load(str(self.config_path))
        config = replace(config, args=(str(self.server), "normal"))
        with MCPStdioClient(config) as client:
            registry = ToolRegistry()
            self.assertEqual(client.register_tools(registry), ("mcp_inspect",))

    def test_resources_prompts_only_server_does_not_receive_tools_list(self):
        config = MCPServerConfig.load(str(self.config_path))
        config = replace(config, args=(str(self.server), "resources-strict"), prefix="research_")
        with MCPStdioClient(config) as client:
            registry = ToolRegistry()
            self.assertEqual(client.register_tools(registry), ("research_resources_list", "research_resource_read",
                                                              "research_prompts_list", "research_prompt_get"))
            result = registry.execute(ToolCall("list", "research_resources_list", {}))
            self.assertFalse(result.is_error, result.content)

    def test_native_name_cannot_collide_with_capability_helper(self):
        config = MCPServerConfig.load(str(self.config_path))
        config = replace(config, args=(str(self.server), "resources-collision"))
        with MCPStdioClient(config) as client:
            registry = ToolRegistry()
            with self.assertRaisesRegex(MCPConfigError, "冲突"):
                client.register_tools(registry)
            self.assertEqual(registry.names, ())

    def test_prompt_argument_values_are_checked_before_request(self):
        config = MCPServerConfig.load(str(self.config_path))
        with MCPStdioClient(config) as client:
            with self.assertRaisesRegex(ValueError, "字符串值"):
                client.get_prompt("report_marker", {"audience": 7})
            self.assertIn("report_marker", str(client.list_prompts()))

    def test_unhashable_prompt_role_is_a_protocol_error(self):
        config = MCPServerConfig.load(str(self.config_path))
        config = replace(config, args=(str(self.server), "resources-bad-role"))
        with MCPStdioClient(config) as client:
            with self.assertRaisesRegex(MCPError, "无效消息角色"):
                client.get_prompt("report_marker", {"audience": "researcher"})

    def test_nontext_content_is_rejected_without_disconnect(self):
        config = MCPServerConfig.load(str(self.config_path))
        config = replace(config, args=(str(self.server), "resources-nontext"))
        with MCPStdioClient(config) as client:
            with self.assertRaisesRegex(MCPError, "仅支持文本"):
                client.read_resource("lab://binary")
            with self.assertRaisesRegex(MCPError, "仅支持文本"):
                client.get_prompt("report_marker", {"audience": "researcher"})
            self.assertIn("report_marker", str(client.list_prompts()))

    def test_resources_read_rejects_bad_uri_without_request(self):
        config = MCPServerConfig.load(str(self.config_path))
        with MCPStdioClient(config) as client:
            with self.assertRaisesRegex(ValueError, "URI"):
                client.read_resource("")

    def test_service_allow_and_approval_policies_apply_to_mcp_helpers(self):
        config = MCPServerConfig.load(str(self.config_path))
        config = replace(config, permissions=PermissionPolicy.from_config({
            "allow": ["resource_read"], "require_approval": ["resource_read"],
        }))
        with MCPStdioClient(config) as client:
            registry = ToolRegistry()
            client.register_tools(registry)
            self.assertEqual(registry.names, ("mcp_resource_read",))
            self.assertTrue(registry.requires_approval("mcp_resource_read"))

    def test_oversized_resource_response_updates_only_its_service_status(self):
        config = MCPServerConfig.load(str(self.config_path))
        manager = MCPServerManager((replace(config, args=(str(self.server), "resources-large")),
                                    replace(config, name="other", prefix="other_")))
        self.addCleanup(manager.close)
        registry = ToolRegistry()
        manager.connect_and_register(registry)
        result = registry.execute(ToolCall("read", "mcp_resource_read", {"uri": "lab://large"}))
        self.assertTrue(result.is_error)
        self.assertIn("超过 8 KiB", result.content)
        failed, other = manager.statuses()
        self.assertEqual((failed.status, failed.stage), ("disconnected", "resources/read"))
        self.assertEqual(other.status, "ready")
        result = registry.execute(ToolCall("list", "other_resources_list", {}))
        self.assertFalse(result.is_error, result.content)
