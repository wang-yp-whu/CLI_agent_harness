"""Tests for the OpenAI-compatible adapter and CLI integration."""

import json
import subprocess
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from harness.config import DEFAULT_MODEL_BASE_URL, RuntimeConfig
from harness.context import HistorySummary, ModelContext, TurnExcerpt
from harness.model_adapter import ModelAdapterError, OpenAICompatibleModel
from harness.session import AssistantMessage, ToolCall, ToolResultMessage, UserMessage
from harness.tools import ToolDefinition


class OpenAICompatibleModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tool = ToolDefinition(
            name="add",
            description="将两个整数相加",
            parameters={
                "type": "object",
                "properties": {
                    "a": {"type": "integer"},
                    "b": {"type": "integer"},
                },
                "required": ["a", "b"],
                "additionalProperties": False,
            },
        )

    def test_builds_chat_request_with_context_layers_and_function_schema(self) -> None:
        context = ModelContext(
            strategy="full",
            system_prompt="系统提示",
            tools=(self.tool,),
            history_summary=HistorySummary(
                excerpts=(TurnExcerpt("早期问题", "早期回答", False),),
                omitted_turns=2,
            ),
            recent_turns=((UserMessage("之前问题"), AssistantMessage("之前回答")),),
            current_turn=(UserMessage("当前问题"),),
        )

        payload = OpenAICompatibleModel.build_payload(context, model="local-qwen")

        self.assertEqual(payload["model"], "local-qwen")
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["messages"][0], {"role": "system", "content": "系统提示"})
        self.assertEqual(payload["messages"][1]["role"], "user")
        self.assertIn("早期问题", payload["messages"][1]["content"])
        self.assertIn("2 个回合已省略", payload["messages"][1]["content"])
        self.assertEqual(
            payload["messages"][2:],
            [
                {"role": "user", "content": "之前问题"},
                {"role": "assistant", "content": "之前回答"},
                {"role": "user", "content": "当前问题"},
            ],
        )
        self.assertEqual(payload["tools"][0]["type"], "function")
        self.assertEqual(payload["tools"][0]["function"]["parameters"], self.tool.parameters)

    def test_serializes_assistant_tool_calls_and_tool_outputs(self) -> None:
        call = ToolCall("call-1", "add", {"a": 2, "b": 3})
        context = ModelContext(
            strategy="full",
            system_prompt="系统",
            tools=(self.tool,),
            history_summary=None,
            recent_turns=(),
            current_turn=(
                UserMessage("请计算"),
                AssistantMessage(tool_calls=(call,)),
                ToolResultMessage("call-1", "5"),
                AssistantMessage("完成"),
            ),
        )

        payload = OpenAICompatibleModel.build_payload(context, model="qwen")
        messages = payload["messages"]

        self.assertEqual(messages[2]["tool_calls"][0]["id"], "call-1")
        self.assertEqual(messages[2]["tool_calls"][0]["function"]["arguments"], '{"a":2,"b":3}')
        self.assertEqual(messages[3], {"role": "tool", "tool_call_id": "call-1", "content": "5"})
        self.assertEqual(messages[4], {"role": "assistant", "content": "完成"})

    def test_parses_text_response_and_tool_call_response(self) -> None:
        text = OpenAICompatibleModel.parse_response(
            {"choices": [{"message": {"content": "你好", "tool_calls": []}}]}
        )
        tool = OpenAICompatibleModel.parse_response(
            {
                "choices": [{
                    "message": {
                        "content": None,
                        "tool_calls": [{
                            "id": "call-9",
                            "type": "function",
                            "function": {"name": "add", "arguments": '{"a":2,"b":3}'},
                        }],
                    },
                }],
            }
        )

        self.assertEqual(text, AssistantMessage("你好"))
        self.assertEqual(
            tool,
            AssistantMessage(tool_calls=(ToolCall("call-9", "add", {"a": 2, "b": 3}),)),
        )

    def test_accepts_object_arguments_but_rejects_invalid_or_non_object_arguments(self) -> None:
        call = {
            "id": "call-1",
            "function": {"name": "add", "arguments": {"a": 1, "b": 2}},
        }
        parsed = OpenAICompatibleModel.parse_response(
            {"choices": [{"message": {"content": None, "tool_calls": [call]}}]}
        )
        self.assertEqual(parsed.tool_calls[0].arguments, {"a": 1, "b": 2})

        for arguments in ('{"a": NaN}', "[]", "not-json"):
            with self.subTest(arguments=arguments):
                call["function"]["arguments"] = arguments
                with self.assertRaises(ModelAdapterError):
                    OpenAICompatibleModel.parse_response(
                        {"choices": [{"message": {"tool_calls": [call]}}]}
                    )

    def test_rejects_incomplete_response_shapes(self) -> None:
        cases = [
            {},
            {"choices": []},
            {"choices": [{"message": None}]},
            {"choices": [{"message": {"content": ["not", "text"]}}]},
            {"choices": [{"message": {"content": "", "tool_calls": []}}]},
        ]
        for value in cases:
            with self.subTest(value=value), self.assertRaises(ModelAdapterError):
                OpenAICompatibleModel.parse_response(value)

    def test_endpoint_uses_existing_v1_prefix_or_adds_one(self) -> None:
        with_v1 = OpenAICompatibleModel(model="qwen", base_url="http://localhost:11434/v1/")
        without_v1 = OpenAICompatibleModel(model="qwen", base_url="http://localhost:8000")
        nested = OpenAICompatibleModel(model="qwen", base_url="http://localhost:8000/proxy/v1")

        self.assertEqual(with_v1._endpoint_url(), "http://localhost:11434/v1/chat/completions")
        self.assertEqual(without_v1._endpoint_url(), "http://localhost:8000/v1/chat/completions")
        self.assertEqual(nested._endpoint_url(), "http://localhost:8000/proxy/v1/chat/completions")

    def test_runtime_config_requires_model_and_defaults_local_ollama_url(self) -> None:
        self.assertEqual(
            RuntimeConfig("qwen2.5:3b", None, 8, provider="openai-compatible").base_url,
            DEFAULT_MODEL_BASE_URL,
        )
        with self.assertRaisesRegex(ValueError, "需要 --model"):
            RuntimeConfig(None, None, 8, provider="openai-compatible")
        with self.assertRaisesRegex(ValueError, "还需要 --provider"):
            RuntimeConfig("qwen", None, 8)

    def test_cli_sends_tool_call_and_result_through_openai_compatible_protocol(self) -> None:
        received: list[dict] = []
        responses = [
            {
                "choices": [{
                    "message": {
                        "content": None,
                        "tool_calls": [{
                            "id": "mock-call-1",
                            "type": "function",
                            "function": {"name": "add", "arguments": '{"a":2,"b":3}'},
                        }],
                    },
                }],
            },
            {"choices": [{"message": {"content": "模型得到 5。", "tool_calls": []}}]},
        ]

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                received.append(json.loads(self.rfile.read(length)))
                response = json.dumps(responses[len(received) - 1]).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(response)))
                self.end_headers()
                self.wfile.write(response)

            def log_message(self, format: str, *args: object) -> None:
                return

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            host, port = server.server_address
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "harness",
                    "请用工具计算 2+3",
                    "--provider",
                    "openai-compatible",
                    "--model",
                    "mock-model",
                    "--base-url",
                    f"http://{host}:{port}/v1",
                ],
                capture_output=True,
                encoding="utf-8",
                timeout=5,
            )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout, "模型得到 5。\n")
        self.assertEqual(len(received), 2)
        self.assertEqual(received[0]["model"], "mock-model")
        self.assertEqual(received[0]["messages"][-1]["content"], "请用工具计算 2+3")
        self.assertEqual(received[0]["tools"][0]["function"]["name"], "add")
        self.assertEqual(received[1]["messages"][-1]["tool_call_id"], "mock-call-1")
        self.assertEqual(received[1]["messages"][-1]["content"], "5")

    def test_cli_reports_unavailable_model_server(self) -> None:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "harness",
                "你好",
                "--provider",
                "openai-compatible",
                "--model",
                "mock-model",
                "--base-url",
                "http://127.0.0.1:1/v1",
            ],
            capture_output=True,
            encoding="utf-8",
            timeout=5,
        )

        self.assertEqual(completed.returncode, 1)
        self.assertEqual(completed.stdout, "")
        self.assertIn("模型调用失败", completed.stderr)


if __name__ == "__main__":
    unittest.main()
