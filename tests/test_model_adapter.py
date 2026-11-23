"""Tests for the OpenAI-compatible adapter and CLI integration."""

import json
import subprocess
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from harness.config import DEFAULT_MODEL_BASE_URL, RuntimeConfig
from harness.context import HistorySummary, ModelContext, RetrievedReference, TurnExcerpt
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
            retrieved_references=(RetrievedReference("preferences.json", '报表格式：\n"Markdown"'),),
        )

        payload = OpenAICompatibleModel.build_payload(context, model="local-qwen")

        self.assertEqual(payload["model"], "local-qwen")
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["messages"][0], {"role": "system", "content": "系统提示"})
        self.assertEqual(payload["messages"][1]["role"], "user")
        self.assertIn("早期问题", payload["messages"][1]["content"])
        self.assertIn("2 个回合已省略", payload["messages"][1]["content"])
        reference_message = payload["messages"][2]
        self.assertEqual(reference_message["role"], "user")
        self.assertEqual(json.loads(reference_message["content"].split("\n", 1)[1]), [
            {"source": "preferences.json", "excerpt": '报表格式：\n"Markdown"'},
        ])
        self.assertEqual(
            payload["messages"][3:],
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

        completed, received = self._run_mock_cli(responses, "请用工具计算 2+3")

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout, "模型得到 5。\n")
        self.assertEqual(len(received), 2)
        self.assertEqual(received[0]["model"], "mock-model")
        self.assertEqual(received[0]["messages"][-1]["content"], "请用工具计算 2+3")
        self.assertEqual(received[0]["tools"][0]["function"]["name"], "add")
        self.assertEqual(received[1]["messages"][-1]["tool_call_id"], "mock-call-1")
        self.assertEqual(received[1]["messages"][-1]["content"], "5")

    def test_cli_round_trips_multiple_tools_with_complex_arguments_and_error(self) -> None:
        text_arguments = {"text": '你好 "朋友"\n🙂'}
        sort_arguments = {"values": [3, 1.5, 3, -2], "options": {"order": "desc", "unique": True}}
        invalid_arguments = {"values": [1, "2"]}
        calls = [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
            }
            for call_id, name, arguments in (
                ("text-1", "text_stats", text_arguments),
                ("sort-1", "sort_numbers", sort_arguments),
                ("bad-1", "sort_numbers", invalid_arguments),
            )
        ]
        responses = [
            {"choices": [{"message": {"content": None, "tool_calls": calls}}]},
            {"choices": [{"message": {"content": "两个结果，另有一个参数错误。"}}]},
            {"choices": [{"message": {"content": "已经收到排序结果。"}}]},
        ]
        completed, received = self._run_mock_cli(
            responses, "--chat", stdin="请调用两个工具。\n刚才有排序结果吗？\n"
        )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout, "两个结果，另有一个参数错误。\n已经收到排序结果。\n")
        self.assertEqual(len(received), 3)
        tools = {entry["function"]["name"]: entry for entry in received[0]["tools"]}
        self.assertEqual(set(tools), {"add", "text_stats", "sort_numbers"})
        self.assertTrue(all(entry["type"] == "function" for entry in tools.values()))
        self.assertEqual(tools["text_stats"]["function"]["parameters"]["properties"]["text"]["type"], "string")
        sort_parameters = tools["sort_numbers"]["function"]["parameters"]
        self.assertEqual(sort_parameters["required"], ["values"])
        self.assertEqual(sort_parameters["properties"]["values"], {"type": "array", "items": {"type": "number"}})
        options = sort_parameters["properties"]["options"]
        self.assertEqual(options["type"], "object")
        self.assertEqual(options["properties"]["order"]["enum"], ["asc", "desc"])
        self.assertEqual(options["properties"]["unique"]["type"], "boolean")

        first_messages = received[0]["messages"]
        messages = received[1]["messages"]
        self.assertEqual(messages[:2], first_messages)
        self.assertEqual(messages[2]["role"], "assistant")
        replayed_calls = messages[2]["tool_calls"]
        self.assertEqual(
            [(call["id"], call["type"], call["function"]["name"]) for call in replayed_calls],
            [("text-1", "function", "text_stats"), ("sort-1", "function", "sort_numbers"),
             ("bad-1", "function", "sort_numbers")],
        )
        self.assertEqual(
            [json.loads(call["function"]["arguments"]) for call in replayed_calls],
            [text_arguments, sort_arguments, invalid_arguments],
        )
        results = messages[3:]
        self.assertEqual(
            [(result["role"], result["tool_call_id"]) for result in results],
            [("tool", "text-1"), ("tool", "sort-1"), ("tool", "bad-1")],
        )
        self.assertEqual(json.loads(results[0]["content"]), {"characters": 9, "words": 3, "lines": 2})
        self.assertEqual(json.loads(results[1]["content"]), [3, 1.5, -2])
        self.assertTrue(results[2]["content"].startswith("工具执行错误："))
        self.assertIn("必须是 number", results[2]["content"])
        self.assertEqual(received[2]["messages"], messages + [
            {"role": "assistant", "content": "两个结果，另有一个参数错误。"},
            {"role": "user", "content": "刚才有排序结果吗？"},
        ])

    def test_cli_reports_malformed_tool_json_at_the_adapter_boundary(self) -> None:
        response = {"choices": [{"message": {"tool_calls": [{
            "id": "bad-json",
            "type": "function",
            "function": {"name": "text_stats", "arguments": '{"text":'},
        }]}}]}
        completed, received = self._run_mock_cli([response], "请统计文本")

        self.assertEqual(completed.returncode, 1, completed.stderr)
        self.assertEqual(completed.stdout, "")
        self.assertIn("function.arguments 不是有效 JSON", completed.stderr)
        self.assertEqual(len(received), 1)

    @staticmethod
    def _run_mock_cli(responses, *cli_arguments, stdin=None):
        received = []
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                received.append(json.loads(self.rfile.read(length)))
                if len(received) > len(responses):
                    self.send_error(500, "Unexpected additional request")
                    return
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
                    *cli_arguments,
                    "--provider",
                    "openai-compatible",
                    "--model",
                    "mock-model",
                    "--base-url",
                    f"http://{host}:{port}/v1",
                ],
                input=stdin,
                capture_output=True,
                encoding="utf-8",
                timeout=5,
            )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

        return completed, received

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
