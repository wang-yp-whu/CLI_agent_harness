from __future__ import annotations

import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from harness.cli import main
from harness.session import AssistantMessage, ToolCall, ToolResultMessage
from harness.tools import ToolRegistry
from harness.web_search import MAX_TOOL_RESULT_BYTES, register_web_search_tool


class FakeResponse:
    status = 200

    def __init__(self, body: bytes) -> None:
        self._body = body

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self, size: int = -1) -> bytes:
        return self._body[:size]


class FakeOpener:
    def __init__(self, response: FakeResponse) -> None:
        self.response = response
        self.request = None
        self.timeout = None

    def open(self, request, *, timeout: int):  # type: ignore[no-untyped-def]
        self.request = request
        self.timeout = timeout
        return self.response


class WebSearchTests(unittest.TestCase):
    def make_registry(self) -> ToolRegistry:
        registry = ToolRegistry()
        register_web_search_tool(registry, api_key="test-api-key")
        return registry

    def call(self, registry: ToolRegistry, arguments: dict[str, object]):
        return registry.execute(ToolCall("test-call", "web_search", arguments), approve=lambda _call, _preview: True)

    def test_registration_is_explicit_and_approval_gated(self) -> None:
        registry = ToolRegistry()
        self.assertEqual(registry.names, ())
        with self.assertRaisesRegex(ValueError, "BRAVE_SEARCH_API_KEY"):
            register_web_search_tool(registry, api_key="  ")
        register_web_search_tool(registry, api_key="test-api-key")
        self.assertTrue(registry.requires_approval("web_search"))

    def test_search_uses_fixed_api_host_and_returns_clean_sources(self) -> None:
        payload = {
            "web": {
                "results": [
                    {
                        "title": "<b>结果</b>",
                        "url": "https://example.org/article",
                        "description": "第一段&nbsp;摘要\n含有\u0007控制字符。",
                    },
                    {"title": "坏链接", "url": "file:///etc/passwd", "description": "忽略"},
                ]
            }
        }
        fake_opener = FakeOpener(FakeResponse(json.dumps(payload).encode()))
        with patch("harness.web_search.build_opener", return_value=fake_opener):
            result = self.call(self.make_registry(), {"query": "测试 关键词"})

        self.assertFalse(result.is_error)
        data = json.loads(result.content)
        self.assertEqual(data["provider"], "Brave Search")
        self.assertEqual(len(data["results"]), 1)
        self.assertEqual(data["results"][0]["title"], "结果")
        self.assertEqual(data["results"][0]["url"], "https://example.org/article")
        self.assertEqual(data["results"][0]["snippet"], "第一段 摘要 含有 控制字符。")
        self.assertEqual(urlsplit(fake_opener.request.full_url).hostname, "api.search.brave.com")
        self.assertEqual(parse_qs(urlsplit(fake_opener.request.full_url).query)["q"], ["测试 关键词"])
        self.assertEqual(fake_opener.request.get_header("X-subscription-token"), "test-api-key")
        self.assertNotIn("test-api-key", result.content)

    def test_invalid_query_is_rejected_before_network_request(self) -> None:
        fake_opener = FakeOpener(FakeResponse(b'{"web":{"results":[]}}'))
        with patch("harness.web_search.build_opener", return_value=fake_opener):
            result = self.call(self.make_registry(), {"query": "多行\n搜索"})
        self.assertTrue(result.is_error)
        self.assertIn("单行", result.content)
        self.assertIsNone(fake_opener.request)

    def test_result_size_is_bounded(self) -> None:
        payload = {
            "web": {
                "results": [
                    {
                        "title": f"结果 {index}" + "标" * 80,
                        "url": f"https://example.org/{index}",
                        "description": "摘要" * 100,
                    }
                    for index in range(5)
                ]
            }
        }
        fake_opener = FakeOpener(FakeResponse(json.dumps(payload).encode()))
        with patch("harness.web_search.build_opener", return_value=fake_opener):
            result = self.call(self.make_registry(), {"query": "bounded", "count": 5})
        self.assertFalse(result.is_error)
        self.assertLessEqual(len(result.content.encode("utf-8")), MAX_TOOL_RESULT_BYTES)
        self.assertTrue(json.loads(result.content)["truncated"])

    def test_network_error_does_not_expose_api_key(self) -> None:
        class BrokenOpener:
            def open(self, *_args: object, **_kwargs: object) -> None:
                raise OSError("secret-bearing transport diagnostic")

        with patch("harness.web_search.build_opener", return_value=BrokenOpener()):
            result = self.call(self.make_registry(), {"query": "test"})
        self.assertTrue(result.is_error)
        self.assertNotIn("test-api-key", result.content)
        self.assertNotIn("secret-bearing", result.content)

    def test_cli_approval_denial_never_opens_connection(self) -> None:
        with patch.dict("os.environ", {"BRAVE_SEARCH_API_KEY": "test-api-key"}):
            with (patch("harness.cli.approve_tool", return_value=False) as approve,
                  patch("harness.web_search.build_opener") as opener, redirect_stderr(StringIO())):
                code = main(["--web-search", "--call-tool", "web_search", "--tool-args", '{"query":"test"}'])
        self.assertEqual(code, 2)
        approve.assert_called_once()
        opener.assert_not_called()

    def test_cli_model_receives_search_result_after_approval(self) -> None:
        payload = {"web": {"results": [{"title": "Source", "url": "https://example.org/"}]}}
        fake_opener = FakeOpener(FakeResponse(json.dumps(payload).encode()))
        contexts = []

        def model(context):
            contexts.append(context)
            if len(contexts) == 1:
                return AssistantMessage("", (ToolCall("search-1", "web_search", {"query": "test"}),))
            result = context.current_turn[-1]
            self.assertIsInstance(result, ToolResultMessage)
            self.assertEqual(result.tool_call_id, "search-1")
            self.assertFalse(result.is_error)
            source = json.loads(result.content)["results"][0]["url"]
            return AssistantMessage(f"Result: {source}")

        output = StringIO()
        with (patch.dict("os.environ", {"BRAVE_SEARCH_API_KEY": "test-api-key"}),
              patch("harness.cli.respond", side_effect=model), patch("harness.cli.approve_tool", return_value=True),
              patch("harness.web_search.build_opener", return_value=fake_opener), redirect_stdout(output)):
            self.assertEqual(main(["--web-search", "--no-turn-stats", "Search for test"]), 0)
        self.assertIn("https://example.org/", output.getvalue())


if __name__ == "__main__":
    unittest.main()
