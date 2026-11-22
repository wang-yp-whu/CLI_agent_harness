"""Offline checks for DeepSeek configuration, authentication, and tool replay."""

import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
from urllib.error import HTTPError
from unittest.mock import Mock, patch

from harness.cli import main
from harness.config import RuntimeConfig
from harness.context_strategies import assemble_context
from harness.model_adapter import DeepSeekModel, ModelAdapterError
from harness.session import UserMessage


TEST_KEY = "sk-test-only"
EXPECTED_URL = "https://api.deepseek.com/chat/completions"


def response(message):
    return BytesIO(json.dumps({"choices": [{"message": message}]}).encode("utf-8"))


class DeepSeekTests(unittest.TestCase):
    def test_deepseek_config_defaults_and_cannot_override_endpoint(self):
        config = RuntimeConfig(None, None, 8, provider="deepseek")
        self.assertEqual(config.model, "deepseek-flash")
        self.assertEqual(config.base_url, "https://api.deepseek.com")
        config = RuntimeConfig("custom-model", None, 8, provider="deepseek")
        self.assertEqual(config.model, "custom-model")
        with self.assertRaisesRegex(ValueError, "不能指定 --base-url"):
            RuntimeConfig(None, "https://example.test", 8, provider="deepseek")

    def test_deepseek_cli_requires_key_only_for_model_requests(self):
        with (
            patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}),
            patch("harness.model_adapter.build_opener") as build_opener,
            redirect_stderr(StringIO()) as stderr,
        ):
            with self.assertRaises(SystemExit) as error:
                main(["--provider", "deepseek", "你好"])
            self.assertEqual(error.exception.code, 2)
            self.assertIn("DEEPSEEK_API_KEY", stderr.getvalue())
            build_opener.assert_not_called()

    def test_show_config_omits_key(self):
        with (
            patch.dict(os.environ, {"DEEPSEEK_API_KEY": TEST_KEY}),
            patch("harness.cli.DeepSeekModel") as model,
            redirect_stdout(StringIO()) as stdout,
        ):
            self.assertEqual(main(["--provider", "deepseek", "--show-config"]), 0)
        model.assert_not_called()
        self.assertEqual(json.loads(stdout.getvalue()), {
            "model": "deepseek-flash", "base_url": "https://api.deepseek.com",
            "max_rounds": 8, "context_strategy": "recent5", "provider": "deepseek",
        })

    def test_cli_posts_authenticated_calls_and_replays_results(self):
        arguments = {"values": [3, 1.5, 3, -2], "options": {"order": "desc", "unique": True}}
        tool_call = {
            "id": "sort-1", "type": "function",
            "function": {"name": "sort_numbers", "arguments": json.dumps(arguments)},
        }
        opener = Mock()
        opener.open.side_effect = [
            response({"content": None, "tool_calls": [tool_call]}),
            response({"content": "排序完成"}),
            response({"content": "最大值为 3"}),
        ]
        with (
            patch.dict(os.environ, {"DEEPSEEK_API_KEY": TEST_KEY}),
            patch("harness.model_adapter.build_opener", return_value=opener),
            patch("sys.stdin", StringIO("请调用工具排序\n最大值是什么？\n")),
            redirect_stdout(StringIO()) as stdout,
        ):
            self.assertEqual(main(["--provider", "deepseek", "--chat"]), 0)
        self.assertEqual(stdout.getvalue(), "排序完成\n最大值为 3\n")
        self.assertEqual(opener.open.call_count, 3)
        payloads = []
        for call in opener.open.call_args_list:
            request = call.args[0]
            self.assertEqual(request.full_url, EXPECTED_URL)
            self.assertEqual(request.get_method(), "POST")
            self.assertEqual(request.get_header("Authorization"), f"Bearer {TEST_KEY}")
            self.assertNotIn("Authorization", request.headers)
            self.assertNotIn(TEST_KEY.encode(), request.data)
            payload = json.loads(request.data)
            self.assertEqual(payload["model"], "deepseek-flash")
            self.assertEqual(payload["thinking"], {"type": "disabled"})
            payloads.append(payload)
        self.assertEqual(payloads[1]["messages"][-1], {
            "role": "tool", "tool_call_id": "sort-1", "content": "[3,1.5,-2]",
        })
        replayed = payloads[1]["messages"][-2]["tool_calls"][0]
        self.assertEqual(replayed["id"], "sort-1")
        self.assertEqual(json.loads(replayed["function"]["arguments"]), arguments)
        self.assertEqual(payloads[2]["messages"][:-2], payloads[1]["messages"])

    def test_local_cli_does_not_read_deepseek_key(self):
        with (
            patch("harness.cli.os.getenv") as getenv,
            patch("harness.model_adapter.urlopen", return_value=response({"content": "本地回复"})) as urlopen,
            redirect_stdout(StringIO()) as stdout,
        ):
            self.assertEqual(main(["--provider", "openai-compatible", "--model", "local", "你好"]), 0)
        getenv.assert_not_called()
        self.assertEqual(stdout.getvalue(), "本地回复\n")
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "http://localhost:11434/v1/chat/completions")
        self.assertFalse(request.has_header("Authorization"))
        self.assertNotIn("thinking", json.loads(request.data))

    def test_deepseek_error_does_not_expose_server_body_or_key(self):
        context = assemble_context((UserMessage("你好"),))
        model = DeepSeekModel(model="deepseek-flash", api_key=TEST_KEY)
        error = HTTPError(EXPECTED_URL, 401, "Unauthorized", {}, BytesIO(TEST_KEY.encode()))
        with patch.object(model._opener, "open", side_effect=error):
            with self.assertRaisesRegex(ModelAdapterError, "HTTP 401") as caught:
                model(context)
        self.assertNotIn(TEST_KEY, str(caught.exception))

    def test_deepseek_opener_does_not_follow_redirects(self):
        model = DeepSeekModel(model="deepseek-flash", api_key=TEST_KEY)
        handler = next(handler for handler in model._opener.handlers if hasattr(handler, "redirect_request"))
        context = assemble_context((UserMessage("你好"),))
        request = model._build_request(context)
        for status in (301, 302, 303, 307, 308):
            with self.subTest(status=status):
                self.assertIsNone(handler.redirect_request(
                    request, None, status, "Redirect", {}, "https://example.test/",
                ))

    def test_invalid_header_characters_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "DEEPSEEK_API_KEY"):
            DeepSeekModel(model="deepseek-flash", api_key="sk-bad\r\nX-Test: x")


if __name__ == "__main__":
    unittest.main()
