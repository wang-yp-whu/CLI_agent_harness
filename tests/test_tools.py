"""Tests for tool registration, validation, and CLI dispatch."""

import json
import subprocess
import sys
import unittest

from harness.session import ToolCall
from harness.tools import ToolDefinition, ToolRegistry, build_default_tool_registry


class ToolRegistryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = build_default_tool_registry()

    def execute_add(self, arguments: object):
        return self.registry.execute(ToolCall("test-call", "add", arguments))

    def test_add_tool_returns_json_result_and_preserves_call_id(self) -> None:
        result = self.execute_add({"a": 2, "b": 3})

        self.assertEqual(result.tool_call_id, "test-call")
        self.assertEqual(json.loads(result.content), 5)
        self.assertFalse(result.is_error)

    def test_sort_numbers_defaults_and_rejects_invalid_options(self) -> None:
        valid = self.registry.execute(ToolCall("sort", "sort_numbers", {"values": [3, 1, 3]}))
        self.assertFalse(valid.is_error)
        self.assertEqual(json.loads(valid.content), [1, 3, 3])

        cases = (
            ({"values": [1, "2"]}, "必须是 number"),
            ({"values": [True]}, "必须是 number"),
            ({"values": [1], "options": {"unique": "false"}}, "必须是 boolean"),
            ({"values": [1], "options": {"order": "reverse"}}, "必须是以下值之一"),
            ({"values": [1], "options": {"unknown": True}}, "不接受未知参数"),
        )
        for arguments, error in cases:
            with self.subTest(arguments=arguments):
                result = self.registry.execute(ToolCall("sort", "sort_numbers", arguments))
                self.assertTrue(result.is_error)
                self.assertEqual(result.tool_call_id, "sort")
                self.assertIn(error, result.content)

    def test_missing_required_arguments_return_structured_error(self) -> None:
        result = self.execute_add({"a": 2})

        self.assertEqual(result.tool_call_id, "test-call")
        self.assertTrue(result.is_error)
        self.assertIn("缺少必需参数", result.content)
        self.assertIn("b", result.content)

    def test_wrong_integer_type_and_booleans_are_rejected(self) -> None:
        for arguments in ({"a": "2", "b": 3}, {"a": True, "b": 3}, {"a": 2, "b": 3.5}):
            with self.subTest(arguments=arguments):
                result = self.execute_add(arguments)
                self.assertTrue(result.is_error)
                self.assertIn("必须是 integer", result.content)

    def test_unknown_parameters_are_rejected(self) -> None:
        result = self.execute_add({"a": 2, "b": 3, "c": 4})

        self.assertTrue(result.is_error)
        self.assertIn("未知参数：c", result.content)

    def test_non_object_arguments_are_rejected(self) -> None:
        for arguments in ([], "a=2", None):
            with self.subTest(arguments=arguments):
                result = self.execute_add(arguments)
                self.assertTrue(result.is_error)
                self.assertIn("JSON object", result.content)

    def test_unknown_tool_returns_structured_error(self) -> None:
        result = self.registry.execute(ToolCall("unknown-call", "missing", {}))

        self.assertEqual(result.tool_call_id, "unknown-call")
        self.assertTrue(result.is_error)
        self.assertIn("未知工具", result.content)

    def test_invalid_schema_and_non_json_arguments_are_rejected(self) -> None:
        registry = ToolRegistry()
        with self.assertRaisesRegex(ValueError, "支持的 JSON 类型"):
            registry.register(
                ToolDefinition("invalid", "bad", {"type": []}),
                lambda arguments: None,
            )

        result = self.execute_add({"a": 2, "b": 3, "extra": {1: "not-json"}})
        self.assertTrue(result.is_error)
        self.assertIn("对象键必须是字符串", result.content)

    def test_handler_failures_and_non_json_results_return_structured_errors(self) -> None:
        registry = ToolRegistry()
        registry.register(
            ToolDefinition("fail", "总是失败", {"type": "object"}),
            lambda arguments: 1 / 0,
        )
        registry.register(
            ToolDefinition("bad-result", "返回无效结果", {"type": "object"}),
            lambda arguments: object(),
        )

        failure = registry.execute(ToolCall("failure", "fail", {}))
        invalid_result = registry.execute(ToolCall("invalid-result", "bad-result", {}))
        self.assertEqual(failure.tool_call_id, "failure")
        self.assertTrue(failure.is_error)
        self.assertIn("执行失败", failure.content)
        self.assertEqual(invalid_result.tool_call_id, "invalid-result")
        self.assertTrue(invalid_result.is_error)
        self.assertIn("非 JSON 类型", invalid_result.content)

    def test_duplicate_registration_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "已注册"):
            self.registry.register(self.registry.definitions[0], lambda arguments: 0)

    def test_nested_schema_validation(self) -> None:
        registry = ToolRegistry()
        definition = ToolDefinition(
            name="sum-list",
            description="计算整数数组的和",
            parameters={
                "type": "object",
                "properties": {
                    "values": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["values"],
                "additionalProperties": False,
            },
        )
        registry.register(definition, lambda arguments: sum(arguments["values"]))

        valid = registry.execute(ToolCall("nested-ok", "sum-list", {"values": [1, 2, 3]}))
        invalid = registry.execute(ToolCall("nested-bad", "sum-list", {"values": [1, "2"]}))
        self.assertEqual(json.loads(valid.content), 6)
        self.assertFalse(valid.is_error)
        self.assertTrue(invalid.is_error)
        self.assertIn("参数 values[1]", invalid.content)

    def test_cli_validates_arguments_and_displays_result(self) -> None:
        cases = [
            (("--call-tool", "add", "--tool-args", '{"a":2,"b":3}'), 0, "5\n", ""),
            (
                ("--call-tool", "text_stats", "--tool-args", '{"text":"你好 CLI"}'),
                0, '{"characters":6,"words":2,"lines":1}\n', "",
            ),
            (
                ("--call-tool", "sort_numbers", "--tool-args",
                 '{"values":[3,1.5,3,-2],"options":{"order":"desc","unique":true}}'),
                0, "[3,1.5,-2]\n", "",
            ),
            (("--call-tool", "add", "--tool-args", '{"a":2}'), 2, "", "缺少必需参数"),
            (("--call-tool", "add", "--tool-args", '{"a":"2","b":3}'), 2, "", "必须是 integer"),
            (("--call-tool", "add", "--tool-args", '{"a":2,"b":3,"c":4}'), 2, "", "未知参数"),
            (("--call-tool", "nope"), 2, "", "未知工具"),
            (("--call-tool", "add", "--tool-args", "{"), 2, "", "不是有效 JSON"),
            (("--call-tool", "add", "--tool-args", '{"a":NaN,"b":3}'), 2, "", "有效 JSON 数值"),
            (("--call-tool", "add", "--tool-args", "[]"), 2, "", "JSON object"),
            (("--tool-args", "{}"), 2, "", "只能与 --call-tool 一起使用"),
            (("--call-tool", "add", "你好"), 2, "", "not allowed with argument"),
        ]
        for arguments, code, stdout, stderr_text in cases:
            with self.subTest(arguments=arguments):
                result = subprocess.run(
                    [sys.executable, "-m", "harness", *arguments],
                    capture_output=True,
                    encoding="utf-8",
                    timeout=5,
                )
                self.assertEqual(result.returncode, code, result)
                self.assertEqual(result.stdout, stdout, result)
                self.assertIn(stderr_text, result.stderr)

    def test_context_exposes_registered_tool_definitions(self) -> None:
        result = subprocess.run(
            [sys.executable, "-m", "harness", "你好", "--show-context"],
            capture_output=True,
            encoding="utf-8",
            check=True,
            timeout=5,
        )
        context = json.loads(result.stderr)

        tools = {tool["name"]: tool["parameters"] for tool in context["tools"]}
        self.assertEqual(set(tools), {"add", "text_stats", "sort_numbers"})
        self.assertEqual(tools["add"]["required"], ["a", "b"])
        self.assertEqual(tools["text_stats"]["required"], ["text"])
        self.assertEqual(tools["sort_numbers"]["required"], ["values"])


if __name__ == "__main__":
    unittest.main()
