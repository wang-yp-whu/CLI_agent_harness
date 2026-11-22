"""Tests for model/tool orchestration and its CLI-visible behavior."""

import json
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest.mock import patch

import harness.cli as cli
from harness.agent_loop import AgentLoop
from harness.context_strategies import FullHistoryStrategy
from harness.session import AssistantMessage, Session, ToolCall, ToolResultMessage, UserMessage
from harness.tools import build_default_tool_registry


class AgentLoopTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tools = build_default_tool_registry()
        self.strategy = FullHistoryStrategy()

    def test_tool_result_is_returned_to_model_before_final_answer(self) -> None:
        contexts = []

        def model(context):
            contexts.append(context)
            if len(contexts) == 1:
                return AssistantMessage(
                    tool_calls=(ToolCall("add-1", "add", {"a": 2, "b": 3}),)
                )
            return AssistantMessage(f"最终结果：{context.current_turn[-1].content}")

        session = Session()
        session.append(UserMessage("计算 2+3"))
        result = AgentLoop(model, self.tools, self.strategy).run(session)

        self.assertTrue(result.completed)
        self.assertEqual(result.stop_reason, "final_answer")
        self.assertEqual(result.model_calls, 2)
        self.assertEqual(result.tool_calls, 1)
        self.assertEqual(result.final_message.content, '最终结果：5')
        self.assertEqual(len(contexts), 2)
        self.assertEqual(contexts[0].tools, self.tools.definitions)
        self.assertIsInstance(contexts[1].current_turn[-1], ToolResultMessage)
        self.assertEqual(contexts[1].current_turn[-1].tool_call_id, "add-1")
        self.assertEqual(
            session.messages,
            (
                UserMessage("计算 2+3"),
                AssistantMessage(tool_calls=(ToolCall("add-1", "add", {"a": 2, "b": 3}),)),
                ToolResultMessage("add-1", "5"),
                AssistantMessage("最终结果：5"),
            ),
        )

    def test_executes_multiple_tool_calls_and_matches_each_call_id(self) -> None:
        contexts = []

        def model(context):
            contexts.append(context)
            if len(contexts) == 1:
                return AssistantMessage(
                    tool_calls=(
                        ToolCall("add-left", "add", {"a": 2, "b": 3}),
                        ToolCall("add-right", "add", {"a": 7, "b": 8}),
                    )
                )
            return AssistantMessage("完成")

        session = Session()
        session.append(UserMessage("分别计算两组数字"))
        result = AgentLoop(model, self.tools, self.strategy).run(session)

        self.assertTrue(result.completed)
        self.assertEqual(result.tool_calls, 2)
        results = [message for message in contexts[1].current_turn if isinstance(message, ToolResultMessage)]
        self.assertEqual([(item.tool_call_id, item.content) for item in results], [
            ("add-left", "5"),
            ("add-right", "15"),
        ])

    def test_tool_errors_are_fed_back_instead_of_stopping_the_loop(self) -> None:
        observed = []

        def model(context):
            observed.append(context)
            if len(observed) == 1:
                return AssistantMessage(
                    tool_calls=(ToolCall("bad-call", "add", {"a": "two", "b": 3}),)
                )
            error = observed[-1].current_turn[-1]
            self.assertTrue(error.is_error)
            self.assertEqual(error.tool_call_id, "bad-call")
            return AssistantMessage("我收到了工具错误")

        session = Session()
        session.append(UserMessage("执行一个无效加法"))
        result = AgentLoop(model, self.tools, self.strategy).run(session)

        self.assertTrue(result.completed)
        self.assertEqual(result.tool_calls, 1)
        self.assertEqual(result.final_message.content, "我收到了工具错误")

    def test_max_rounds_stops_after_exactly_the_configured_model_calls(self) -> None:
        calls = []

        def model(context):
            calls.append(context)
            return AssistantMessage(
                tool_calls=(ToolCall(f"call-{len(calls)}", "add", {"a": 1, "b": 1}),)
            )

        session = Session()
        session.append(UserMessage("循环调用工具"))
        result = AgentLoop(model, self.tools, self.strategy, max_rounds=2).run(session)

        self.assertFalse(result.completed)
        self.assertEqual(result.stop_reason, "max_rounds")
        self.assertEqual(result.model_calls, 2)
        self.assertEqual(result.tool_calls, 2)
        self.assertIsNone(result.final_message)
        self.assertEqual(len(calls), 2)
        self.assertEqual(
            [message.content for message in session.messages if isinstance(message, ToolResultMessage)],
            ["2", "2"],
        )

    def test_rejects_invalid_limit_and_non_user_start(self) -> None:
        with self.assertRaisesRegex(ValueError, "正整数"):
            AgentLoop(lambda context: AssistantMessage("完成"), self.tools, self.strategy, 0)

        session = Session()
        session.append(AssistantMessage("孤立回复"))
        with self.assertRaisesRegex(ValueError, "新的用户消息"):
            AgentLoop(lambda context: AssistantMessage("完成"), self.tools, self.strategy).run(session)

    def test_cli_exercises_loop_and_preserves_simple_echo(self) -> None:
        cases = [
            (("请计算 2 + 3",), 0, "计算结果：5\n", ""),
            (("你好",), 0, "收到：你好\n", ""),
            (("计算 2+3", "--max-rounds", "1"), 1, "", "尚未生成最终答复"),
        ]
        for arguments, code, stdout, stderr_text in cases:
            with self.subTest(arguments=arguments):
                completed = subprocess.run(
                    [sys.executable, "-m", "harness", *arguments],
                    capture_output=True,
                    encoding="utf-8",
                    timeout=5,
                )
                self.assertEqual(completed.returncode, code, completed)
                self.assertEqual(completed.stdout, stdout, completed)
                self.assertIn(stderr_text, completed.stderr)

    def test_chat_reuses_session_and_selected_context_strategy_across_loop_calls(self) -> None:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "harness",
                "--chat",
                "--show-context",
                "--context-strategy",
                "full",
            ],
            input="计算 2+3\n请计算 4 + 6\n你好\n",
            capture_output=True,
            encoding="utf-8",
            check=True,
            timeout=5,
        )

        contexts = [json.loads(line) for line in completed.stderr.splitlines()]
        self.assertEqual([context["strategy"] for context in contexts], ["full"] * 5)
        self.assertEqual(completed.stdout, "计算结果：5\n计算结果：10\n收到：你好\n")
        self.assertEqual(contexts[2]["current_turn"][0]["content"], "请计算 4 + 6")
        self.assertEqual(contexts[3]["current_turn"][-1]["tool_call_id"], "fake-add-call-2")
        self.assertEqual(contexts[4]["recent_turns"][1][-1]["content"], "计算结果：10")
        self.assertEqual(contexts[4]["current_turn"][0]["content"], "你好")

    def test_keyboard_interrupt_is_reported_as_cancellation(self) -> None:
        stdout, stderr = StringIO(), StringIO()
        with (
            patch("harness.cli.respond", side_effect=KeyboardInterrupt),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            status = cli.main(["你好"])

        self.assertEqual(status, 130)
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("已取消", stderr.getvalue())

    def test_show_context_emits_one_context_per_model_call(self) -> None:
        completed = subprocess.run(
            [sys.executable, "-m", "harness", "计算 1+4", "--show-context"],
            capture_output=True,
            encoding="utf-8",
            check=True,
            timeout=5,
        )

        contexts = [json.loads(line) for line in completed.stderr.splitlines()]
        self.assertEqual(len(contexts), 2)
        self.assertEqual(contexts[0]["current_turn"][0]["content"], "计算 1+4")
        self.assertEqual(contexts[1]["current_turn"][-1]["role"], "tool")
        self.assertEqual(contexts[1]["current_turn"][-1]["content"], "5")
        self.assertEqual(contexts[1]["current_turn"][-1]["tool_call_id"], "fake-add-call-1")
        self.assertEqual(completed.stdout, "计算结果：5\n")


if __name__ == "__main__":
    unittest.main()
