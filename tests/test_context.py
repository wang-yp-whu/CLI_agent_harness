"""Unit tests for layered context assembly."""

import json
import subprocess
import sys
import unittest

from harness.context import (
    RECENT_TURN_LIMIT,
    SUMMARY_EXCERPT_LIMIT,
    SUMMARY_TURN_LIMIT,
    TOOL_OUTPUT_LIMIT,
    ToolDefinition,
    assemble_context,
)
from harness.session import AssistantMessage, ToolCall, ToolResultMessage, UserMessage


def user_turn(text: str) -> tuple[UserMessage, AssistantMessage]:
    return UserMessage(text), AssistantMessage(f"答复：{text}")


class AssembleContextTests(unittest.TestCase):
    def test_first_turn_has_fixed_layers_and_current_input(self) -> None:
        context = assemble_context((UserMessage("你好"),), system_prompt="自定义系统提示")

        self.assertEqual(context.system_prompt, "自定义系统提示")
        self.assertEqual(context.tools, ())
        self.assertIsNone(context.history_summary)
        self.assertEqual(context.recent_turns, ())
        self.assertEqual(context.current_turn, (UserMessage("你好"),))

    def test_keeps_five_complete_prior_turns_and_separates_current_turn(self) -> None:
        turns = [user_turn(f"第 {index} 轮") for index in range(1, 8)]
        turns.append((UserMessage("当前问题"),))
        messages = tuple(message for turn in turns for message in turn)

        context = assemble_context(messages)

        self.assertEqual(len(context.recent_turns), RECENT_TURN_LIMIT)
        self.assertEqual(context.recent_turns[0][0], UserMessage("第 3 轮"))
        self.assertEqual(context.recent_turns[-1][0], UserMessage("第 7 轮"))
        self.assertEqual(context.current_turn, (UserMessage("当前问题"),))
        self.assertEqual(context.history_summary.excerpts[0].user, "第 1 轮")
        self.assertEqual(context.history_summary.excerpts[1].user, "第 2 轮")

    def test_old_summary_has_fixed_excerpt_budget_and_reports_omissions(self) -> None:
        completed_turns = [user_turn(f"第 {index} 轮") for index in range(20)]
        messages = tuple(message for turn in completed_turns for message in turn)
        messages += (UserMessage("当前问题"),)

        context = assemble_context(messages)

        self.assertEqual(len(context.recent_turns), RECENT_TURN_LIMIT)
        self.assertEqual(len(context.history_summary.excerpts), SUMMARY_TURN_LIMIT)
        self.assertEqual(context.history_summary.omitted_turns, 7)
        self.assertEqual(context.history_summary.excerpts[0].user, "第 7 轮")
        self.assertEqual(context.history_summary.excerpts[-1].user, "第 14 轮")

    def test_summary_excerpts_are_clipped(self) -> None:
        long_text = "甲" * (SUMMARY_EXCERPT_LIMIT + 100)
        recent = user_turn("近期对话") * RECENT_TURN_LIMIT
        context = assemble_context((*user_turn(long_text), *recent, UserMessage("当前问题")))

        excerpt = context.history_summary.excerpts[0]
        self.assertTrue(excerpt.user_truncated)
        self.assertLessEqual(len(excerpt.user), SUMMARY_EXCERPT_LIMIT)
        self.assertIn("已截断", excerpt.user)
        self.assertLessEqual(len(excerpt.assistant), SUMMARY_EXCERPT_LIMIT)

    def test_tool_definitions_are_carried_as_a_separate_layer(self) -> None:
        tool = ToolDefinition(
            name="read_file",
            description="读取指定文件",
            parameters={"type": "object", "properties": {"path": {"type": "string"}}},
        )
        context = assemble_context((UserMessage("读文件"),), tools=(tool,))

        self.assertEqual(context.tools, (tool,))
        self.assertEqual(context.current_turn, (UserMessage("读文件"),))

    def test_tool_output_is_clipped_only_in_model_view_and_keeps_call_id(self) -> None:
        call = ToolCall("call-1", "read_file", {"path": "notes.txt"})
        call_message = AssistantMessage(tool_calls=(call,))
        raw_output = "BEGIN" + "x" * (TOOL_OUTPUT_LIMIT * 3) + "END"
        tool_result = ToolResultMessage("call-1", raw_output, is_error=True)
        messages = (UserMessage("读文件"), call_message, tool_result)

        context = assemble_context(messages)
        clipped_result = context.current_turn[2]

        self.assertIsInstance(clipped_result, ToolResultMessage)
        self.assertEqual(clipped_result.tool_call_id, "call-1")
        self.assertTrue(clipped_result.is_error)
        self.assertLessEqual(len(clipped_result.content), TOOL_OUTPUT_LIMIT)
        self.assertIn("已截断", clipped_result.content)
        self.assertTrue(clipped_result.content.startswith("BEGIN"))
        self.assertTrue(clipped_result.content.endswith("END"))
        self.assertEqual(tool_result.content, raw_output)
        self.assertEqual(context.current_turn[1], call_message)

        next_context = assemble_context((*messages, AssistantMessage("完成"), UserMessage("继续")))
        self.assertEqual(next_context.recent_turns[0][1:3], (call_message, clipped_result))

    def test_short_tool_output_is_unchanged(self) -> None:
        call = AssistantMessage(tool_calls=(ToolCall("call-2", "test", {}),))
        result = ToolResultMessage("call-2", "短结果")
        context = assemble_context((UserMessage("执行工具"), call, result))

        self.assertEqual(context.current_turn[-1], result)

    def test_requires_a_user_message_to_start_the_session(self) -> None:
        with self.assertRaisesRegex(ValueError, "从用户消息开始"):
            assemble_context((AssistantMessage("孤立回复"),))

    def test_cli_dumps_the_context_used_for_the_reply(self) -> None:
        result = subprocess.run(
            [sys.executable, "-m", "harness", "--chat", "--show-context"],
            input="我叫小林\n" + "闲聊\n" * 5 + "我叫什么？\n",
            capture_output=True,
            encoding="utf-8",
            check=True,
            timeout=5,
        )

        contexts = [json.loads(line) for line in result.stderr.splitlines()]
        self.assertEqual(len(contexts), 7)
        final_context = contexts[-1]
        self.assertEqual(final_context["history_summary"]["excerpts"][0]["user"], "我叫小林")
        self.assertEqual(len(final_context["recent_turns"]), 5)
        self.assertEqual(final_context["current_turn"], [{"role": "user", "content": "我叫什么？"}])
        self.assertEqual(result.stdout.splitlines()[-1], "你叫小林。")


if __name__ == "__main__":
    unittest.main()
