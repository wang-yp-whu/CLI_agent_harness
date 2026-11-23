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
    HistorySummary,
    ModelContext,
    RetrievedReference,
    Turn,
    context_input_json,
)
from harness.context_strategies import (
    BudgetHistoryStrategy,
    ContextStrategyRegistry,
    ExtractiveHistorySummarizer,
    FullHistoryStrategy,
    RecentTurnsStrategy,
    assemble_context,
    with_retrieved_references,
)
from harness.session import AssistantMessage, Message, ToolCall, ToolResultMessage, UserMessage
from harness.tools import ToolDefinition


def user_turn(text: str) -> tuple[UserMessage, AssistantMessage]:
    return UserMessage(text), AssistantMessage(f"答复：{text}")


class AssembleContextTests(unittest.TestCase):
    def test_first_turn_has_fixed_layers_and_current_input(self) -> None:
        context = assemble_context((UserMessage("你好"),), system_prompt="自定义系统提示")

        self.assertEqual(context.strategy, "recent5")
        self.assertEqual(context.system_prompt, "自定义系统提示")
        self.assertEqual(context.tools, ())
        self.assertIsNone(context.history_summary)
        self.assertEqual(context.recent_turns, ())
        self.assertEqual(context.current_turn, (UserMessage("你好"),))

    def test_budget_prioritizes_current_turn_and_counts_references(self) -> None:
        prompt = UserMessage("报表格式？")
        references = (RetrievedReference("a.json", 'Markdown\n"表格"'), RetrievedReference("b.json", "乙" * 400))
        summarizer = ExtractiveHistorySummarizer()
        base = BudgetHistoryStrategy(summarizer)
        bare_size = len(context_input_json(base.assemble((prompt,))))
        first_size = len(context_input_json(with_retrieved_references(base, references[:1]).assemble((prompt,))))
        messages = (*user_turn("早期内容" * 400), prompt)

        for size, expected in ((bare_size, ()), (first_size, references[:1])):
            with self.subTest(size=size):
                strategy = with_retrieved_references(BudgetHistoryStrategy(summarizer, size), references)
                result = strategy.assemble(messages)
                self.assertEqual(result.current_turn, (prompt,))
                self.assertEqual(result.retrieved_references, expected)
                self.assertLessEqual(len(context_input_json(result)), size)

    def test_keeps_five_complete_prior_turns_and_separates_current_turn(self) -> None:
        turns = [user_turn(f"第 {index} 轮") for index in range(1, 8)]
        turns.append((UserMessage("当前问题"),))
        messages = tuple(message for turn in turns for message in turn)

        context = assemble_context(messages)

        self.assertEqual(context.strategy, "recent5")
        self.assertEqual(len(context.recent_turns), RECENT_TURN_LIMIT)
        self.assertEqual(context.recent_turns[0][0], UserMessage("第 3 轮"))
        self.assertEqual(context.recent_turns[-1][0], UserMessage("第 7 轮"))
        self.assertEqual(context.current_turn, (UserMessage("当前问题"),))
        self.assertEqual([excerpt.user for excerpt in context.history_summary.excerpts],
                         ["第 1 轮", "第 2 轮"])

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

    def test_full_history_strategy_is_selectable_for_comparison(self) -> None:
        messages = (*user_turn("第一轮"), *user_turn("第二轮"), UserMessage("当前问题"))
        context = assemble_context(messages, strategy=FullHistoryStrategy())

        self.assertEqual(context.strategy, "full")
        self.assertIsNone(context.history_summary)
        self.assertEqual([turn[0].content for turn in context.recent_turns], ["第一轮", "第二轮"])

    def test_summarizer_is_an_injected_component(self) -> None:
        class RecordingSummarizer:
            def __init__(self) -> None:
                self.received: tuple[Turn, ...] = ()

            def summarize(self, turns: tuple[Turn, ...]) -> HistorySummary:
                self.received = turns
                return HistorySummary(content="stub summary")

        summarizer = RecordingSummarizer()
        turns = [user_turn(f"第 {index} 轮") for index in range(7)]
        messages = tuple(message for turn in turns for message in turn) + (UserMessage("当前问题"),)
        context = assemble_context(messages, strategy=RecentTurnsStrategy(summarizer))

        self.assertEqual(len(summarizer.received), 2)
        self.assertEqual(summarizer.received[0][0], UserMessage("第 0 轮"))
        self.assertEqual(len(context.recent_turns), RECENT_TURN_LIMIT)
        self.assertEqual(context.history_summary, HistorySummary(content="stub summary"))

    def test_strategy_registry_accepts_pluggable_factories(self) -> None:
        class TestStrategy:
            name = "test-plugin"

            def assemble(
                self,
                messages: tuple[Message, ...],
                *,
                system_prompt: str,
                tools: tuple[ToolDefinition, ...],
            ) -> ModelContext:
                return ModelContext(self.name, system_prompt, tools, None, (), (messages[-1],))

        registry = ContextStrategyRegistry()
        registry.register("test-plugin", TestStrategy)

        self.assertEqual(registry.names, ("test-plugin",))
        self.assertEqual(registry.create("test-plugin").name, "test-plugin")
        with self.assertRaisesRegex(ValueError, "已注册"):
            registry.register("test-plugin", TestStrategy)

    def test_tool_outputs_are_clipped_before_the_summarizer_receives_old_turns(self) -> None:
        class RecordingSummarizer:
            def __init__(self) -> None:
                self.received: tuple[Turn, ...] = ()

            def summarize(self, turns: tuple[Turn, ...]) -> HistorySummary:
                self.received = turns
                return HistorySummary(content="summary")

        raw_output = "A" * (TOOL_OUTPUT_LIMIT * 2)
        call = AssistantMessage(tool_calls=(ToolCall("old-call", "read_file", {}),))
        raw_result = ToolResultMessage("old-call", raw_output)
        old_turn = (UserMessage("读取旧文件"), call, raw_result, AssistantMessage("已读取"))
        recent_turns = tuple(user_turn(f"近 {index} 轮") for index in range(RECENT_TURN_LIMIT))
        messages = (*old_turn, *(message for turn in recent_turns for message in turn), UserMessage("当前问题"))
        summarizer = RecordingSummarizer()

        assemble_context(messages, strategy=RecentTurnsStrategy(summarizer))

        summarized_result = summarizer.received[0][2]
        self.assertIsInstance(summarized_result, ToolResultMessage)
        self.assertEqual(summarized_result.tool_call_id, "old-call")
        self.assertLessEqual(len(summarized_result.content), TOOL_OUTPUT_LIMIT)
        self.assertEqual(raw_result.content, raw_output)

    def test_strategy_limits_are_validated(self) -> None:
        with self.assertRaisesRegex(ValueError, "recent_turn_limit"):
            RecentTurnsStrategy(ExtractiveHistorySummarizer(), recent_turn_limit=-1)
        with self.assertRaisesRegex(ValueError, "max_turns"):
            ExtractiveHistorySummarizer(max_turns=0)

    def test_cli_can_compare_registered_context_strategies(self) -> None:
        result = subprocess.run(
            [sys.executable, "-m", "harness", "--chat", "--context-strategy", "full", "--show-context"],
            input="我叫小林\n" + "闲聊\n" * 6 + "我叫什么？\n",
            capture_output=True,
            encoding="utf-8",
            check=True,
            timeout=5,
        )
        contexts = [json.loads(line) for line in result.stderr.splitlines()]
        self.assertEqual(contexts[-1]["strategy"], "full")
        self.assertIsNone(contexts[-1]["history_summary"])
        self.assertEqual(len(contexts[-1]["recent_turns"]), 7)
        self.assertEqual(result.stdout.splitlines()[-1], "你叫小林。")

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
        self.assertEqual(final_context["strategy"], "recent5")
        self.assertEqual(final_context["history_summary"]["excerpts"][0]["user"], "我叫小林")
        self.assertEqual(len(final_context["recent_turns"]), 5)
        self.assertEqual(final_context["current_turn"], [{"role": "user", "content": "我叫什么？"}])
        self.assertEqual(result.stdout.splitlines()[-1], "你叫小林。")


if __name__ == "__main__":
    unittest.main()
