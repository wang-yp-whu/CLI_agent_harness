from __future__ import annotations

import unittest

from harness.context import DEFAULT_SYSTEM_PROMPT, HistorySummary, ModelContext
from harness.context_strategies import ExtractiveHistorySummarizer, RecentTurnsStrategy
from harness.session import UserMessage
from harness.system_prompt import DEFAULT_SYSTEM_PROMPT_PATH, load_system_prompt
from harness.token_budget import TokenBudget, TokenBudgetError


class SystemPromptTests(unittest.TestCase):
    def test_default_system_prompt_is_loaded_from_file(self) -> None:
        expected = DEFAULT_SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()
        self.assertEqual(load_system_prompt(), expected)
        self.assertEqual(DEFAULT_SYSTEM_PROMPT, expected)

    def test_recent_history_does_not_compress_system_prompt(self) -> None:
        strategy = RecentTurnsStrategy(ExtractiveHistorySummarizer(), recent_turn_limit=0)
        context = strategy.assemble(
            (UserMessage("第一轮"), UserMessage("当前轮")),
            system_prompt="固定指令必须保留",
        )
        self.assertEqual(context.system_prompt, "固定指令必须保留")

    def test_token_budget_drops_history_before_system_prompt(self) -> None:
        original = ModelContext(
            strategy="test",
            system_prompt="固定系统指令",
            tools=(),
            history_summary=HistorySummary(content="旧摘要" * 500),
            recent_turns=((UserMessage("旧消息" * 500),),),
            current_turn=(UserMessage("当前问题"),),
        )
        fitted, _report = TokenBudget(window=600, output=100).fit(original)
        self.assertEqual(fitted.system_prompt, "固定系统指令")
        self.assertIsNone(fitted.history_summary)
        self.assertEqual(fitted.recent_turns, ())

    def test_token_budget_does_not_truncate_large_system_prompt(self) -> None:
        system_prompt = "固定系统指令" * 100
        original = ModelContext(
            strategy="test", system_prompt=system_prompt, tools=(), history_summary=None,
            recent_turns=(), current_turn=(UserMessage("当前问题"),),
        )
        with self.assertRaisesRegex(TokenBudgetError, "超过输入预算"):
            TokenBudget(window=600, output=100).fit(original)


if __name__ == "__main__":
    unittest.main()
