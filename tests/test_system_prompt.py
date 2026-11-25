from __future__ import annotations

import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from harness.cli import main
from harness.context import DEFAULT_SYSTEM_PROMPT, HistorySummary, ModelContext, context_input_json
from harness.context_strategies import (
    BudgetHistoryStrategy,
    ContextBudgetError,
    ExtractiveHistorySummarizer,
    RecentTurnsStrategy,
    with_project_rules,
)
from harness.model_adapter import OpenAICompatibleModel
from harness.project_rules import PROJECT_RULES_MAX_BYTES
from harness.session import AssistantMessage, UserMessage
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
        self.assertIsNotNone(fitted.history_summary)
        self.assertTrue(fitted.history_summary.content)
        self.assertEqual(fitted.recent_turns, ())

    def test_token_budget_does_not_truncate_large_system_prompt(self) -> None:
        system_prompt = "固定系统指令" * 100
        original = ModelContext(
            strategy="test", system_prompt=system_prompt, tools=(), history_summary=None,
            recent_turns=(), current_turn=(UserMessage("当前问题"),),
        )
        with self.assertRaisesRegex(TokenBudgetError, "超过输入预算"):
            TokenBudget(window=600, output=100).fit(original)

    def test_budget_strategy_reserves_space_for_old_history_summary(self) -> None:
        messages = (
            UserMessage("第一轮"), AssistantMessage("答复：第一轮"),
            UserMessage("第二轮"), AssistantMessage("答复：第二轮"),
            UserMessage("第三轮"), AssistantMessage("答复：第三轮"),
            UserMessage("当前问题"),
        )
        context = BudgetHistoryStrategy(
            ExtractiveHistorySummarizer(), max_bytes=420,
        ).assemble(messages)
        self.assertIsNotNone(context.history_summary)
        self.assertTrue(context.history_summary.excerpts or context.history_summary.content)
        self.assertLessEqual(len(context_input_json(context)), 420)

    def test_project_rules_are_separate_and_counted_by_both_budgets(self) -> None:
        rules = '项目规则 "保留原文"\n'
        strategy = with_project_rules(BudgetHistoryStrategy(ExtractiveHistorySummarizer()), rules)
        context = strategy.assemble((UserMessage("当前轮"),), system_prompt="固定指令")
        self.assertEqual(context.project_rules, rules)
        self.assertEqual(context.system_prompt, "固定指令")
        payload = OpenAICompatibleModel.build_payload(context, model="fixture")
        self.assertEqual([m["role"] for m in payload["messages"]], ["system", "user"])
        self.assertIn(rules, payload["messages"][0]["content"])
        estimate = TokenBudget.estimate(context)
        with self.assertRaises(TokenBudgetError) as error:
            TokenBudget(estimate, 1).fit(context)
        self.assertGreater(error.exception.report["estimate_project_rules"], 0)
        with self.assertRaises(ContextBudgetError):
            with_project_rules(BudgetHistoryStrategy(
                ExtractiveHistorySummarizer(), max_bytes=len(context_input_json(context)) - 1,
            ), rules).assemble((UserMessage("当前轮"),), system_prompt="固定指令")

    def test_cli_reads_only_root_rules_with_context_comparison(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            nested = root / "nested"
            nested.mkdir()
            (nested / "AGENTS.md").write_text("nested rules", encoding="utf-8")
            args = ["--workspace", str(root), "--show-context", "--compare-context", "检查规则"]
            stdout, stderr = StringIO(), StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                self.assertEqual(main(args), 0)
            self.assertTrue(all("project_rules" not in row["context"]
                                for row in json.loads(stdout.getvalue())["strategies"]))
            rule_path = root / "AGENTS.md"
            rule_path.write_text("根目录规则\n", encoding="utf-8")
            stdout, stderr = StringIO(), StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                self.assertEqual(main(args), 0)
            self.assertIn(str(rule_path), stderr.getvalue())
            self.assertTrue(all(row["context"]["project_rules"] == "根目录规则\n"
                                for row in json.loads(stdout.getvalue())["strategies"]))

    def test_cli_rejects_invalid_project_rules_before_model_call(self) -> None:
        with TemporaryDirectory() as directory, patch("harness.cli.respond") as model:
            root = Path(directory).resolve()
            path = root / "AGENTS.md"
            (root / "other.md").write_text("rules", encoding="utf-8")
            for content, error in ((None, "无法读取"), (b"x" * (PROJECT_RULES_MAX_BYTES + 1), "超过"),
                                   (b"\xff", "UTF-8")):
                with self.subTest(error=error), redirect_stderr(StringIO()) as stderr:
                    if content is None:
                        path.symlink_to("other.md")
                    else:
                        path.write_bytes(content)
                    self.assertEqual(main(["--workspace", directory, "检查规则"]), 2)
                    self.assertIn(error, stderr.getvalue())
                    self.assertIn(str(path), stderr.getvalue())
                    path.unlink()
            model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
