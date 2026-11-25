"""Request budgeting and provider usage are separate measurements."""

import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError

from harness.cli import main
from harness.context import HistorySummary, ModelContext, RetrievedReference
from harness.model_adapter import OpenAICompatibleModel
from harness.session import AssistantMessage, ToolCall, ToolResultMessage, UserMessage
from harness.token_budget import ESTIMATOR, TokenBudget, TokenBudgetError
from harness.tools import build_default_tool_registry


class TokenBudgetTests(unittest.TestCase):
    def test_breakdown_matches_compact_payload_for_mixed_content(self):
        ctx = ModelContext(
            "test", "项目固定规则", build_default_tool_registry().definitions, HistorySummary(content="旧摘要"),
            ((UserMessage("Hello"), AssistantMessage("World")),),
            (UserMessage('def f():\n    return {"中文": 1}'),), (RetrievedReference("past", "reference"),),
        )
        payload = OpenAICompatibleModel.build_payload(ctx, model="fixture")
        estimated = len(json.dumps([payload["messages"], payload["tools"]], ensure_ascii=False,
                                   separators=(",", ":")).encode()) + 128 + 8 * len(payload["messages"])
        parts = TokenBudget.breakdown(ctx)
        self.assertEqual(sum(parts.values()), estimated)
        self.assertTrue(all(parts[field] > 0 for field in ("system", "tools", "summary", "history", "references", "current_input")))

    def test_prunes_optional_layers_and_preserves_current_tool_exchange(self):
        user = UserMessage("保留用户输入")
        call = AssistantMessage("", (ToolCall("call-one", "add", {"a": 3, "b": 5}),))
        result = ToolResultMessage("call-one", "结果" * 1000, is_error=True)
        recent = ((UserMessage("keep this history"), AssistantMessage("ok")),)
        context = ModelContext("test", "固定系统指令和项目规则", (), HistorySummary(content="old" * 200), recent,
                               (user, call, result), (RetrievedReference("past", "ref" * 200),))
        fitted, report = TokenBudget(840, 100).fit(context)
        self.assertEqual(fitted.system_prompt, context.system_prompt)
        self.assertEqual(fitted.current_turn[:2], (user, call))
        self.assertEqual(fitted.current_turn[-1].tool_call_id, "call-one")
        self.assertTrue(fitted.current_turn[-1].is_error)
        self.assertFalse(report["dropped_summary"])
        self.assertTrue(report["summary_preserved"])
        self.assertTrue(report["summary_clipped"])
        self.assertTrue(fitted.history_summary.content)
        self.assertEqual((report["dropped_references"], report["dropped_turns"], report["clipped_results"]), (1, 1, 1))
        self.assertLessEqual(report["estimated_input"], report["input_limit"])
        self.assertEqual(context.current_turn[-1], result)

    def test_keeps_recent_history_before_retrieved_reference(self):
        recent = ((UserMessage("recent"), AssistantMessage("reply")),)
        context = ModelContext("test", "fixed", (), None, recent, (UserMessage("now"),),
                               (RetrievedReference("past", "ref" * 200),))
        fitted, report = TokenBudget(600, 100).fit(context)
        self.assertEqual(fitted.recent_turns, recent)
        self.assertEqual(report["dropped_references"], 1)

    def test_keeps_task_state_reference_before_ordinary_references(self):
        context = ModelContext(
            "test", "fixed", (), HistorySummary(content="old" * 100), (),
            (UserMessage("now"),),
            (
                RetrievedReference("checkpoint", "state", "task_state"),
                RetrievedReference("past", "ref" * 200),
            ),
        )
        fitted, report = TokenBudget(700, 100).fit(context)
        self.assertEqual([reference.kind for reference in fitted.retrieved_references], ["task_state"])
        self.assertEqual(report["dropped_references"], 1)
        self.assertTrue(report["summary_preserved"])

    def test_rejection_explains_essential_input(self):
        context = ModelContext("test", "fixed", build_default_tool_registry().definitions, None, (),
                               (UserMessage("x" * 2000),))
        with self.assertRaises(TokenBudgetError) as error:
            TokenBudget(600, 100).fit(context)
        self.assertEqual(error.exception.report["status"], "rejected")
        self.assertGreater(error.exception.report["estimate_tools"], 0)
        self.assertIn("当前输入", str(error.exception))

    def run_cli(self, response=None, *, args=(), failure=None):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()) as stdout, redirect_stderr(StringIO()) as stderr:
            log = Path(directory) / "run.jsonl"
            with patch.object(OpenAICompatibleModel, "_send", return_value=BytesIO(response or b""), side_effect=failure) as send:
                code = main(["--provider", "openai-compatible", "--model", "fixture", "--context-window", "4096",
                             "--reserve-output-tokens", "512", "--run-log", str(log), "--no-turn-stats", *args,
                             "private-test-prompt"])
            wire = json.loads(send.call_args.args[0].data) if send.called else None
            raw_log = log.read_text()
            self.assertNotIn("private-test-prompt", raw_log)
            return code, [json.loads(line) for line in raw_log.splitlines()], wire, stdout.getvalue(), stderr.getvalue()

    def test_log_matches_actual_request_and_reserve_with_stats_disabled(self):
        code, rows, wire, _, stderr = self.run_cli(json.dumps({
            "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 123, "completion_tokens": 5},
        }).encode())
        self.assertEqual(code, 0, stderr)
        checked = next(row for row in rows if row["event"] == "context_budget")
        actual = next(row for row in rows if row["event"] == "model_request")
        self.assertEqual((checked["status"], checked["estimator"], checked["round"], actual["round"]), ("fit", ESTIMATOR, 1, 1))
        self.assertEqual(wire["max_tokens"], checked["reserved_output"])
        self.assertEqual((actual["actual_input"], actual["actual_output"]), (123, 5))
        self.assertEqual(actual["estimate_minus_actual"], checked["estimated_input"] - 123)

    def test_logs_preflight_rejection_without_sending_request(self):
        code, rows, wire, _, stderr = self.run_cli(args=("--context-window", "600"))
        self.assertEqual(code, 1, stderr)
        self.assertIsNone(wire)
        budget = next(row for row in rows if row["event"] == "context_budget")
        self.assertEqual((budget["status"], budget["round"]), ("rejected", 1))
        self.assertFalse(any(row["event"] == "model_request" for row in rows))

    def test_logs_http_context_rejection_without_response_body(self):
        response = b'{"error":{"code":"context_length_exceeded","message":"private-server-body"}}'
        failure = HTTPError("http://localhost", 400, "bad request", {}, BytesIO(response))
        code, rows, wire, _, _ = self.run_cli(failure=failure)
        self.assertEqual(code, 1)
        self.assertIsNotNone(wire)
        self.assertNotIn("private-server-body", str(rows))
        request = next(row for row in rows if row["event"] == "model_request")
        self.assertEqual((request["failure_reason"], request["http_status"], request["actual_input"]),
                         ("context_limit", 400, None))

    def test_stream_output_limit_keeps_reported_usage_without_final_answer(self):
        response = (b'data: {"choices":[{"delta":{"content":"partial"},"finish_reason":"length"}]}\n\n'
                    b'data: {"choices":[],"usage":{"prompt_tokens":92,"completion_tokens":512}}\n\n'
                    b'data: [DONE]\n\n')
        code, rows, wire, stdout, stderr = self.run_cli(response, args=("--stream",))
        self.assertEqual(code, 1, stderr)
        self.assertEqual(stdout.strip(), "partial")
        self.assertEqual(wire["stream_options"], {"include_usage": True})
        request = next(row for row in rows if row["event"] == "model_request")
        self.assertEqual((request["failure_reason"], request["actual_input"], request["actual_output"]),
                         ("output_limit", 92, 512))
        self.assertEqual(next(row for row in rows if row["event"] == "run_end")["stop_reason"], "model_error")
