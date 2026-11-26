"""Exercise model wire validation and tool recovery through the CLI."""

import json
import socket
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from unittest.mock import patch

from harness.cli import main
from harness.model_adapter import DeepSeekModel, OpenAICompatibleModel
from harness.session import UserMessage
from harness.session_persistence import load_session


def tool_call(name="add", arguments='{"a":2,"b":3}', *, call_id="call-1"):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def completion(*calls, reason="tool_calls", content=None):
    return BytesIO(json.dumps({"choices": [{"finish_reason": reason, "message": {
        "content": content, "tool_calls": calls,
    }}]}).encode())


def event(delta, reason=None):
    return b"data: " + json.dumps({"choices": [{"delta": delta, "finish_reason": reason}]}).encode() + b"\n\n"


def stream_tools(*calls):
    return event({"tool_calls": [{"index": i, **call} for i, call in enumerate(calls)]}, "tool_calls")


def unsupported_usage():
    return HTTPError("http://localhost", 400, "bad request", {}, BytesIO(
        b'{"error":{"code":"unsupported_parameter","param":"stream_options"}}',
    ))


DONE = b"data: [DONE]\n\n"


class ModelToolCallsTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.session = self.root / "session.json"
        self.log_number = 0

    def cli(self, responses, *args):
        self.log_number += 1
        log = self.root / f"run-{self.log_number}.jsonl"
        with redirect_stdout(StringIO()) as stdout, redirect_stderr(StringIO()) as stderr, \
                patch.object(OpenAICompatibleModel, "_send", side_effect=responses) as send:
            code = main(["--provider", "openai-compatible", "--model", "fixture", "--run-log", str(log),
                         "--session", str(self.session), "--no-turn-stats", *args])
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        payloads = [json.loads(call.args[0].data) for call in send.call_args_list]
        return code, stdout.getvalue(), stderr.getvalue(), rows, payloads

    def assert_model_failure(self, result, reason, *, attempts=1):
        code, _, stderr, rows, payloads = result
        self.assertEqual(code, 1, stderr)
        self.assertIn("--resume", stderr)
        request, = [row for row in rows if row["event"] == "model_request"]
        self.assertEqual((request["failure_reason"], request["attempts"]), (reason, attempts))
        self.assertEqual(len(payloads), attempts)
        self.assertFalse(any(row["event"] == "tool_start" for row in rows))
        self.assertEqual(tuple(load_session(self.session).messages), (UserMessage("run tools"),))
        self.session.unlink()

    def test_complete_nonstream_batch_accepts_string_and_object_arguments(self):
        code, stdout, stderr, rows, payloads = self.cli([
            completion(tool_call(), tool_call("text_stats", {"text": "two words"}, call_id="call-2")),
            completion(reason="stop", content="finished"),
        ], "run tools")
        self.assertEqual(code, 0, stderr)
        self.assertEqual(stdout.strip(), "finished")
        request = next(row for row in rows if row["event"] == "model_request")
        self.assertEqual(request["validated_tool_calls"], 2)
        self.assertGreater(request["response_bytes"], 0)
        results = [message for message in payloads[1]["messages"] if message["role"] == "tool"]
        self.assertEqual([message["tool_call_id"] for message in results], ["call-1", "call-2"])

    def test_nonstream_invalid_second_call_discards_entire_batch(self):
        missing = tool_call(call_id="call-2")
        del missing["function"]["arguments"]
        cases = [missing, tool_call(arguments=None, call_id="call-2"),
                 tool_call(arguments="[]", call_id="call-2"),
                 tool_call(arguments='{"a":1,"a":2}', call_id="call-2"),
                 tool_call(arguments='{"a":1e9999}', call_id="call-2"),
                 tool_call(arguments='{"a":"\\ud800"}', call_id="call-2"),
                 tool_call()]
        for invalid in cases:
            with self.subTest(invalid=invalid):
                self.assert_model_failure(self.cli([completion(tool_call(), invalid)], "run tools"), "invalid_tool_call")
        self.assert_model_failure(self.cli([completion(content="partial")], "run tools"), "invalid_tool_call")

    def test_fragmented_sse_arguments_reassembled_per_call(self):
        response = event({"tool_calls": [{"index": 1, **tool_call(arguments='{"a":4,', call_id="call-2")},
                                         {"index": 0, **tool_call(arguments='{"a":2,')}]})
        response += event({"tool_calls": [{"index": 0, "function": {"arguments": '"b":3}'}},
                                          {"index": 1, "function": {"arguments": '"b":6}'}}]}, "tool_calls") + DONE
        code, _, stderr, rows, payloads = self.cli([
            BytesIO(response), BytesIO(event({"content": "finished"}, "stop") + DONE),
        ], "--stream", "run tools")
        self.assertEqual(code, 0, stderr)
        results = [message["content"] for message in payloads[1]["messages"] if message["role"] == "tool"]
        self.assertEqual(results, ["5", "10"])
        self.assertEqual(next(row for row in rows if row["event"] == "model_request")["response_bytes"], len(response))

    def test_stream_rejects_truncated_and_malformed_batches(self):
        complete = stream_tools(tool_call())
        malformed = stream_tools(tool_call(), tool_call(arguments='{"a":', call_id="call-2"))
        duplicate = stream_tools(tool_call(), tool_call())
        wrong_index = event({"tool_calls": [{"index": 2, **tool_call()}]}, "tool_calls")
        for wire, reason in ((complete, "incomplete_stream"), (malformed + DONE, "invalid_tool_call"),
                             (duplicate + DONE, "invalid_tool_call"), (wrong_index + DONE, "invalid_tool_call"),
                             (b'data: {\n\n', "invalid_response")):
            with self.subTest(wire=wire):
                self.assert_model_failure(self.cli([BytesIO(wire)], "--stream", "run tools"), reason)

    def test_generation_limit_discards_tool_calls_in_both_modes(self):
        cases = [
            (completion(tool_call(), reason="length"), ()),
            (BytesIO(event({"tool_calls": [{"index": 0, **tool_call()}]}, "length") + DONE), ("--stream",)),
        ]
        for response, args in cases:
            with self.subTest(args=args):
                self.assert_model_failure(self.cli([response], *args, "run tools"), "output_limit")

    def test_runtime_replies_with_unknown_tool_and_schema_errors(self):
        code, _, stderr, rows, payloads = self.cli([
            completion(tool_call("private-unknown"), tool_call(arguments={"a": 1}, call_id="missing"),
                       tool_call(arguments={"a": "private-argument", "b": 2}, call_id="wrong-type")),
            completion(tool_call(call_id="corrected")), completion(reason="stop", content="5"),
        ], "run tools")
        self.assertEqual(code, 0, stderr)
        failures = [row for row in rows if row["event"] == "tool_end" and row["is_error"]]
        self.assertEqual([row["failure_reason"] for row in failures], ["unknown_tool", "invalid_arguments", "invalid_arguments"])
        self.assertNotIn("private-unknown", str(rows))
        self.assertNotIn("private-argument", str(rows))
        results = [message for message in payloads[1]["messages"] if message["role"] == "tool"]
        self.assertEqual([message["tool_call_id"] for message in results], ["call-1", "missing", "wrong-type"])

    def test_handler_error_logged_separately_from_schema_error(self):
        with patch("harness.tools._sort_numbers", side_effect=OSError("private-error-body")):
            code, _, stderr, rows, _ = self.cli([
                completion(tool_call("sort_numbers", {"values": [1]})), completion(reason="stop", content="handled"),
            ], "run tools")
        self.assertEqual(code, 0, stderr)
        self.assertEqual(next(row for row in rows if row["event"] == "tool_end")["failure_reason"], "execution_failed")
        self.assertNotIn("private-error-body", str(rows))

    def test_connect_retry_before_delivery(self):
        with patch("harness.model_adapter.sleep"):
            code, _, stderr, rows, _ = self.cli([
                URLError(socket.gaierror(socket.EAI_AGAIN, "temporary DNS")), completion(reason="stop", content="ok"),
            ], "run tools")
        self.assertEqual(code, 0, stderr)
        self.assertEqual(next(row for row in rows if row["event"] == "model_request")["attempts"], 2)

    def test_usage_fallback_is_shared_with_connect_retry(self):
        wire = event({"content": "ok"}, "stop") + DONE
        code, _, stderr, rows, payloads = self.cli([unsupported_usage(), BytesIO(wire)], "--stream", "run tools")
        self.assertEqual(code, 0, stderr)
        first, second = payloads
        self.assertEqual(first.pop("stream_options"), {"include_usage": True})
        self.assertEqual(first, second)
        self.assertEqual(next(row for row in rows if row["event"] == "model_request")["attempts"], 2)

        self.session.unlink()
        with patch("harness.model_adapter.sleep"):
            self.assert_model_failure(self.cli([URLError(ConnectionRefusedError()), unsupported_usage()],
                                               "--stream", "run tools"), "stream_options_unsupported", attempts=2)

    def test_unrelated_http_rejection_does_not_trigger_stream_usage_fallback(self):
        error = HTTPError("http://localhost", 400, "bad request", {}, BytesIO(
            b'{"error":{"message":"unsupported model; stream_options was present"}}',
        ))
        self.assert_model_failure(self.cli([error], "--stream", "run tools"), "http_error")

    def test_no_replay_after_timeout_or_stream_disconnect(self):
        class InterruptedStream(BytesIO):
            def __next__(self):
                line = super().__next__()
                if line == DONE.splitlines(keepends=True)[0]:
                    raise ConnectionResetError("private-network-error")
                return line

        self.assert_model_failure(self.cli([URLError(TimeoutError())], "run tools"), "transport_error")
        self.assert_model_failure(self.cli([InterruptedStream(stream_tools(tool_call()) + DONE)],
                                           "--stream", "run tools"), "transport_error")

    def test_resume_after_tool_and_model_error_reuses_checkpoint_result(self):
        code, _, stderr, rows, _ = self.cli([completion(tool_call()), URLError(TimeoutError())], "run tools")
        self.assertEqual(code, 1, stderr)
        self.assertIn("--resume", stderr)
        self.assertEqual(len([row for row in rows if row["event"] == "tool_end"]), 1)
        initial = next(row for row in rows if row["event"] == "run_start")
        code, _, stderr, rows, payloads = self.cli([completion(reason="stop", content="5")], "--resume")
        self.assertEqual(code, 0, stderr)
        self.assertFalse(any(row["event"] == "tool_start" for row in rows))
        self.assertEqual(payloads[0]["messages"][-1]["content"], "5")
        resumed = next(row for row in rows if row["event"] == "run_start")
        recovery = next(row for row in rows if row["event"] == "recovery")
        self.assertEqual((initial["session_id"], initial["turn_id"]), (resumed["session_id"], resumed["turn_id"]))
        self.assertNotEqual(initial["run_id"], resumed["run_id"])
        self.assertEqual((recovery["action"], recovery["completed_tools"]), ("continue_from_checkpoint", 1))

    def test_replay_is_read_only_and_records_no_request_or_response_text(self):
        secret = "private-env-key"
        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": secret}):
            code, _, stderr, rows, _ = self.cli([
                completion(tool_call("text_stats", {"text": "private-tool-argument"}, call_id=secret)),
                completion(reason="stop", content="private-model-response"),
            ], "--model", f"test-{secret}", "private-prompt")
        self.assertEqual(code, 0, stderr)
        log = self.root / "run-1.jsonl"
        log_before, session_before = log.read_bytes(), self.session.read_bytes()
        self.assertEqual(log.stat().st_mode & 0o777, 0o600)
        for value in (secret, "private-tool-argument", "private-model-response", "private-prompt"):
            self.assertNotIn(value.encode(), log_before)
        with redirect_stdout(StringIO()) as stdout, redirect_stderr(StringIO()) as stderr, \
                patch("harness.cli.load_session", side_effect=AssertionError("session read")), \
                patch("harness.cli.AgentLoop", side_effect=AssertionError("agent run")), \
                patch("harness.cli.OpenAICompatibleModel", side_effect=AssertionError("model initialized")):
            self.assertEqual(main(["--replay", str(log)]), 0, stderr.getvalue())
        self.assertEqual([json.loads(line) for line in stdout.getvalue().splitlines()], rows)
        self.assertEqual((log.read_bytes(), self.session.read_bytes()), (log_before, session_before))
        for event in ("context", "model_start", "model_request", "model_end"):
            selected = next(row for row in rows if row["event"] == event)
            self.assertEqual(selected["request_id"], f"{selected['run_id']}:1")

    def test_replay_warns_for_partial_tail_and_rejects_corrupt_complete_record(self):
        log = self.root / "old-run.jsonl"
        legacy_start = json.dumps({"event": "run_start", "run_id": "old"})
        for suffix, expected_code, expected_message in (("{", 0, "缺少结束记录"), ("{\n", 2, "格式无效")):
            with self.subTest(suffix=suffix), redirect_stdout(StringIO()) as stdout, redirect_stderr(StringIO()) as stderr:
                log.write_text(legacy_start + "\n" + suffix)
                self.assertEqual(main(["--replay", str(log)]), expected_code)
                self.assertEqual(stdout.getvalue().strip(), legacy_start)
                self.assertIn(expected_message, stderr.getvalue())

    def test_deepseek_uses_shared_http_classification_and_keeps_auth_hint(self):
        key = "fake-offline-token"
        response = HTTPError("https://api.deepseek.com", 401, "bad key", {}, BytesIO(key.encode()))
        with patch.object(DeepSeekModel, "_send", side_effect=response) as send, redirect_stderr(StringIO()) as stderr:
            with patch.dict("os.environ", {"DEEPSEEK_API_KEY": key}):
                code = main(["--provider", "deepseek", "--no-turn-stats", "offline request"])
        self.assertEqual(code, 1)
        self.assertEqual(send.call_count, 1)
        self.assertEqual(send.call_args.args[0].get_header("Authorization"), f"Bearer {key}")
        self.assertIn("DEEPSEEK_API_KEY", stderr.getvalue())
        self.assertNotIn(key, stderr.getvalue())
