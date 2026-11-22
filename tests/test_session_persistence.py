"""Tests for versioned session persistence and CLI resume behavior."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from harness.session import AssistantMessage, Session, ToolCall, ToolResultMessage, UserMessage
from harness.session_persistence import (
    SESSION_FORMAT_VERSION,
    SessionPersistenceError,
    load_session,
    save_session,
)


class SessionPersistenceTests(unittest.TestCase):
    def test_round_trip_preserves_all_message_types(self) -> None:
        session = Session()
        session.append(UserMessage("请计算"))
        session.append(
            AssistantMessage(
                tool_calls=(ToolCall("call-1", "add", {"a": 2, "b": 3, "meta": {"ok": True}}),),
            )
        )
        session.append(ToolResultMessage("call-1", "5"))
        session.append(AssistantMessage("结果是 5"))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "session.json"
            save_session(session, path)
            self.assertEqual(load_session(path).messages, session.messages)
            document = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(document["version"], SESSION_FORMAT_VERSION)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_missing_file_starts_empty_and_parent_directories_are_created(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sessions" / "new.json"
            session = load_session(path)
            self.assertEqual(session.messages, ())
            save_session(session, path)
            self.assertEqual(load_session(path).messages, ())

    def test_rejects_unknown_version_and_malformed_messages(self) -> None:
        cases = [
            {"version": 2, "messages": []},
            {"version": 1, "messages": [{"role": "assistant", "content": "缺少 tool_calls"}]},
            {"version": 1, "messages": [{"role": "tool", "tool_call_id": "x", "content": "ok", "is_error": 1}]},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            for document in cases:
                path.write_text(json.dumps(document), encoding="utf-8")
                with self.subTest(document=document), self.assertRaisesRegex(SessionPersistenceError, "格式无效"):
                    load_session(path)

    def test_save_is_not_partial_when_serialization_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.json"
            path.write_text('{"version": 1, "messages": []}\n', encoding="utf-8")
            session = Session()
            session.append(UserMessage("保留旧文件"))
            # Bypass normal dataclass typing to exercise the atomic-save boundary.
            session._messages.append(UserMessage("\ud800"))
            with self.assertRaises(SessionPersistenceError):
                save_session(session, path)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["messages"], [])

    def test_cli_resumes_history_from_a_previous_process(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "conversation.json"
            first = subprocess.run(
                [sys.executable, "-m", "harness", "--session", str(path), "我叫小明"],
                capture_output=True,
                encoding="utf-8",
                check=True,
                timeout=5,
            )
            second = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "harness",
                    "--session",
                    str(path),
                    "--show-context",
                    "我叫什么",
                ],
                capture_output=True,
                encoding="utf-8",
                check=True,
                timeout=5,
            )
            self.assertEqual(first.stdout, "收到：我叫小明\n")
            self.assertEqual(second.stdout, "你叫小明。\n")
            contexts = [json.loads(line) for line in second.stderr.splitlines()]
            self.assertEqual(contexts[0]["recent_turns"][0][0]["content"], "我叫小明")
            self.assertEqual(len(json.loads(path.read_text(encoding="utf-8"))["messages"]), 4)

    def test_cli_reports_invalid_session_without_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text("not json", encoding="utf-8")
            completed = subprocess.run(
                [sys.executable, "-m", "harness", "--session", str(path), "你好"],
                capture_output=True,
                encoding="utf-8",
                timeout=5,
            )
            self.assertEqual(completed.returncode, 2)
            self.assertIn("会话加载失败", completed.stderr)
            self.assertNotIn("Traceback", completed.stderr)


if __name__ == "__main__":
    unittest.main()
