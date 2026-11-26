"""Regression coverage for approving a concrete file change through the CLI."""

import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from harness.cli import main
from harness.session import AssistantMessage, ToolCall, ToolResultMessage


class TerminalInput(StringIO):
    def isatty(self) -> bool:
        return True


class FileApprovalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.workspace = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.target = self.workspace / "note.txt"
        self.stdout = self.enterContext(redirect_stdout(StringIO()))
        self.stderr = self.enterContext(redirect_stderr(StringIO()))

    def call(self, tool, arguments, *, answer="n", during_approval=None, tty=True):
        def prompt():
            if during_approval is not None:
                during_approval()
            return answer

        stdin = TerminalInput() if tty else StringIO()
        with patch("sys.stdin", stdin), patch("builtins.input", side_effect=prompt) as approve:
            code = main([
                "--workspace", str(self.workspace), "--file-tools", "--call-tool", tool,
                "--tool-args", json.dumps({"path": "note.txt", **arguments}),
            ])
        return code, approve.call_count

    def test_denial_leaves_existing_file_and_metadata_unchanged(self):
        self.target.write_text("before\n")
        self.target.chmod(0o640)
        before = self.target.stat()
        self.assertEqual(self.call("edit_file", {"old_text": "before", "new_text": "after"}), (2, 1))
        after = self.target.stat()
        self.assertEqual((before.st_ino, before.st_mode, before.st_mtime_ns, before.st_ctime_ns),
                         (after.st_ino, after.st_mode, after.st_mtime_ns, after.st_ctime_ns))
        self.assertEqual(self.target.read_text(), "before\n")
        self.assertEqual(list(self.workspace.iterdir()), [self.target])
        self.assertIn("-before\n+after\n", self.stderr.getvalue())
        self.assertNotIn("old_text", self.stderr.getvalue())

    def test_approved_creation_and_noninteractive_denial(self):
        self.assertEqual(self.call("create_file", {"content": "first"}, tty=False), (2, 0))
        self.assertFalse(self.target.exists())
        self.assertEqual(self.call("create_file", {"content": "first"}, answer="y"), (0, 1))
        self.assertEqual(self.target.read_bytes(), b"first")
        self.assertIn("--- /dev/null\n", self.stderr.getvalue())
        self.assertIn("+first\n\\ No newline at end of file", self.stderr.getvalue())
        self.assertEqual(json.loads(self.stdout.getvalue())["diff_summary"], {
            "added_lines": 1, "removed_lines": 0, "preview_truncated": False,
        })

    def test_edit_conflict_even_when_old_text_still_matches(self):
        self.target.write_text("before\noriginal line\n")
        newer = "before\nexternal line\n"
        self.assertEqual(self.call(
            "edit_file", {"old_text": "before", "new_text": "after"}, answer="y",
            during_approval=lambda: self.target.write_text(newer),
        ), (2, 1))
        self.assertEqual(self.target.read_text(), newer)
        self.assertIn("发生变化", self.stderr.getvalue())

    def test_concurrent_creation_is_preserved(self):
        self.assertEqual(self.call(
            "create_file", {"content": "proposed"}, answer="y",
            during_approval=lambda: self.target.write_text("external"),
        ), (2, 1))
        self.assertEqual(self.target.read_text(), "external")
        self.assertEqual(list(self.workspace.iterdir()), [self.target])

    def test_invalid_edit_does_not_ask_for_approval(self):
        self.target.write_text("before\nbefore\n")
        self.assertEqual(self.call("edit_file", {"old_text": "before", "new_text": "after"}), (2, 0))
        self.assertIn("匹配多处", self.stderr.getvalue())

    def test_failed_publish_leaves_original_and_removes_temporary_file(self):
        self.target.write_text("before\n")
        with patch("harness.file_tools.os.replace", side_effect=OSError("write error")):
            self.assertEqual(self.call("edit_file", {"old_text": "before", "new_text": "after"}, answer="y"), (2, 1))
        self.assertEqual(self.target.read_text(), "before\n")
        self.assertEqual(list(self.workspace.iterdir()), [self.target])

    def test_long_preview_is_bounded_and_escapes_terminal_controls(self):
        content = "\x1b[2J\n" + "a" * 20_000
        self.assertEqual(self.call("create_file", {"content": content}, answer="y"), (0, 1))
        preview = self.stderr.getvalue()
        self.assertNotIn("\x1b", preview)
        self.assertIn(r"\x1b[2J", preview)
        self.assertIn("预览已截断", preview)
        self.assertLess(len(preview), 4_300)
        self.assertEqual(self.target.read_text(), content)

    def test_model_edit_writes_previewed_bytes_and_logs_only_counts(self):
        self.target.write_bytes(b"before\r\nlast")
        self.target.chmod(0o640)
        log = self.workspace / "run.jsonl"
        seen = []

        def model(context):
            seen.append(context)
            if len(seen) == 1:
                return AssistantMessage("", (ToolCall("edit-1", "edit_file", {
                    "path": "note.txt", "old_text": "before", "new_text": "after",
                }),))
            result = context.current_turn[-1]
            self.assertIsInstance(result, ToolResultMessage)
            self.assertFalse(result.is_error, result.content)
            self.assertEqual(json.loads(result.content)["diff_summary"]["added_lines"], 1)
            return AssistantMessage("done")

        with patch("harness.cli.respond", side_effect=model), patch("sys.stdin", TerminalInput("y\n")):
            self.assertEqual(main([
                "--workspace", str(self.workspace), "--file-tools", "--run-log", str(log),
                "--no-turn-stats", "Edit the file",
            ]), 0)
        self.assertEqual(len(seen), 2)
        self.assertEqual(self.target.read_bytes(), b"after\r\nlast")
        self.assertEqual(self.target.stat().st_mode & 0o777, 0o640)
        self.assertIn("-before\\r\n+after\\r\n", self.stderr.getvalue())
        records = log.read_text()
        rows = [json.loads(line) for line in records.splitlines()]
        summary = next(row for row in rows if row["event"] == "tool_end")
        approval = next(row for row in rows if row["event"] == "tool_approval")
        self.assertEqual((summary["added_lines"], summary["removed_lines"], summary["preview_truncated"]), (1, 1, False))
        self.assertEqual(approval["tool_call_id"], summary["tool_call_id"])
        self.assertEqual((approval["decision"], approval["decision_source"]), ("approved", "tool_definition"))
        self.assertNotEqual(summary["file_before"], summary["file_after"])
        self.assertNotIn("note.txt", records)
        self.assertNotIn('"before"', records)

    def test_new_parent_directory_is_not_used_after_approval(self):
        moved = self.workspace / "moved"
        parent = self.workspace / "subdir"
        parent.mkdir()

        def replace_parent():
            os.rename(parent, moved)
            parent.mkdir()

        self.assertEqual(self.call("create_file", {"path": "subdir/note.txt", "content": "x"},
                                   answer="y", during_approval=replace_parent), (2, 1))
        self.assertIn("父目录", self.stderr.getvalue())
        self.assertEqual(list(parent.iterdir()), [])
        self.assertEqual(list(moved.iterdir()), [])
