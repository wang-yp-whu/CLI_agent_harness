"""Exercise the CLI across persisted recovery boundaries without a model service."""

import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from harness.cli import main
from harness.session import AssistantMessage, ToolCall
from harness.session_persistence import lock_session, save_session


class TaskRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.session = self.root / "session.json"
        self.target = self.root / "example.py"
        self.workspace = ("--workspace", str(self.root), "--file-tools")
        self.create = ToolCall("write", "create_file", {"path": "example.py", "content": "def f(): return 1\n"})

    def cli(self, *args):
        stdout, stderr = StringIO(), StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(["--session", str(self.session), *args])
        return code, stdout.getvalue(), stderr.getvalue()

    def status(self):
        code, out, err = self.cli("--task-status")
        self.assertEqual(code, 0, err)
        return json.loads(out)

    def test_saved_write_is_not_replayed_when_model_uses_new_call_id(self):
        with patch("harness.cli.respond", return_value=AssistantMessage(tool_calls=(self.create,))), \
                patch("harness.cli.approve_tool", return_value=True):
            self.assertEqual(self.cli(*self.workspace, "--max-rounds", "1", "Create a file")[0], 1)
        state = self.status()
        self.assertEqual(state["status"], "resumable")
        self.assertEqual(state["modified_files"], [str(self.target)])
        self.assertEqual(state["verified"], [])
        self.assertTrue(state["last_checkpoint"])

        duplicate = ToolCall("retry", self.create.name, dict(reversed(tuple(self.create.arguments.items()))))
        with patch("harness.cli.respond", side_effect=[AssistantMessage(tool_calls=(duplicate,)), AssistantMessage("done")]) as model, \
                patch("harness.cli.approve_tool") as approve:
            code, out, err = self.cli(*self.workspace, "--resume", "--context-window", "16384")
        self.assertEqual(code, 0, err)
        self.assertEqual(out.strip(), "done")
        approve.assert_not_called()
        refs = model.call_args_list[0].args[0].retrieved_references
        self.assertEqual(refs[0].kind, "task_state")
        self.assertNotIn("def f()", refs[0].excerpt)
        self.assertEqual(self.status()["completed"][-1]["status"], "duplicate_skipped")
        self.assertEqual(self.status()["status"], "answered")

    def test_interrupt_after_write_requires_ordered_human_resolution(self):
        first = ToolCall("compute", "add", {"a": 2, "b": 3})
        last = ToolCall("later", "add", {"a": 1, "b": 1})

        def interrupt_checkpoint(session, path):
            if self.target.exists():
                raise KeyboardInterrupt()
            save_session(session, path)

        with patch("harness.cli.respond", return_value=AssistantMessage(tool_calls=(first, self.create, last))), \
                patch("harness.cli.approve_tool", return_value=True), \
                patch("harness.cli.save_session", side_effect=interrupt_checkpoint):
            self.assertEqual(self.cli(*self.workspace, "Create a file")[0], 130)
        self.assertTrue(self.target.exists())
        state = self.status()
        self.assertEqual(state["status"], "blocked")
        self.assertEqual([step["call_id"] for step in state["completed"]], ["compute"])
        self.assertEqual([step["call_id"] for step in state["pending"]], ["write", "later"])
        resolution = '{"content":"Inspected manually","is_error":false}'
        with patch("harness.cli.respond") as model:
            self.assertEqual(self.cli(*self.workspace, "--resume")[0], 2)
            model.assert_not_called()
        self.assertEqual(self.cli("--resolve-tool", "later", "--resolution-json", resolution)[0], 2)
        self.assertEqual(self.cli("--resolve-tool", "write", "--resolution-json", resolution)[0], 0)
        self.assertEqual(self.status()["completed"][-1]["source"], "human")
        self.assertEqual(self.status()["verified"], [])
        self.assertEqual(self.cli("--resolve-tool", "later", "--resolution-json",
                                  '{"content":"Not executed","is_error":true}')[0], 0)
        with patch("harness.cli.respond", side_effect=[AssistantMessage(tool_calls=(self.create,)), AssistantMessage("done")]), \
                patch("harness.cli.approve_tool") as approve:
            self.assertEqual(self.cli(*self.workspace, "--resume")[0], 0)
            approve.assert_not_called()

    def test_verification_is_distinct_from_dispatch_and_invalidated_by_later_edit(self):
        check = ToolCall("check", "run_python", {"path": "./example.py", "function": "f",
                                               "case_json": '{"args":[],"expected":1}'})
        edit = ToolCall("edit", "edit_file", {"path": "example.py", "old_text": "return 1", "new_text": "return 2"})
        with patch("harness.cli.respond", side_effect=[AssistantMessage(tool_calls=(self.create, check)),
                                                      AssistantMessage(tool_calls=(edit,)), AssistantMessage("done")]), \
                patch("harness.cli.approve_tool", return_value=True), \
                patch("harness.python_tool._run", return_value={"matched": True, "exit_code": 0, "status": "exited"}):
            self.assertEqual(self.cli(*self.workspace, "--python-tool", "--max-rounds", "1", "Verify the file")[0], 1)
            state = self.status()
            self.assertEqual(state["verified"][0]["path"], str(self.target))
            self.assertEqual(state["external_operations"][0]["call_id"], "check")
            self.assertEqual(self.cli(*self.workspace, "--python-tool", "--resume")[0], 0)
        self.assertEqual(self.status()["verified"], [])

    def test_effectful_error_blocks_and_preserves_pending_call(self):
        def interrupted_publish(*args, **kwargs):
            self.target.write_text("already written")
            raise OSError("failure after publish")

        with patch("harness.cli.respond", return_value=AssistantMessage(tool_calls=(self.create,))), \
                patch("harness.cli.approve_tool", return_value=True), \
                patch("harness.file_tools._publish", side_effect=interrupted_publish):
            self.assertEqual(self.cli(*self.workspace, "Create a file")[0], 2)
        self.assertEqual(self.status()["blocked"][0]["call_id"], "write")
        self.assertEqual(self.target.read_text(), "already written")

    def test_legacy_status_is_read_only_even_with_a_writer_lock(self):
        self.session.write_text(json.dumps({"version": 1, "messages": [
            {"role": "user", "content": "计算 2+3"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "name": "add", "arguments": {"a": 2, "b": 3}}]},
            {"role": "tool", "tool_call_id": "a", "content": "5", "is_error": False},
        ]}))
        original = self.session.read_bytes()
        with lock_session(self.session):
            state = self.status()
        self.assertEqual(self.session.read_bytes(), original)
        self.assertEqual(state["completed"][0]["source"], "legacy")
        self.assertIsNone(state["last_checkpoint"])
        self.assertEqual(state["verified"], [])
        code, out, err = self.cli("--resume")
        self.assertEqual(code, 0, err)
        self.assertIn("5", out)
        upgraded = json.loads(self.session.read_text())
        self.assertEqual(upgraded["version"], 3)
        self.assertEqual(len(upgraded["session_id"]), 32)

    def test_status_missing_file_does_not_create_lock_or_directory(self):
        self.session = self.root / "missing" / "session.json"
        self.assertEqual(self.cli("--task-status")[0], 2)
        self.assertFalse(self.session.parent.exists())
