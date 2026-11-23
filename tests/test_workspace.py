from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harness.cli import main
from harness.retrieval import MAX_SESSION_BYTES
from harness.session import AssistantMessage, Session, UserMessage
from harness.session_persistence import save_session
from harness.workspace import Workspace, WorkspaceError


class WorkspaceTests(unittest.TestCase):
    def test_init_creates_standard_layout_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "project"
            workspace = Workspace.open(str(root), create=True)

            workspace.initialize()
            original = workspace.config_path.read_text(encoding="utf-8")
            workspace.initialize()

            self.assertEqual(workspace.config_path.read_text(encoding="utf-8"), original)
            self.assertTrue(workspace.skills_dir.is_dir())
            self.assertTrue(workspace.session_dir.is_dir())
            self.assertTrue(workspace.run_log_dir.is_dir())
            self.assertEqual(json.loads(original)["name"], "project")

    def test_configured_directories_must_stay_inside_root(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "workspace"
            (root / ".harness").mkdir(parents=True)
            (root / ".harness/workspace.json").write_text(
                json.dumps({"version": 1, "skills_dir": "../outside"}), encoding="utf-8"
            )

            with self.assertRaisesRegex(WorkspaceError, "不能超出目录"):
                Workspace.open(str(root))

    def test_workspace_relative_paths_are_confined_to_their_base_directories(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Workspace.open(temporary)

            self.assertEqual(
                workspace.resolve_session_path("chat.json"),
                str(workspace.session_dir / "chat.json"),
            )
            self.assertEqual(
                workspace.resolve_run_log_path("run.jsonl"),
                str(workspace.run_log_dir / "run.jsonl"),
            )
            with self.assertRaises(WorkspaceError):
                workspace.resolve_session_path("../../outside.json")
            with self.assertRaises(WorkspaceError):
                workspace.resolve_run_log_path("../outside.jsonl")

    def test_explicit_absolute_session_path_is_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Workspace.open(temporary)
            explicit = Path(temporary).parent / "explicit-session.json"
            self.assertEqual(workspace.resolve_session_path(str(explicit)), str(explicit))

    def test_cli_rejects_a_relative_session_symlink_outside_its_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            outside = root / "outside"
            outside.mkdir()
            sessions = root / ".harness/sessions"
            sessions.mkdir(parents=True)
            (sessions / "link").symlink_to(outside, target_is_directory=True)

            with contextlib.redirect_stderr(errors := io.StringIO()):
                self.assertEqual(main(["--workspace", str(root), "--session", "link/chat.json", "hello"]), 2)
            self.assertIn("--session", errors.getvalue())
            self.assertFalse((outside / "chat.json").exists())

    def test_compare_retrieves_only_other_workspace_session_user_messages(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            session_dir = Workspace.open(str(root)).session_dir

            def save(path: Path, text: str, reply: str = "已记录") -> None:
                session = Session()
                session.append(UserMessage(text))
                session.append(AssistantMessage(reply))
                save_session(session, path)

            save(session_dir / "nested/preferences.json", "报表格式偏好：Markdown")
            current = session_dir / "current.json"
            save(current, "报表格式应排除当前会话")
            os.link(current, session_dir / "current-alias.json")
            save(session_dir / "unrelated.json", "你好", "报表格式来自模型，应排除")
            outside = root / "outside"
            save(outside / "outside.json", "报表格式来自会话目录外，应排除")
            (session_dir / "link-dir").symlink_to(outside, target_is_directory=True)
            (session_dir / "link.json").symlink_to(outside / "outside.json")
            (session_dir / "broken.json").write_text("{", encoding="utf-8")
            (session_dir / "oversized.json").write_bytes(
                (session_dir / "nested/preferences.json").read_bytes() + b" " * MAX_SESSION_BYTES
            )
            arguments = [
                "--workspace", str(root), "--session", "current.json",
                "--compare-context", "报表格式是什么？", "--show-context",
            ]
            for extra in ([], ["--retrieve-sessions"]):
                with contextlib.redirect_stdout(output := io.StringIO()):
                    self.assertEqual(main([*arguments, *extra]), 0)
                for row in json.loads(output.getvalue())["strategies"]:
                    context = row["context"]
                    if extra:
                        self.assertEqual(context["retrieved_references"], [{
                            "source": "nested/preferences.json", "excerpt": "报表格式偏好：Markdown",
                        }])
                    else:
                        self.assertNotIn("retrieved_references", context)
            self.assertFalse(current.with_name(".current.json.harness.lock").exists())

    def test_cli_workspace_init_info_and_skills(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "project"
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main(["--workspace", str(root), "--workspace-init"]), 0)
            initialized = json.loads(output.getvalue())
            self.assertEqual(initialized["root"], str(root.resolve()))
            self.assertTrue((root / "skills").is_dir())

            with contextlib.redirect_stdout(output := io.StringIO()):
                self.assertEqual(main(["--workspace", str(root), "--workspace-info"]), 0)
            self.assertEqual(json.loads(output.getvalue()), initialized)

            skill_file = root / "skills" / "demo" / "SKILL.md"
            skill_file.parent.mkdir(parents=True)
            skill_file.write_text("# Demo\n\nDemo instructions.", encoding="utf-8")
            with contextlib.redirect_stdout(output := io.StringIO()):
                self.assertEqual(main(["--workspace", str(root), "--list-skills"]), 0)
            skills = json.loads(output.getvalue())
            self.assertEqual([skill["name"] for skill in skills], ["demo"])
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(errors := io.StringIO()):
                self.assertEqual(main(["--workspace", str(root), "--skill", "demo", "--show-context", "hello"]), 0)
            self.assertIn("Demo instructions.", errors.getvalue())

    def test_cli_loads_relative_configuration_from_workspace_root(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            (root / "hooks.json").write_text('{"trace": ["user_input"]}', encoding="utf-8")
            (root / "permissions.json").write_text('{"deny": ["add"]}', encoding="utf-8")
            (root / "mcp.json").write_text('{"command": "test-server"}', encoding="utf-8")

            with (
                patch("harness.cli.MCPStdioClient") as client,
                contextlib.redirect_stdout(output := io.StringIO()),
                contextlib.redirect_stderr(errors := io.StringIO()),
            ):
                client.return_value.register_tools.return_value = ()
                result = main([
                    "--workspace", str(root), "--hooks-config", "hooks.json",
                    "--permissions-config", "permissions.json", "--mcp-config", "mcp.json", "计算 2+3",
                ])

            self.assertEqual(result, 0, errors.getvalue())
            self.assertIn('"event": "user_input"', errors.getvalue())
            self.assertIn("权限策略拒绝", output.getvalue())
            self.assertEqual(client.call_args.args[0].command, "test-server")

    def test_cli_saves_session_and_run_log_under_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with (
                contextlib.redirect_stdout(output := io.StringIO()),
                contextlib.redirect_stderr(errors := io.StringIO()),
            ):
                result = main([
                    "--workspace", str(root),
                    "--session", "chat.json",
                    "--run-log", "turn.jsonl",
                    "我叫演示",
                ])

            self.assertEqual(result, 0, errors.getvalue())
            self.assertTrue((root / ".harness/sessions/chat.json").is_file())
            self.assertTrue((root / ".harness/logs/turn.jsonl").is_file())
            with contextlib.redirect_stdout(output := io.StringIO()):
                self.assertEqual(main(["--workspace", str(root), "--session", "chat.json", "我叫什么"]), 0)
            self.assertEqual(output.getvalue().strip(), "你叫演示。")

    def test_workspace_inspection_does_not_create_state(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            for flag in ("--show-config", "--workspace-info"):
                with self.subTest(flag=flag), contextlib.redirect_stdout(output := io.StringIO()):
                    self.assertEqual(main(["--workspace", str(root), flag]), 0)
                    values = json.loads(output.getvalue())
                    self.assertEqual(values.get("workspace", values)["root"], str(root))
                    self.assertEqual(list(root.iterdir()), [])
            missing = root / "missing"
            with contextlib.redirect_stderr(errors := io.StringIO()):
                self.assertEqual(main(["--workspace", str(missing), "--workspace-info"]), 2)
            self.assertIn("--workspace-init", errors.getvalue())
            self.assertFalse(missing.exists())

    def test_init_and_info_require_a_workspace(self) -> None:
        for option in ("--workspace-init", "--workspace-info"):
            with self.subTest(option=option), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    main([option])
            self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
