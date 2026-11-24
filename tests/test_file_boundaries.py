"""Offline checks for the built-in workspace file tools and their scan budgets."""

import errno
import json
import os
import stat
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from harness import file_tools
from harness.cli import main
from harness.session import ToolCall
from harness.tools import ToolRegistry
from harness.workspace import Workspace


class FileBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.fixture = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.root = self.fixture / "workspace"
        self.root.mkdir()
        self.sibling = self.fixture / "sibling"
        self.sibling.mkdir()
        self.marker = self.sibling / "marker.txt"
        self.marker.write_text("private-marker\n")
        self.registry = ToolRegistry()
        file_tools.register_file_tools(self.registry, Workspace.open(str(self.root)))
        self.approve = Mock(return_value=True)

    def dispatch(self, name, path=".", **kwargs):
        return self.registry.dispatch(ToolCall("boundary", name, {"path": str(path), **kwargs}), approve=self.approve)

    def reject(self, name, path=".", reason=None, **kwargs):
        execution = self.dispatch(name, path, **kwargs)
        self.assertEqual(execution.status, "error")
        self.assertEqual(execution.result.tool_call_id, "boundary")
        self.assertTrue(execution.result.is_error)
        self.assertNotIn("private-marker", execution.result.content)
        if reason is not None:
            self.assertIn(reason, execution.result.content)

    def ok(self, name, path=".", **kwargs):
        execution = self.dispatch(name, path, **kwargs)
        self.assertEqual(execution.status, "ok", execution.result.content)
        return json.loads(execution.result.content)

    def test_all_tools_reject_parent_and_outside_absolute_paths(self):
        for base in ("../sibling", self.sibling, self.root / ".." / "sibling"):
            for name, path, args in (
                ("list_dir", base, {}), ("search_text", base, {"query": "private"}),
                ("read_file", f"{base}/marker.txt", {}),
                ("create_file", f"{base}/new.txt", {"content": "new"}),
                ("edit_file", f"{base}/marker.txt", {"old_text": "private", "new_text": "changed"}),
            ):
                with self.subTest(name=name, path=path):
                    self.reject(name, path, reason="工作区", **args)
        self.approve.assert_not_called()
        self.assertEqual(list(self.sibling.iterdir()), [self.marker])
        self.assertEqual(self.marker.read_text(), "private-marker\n")
        local = self.root / "local.txt"
        local.write_text("inside\n")
        self.assertEqual(self.ok("read_file", local)["absolute_path"], str(local))
        self.assertEqual(self.ok("list_dir", self.root)["path"], ".")

    def test_symlinks_are_not_traversed_or_modified(self):
        (self.root / "alias").symlink_to(self.sibling, target_is_directory=True)
        (self.root / "note.txt").symlink_to(self.marker)
        self.reject("read_file", "note.txt", reason="符号链接")
        self.reject("edit_file", "note.txt", old_text="private", new_text="changed")
        self.reject("create_file", "note.txt", content="new")
        self.reject("list_dir", "alias")
        self.reject("search_text", "alias", query="private")
        self.reject("read_file", "alias/marker.txt")
        self.reject("create_file", "alias/new.txt", content="new")
        self.assertEqual(self.ok("list_dir")["entries"], [])
        self.assertEqual(self.ok("search_text", query="private")["matches"], [])
        self.approve.assert_not_called()
        self.assertEqual(list(self.sibling.iterdir()), [self.marker])
        self.assertEqual(self.marker.read_text(), "private-marker\n")

    def test_protected_directories_include_custom_session_and_log_paths(self):
        config = self.root / ".harness"
        config.mkdir()
        (config / "workspace.json").write_text(json.dumps({"session_dir": "state/sessions", "run_log_dir": "logs"}))
        self.registry = ToolRegistry()
        file_tools.register_file_tools(self.registry, Workspace.open(str(self.root)))
        for directory in (".GIT", ".harness", "state/sessions", "logs", ".harness-write-old"):
            hidden = self.root / directory
            hidden.mkdir(parents=True, exist_ok=True)
            (hidden / "hidden.txt").write_text("private-marker")
            self.reject("read_file", f"{directory}/hidden.txt")
            self.reject("create_file", f"{directory}/new.txt", content="new")
        self.assertEqual(self.ok("list_dir")["entries"], [{"name": "state", "type": "directory"}])
        self.assertEqual(self.ok("list_dir", "state")["entries"], [])
        self.assertEqual(self.ok("search_text", query="private")["matches"], [])
        self.approve.assert_not_called()

    def test_hard_links_and_special_files_are_rejected_before_opening(self):
        link, fifo = self.root / "linked.txt", self.root / "pipe"
        os.link(self.marker, link)
        os.mkfifo(fifo)
        actual_open = os.open

        def check_open(path, *args, **kwargs):
            self.assertNotIn(path, (link.name, fifo.name, "device"))
            return actual_open(path, *args, **kwargs)

        actual_stat = os.stat

        def fake_device(path, *args, **kwargs):
            if path == "device":
                return SimpleNamespace(st_mode=stat.S_IFCHR, st_nlink=1)
            return actual_stat(path, *args, **kwargs)

        with patch("harness.file_tools.os.open", side_effect=check_open), \
                patch("harness.file_tools.os.stat", side_effect=fake_device):
            for path in (link.name, fifo.name, "device"):
                self.reject("read_file", path, reason="普通文件")
                self.reject("edit_file", path, reason="普通文件", old_text="private", new_text="changed")
        self.approve.assert_not_called()
        self.assertEqual(self.marker.read_text(), "private-marker\n")

    def test_nested_filesystem_is_not_traversed(self):
        folder = self.root / "mount"
        folder.mkdir()
        (folder / "note.txt").write_text("private-marker")
        inode = folder.stat().st_ino
        real_fstat = os.fstat

        def different_device(fd):
            info = real_fstat(fd)
            return SimpleNamespace(st_dev=info.st_dev + 1) if info.st_ino == inode else info

        with patch("harness.file_tools.os.fstat", side_effect=different_device):
            self.reject("read_file", "mount/note.txt", reason="其他文件系统")
            self.reject("create_file", "mount/new.txt", reason="其他文件系统", content="new")
            found = self.ok("search_text", query="private")
        self.assertEqual((found["matches"], found["skipped_entries"]), ([], 1))
        self.approve.assert_not_called()

    def test_binary_invalid_text_and_large_files_return_bounded_results(self):
        (self.root / "invalid.txt").write_bytes(b"\xff\xfeprivate-marker")
        (self.root / "binary.txt").write_bytes(b"private-marker\0")
        (self.root / "large.txt").write_bytes(b"a" * (file_tools.MAX_FILE_BYTES + 1))
        for path, reason in (("invalid.txt", "UTF-8"), ("binary.txt", "UTF-8"), ("large.txt", "256 KiB")):
            self.reject("read_file", path, reason=reason)
        self.reject("create_file", "new.txt", reason="256 KiB", content="中" * (file_tools.MAX_FILE_BYTES // 3 + 1))
        self.reject("create_file", "new.txt", reason="UTF-8", content="\udcff")
        self.approve.assert_not_called()
        self.assertFalse((self.root / "new.txt").exists())
        found = self.ok("search_text", query="private")
        self.assertEqual((found["matches"], found["skipped_entries"], found["truncated"]), ([], 3, False))
        (self.root / "lines.txt").write_text("a" * file_tools.READ_CHARS + "more\nnext\n")
        part = self.ok("read_file", "lines.txt")
        self.assertEqual(len(part["content"]), file_tools.READ_CHARS)
        self.assertTrue(part["line_truncated"])
        self.assertEqual(self.ok("read_file", "lines.txt", start_line=part["next_line"])["content"], "next\n")

    def test_path_limits_are_applied_before_filesystem_access(self):
        real_open = os.open
        with patch("harness.file_tools.os.open", wraps=real_open) as open_file:
            for path, reason in (("中" * 86, "255"), ("/".join(["a" * 205] * 5), "1024"),
                                 ("a/" * 32 + "z", "32"), ("/" * 4096 + "x", "4096"), ("\udcff", "UTF-8")):
                with self.subTest(reason=reason):
                    self.reject("read_file", path, reason=reason)
            open_file.assert_not_called()

    def test_directory_listing_scans_only_the_bounded_prefix_and_paginates(self):
        for index in range(40):
            (self.root / f"file-{index:02}").touch()
        pulled = []
        real_scan = os.scandir

        @contextmanager
        def count_scan(descriptor):
            with real_scan(descriptor) as entries:
                def iterator():
                    for entry in entries:
                        pulled.append(entry.name)
                        yield entry
                yield iterator()

        with patch("harness.file_tools.LIST_ENTRIES", 25), patch("harness.file_tools.os.scandir", side_effect=count_scan):
            first = self.ok("list_dir")
            self.assertEqual(len(pulled), 26)
            second = self.ok("list_dir", offset=first["next_offset"])
        self.assertTrue(first["truncated"] and second["truncated"])
        self.assertIsNone(second["next_offset"])
        listed = [entry["name"] for page in (first, second) for entry in page["entries"]]
        self.assertEqual(listed, sorted(pulled[:25]))
        self.assertFalse(self.ok("list_dir", offset=20)["truncated"])

    def test_search_limits_file_attempts_and_match_count(self):
        for index in range(5):
            (self.root / f"file-{index}").write_text("needle\n" * 10)
        with patch("harness.file_tools.SEARCH_FILES", 2), \
                patch("harness.file_tools._read_text", wraps=file_tools._read_text) as read:
            empty = self.ok("search_text", query="missing")
        self.assertEqual(read.call_count, 2)
        self.assertEqual(empty["matches"], [])
        self.assertTrue(empty["truncated"])
        found = self.ok("search_text", query="needle")
        self.assertEqual(len(found["matches"]), file_tools.SEARCH_MATCHES)
        self.assertTrue(found["truncated"])

    def test_search_counts_entries_and_limits_recursive_depth(self):
        depth = self.root.joinpath(*(["d"] * file_tools.SEARCH_DEPTH))
        depth.mkdir(parents=True)
        (depth / "accepted.txt").write_text("needle")
        (depth / "more").mkdir()
        (depth / "more" / "not-scanned.txt").write_text("needle")
        found = self.ok("search_text", query="needle")
        self.assertTrue(found["truncated"])
        self.assertEqual([entry["path"] for entry in found["matches"]], [(depth / "accepted.txt").relative_to(self.root).as_posix()])
        with patch("harness.file_tools.SEARCH_ENTRIES", 3):
            limited = self.ok("search_text", query="needle")
        self.assertTrue(limited["truncated"])
        self.assertEqual(limited["matches"], [])

    def test_replaced_root_is_rejected_even_with_same_workspace_path(self):
        (self.root / "note.txt").write_text("before")
        self.root.rename(self.fixture / "previous")
        self.root.mkdir()
        (self.root / "note.txt").write_text("private-marker")
        self.reject("list_dir", reason="根目录已变更")
        self.reject("read_file", "note.txt", reason="根目录已变更")
        self.reject("create_file", "new.txt", reason="根目录已变更", content="new")
        self.approve.assert_not_called()

    def test_changed_parent_is_rejected_before_atomic_publication(self):
        original_fsync = os.fsync
        for tool in ("create_file", "edit_file"):
            with self.subTest(tool=tool):
                parent = self.root / tool
                moved = self.fixture / f"moved-{tool}"
                parent.mkdir()
                if tool == "edit_file":
                    (parent / "note.txt").write_text("before")
                args = {"content": "new"} if tool == "create_file" else {"old_text": "before", "new_text": "new"}

                def move_before_publish(fd):
                    original_fsync(fd)
                    parent.rename(moved)
                    parent.mkdir()

                with patch("harness.file_tools.os.fsync", side_effect=move_before_publish):
                    self.reject(tool, f"{tool}/note.txt", reason="目标目录已变更", **args)
                self.assertEqual(list(parent.iterdir()), [])
                if tool == "edit_file":
                    self.assertEqual(list(moved.iterdir()), [moved / "note.txt"])
                    self.assertEqual((moved / "note.txt").read_text(), "before")
                else:
                    self.assertEqual(list(moved.iterdir()), [])
        self.assertEqual(self.approve.call_count, 2)

    def test_directory_moved_while_reading_does_not_return_partial_results(self):
        real_read = file_tools._read_text
        for tool in ("read_file", "search_text"):
            with self.subTest(tool=tool):
                folder = self.root / tool
                folder.mkdir()
                (folder / "in.txt").write_text("private-marker")

                def move_after_read(descriptor, name):
                    result = real_read(descriptor, name)
                    folder.rename(self.fixture / f"moved-{tool}")
                    return result

                with patch("harness.file_tools._read_text", side_effect=move_after_read):
                    if tool == "search_text":
                        self.reject(tool, query="private", reason="目标目录已变更")
                    else:
                        self.reject(tool, f"{tool}/in.txt", reason="目标目录已变更")

    def test_permission_and_io_errors_stay_in_the_tool_channel(self):
        (self.root / "subdir").mkdir()
        (self.root / "note.txt").write_text("needle")
        actual_open = os.open

        def fail_selected_path(path, *args, **kwargs):
            if path == "subdir":
                raise PermissionError(errno.EACCES, "test permission denied")
            if path == "note.txt":
                raise OSError(errno.EIO, "test IO error")
            return actual_open(path, *args, **kwargs)

        with patch("harness.file_tools.os.open", side_effect=fail_selected_path):
            self.reject("list_dir", "subdir", reason="permission denied")
            self.reject("read_file", "note.txt", reason="IO error")
            result = self.ok("search_text", query="needle")
            self.assertEqual((result["matches"], result["skipped_entries"]), ([], 2))
        with redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err:
            code = main(["--workspace", str(self.root), "--file-tools", "--call-tool", "read_file",
                         "--tool-args", '{"path":"../sibling/marker.txt"}'])
        self.assertEqual(code, 2)
        self.assertEqual(out.getvalue(), "")
        self.assertIn("工具错误", err.getvalue())
        self.assertNotIn("Traceback", err.getvalue())
