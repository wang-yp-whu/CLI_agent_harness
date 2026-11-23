"""Bounded text-file tools rooted at an explicitly enabled workspace."""

import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from .session import JSONValue
from .tools import ToolDefinition, ToolHandler, ToolRegistry
from .workspace import Workspace


MAX_FILE_BYTES = 256 * 1024
READ_CHARS = 1200
LIST_PAGE_SIZE = 20
SEARCH_ENTRIES = 300
SEARCH_DEPTH = 12
SEARCH_MATCHES = 8
_TEMP_PREFIX = ".harness-write-"


class WorkspaceFiles:
    def __init__(self, workspace: Workspace) -> None:
        if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
            raise OSError("文件工具需要支持目录文件描述符和 O_NOFOLLOW 的系统（例如 macOS 或 Linux）。")
        self.root = workspace.root
        self.directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        with self._open_root() as descriptor:
            self.root_identity = _identity(os.fstat(descriptor))
        self.protected = [(".harness",)]
        for directory in (workspace.session_dir, workspace.run_log_dir):
            parts = directory.relative_to(self.root).parts
            if parts:
                self.protected.append(tuple(part.casefold() for part in parts))

    def _allowed(self, parts: tuple[str, ...]) -> bool:
        folded = tuple(part.casefold() for part in parts)
        if ".git" in folded or any(part.startswith(_TEMP_PREFIX) for part in folded):
            return False
        return not any(folded[:len(prefix)] == prefix for prefix in self.protected)

    def _path(self, raw: str, *, directory: bool = False) -> tuple[str, ...]:
        if not raw.strip() or "\0" in raw or not _utf8_name(raw):
            raise ValueError("路径必须是非空字符串。")
        path = Path(raw)
        if path.is_absolute():
            if not path.is_relative_to(self.root):
                raise ValueError("路径必须位于工作区内。")
            path = path.relative_to(self.root)
        parts = path.parts
        if ".." in parts or not self._allowed(parts):
            raise ValueError("路径不可用。请选择工作区中的普通文件或目录。")
        if not parts and not directory:
            raise ValueError("请指定文件路径。")
        return parts

    @contextmanager
    def _open_root(self) -> Iterator[int]:
        # Walk the canonical path too, so a replaced ancestor cannot redirect the root.
        anchor, *parts = self.root.parts
        with _walk_directories(os.open(anchor, self.directory_flags), parts, self.directory_flags) as descriptor:
            yield descriptor

    @contextmanager
    def _directory(self, parts: tuple[str, ...]) -> Iterator[int]:
        with self._open_root() as root:
            if _identity(os.fstat(root)) != self.root_identity:
                raise ValueError("工作区根目录已变更，请重新启动 CLI 确认工作区。")
            with _walk_directories(os.dup(root), parts, self.directory_flags) as descriptor:
                yield descriptor

    def _location(self, parts: tuple[str, ...]) -> dict[str, str]:
        return {"path": _display(parts), "absolute_path": str(self.root.joinpath(*parts))}

    def list_dir(self, args: dict[str, JSONValue]) -> JSONValue:
        parts = self._path(args.get("path", "."), directory=True)
        offset = args.get("offset", 0)
        if offset < 0:
            raise ValueError("offset 必须大于或等于 0。")
        with self._directory(parts) as descriptor, os.scandir(descriptor) as entries:
            items = []
            for entry in entries:
                if not self._allowed((*parts, entry.name)) or not _utf8_name(entry.name):
                    continue
                if entry.is_dir(follow_symlinks=False):
                    items.append({"name": entry.name, "type": "directory"})
                elif entry.is_file(follow_symlinks=False):
                    items.append({"name": entry.name, "type": "file"})
        items.sort(key=lambda item: item["name"])
        stop = offset + LIST_PAGE_SIZE
        return {
            **self._location(parts), "entries": items[offset:stop],
            "next_offset": stop if stop < len(items) else None,
        }

    def read_file(self, args: dict[str, JSONValue]) -> JSONValue:
        parts = self._path(args["path"])
        first, count = args.get("start_line", 1), args.get("max_lines", 40)
        if first < 1 or not 1 <= count <= 100:
            raise ValueError("start_line 从 1 开始，max_lines 必须在 1 到 100 之间。")
        with self._directory(parts[:-1]) as descriptor:
            text, _ = _read_text(descriptor, parts[-1])
        lines = text.splitlines(keepends=True)
        visited, remaining = 0, READ_CHARS
        output = []
        clipped_line = False
        for line in lines[first - 1:first - 1 + count]:
            if len(line) > remaining and output:
                break
            output.append(line[:remaining])
            visited += 1
            remaining -= len(output[-1])
            clipped_line = len(output[-1]) < len(line)
            if remaining == 0:
                break
        return {
            **self._location(parts), "start_line": first, "content": "".join(output),
            "next_line": first + visited if first + visited <= len(lines) else None,
            "line_truncated": clipped_line,
        }

    def python_source(self, path: str) -> str:
        parts = self._path(path)
        if Path(parts[-1]).suffix != ".py":
            raise ValueError("只能验证工作区内的 .py 文件。")
        with self._directory(parts[:-1]) as descriptor:
            source, _ = _read_text(descriptor, parts[-1])
        return source

    def search_text(self, args: dict[str, JSONValue]) -> JSONValue:
        start = self._path(args.get("path", "."), directory=True)
        query = args["query"]
        if not 1 <= len(query) <= 120 or query.splitlines() != [query]:
            raise ValueError("query 必须是 1 到 120 字符的单行文本。")
        matches = []
        visited = 0
        truncated = False

        def scan(descriptor: int, parts: tuple[str, ...], depth: int) -> None:
            nonlocal visited, truncated
            with os.scandir(descriptor) as entries:
                for entry in entries:
                    if visited >= SEARCH_ENTRIES or len(matches) >= SEARCH_MATCHES:
                        truncated = True
                        return
                    visited += 1
                    relative = (*parts, entry.name)
                    if not self._allowed(relative) or not _utf8_name(entry.name):
                        continue
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if depth >= SEARCH_DEPTH:
                                truncated = True
                                continue
                            child = os.open(entry.name, self.directory_flags, dir_fd=descriptor)
                            try:
                                scan(child, relative, depth + 1)
                            finally:
                                os.close(child)
                            continue
                        if not entry.is_file(follow_symlinks=False):
                            continue
                        text, _ = _read_text(descriptor, entry.name)
                    except (ValueError, OSError):
                        continue
                    for line_number, line in enumerate(text.splitlines(), 1):
                        index = line.find(query)
                        if index < 0:
                            continue
                        if len(matches) >= SEARCH_MATCHES:
                            truncated = True
                            return
                        begin = max(0, index - 20)
                        excerpt = line[begin:index + len(query) + 20]
                        matches.append({"path": _display(relative), "line": line_number, "text": excerpt})

        with self._directory(start) as descriptor:
            scan(descriptor, start, 0)
        return {"workspace_root": str(self.root), "matches": matches, "truncated": truncated}

    def create_file(self, args: dict[str, JSONValue]) -> JSONValue:
        parts = self._path(args["path"])
        content = _encode_text(args["content"])
        with self._directory(parts[:-1]) as descriptor:
            _publish(descriptor, parts[-1], content)
        return {**self._location(parts), "created": True, "bytes": len(content)}

    def edit_file(self, args: dict[str, JSONValue]) -> JSONValue:
        parts = self._path(args["path"])
        old, new = args["old_text"], args["new_text"]
        if not old:
            raise ValueError("old_text 不能为空。")
        with self._directory(parts[:-1]) as descriptor:
            text, original = _read_text(descriptor, parts[-1])
            index = text.find(old)
            if index < 0:
                raise ValueError("文件中找不到 old_text。请先读取原文。")
            if text.find(old, index + 1) >= 0:
                raise ValueError("old_text 在文件中匹配多处，请提供更长的原文片段。")
            content = _encode_text(text[:index] + new + text[index + len(old):])
            _publish(descriptor, parts[-1], content, original=original)
        return {**self._location(parts), "replacements": 1, "bytes": len(content)}


@contextmanager
def _walk_directories(descriptor: int, parts: list[str] | tuple[str, ...], flags: int) -> Iterator[int]:
    """Walk from an owned directory descriptor without following symlinks."""
    try:
        for part in parts:
            child = os.open(part, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        yield descriptor
    finally:
        os.close(descriptor)


def _identity(info: os.stat_result) -> tuple[int, int]:
    return info.st_dev, info.st_ino


def _display(parts: tuple[str, ...]) -> str:
    return Path(*parts).as_posix()


def _utf8_name(name: str) -> bool:
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _read_text(descriptor: int, filename: str) -> tuple[str, os.stat_result]:
    source = os.open(filename, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=descriptor)
    try:
        info = os.fstat(source)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("仅支持无硬链接的普通文件。")
        if info.st_size > MAX_FILE_BYTES:
            raise ValueError("文件超过 256 KiB。")
        with open(source, "rb", closefd=False) as handle:
            raw = handle.read(MAX_FILE_BYTES + 1)
        if len(raw) > MAX_FILE_BYTES:
            raise ValueError("文件超过 256 KiB。")
        if b"\0" in raw:
            raise ValueError("仅支持 UTF-8 文本文件。")
    finally:
        os.close(source)
    return raw.decode("utf-8"), info


def _encode_text(text: str) -> bytes:
    raw = text.encode("utf-8")
    if b"\0" in raw or len(raw) > MAX_FILE_BYTES:
        raise ValueError("写入内容必须是最多 256 KiB 的 UTF-8 文本。")
    return raw


def _publish(descriptor: int, filename: str, content: bytes, *, original: os.stat_result | None = None) -> None:
    temporary = _TEMP_PREFIX + uuid4().hex
    target = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=descriptor)
    try:
        with os.fdopen(target, "wb") as handle:
            handle.write(content)
            if original is not None:
                os.fchmod(handle.fileno(), original.st_mode & 0o777)
            handle.flush()
            os.fsync(handle.fileno())
        if original is None:
            try:
                os.link(temporary, filename, src_dir_fd=descriptor, dst_dir_fd=descriptor, follow_symlinks=False)
            except FileExistsError as exc:
                raise ValueError("目标文件已存在。请使用 edit_file 编辑现有文件。") from exc
        else:
            current = os.stat(filename, dir_fd=descriptor, follow_symlinks=False)
            if _revision(current) != _revision(original):
                raise ValueError("文件在编辑期间发生变化，请重新读取后再编辑。")
            os.replace(temporary, filename, src_dir_fd=descriptor, dst_dir_fd=descriptor)
            temporary = None
    finally:
        if temporary is not None:
            os.unlink(temporary, dir_fd=descriptor)


def _revision(info: os.stat_result) -> tuple[int, int, int, int, int, int]:
    # Reading may itself change atime, so compare identity and modification metadata only.
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_nlink)


def register_file_tools(registry: ToolRegistry, workspace: Workspace) -> None:
    files = WorkspaceFiles(workspace)
    path = {"type": "string", "description": "工作区内的路径，优先使用相对路径。"}

    def add(handler: ToolHandler, description: str, properties: dict[str, JSONValue], required: list[str],
            *, write: bool = False) -> None:
        registry.register(ToolDefinition(handler.__name__, description, {
            "type": "object", "properties": {"path": path, **properties},
            "required": required, "additionalProperties": False,
        }), handler, requires_approval=write)

    add(files.list_dir, "列出工作区一个目录中的文件与子目录。默认列出工作区根目录。", {
        "offset": {"type": "integer", "description": "从 0 开始。更多结果请传入 next_offset。"},
    }, [])
    add(files.search_text, "递归搜索工作区目录内的 UTF-8 文本，按区分大小写的字面文字匹配，返回路径与行号。默认搜索根目录。", {
        "query": {"type": "string", "description": "要搜索的单行字面文本。"},
    }, ["query"])
    add(files.read_file, "按行读取工作区内的 UTF-8 文本文件。", {
        "start_line": {"type": "integer", "description": "起始行号，从 1 开始。默认 1。"},
        "max_lines": {"type": "integer", "description": "最多读取的行数，1 到 100。默认 40。"},
    }, ["path"])
    add(files.create_file, "创建工作区内的新 UTF-8 文本文件。需要已有父目录。目标已存在时返回错误。需要用户审批。", {
        "content": {"type": "string", "description": "写入文件的完整文本。"},
    }, ["path", "content"], write=True)
    add(files.edit_file, "用新文本替换工作区内 UTF-8 文件中唯一匹配的一段原文。先读取文件再编辑。需要用户审批。", {
        "old_text": {"type": "string", "description": "要精确匹配的原文，含空格和换行。"},
        "new_text": {"type": "string", "description": "替换后的文本。"},
    }, ["path", "old_text", "new_text"], write=True)
