"""Bounded text-file tools rooted at an explicitly enabled workspace."""

import os
import stat
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from .memory import GLOBAL_MEMORY_DIR
from .session import JSONValue
from .tools import PreparedTool, PrepareTool, ToolDefinition, ToolHandler, ToolRegistry
from .workspace import Workspace


MAX_FILE_BYTES = 256 * 1024
READ_CHARS = 1200
LIST_PAGE_SIZE = 20
LIST_ENTRIES = 512
SEARCH_ENTRIES = 300
SEARCH_FILES = 32
SEARCH_DEPTH = 12
SEARCH_MATCHES = 8
MAX_NAME_BYTES = 255
MAX_RELATIVE_BYTES = 1024
MAX_PATH_PARTS = 32
MAX_INPUT_BYTES = 4096
_TEMP_PREFIX = ".harness-write-"
_PREVIEW_CHARS = 4_000
_EDIT_CONFLICT = "文件在预览或审批期间发生变化，请重新读取后再编辑。"


class _DirectoryChanged(ValueError):
    """Do not return partial search results from a directory that has moved."""


@dataclass(frozen=True, slots=True)
class _FileSnapshot:
    text: str
    info: os.stat_result

    @property
    def digest(self) -> bytes:
        return sha256(self.text.encode("utf-8")).digest()


class WorkspaceFiles:
    def __init__(self, workspace: Workspace) -> None:
        if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
            raise OSError("文件工具需要支持目录文件描述符和 O_NOFOLLOW 的系统（例如 macOS 或 Linux）。")
        self.root = workspace.root
        if _utf8_size(str(self.root)) is None:
            raise ValueError("工作区路径必须是有效的 UTF-8。")
        self.directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        with self._open_root() as descriptor:
            self.root_identity = _identity(os.fstat(descriptor))
        self.protected = [(".harness",)]
        global_memory = Path.home().resolve() / GLOBAL_MEMORY_DIR
        if self.root.is_relative_to(global_memory):
            raise ValueError("全局记忆目录不能作为文件工具的工作区。")
        for directory in (workspace.session_dir, workspace.run_log_dir, global_memory):
            if not directory.is_relative_to(self.root):
                continue
            parts = directory.relative_to(self.root).parts
            if parts:
                self.protected.append(tuple(part.casefold() for part in parts))

    def _allowed(self, parts: tuple[str, ...]) -> bool:
        folded = tuple(part.casefold() for part in parts)
        if ".git" in folded or any(part.startswith(_TEMP_PREFIX) for part in folded):
            return False
        return not any(folded[:len(prefix)] == prefix for prefix in self.protected)

    def _path(self, raw: str, *, directory: bool = False) -> tuple[str, ...]:
        if len(raw) > MAX_INPUT_BYTES:
            raise ValueError("输入路径不能超过 4096 字节。")
        size = _utf8_size(raw)
        if not raw.strip() or "\0" in raw or size is None:
            raise ValueError("路径必须是非空的 UTF-8 字符串，且不能含空字符。")
        if size > MAX_INPUT_BYTES:
            raise ValueError("输入路径不能超过 4096 字节。")
        path = Path(raw)
        if path.is_absolute():
            if not path.is_relative_to(self.root):
                raise ValueError("路径必须位于工作区内。")
            path = path.relative_to(self.root)
        parts = path.parts
        if ".." in parts or not self._allowed(parts):
            raise ValueError("路径不可用。请选择工作区中的普通文件或目录。")
        if not _bounded_parts(parts):
            raise ValueError("路径最多 32 层、相对路径最多 1024 字节，单个名称最多 255 字节。")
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
            with _walk_directories(os.dup(root), parts, self.directory_flags, device=self.root_identity[0]) as descriptor:
                yield descriptor

    def _verify_directory(self, parts: tuple[str, ...], descriptor: int) -> None:
        try:
            with self._directory(parts) as current:
                same = _identity(os.fstat(current)) == _identity(os.fstat(descriptor))
        except (OSError, ValueError) as exc:
            raise _DirectoryChanged("工作区根目录或目标目录已变更或无法重新验证，请重新确认路径。") from exc
        if not same:
            raise _DirectoryChanged("目标目录已变更，请重新确认路径。")

    def _location(self, parts: tuple[str, ...]) -> dict[str, str]:
        return {"path": _display(parts), "absolute_path": str(self.root.joinpath(*parts))}

    def list_dir(self, args: dict[str, JSONValue]) -> JSONValue:
        parts = self._path(args.get("path", "."), directory=True)
        offset = args.get("offset", 0)
        if offset < 0:
            raise ValueError("offset 必须大于或等于 0。")
        truncated = False
        with self._directory(parts) as descriptor:
            items = []
            with os.scandir(descriptor) as entries:
                for index, entry in enumerate(entries):
                    if index == LIST_ENTRIES:
                        truncated = True
                        break
                    relative = (*parts, entry.name)
                    if not self._allowed(relative) or not _bounded_parts(relative):
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        items.append({"name": entry.name, "type": "directory"})
                    elif entry.is_file(follow_symlinks=False):
                        items.append({"name": entry.name, "type": "file"})
            self._verify_directory(parts, descriptor)
        items.sort(key=lambda item: item["name"])
        stop = offset + LIST_PAGE_SIZE
        return {
            **self._location(parts), "entries": items[offset:stop],
            "next_offset": stop if stop < len(items) else None,
            "truncated": truncated,
        }

    def read_file(self, args: dict[str, JSONValue]) -> JSONValue:
        parts = self._path(args["path"])
        first, count = args.get("start_line", 1), args.get("max_lines", 40)
        if first < 1 or not 1 <= count <= 100:
            raise ValueError("start_line 从 1 开始，max_lines 必须在 1 到 100 之间。")
        with self._directory(parts[:-1]) as descriptor:
            text, _ = _read_text(descriptor, parts[-1])
            self._verify_directory(parts[:-1], descriptor)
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

    def python_source(self, path: str) -> tuple[str, dict[str, str]]:
        parts = self._path(path)
        if Path(parts[-1]).suffix != ".py":
            raise ValueError("只能验证工作区内的 .py 文件。")
        return self._text_snapshot(parts)

    def text_snapshot(self, path: str) -> tuple[str, dict[str, str]]:
        return self._text_snapshot(self._path(path))

    def _text_snapshot(self, parts: tuple[str, ...]) -> tuple[str, dict[str, str]]:
        with self._directory(parts[:-1]) as descriptor:
            source, _ = _read_text(descriptor, parts[-1])
            self._verify_directory(parts[:-1], descriptor)
        return source, self._location(parts)

    def search_text(self, args: dict[str, JSONValue]) -> JSONValue:
        start = self._path(args.get("path", "."), directory=True)
        query = args["query"]
        if not 1 <= len(query) <= 120 or "\0" in query or query.splitlines() != [query] or _utf8_size(query) is None:
            raise ValueError("query 必须是 1 到 120 字符的单行文本。")
        matches = []
        visited = files = skipped = 0
        truncated = False
        exhausted = False

        def scan(descriptor: int, parts: tuple[str, ...], depth: int) -> None:
            self._verify_directory(parts, descriptor)
            scan_entries(descriptor, parts, depth)
            self._verify_directory(parts, descriptor)

        def scan_entries(descriptor: int, parts: tuple[str, ...], depth: int) -> None:
            nonlocal visited, files, skipped, truncated, exhausted
            with os.scandir(descriptor) as entries:
                for entry in entries:
                    if exhausted or visited >= SEARCH_ENTRIES or len(matches) >= SEARCH_MATCHES:
                        truncated = exhausted = True
                        return
                    visited += 1
                    relative = (*parts, entry.name)
                    if not self._allowed(relative):
                        continue
                    if not _bounded_parts(relative):
                        skipped += 1
                        continue
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if depth >= SEARCH_DEPTH:
                                truncated = True
                                continue
                            with _walk_directories(os.dup(descriptor), (entry.name,), self.directory_flags,
                                                   device=self.root_identity[0]) as child:
                                scan(child, relative, depth + 1)
                            if exhausted:
                                return
                            continue
                        if not entry.is_file(follow_symlinks=False):
                            continue
                        if files >= SEARCH_FILES:
                            truncated = exhausted = True
                            return
                        files += 1
                        text, _ = _read_text(descriptor, entry.name)
                        self._verify_directory(parts, descriptor)
                    except _DirectoryChanged:
                        raise
                    except (ValueError, OSError):
                        skipped += 1
                        continue
                    for line_number, line in enumerate(text.splitlines(), 1):
                        index = line.find(query)
                        if index < 0:
                            continue
                        if len(matches) >= SEARCH_MATCHES:
                            truncated = exhausted = True
                            return
                        begin = max(0, index - 20)
                        excerpt = line[begin:index + len(query) + 20]
                        matches.append({"path": _display(relative), "line": line_number, "text": excerpt})

        with self._directory(start) as descriptor:
            scan(descriptor, start, 0)
        return {
            "workspace_root": str(self.root), "matches": matches,
            "truncated": truncated, "skipped_entries": skipped,
        }

    def create_file(self, args: dict[str, JSONValue]) -> PreparedTool:
        parts = self._path(args["path"])
        text = args["content"]
        content = _encode_text(text)
        with self._directory(parts[:-1]) as descriptor:
            parent = _identity(os.fstat(descriptor))
            try:
                os.stat(parts[-1], dir_fd=descriptor, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                raise ValueError("目标文件已存在。请使用 edit_file 编辑现有文件。")
            self._verify_directory(parts[:-1], descriptor)
        return self._prepare_write(parts, parent, text, content)

    def edit_file(self, args: dict[str, JSONValue]) -> PreparedTool:
        parts = self._path(args["path"])
        old, new = args["old_text"], args["new_text"]
        if not old:
            raise ValueError("old_text 不能为空。")
        _encode_text(old)
        _encode_text(new)
        with self._directory(parts[:-1]) as descriptor:
            parent = _identity(os.fstat(descriptor))
            text, original = _read_text(descriptor, parts[-1])
            self._verify_directory(parts[:-1], descriptor)
        index = text.find(old)
        if index < 0:
            raise ValueError("文件中找不到 old_text。请先读取原文。")
        if text.find(old, index + 1) >= 0:
            raise ValueError("old_text 在文件中匹配多处，请提供更长的原文片段。")
        if old == new:
            raise ValueError("替换内容与原文相同，文件无需修改。")
        updated = text[:index] + new + text[index + len(old):]
        return self._prepare_write(parts, parent, updated, _encode_text(updated), _FileSnapshot(text, original))

    def _prepare_write(
        self, parts: tuple[str, ...], parent: tuple[int, int], text: str, content: bytes,
        original: _FileSnapshot | None = None,
    ) -> PreparedTool:
        location = self._location(parts)
        preview, summary = _write_preview(location["absolute_path"], text, original)
        original_digest = original.digest if original is not None else None

        def apply() -> JSONValue:
            with self._directory(parts[:-1]) as descriptor:
                if _identity(os.fstat(descriptor)) != parent:
                    raise ValueError("目标父目录在审批期间发生变化，请重新确认路径。")
                if original is not None:
                    try:
                        current_text, current_info = _read_text(descriptor, parts[-1])
                    except (OSError, ValueError) as exc:
                        raise ValueError(_EDIT_CONFLICT) from exc
                    current = _FileSnapshot(current_text, current_info)
                    if _revision(current.info) != _revision(original.info) or current.digest != original_digest:
                        raise ValueError(_EDIT_CONFLICT)
                _publish(
                    descriptor, parts[-1], content, original=original.info if original else None,
                    verify_parent=lambda: self._verify_directory(parts[:-1], descriptor),
                )
            operation = {"created": True} if original is None else {"replacements": 1}
            return {**location, **operation, "bytes": len(content), "diff_summary": summary}

        return PreparedTool(preview, apply, {
            **summary,
            "file_path": location["absolute_path"],
            "file_before": original_digest.hex() if original_digest is not None else None,
            "file_after": sha256(content).hexdigest(),
        })


def _terminal_text(text: str) -> str:
    return "".join(
        "\\\\" if char == "\\" else char if char.isprintable() else ascii(char)[1:-1]
        for char in text
    )


def _diff_lines(text: str) -> list[str]:
    # A CR or Unicode line separator is data here, and is escaped for the terminal.
    *lines, last = text.split("\n")
    return [line + "\n" for line in lines] + ([last] if last else [])


def _diff_range(start: int, stop: int) -> str:
    count = stop - start
    if count == 1:
        return str(start + 1)
    return f"{start + (count > 0)},{count}"


def _write_preview(
    path: str, updated: str, original: _FileSnapshot | None,
) -> tuple[str, dict[str, int | bool]]:
    before = _diff_lines(original.text) if original is not None else []
    after = _diff_lines(updated)
    # A single replacement needs at most one hunk. Finding common prefix/suffix
    # lines keeps preview generation linear even for repetitive files.
    shared = 0
    while shared < min(len(before), len(after)) and before[shared] == after[shared]:
        shared += 1
    old_stop, new_stop = len(before), len(after)
    while min(old_stop, new_stop) > shared and before[old_stop - 1] == after[new_stop - 1]:
        old_stop -= 1
        new_stop -= 1
    start = max(0, shared - 3)
    context = min(3, len(before) - old_stop)
    display = _terminal_text(path[:_PREVIEW_CHARS])
    if len(display) > 800 or len(path) > _PREVIEW_CHARS:
        display = display[:797] + "..."
    details = "新建（不覆盖已有文件）" if original is None else "编辑"
    lines = [f"{details} {display}", f"--- {'/dev/null' if original is None else display}", f"+++ {display}"]
    remaining = _PREVIEW_CHARS - sum(len(line) + 1 for line in lines)
    truncated = False
    if old_stop != shared or new_stop != shared:
        hunk = f"@@ -{_diff_range(start, old_stop + context)} +{_diff_range(start, new_stop + context)} @@"
        lines.append(hunk)
        remaining -= len(hunk) + 1
        for marker, group in ((" ", before[start:shared]), ("-", before[shared:old_stop]),
                              ("+", after[shared:new_stop]), (" ", before[old_stop:old_stop + context])):
            for line in group:
                body = line.removesuffix("\n")
                shown = marker + _terminal_text(body[:max(0, remaining)])
                if not line.endswith("\n") and len(body) <= remaining:
                    shown += "\n\\ No newline at end of file"
                if len(shown) + 1 > remaining or len(body) > remaining:
                    if remaining > 5:
                        lines.append(shown[:remaining - 5] + " …")
                    truncated = True
                    break
                lines.append(shown)
                remaining -= len(shown) + 1
            if truncated:
                break
    added, removed = new_stop - shared, old_stop - shared
    lines.append(f"差异统计 +{added} / -{removed} 行")
    if truncated:
        lines.append("预览已截断。批准将应用完整变更，包括未显示的内容。")
    return "\n".join(lines), {"added_lines": added, "removed_lines": removed, "preview_truncated": truncated}


@contextmanager
def _walk_directories(
    descriptor: int, parts: list[str] | tuple[str, ...], flags: int, *, device: int | None = None,
) -> Iterator[int]:
    """Walk from an owned directory descriptor without following symlinks."""
    try:
        for part in parts:
            child = os.open(part, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
            if device is not None and os.fstat(descriptor).st_dev != device:
                raise ValueError("文件工具不能跨入工作区内挂载的其他文件系统。")
        yield descriptor
    finally:
        os.close(descriptor)


def _identity(info: os.stat_result) -> tuple[int, int]:
    return info.st_dev, info.st_ino


def _display(parts: tuple[str, ...]) -> str:
    return Path(*parts).as_posix()


def _utf8_size(text: str) -> int | None:
    try:
        return len(text.encode("utf-8"))
    except UnicodeEncodeError:
        return None


def _bounded_parts(parts: tuple[str, ...]) -> bool:
    if len(parts) > MAX_PATH_PARTS:
        return False
    size = max(0, len(parts) - 1)  # Separators in the relative path.
    for part in parts:
        length = _utf8_size(part)
        if length is None or length > MAX_NAME_BYTES:
            return False
        size += length
    return size <= MAX_RELATIVE_BYTES


def _read_text(descriptor: int, filename: str) -> tuple[str, os.stat_result]:
    # Reject special files before opening them. Recheck the opened descriptor
    # as the entry may have changed between the two operations.
    before = os.stat(filename, dir_fd=descriptor, follow_symlinks=False)
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
        raise ValueError("仅支持无硬链接的普通文件，不跟随符号链接。")
    if before.st_dev != os.fstat(descriptor).st_dev:
        raise ValueError("文件工具不能访问挂载自其他文件系统的文件。")
    if before.st_size > MAX_FILE_BYTES:
        raise ValueError("文件超过 256 KiB。")
    source = os.open(filename, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=descriptor)
    try:
        info = os.fstat(source)
        if _revision(info) != _revision(before):
            raise ValueError("文件在打开期间发生变化，请重试。")
        with open(source, "rb", closefd=False) as handle:
            raw = handle.read(MAX_FILE_BYTES + 1)
        try:
            current = os.stat(filename, dir_fd=descriptor, follow_symlinks=False)
        except FileNotFoundError as exc:
            raise ValueError("文件在读取期间发生变化，请重试。") from exc
        if _revision(os.fstat(source)) != _revision(info) or _revision(current) != _revision(info):
            raise ValueError("文件在读取期间发生变化，请重试。")
        if len(raw) > MAX_FILE_BYTES:
            raise ValueError("文件超过 256 KiB。")
        if b"\0" in raw:
            raise ValueError("仅支持 UTF-8 文本文件。")
    finally:
        os.close(source)
    try:
        return raw.decode("utf-8"), info
    except UnicodeDecodeError as exc:
        raise ValueError("仅支持 UTF-8 文本文件。") from exc


def _encode_text(text: str) -> bytes:
    if len(text) <= MAX_FILE_BYTES and "\0" not in text:
        try:
            raw = text.encode("utf-8")
        except UnicodeEncodeError:
            pass
        else:
            if len(raw) <= MAX_FILE_BYTES:
                return raw
    raise ValueError("写入内容必须是最多 256 KiB 的 UTF-8 文本，且不能含空字符。")


def _publish(
    descriptor: int, filename: str, content: bytes, *,
    original: os.stat_result | None = None, verify_parent: Callable[[], None],
) -> None:
    verify_parent()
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
            verify_parent()
            try:
                os.link(temporary, filename, src_dir_fd=descriptor, dst_dir_fd=descriptor, follow_symlinks=False)
            except FileExistsError as exc:
                raise ValueError("目标文件已存在。请使用 edit_file 编辑现有文件。") from exc
        else:
            try:
                current = os.stat(filename, dir_fd=descriptor, follow_symlinks=False)
            except FileNotFoundError as exc:
                raise ValueError(_EDIT_CONFLICT) from exc
            if _revision(current) != _revision(original):
                raise ValueError(_EDIT_CONFLICT)
            verify_parent()
            os.replace(temporary, filename, src_dir_fd=descriptor, dst_dir_fd=descriptor)
            temporary = None
    finally:
        if temporary is not None:
            os.unlink(temporary, dir_fd=descriptor)


def _revision(info: os.stat_result) -> tuple[int, ...]:
    # Reading may itself change atime, so compare identity and modification metadata only.
    return (*_identity(info), info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_nlink, info.st_mode)


def register_file_tools(registry: ToolRegistry, workspace: Workspace) -> None:
    files = WorkspaceFiles(workspace)
    path = {"type": "string", "description": "工作区内的路径，优先使用相对路径。"}

    def add(handler: ToolHandler | PrepareTool, description: str, properties: dict[str, JSONValue], required: list[str],
            *, write: bool = False) -> None:
        definition = ToolDefinition(handler.__name__, description, {
            "type": "object", "properties": {"path": path, **properties},
            "required": required, "additionalProperties": False,
        })
        if write:
            registry.register(definition, prepare=handler, effect="workspace_write")
        else:
            registry.register(definition, handler, effect="none")

    add(files.list_dir, "分页列出工作区目录（默认根目录）。truncated 表示扫描上限内的列表不完整。", {
        "offset": {"type": "integer", "description": "从 0 开始。下一页请使用 next_offset。"},
    }, [])
    add(files.search_text, "在工作区按区分大小写的字面文本搜索（默认根目录），返回路径与行号。truncated 或 skipped_entries 表示结果可能不全。", {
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
