"""User-managed workspace memory, separate from conversation transcripts."""

import json
import os
import stat
from pathlib import Path

from .context import RetrievedReference
from .retrieval import lexical_terms
from .session_persistence import lock_session, save_private_json


MAX_ENTRIES = 32
MAX_BYTES = 256 * 1024
_FIELDS = {"key": 80, "value": 400, "source": 160}


def _field(value: object, field: str) -> str:
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= _FIELDS[field] or not value.strip().isprintable():
        raise ValueError(f"记忆 {field} 必须是 1 至 {_FIELDS[field]} 个可显示字符的单行文本。")
    return value.strip()


class WorkspaceMemory:
    def __init__(self, root: Path) -> None:
        self.path = root / ".harness" / "memory.json"
        if self.path.parent.is_symlink() or self.path.is_symlink():
            raise ValueError("记忆文件和 .harness 不允许是符号链接。")

    def entries(self) -> list[dict[str, str]]:
        try:
            descriptor = os.open(self.path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        except FileNotFoundError:
            return []
        with os.fdopen(descriptor, "rb") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("记忆必须保存在没有硬链接的普通文件中。")
            raw = handle.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError("记忆文件过大。")
        data = json.loads(raw.decode("utf-8"))
        if (not isinstance(data, dict) or set(data) != {"version", "entries"} or type(data["version"]) is not int
                or data["version"] != 1 or not isinstance(data["entries"], list) or len(data["entries"]) > MAX_ENTRIES):
            raise ValueError("记忆文件格式无效。")
        entries = []
        seen = set()
        for item in data["entries"]:
            if not isinstance(item, dict) or item.keys() != _FIELDS.keys():
                raise ValueError("记忆条目格式无效。")
            entry = {field: _field(item[field], field) for field in _FIELDS}
            key = entry["key"].casefold()
            if key in seen:
                raise ValueError("记忆文件中键重复。")
            seen.add(key)
            entries.append(entry)
        return entries

    def update(self, key: str, *, value: str | None = None, source: str | None = None) -> None:
        key = _field(key, "key")
        entry = None if value is None else {"key": key, "value": _field(value, "value"), "source": _field(source, "source")}
        with lock_session(self.path):
            current = self.entries()
            entries = [item for item in current if item["key"].casefold() != key.casefold()]
            if entry is not None:
                entries.append(entry)
            elif len(entries) == len(current):
                raise ValueError(f"没有键为 {key!r} 的记忆。")
            if len(entries) > MAX_ENTRIES:
                raise ValueError(f"记忆上限为 {MAX_ENTRIES} 条，请先删除不再需要的条目。")
            save_private_json(self.path, {"version": 1, "entries": entries})

    def retrieve(self, prompt: str) -> tuple[RetrievedReference, ...]:
        query = lexical_terms(prompt)
        ranked = []
        for index, item in enumerate(self.entries()):
            score = 2 * len(query & lexical_terms(item["key"])) + len(query & lexical_terms(item["value"]))
            if score:
                ranked.append((score, index, item))
        ranked.sort(reverse=True)
        return tuple(
            RetrievedReference(source=item["source"], excerpt=f'{item["key"]}：{item["value"]}', kind="memory")
            for _, _, item in ranked[:3]
        )
