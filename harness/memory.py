"""User-managed memory, separate from conversation transcripts."""

import json
import os
import stat
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from .context import RetrievedReference
from .retrieval import lexical_terms
from .session_persistence import lock_session, save_private_json


MAX_ENTRIES = 32
MAX_BYTES = 256 * 1024
MAX_TTL_DAYS = 36500
GLOBAL_MEMORY_DIR = ".cli-agent-harness"
_FIELDS = {"key": 80, "value": 400, "source": 160}
type MemoryScope = Literal["project", "global"]


@dataclass(frozen=True, slots=True)
class MemoryEntry:
    key: str
    value: str
    source: str
    scope: MemoryScope
    created_at: str | None = None
    updated_at: str | None = None
    expires_at: str | None = None
    confidence: float | None = None
    confirmed: bool = True
    local_only: bool = False

    def expired(self, now: datetime) -> bool:
        return self.expires_at is not None and _timestamp(self.expires_at) <= now


@dataclass(frozen=True, slots=True)
class MemoryMatches:
    references: tuple[RetrievedReference, ...]
    conflicts: int
    withheld: int
    local_only: bool


def _field(value: object, field: str) -> str:
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= _FIELDS[field] or not value.strip().isprintable():
        raise ValueError(f"记忆 {field} 必须是 1 至 {_FIELDS[field]} 个可显示字符的单行文本。")
    return value.strip()


def _timestamp(value: object) -> datetime:
    if not isinstance(value, str):
        raise ValueError("记忆时间戳必须是带时区的 ISO 8601 字符串。")
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError("记忆时间戳必须带时区。")
    return parsed


def _confidence(value: object) -> float | None:
    if value is None:
        return None
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("记忆置信度必须在 0 到 1 之间。")
    return float(value)


class MemoryStore:
    def __init__(self, path: Path, scope: MemoryScope) -> None:
        self.path = path
        self.scope = scope

    @classmethod
    def project(cls, root: Path) -> "MemoryStore":
        return cls(root / ".harness" / "memory.json", "project")

    @classmethod
    def global_store(cls) -> "MemoryStore":
        return cls(Path.home() / GLOBAL_MEMORY_DIR / "memory.json", "global")

    def _check_path(self) -> None:
        if self.path.parent.is_symlink() or self.path.is_symlink():
            raise ValueError("记忆文件和直属目录不允许是符号链接。")

    def entries(self) -> list[MemoryEntry]:
        self._check_path()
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
        try:
            data = json.loads(raw.decode("utf-8"))
        except RecursionError:
            raise ValueError("记忆文件嵌套过深。") from None
        if (not isinstance(data, dict) or set(data) != {"version", "entries"} or type(data["version"]) is not int
                or data["version"] not in {1, 2} or not isinstance(data["entries"], list)
                or len(data["entries"]) > MAX_ENTRIES):
            raise ValueError("记忆文件格式无效。")
        entries = [self._decode(item, version=data["version"]) for item in data["entries"]]
        if len({entry.key.casefold() for entry in entries}) != len(entries):
            raise ValueError("记忆文件中键重复。")
        return entries

    def _decode(self, item: object, *, version: int) -> MemoryEntry:
        if not isinstance(item, dict):
            raise ValueError("记忆条目格式无效。")
        if version == 1:
            if item.keys() != _FIELDS.keys():
                raise ValueError("记忆条目格式无效。")
            return MemoryEntry(*(_field(item[field], field) for field in _FIELDS), scope=self.scope)
        if (item.keys() != {field.name for field in fields(MemoryEntry)} or item["scope"] != self.scope
                or type(item["confirmed"]) is not bool or type(item["local_only"]) is not bool):
            raise ValueError("记忆条目格式或作用域无效。")
        for field in ("created_at", "updated_at", "expires_at"):
            if item[field] is not None:
                _timestamp(item[field])
        values = {field: _field(item[field], field) for field in _FIELDS}
        return MemoryEntry(**{**item, **values, "confidence": _confidence(item["confidence"])})

    def update(
        self, key: str, *, value: str | None = None, source: str | None = None,
        ttl_days: int | None = None, confidence: float | None = None, confirmed: bool = True,
        local_only: bool | None = None,
    ) -> None:
        key = _field(key, "key")
        if ttl_days is not None and (type(ttl_days) is not int or not 0 <= ttl_days <= MAX_TTL_DAYS):
            raise ValueError(f"记忆有效期必须是 0 至 {MAX_TTL_DAYS} 天。")
        self._check_path()
        with lock_session(self.path):
            current = self.entries()
            previous = next((item for item in current if item.key.casefold() == key.casefold()), None)
            entries = [item for item in current if item is not previous]
            if value is not None:
                now = datetime.now(UTC)
                timestamp = now.isoformat()
                expires = previous.expires_at if previous else None
                if ttl_days is not None:
                    expires = (now + timedelta(days=ttl_days)).isoformat() if ttl_days else None
                sensitive = previous.local_only if local_only is None and previous else bool(local_only)
                entries.append(MemoryEntry(
                    key, _field(value, "value"), _field(source, "source"), self.scope,
                    created_at=previous.created_at if previous else timestamp, updated_at=timestamp,
                    expires_at=expires, confidence=_confidence(confidence), confirmed=confirmed, local_only=sensitive,
                ))
            elif previous is None:
                raise ValueError(f"没有键为 {key!r} 的记忆。")
            if len(entries) > MAX_ENTRIES:
                raise ValueError(f"每个作用域的记忆上限为 {MAX_ENTRIES} 条，请先删除不再需要的条目。")
            save_private_json(self.path, {"version": 2, "entries": [asdict(item) for item in entries]})


def retrieve_memory(
    prompt: str, project: MemoryStore, global_store: MemoryStore | None, *, allow_local: bool,
) -> MemoryMatches:
    query = lexical_terms(prompt)
    now = datetime.now(UTC)
    ranked = []
    project_keys = set()
    conflicts = withheld = 0
    stores = (project,) if global_store is None else (project, global_store)
    for store in stores:
        for index, entry in enumerate(store.entries()):
            if not entry.confirmed or entry.expired(now):
                continue
            key = entry.key.casefold()
            if entry.scope == "project":
                project_keys.add(key)
            # For withheld entries, avoid reporting relevance based on private values.
            private = entry.local_only and not allow_local
            score = 2 * len(query & lexical_terms(entry.key))
            if not private:
                score += len(query & lexical_terms(entry.value))
            if not score:
                continue
            if private:
                withheld += 1
            elif entry.scope == "global" and key in project_keys:
                conflicts += 1
            else:
                ranked.append((score, entry.scope == "project", index, entry))
    ranked.sort(reverse=True)
    selected = [entry for _, _, _, entry in ranked[:3]]
    references = tuple(RetrievedReference(
        source=f"{entry.scope}: {entry.source}", excerpt=f"{entry.key}：{entry.value}", kind="memory",
    ) for entry in selected)
    return MemoryMatches(references, conflicts, withheld, any(entry.local_only for entry in selected))
