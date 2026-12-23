"""Markdown-First long-term memory v3 storage (MEMORY.md + topic .md files) with v1/v2 JSON migration."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import tempfile
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from ..memory import GLOBAL_MEMORY_DIR
from ..session_persistence import lock_session

MemoryScope = Literal["project", "global"]
MemoryKind = Literal["semantic", "episodic"]
MemoryStatus = Literal["active", "pending", "superseded", "archived"]

MEMORY_FORMAT_VERSION = 3
DEFAULT_MAX_ACTIVE_PROJECT = 256
DEFAULT_MAX_ACTIVE_GLOBAL = 128
MAX_FILE_BYTES = 64 * 1024
MAX_LEGACY_JSON_BYTES = 2 * 1024 * 1024
MAX_TTL_DAYS = 36500
MAX_INDEX_LINES = 150
_FIELD_LIMITS = {"key": 100, "value": 800, "source": 160}
_VALID_KINDS = frozenset({"semantic", "episodic"})
_VALID_STATUSES = frozenset({"active", "pending", "superseded", "archived"})
_SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"(?i)\b(?:api[_-]?key|secret[_-]?key|access[_-]?token)\s*[:=]\s*['\"]?[A-Za-z0-9._-]{12,}"),
)
_SLUG_RE = re.compile(r"[^a-zA-Z0-9\u3400-\u9fff_-]+")


def contains_secret(text: str) -> bool:
    """Detect common API keys or credentials that must never be persisted to memory."""
    return any(pattern.search(text) is not None for pattern in _SECRET_PATTERNS)


def _clean_text(value: object, field: str, *, allow_multiline: bool = False) -> str:
    if not isinstance(value, str):
        raise ValueError(f"记忆 {field} 必须是字符串。")
    normalized = value.strip()
    if not allow_multiline:
        normalized = " ".join(normalized.splitlines()).strip()
    else:
        normalized = "\n".join(line.rstrip() for line in normalized.splitlines()).strip()
    limit = _FIELD_LIMITS[field]
    if not 1 <= len(normalized) <= limit:
        raise ValueError(f"记忆 {field} 长度必须在 1 至 {limit} 字符之间。")
    if any(ord(ch) < 32 and ch not in ("\n", "\t") for ch in normalized):
        raise ValueError(f"记忆 {field} 包含不可显示控制字符。")
    return normalized


def _parse_ts(value: object) -> datetime:
    if not isinstance(value, str):
        raise ValueError("记忆时间戳必须是带时区的 ISO 8601 字符串。")
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError("记忆时间戳必须带时区。")
    return parsed


def _clamp_unit(value: object, name: str, default: float) -> float:
    if value is None:
        return default
    if type(value) not in (int, float) or not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"记忆 {name} 必须在 0 到 1 之间。")
    return round(float(value), 4)


def _clean_tags(tags: object) -> tuple[str, ...]:
    if tags is None:
        return ()
    if isinstance(tags, str):
        cleaned_str = tags.strip().strip("[]")
        items = [part.strip().strip("'\"") for part in cleaned_str.split(",")]
    elif isinstance(tags, (list, tuple)):
        items = [str(part).strip() for part in tags]
    else:
        raise ValueError("记忆 tags 必须是字符串数组。")
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in items:
        low = item.casefold()
        if item and len(item) <= 40 and low not in seen:
            seen.add(low)
            cleaned.append(item)
    return tuple(cleaned[:8])


def _stable_id(scope: str, key: str, created_at: str | None = None) -> str:
    seed = f"{scope}:{key.casefold()}:{created_at or 'v1'}"
    return "mem_" + hashlib.sha256(seed.encode("utf-8")).hexdigest()[:10]


def _slugify_key(key: str) -> str:
    slug = _SLUG_RE.sub("-", key.strip().lower()).strip("-_")
    return (slug[:40] or "memory").strip("-_")


def _atomic_write_private(path: Path, text: str) -> None:
    """Atomically write UTF-8 text with 0o600 permissions, rejecting symlinks."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.parent.is_symlink() or (path.exists() and path.is_symlink()):
        raise ValueError(f"记忆文件或目录不允许是符号链接：{path}")
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as handle:
            tmp_path = handle.name
            os.fchmod(handle.fileno(), 0o600)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _read_private_text(path: Path, *, max_bytes: int = MAX_FILE_BYTES) -> str:
    if path.parent.is_symlink() or path.is_symlink():
        raise ValueError(f"记忆文件不允许是符号链接：{path}")
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError(f"记忆必须保存在无硬链接的普通文件中：{path}")
        raw = handle.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError(f"记忆文件超过大小限制：{path}")
    return raw.decode("utf-8")


@dataclass(frozen=True, slots=True)
class MemoryRecord:
    """Version 3 structured long-term memory entry backed by a Markdown file."""

    id: str
    key: str
    value: str
    source: str
    scope: MemoryScope
    kind: MemoryKind = "semantic"
    status: MemoryStatus = "active"
    tags: tuple[str, ...] = ()
    importance: float = 0.7
    confidence: float = 0.85
    access_count: int = 0
    last_accessed_at: str | None = None
    created_at: str | None = None
    updated_at: str | None = None
    expires_at: str | None = None
    supersedes: str | None = None
    local_only: bool = False
    file_path: str | None = None

    @property
    def confirmed(self) -> bool:
        return self.status == "active"

    def expired(self, now: datetime) -> bool:
        return self.expires_at is not None and _parse_ts(self.expires_at) <= now

    def content_hash(self) -> str:
        raw = f"{self.kind}\0{self.key}\0{','.join(self.tags)}\0{self.value}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def embedding_text(self) -> str:
        tag_part = f" [{', '.join(self.tags)}]" if self.tags else ""
        return f"{self.key}{tag_part}: {self.value}"

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["tags"] = list(self.tags)
        data["confirmed"] = self.confirmed
        return data


def render_memory_markdown(rec: MemoryRecord) -> str:
    """Render a MemoryRecord as human-readable Markdown with YAML front-matter."""
    lines = [
        "---",
        f"id: {rec.id}",
        f"key: {rec.key}",
        f"kind: {rec.kind}",
        f"status: {rec.status}",
        f"scope: {rec.scope}",
        f"source: {rec.source}",
        f"tags: [{', '.join(rec.tags)}]",
        f"importance: {rec.importance}",
        f"confidence: {rec.confidence}",
        f"access_count: {rec.access_count}",
        f"local_only: {'true' if rec.local_only else 'false'}",
    ]
    if rec.created_at:
        lines.append(f"created_at: {rec.created_at}")
    if rec.updated_at:
        lines.append(f"updated_at: {rec.updated_at}")
    if rec.last_accessed_at:
        lines.append(f"last_accessed_at: {rec.last_accessed_at}")
    if rec.expires_at:
        lines.append(f"expires_at: {rec.expires_at}")
    if rec.supersedes:
        lines.append(f"supersedes: {rec.supersedes}")
    lines.append("---")
    lines.append("")
    lines.append(f"# {rec.key}")
    lines.append("")
    lines.append(rec.value.strip())
    lines.append("")
    return "\n".join(lines)


def parse_memory_markdown(
    path: Path,
    *,
    scope: MemoryScope,
    default_kind: MemoryKind = "semantic",
    default_status: MemoryStatus = "active",
) -> MemoryRecord:
    """Parse a Markdown memory file, gracefully accepting human-edited or minimal .md files."""
    content = _read_private_text(path)
    meta: dict[str, str] = {}
    body = content

    if content.startswith("---\n"):
        end = content.find("\n---\n", 4)
        if end < 0 and content.endswith("\n---"):
            end = len(content) - 4
        if end >= 0:
            for line in content[4:end].splitlines():
                if not line.strip() or ":" not in line:
                    continue
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
            body = content[end + 5 :] if content[end : end + 5] == "\n---\n" else ""

    # Strip optional leading `# <key>` heading to recover clean body value.
    body_lines = [ln for ln in body.strip().splitlines()]
    inferred_key = ""
    if body_lines and body_lines[0].startswith("# "):
        inferred_key = body_lines[0][2:].strip()
        body_lines = body_lines[1:]
    raw_value = "\n".join(body_lines).strip()
    if not raw_value:
        raw_value = inferred_key or path.stem

    fallback_key = inferred_key or path.stem.split("__")[0]
    key = _clean_text(meta.get("key") or fallback_key, "key")
    value = _clean_text(raw_value[: _FIELD_LIMITS["value"]], "value", allow_multiline=True)
    source = _clean_text(meta.get("source") or "manual_markdown", "source")

    kind_raw = meta.get("kind", default_kind)
    kind: MemoryKind = kind_raw if kind_raw in _VALID_KINDS else default_kind  # type: ignore[assignment]
    status_raw = meta.get("status", default_status)
    status: MemoryStatus = status_raw if status_raw in _VALID_STATUSES else default_status  # type: ignore[assignment]

    def _opt_ts(name: str) -> str | None:
        val = meta.get(name)
        if not val or val.lower() == "none":
            return None
        _parse_ts(val)
        return val

    created_at = _opt_ts("created_at")
    updated_at = _opt_ts("updated_at")
    if updated_at is None:
        mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC).isoformat(timespec="seconds")
        updated_at = mtime
    if created_at is None:
        created_at = updated_at

    rec_id = meta.get("id") or _stable_id(scope, key, created_at)
    importance = _clamp_unit(float(meta["importance"]) if "importance" in meta else None, "importance", 0.7)
    confidence = _clamp_unit(float(meta["confidence"]) if "confidence" in meta else None, "confidence", 0.85)
    access_count = max(0, int(meta.get("access_count", "0") or 0))
    local_only = meta.get("local_only", "false").lower() in {"true", "1", "yes"}
    supersedes = meta.get("supersedes") or None
    if supersedes and supersedes.lower() == "none":
        supersedes = None

    return MemoryRecord(
        id=rec_id,
        key=key,
        value=value,
        source=source,
        scope=scope,
        kind=kind,
        status=status,
        tags=_clean_tags(meta.get("tags")),
        importance=importance,
        confidence=confidence,
        access_count=access_count,
        last_accessed_at=_opt_ts("last_accessed_at"),
        created_at=created_at,
        updated_at=updated_at,
        expires_at=_opt_ts("expires_at"),
        supersedes=supersedes,
        local_only=local_only,
        file_path=str(path),
    )


def _recency_factor(record: MemoryRecord, now: datetime) -> float:
    ref_ts = record.last_accessed_at or record.updated_at or record.created_at
    if ref_ts is None:
        return 0.85
    try:
        age_days = max(0.0, (now - _parse_ts(ref_ts)).total_seconds() / 86400.0)
    except ValueError:
        return 0.85
    half_life = 90.0 if record.kind == "semantic" else 30.0
    return max(0.35, math.exp(-math.log(2.0) * age_days / half_life))


def retention_score(record: MemoryRecord, now: datetime) -> float:
    """Compute cold-eviction retention priority combining importance, recency, and hits."""
    rec = _recency_factor(record, now)
    access_boost = 1.0 + min(0.5, 0.1 * math.log1p(max(0, record.access_count)))
    return record.importance * (0.5 + 0.5 * record.confidence) * rec * access_boost


class MemoryStoreV3:
    """Markdown-First long-term memory store (MEMORY.md + semantic/episodic/pending/archive .md files).

    Backward-compatible with legacy memory.json (v1/v2/v3): if a legacy JSON file exists
    and the Markdown memory directory is empty, entries are migrated into .md files automatically.
    """

    def __init__(
        self,
        path: Path,
        scope: MemoryScope,
        *,
        max_active: int | None = None,
        archive_path: Path | None = None,
    ) -> None:
        self.scope = scope
        self.max_active = (
            max_active
            if max_active is not None
            else (DEFAULT_MAX_ACTIVE_PROJECT if scope == "project" else DEFAULT_MAX_ACTIVE_GLOBAL)
        )
        # Accept either `<dir>/memory.json` (legacy compat), `<dir>/memory/MEMORY.md`, or `<dir>/memory`.
        if path.suffix.casefold() == ".json":
            self.legacy_json_path: Path | None = path
            self.memory_dir = path.with_suffix("")
            self.path = self.memory_dir
        elif path.name == "MEMORY.md":
            self.memory_dir = path.parent
            self.legacy_json_path = self.memory_dir.parent / "memory.json"
            self.path = self.memory_dir
        else:
            self.memory_dir = path
            self.legacy_json_path = path.parent / "memory.json"
            self.path = self.memory_dir

        self.index_md_path = self.memory_dir / "MEMORY.md"
        self.semantic_dir = self.memory_dir / "semantic"
        self.episodic_dir = self.memory_dir / "episodic"
        self.pending_dir = self.memory_dir / "pending"
        self.archive_dir = self.memory_dir / "archive"
        self.lock_target = self.memory_dir / "MEMORY.md"
        # Optional JSONL audit archive kept for backward-compat inspection alongside archive/*.md
        self.archive_path = archive_path or (self.archive_dir / "archive_log.jsonl")

    @classmethod
    def project(cls, root: Path, *, max_active: int | None = None) -> "MemoryStoreV3":
        return cls(root / ".harness" / "memory.json", "project", max_active=max_active)

    @classmethod
    def global_store(cls, *, max_active: int | None = None) -> "MemoryStoreV3":
        return cls(Path.home() / GLOBAL_MEMORY_DIR / "memory.json", "global", max_active=max_active)

    def _check_root(self) -> None:
        if self.memory_dir.parent.is_symlink() or (self.memory_dir.exists() and self.memory_dir.is_symlink()):
            raise ValueError("记忆目录不允许是符号链接。")

    def _ensure_dirs(self) -> None:
        self._check_root()
        for d in (self.memory_dir, self.semantic_dir, self.episodic_dir, self.pending_dir, self.archive_dir):
            d.mkdir(parents=True, exist_ok=True)

    def _folder_for(self, kind: MemoryKind, status: MemoryStatus) -> Path:
        if status == "pending":
            return self.pending_dir
        if status in {"archived", "superseded"}:
            return self.archive_dir
        return self.episodic_dir if kind == "episodic" else self.semantic_dir

    def _file_for(self, rec: MemoryRecord) -> Path:
        folder = self._folder_for(rec.kind, rec.status)
        return folder / f"{_slugify_key(rec.key)}__{rec.id}.md"

    def _has_markdown_files(self) -> bool:
        for folder in (self.semantic_dir, self.episodic_dir, self.pending_dir, self.archive_dir):
            if folder.is_dir() and any(p.suffix == ".md" for p in folder.iterdir()):
                return True
        return False

    def _maybe_migrate_legacy_json(self) -> None:
        if self._has_markdown_files():
            return
        legacy = self.legacy_json_path
        if legacy is None or not legacy.is_file():
            return
        self._check_root()
        with lock_session(self.lock_target):
            if self._has_markdown_files() or not legacy.is_file():
                return
            raw_text = _read_private_text(legacy, max_bytes=MAX_LEGACY_JSON_BYTES)
            data = json.loads(raw_text)
            if not isinstance(data, dict) or "version" not in data or "entries" not in data:
                raise ValueError("旧版记忆 JSON 文件格式无效。")
            version = data["version"]
            if type(version) is not int or version not in {1, 2, 3} or not isinstance(data["entries"], list):
                raise ValueError("旧版记忆 JSON 版本或条目格式无效。")
            self._ensure_dirs()
            migrated = [self._decode_legacy_entry(item, version=version) for item in data["entries"]]
            for rec in migrated:
                target = self._file_for(rec)
                _atomic_write_private(target, render_memory_markdown(rec))
            self._rebuild_index_md_locked(migrated)

    def _decode_legacy_entry(self, item: object, *, version: int) -> MemoryRecord:
        if not isinstance(item, dict):
            raise ValueError("记忆条目格式无效。")
        key = _clean_text(item.get("key"), "key")
        value = _clean_text(item.get("value"), "value", allow_multiline=(version == 3))
        source = _clean_text(item.get("source"), "source")
        if version == 1:
            return MemoryRecord(id=_stable_id(self.scope, key), key=key, value=value, source=source, scope=self.scope)
        if version == 2:
            confirmed = bool(item.get("confirmed", True))
            created = item.get("created_at")
            return MemoryRecord(
                id=_stable_id(self.scope, key, created if isinstance(created, str) else None),
                key=key,
                value=value,
                source=source,
                scope=self.scope,
                kind="semantic",
                status="active" if confirmed else "pending",
                confidence=_clamp_unit(item.get("confidence"), "confidence", 0.85),
                created_at=created if isinstance(created, str) else None,
                updated_at=item.get("updated_at") if isinstance(item.get("updated_at"), str) else None,
                expires_at=item.get("expires_at") if isinstance(item.get("expires_at"), str) else None,
                local_only=bool(item.get("local_only", False)),
            )
        kind = str(item.get("kind", "semantic"))
        status = str(item.get("status", "active" if item.get("confirmed", True) else "pending"))
        if kind not in _VALID_KINDS or status not in _VALID_STATUSES:
            raise ValueError("记忆条目 kind 或 status 无效。")
        return MemoryRecord(
            id=str(item.get("id") or _stable_id(self.scope, key, str(item.get("created_at") or ""))),
            key=key,
            value=value,
            source=source,
            scope=self.scope,
            kind=kind,  # type: ignore[arg-type]
            status=status,  # type: ignore[arg-type]
            tags=_clean_tags(item.get("tags")),
            importance=_clamp_unit(item.get("importance"), "importance", 0.7),
            confidence=_clamp_unit(item.get("confidence"), "confidence", 0.85),
            access_count=max(0, int(item.get("access_count", 0))),
            last_accessed_at=item.get("last_accessed_at"),
            created_at=item.get("created_at"),
            updated_at=item.get("updated_at"),
            expires_at=item.get("expires_at"),
            supersedes=item.get("supersedes"),
            local_only=bool(item.get("local_only", False)),
        )

    def _scan_dir_records(self, *, include_archived: bool = False) -> list[MemoryRecord]:
        self._check_root()
        buckets: list[tuple[Path, MemoryKind, MemoryStatus]] = [
            (self.semantic_dir, "semantic", "active"),
            (self.episodic_dir, "episodic", "active"),
            (self.pending_dir, "semantic", "pending"),
        ]
        if include_archived:
            buckets.append((self.archive_dir, "semantic", "archived"))

        found: list[MemoryRecord] = []
        for folder, def_kind, def_status in buckets:
            if not folder.is_dir():
                continue
            for md_file in sorted(folder.iterdir(), key=lambda p: p.name):
                if md_file.suffix.casefold() != ".md" or md_file.name.startswith("."):
                    continue
                found.append(
                    parse_memory_markdown(
                        md_file, scope=self.scope, default_kind=def_kind, default_status=def_status,
                    )
                )
        return found

    def records(self, *, include_archived: bool = False) -> list[MemoryRecord]:
        self._maybe_migrate_legacy_json()
        return self._scan_dir_records(include_archived=include_archived)

    def active_records(self, *, now: datetime | None = None) -> list[MemoryRecord]:
        current = now or datetime.now(UTC)
        return [rec for rec in self.records() if rec.status == "active" and not rec.expired(current)]

    def pending_records(self) -> list[MemoryRecord]:
        return [rec for rec in self.records() if rec.status == "pending"]

    def archived_records(self) -> list[MemoryRecord]:
        return [rec for rec in self.records(include_archived=True) if rec.status in {"archived", "superseded"}]

    def render_index_markdown(self, *, allow_local: bool = True, now: datetime | None = None) -> str:
        """Render a concise Claude-Code-style MEMORY.md table of contents (<= MAX_INDEX_LINES)."""
        current = now or datetime.now(UTC)
        all_recs = self._scan_dir_records(include_archived=False)
        active_sem = [
            r for r in all_recs
            if r.status == "active" and r.kind == "semantic" and not r.expired(current)
            and (allow_local or not r.local_only)
        ]
        active_epi = [
            r for r in all_recs
            if r.status == "active" and r.kind == "episodic" and not r.expired(current)
            and (allow_local or not r.local_only)
        ]
        pending = [
            r for r in all_recs
            if r.status == "pending" and (allow_local or not r.local_only)
        ]

        active_sem.sort(key=lambda r: (-retention_score(r, current), r.key))
        active_epi.sort(key=lambda r: (-retention_score(r, current), r.key))

        lines = [
            f"# Long-Term Memory Index ({self.scope})",
            "",
            "> Source of truth: Markdown files under this directory. You may edit any `.md` file directly;",
            "> the local SQLite vector cache automatically refreshes on content hash change.",
            "",
        ]

        def _append_section(title: str, items: list[MemoryRecord], max_rows: int) -> None:
            lines.append(f"## {title} ({len(items)})")
            if not items:
                lines.append("- _(none)_")
                lines.append("")
                return
            for rec in items[:max_rows]:
                rel = Path(rec.file_path).relative_to(self.memory_dir).as_posix() if rec.file_path else self._file_for(rec).relative_to(self.memory_dir).as_posix()
                priv = " `[local-only]`" if rec.local_only else ""
                tag_str = f" `{', '.join(rec.tags)}`" if rec.tags else ""
                snippet = " ".join(rec.value.splitlines())[:110]
                lines.append(f"- [{rec.key}]({rel}){priv}{tag_str}: {snippet}")
            if len(items) > max_rows:
                lines.append(f"- _... ({len(items) - max_rows} more entries in directory)_")
            lines.append("")

        _append_section("Semantic Memory (Facts & Conventions)", active_sem, max_rows=60)
        _append_section("Episodic Memory (Lessons & Debugging)", active_epi, max_rows=45)
        _append_section("Pending Proposals (Awaiting /memory confirm)", pending, max_rows=20)
        return "\n".join(lines[:MAX_INDEX_LINES]) + "\n"

    def _rebuild_index_md_locked(self, _items: list[MemoryRecord] | None = None, *, now: datetime | None = None) -> None:
        self._ensure_dirs()
        _atomic_write_private(self.index_md_path, self.render_index_markdown(allow_local=True, now=now))

    def _append_archive_log(self, records: list[MemoryRecord]) -> None:
        if not records:
            return
        self.archive_path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW
        fd = os.open(self.archive_path, flags, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as handle:
            for rec in records:
                handle.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")

    def _write_record_locked(self, rec: MemoryRecord, *, old_file: Path | None = None) -> MemoryRecord:
        self._ensure_dirs()
        target = self._file_for(rec)
        final_rec = replace(rec, file_path=str(target))
        _atomic_write_private(target, render_memory_markdown(final_rec))
        if old_file is not None and old_file != target and old_file.exists():
            try:
                old_file.unlink()
            except OSError:
                pass
        return final_rec

    def _enforce_soft_capacity_locked(self, *, now: datetime) -> list[MemoryRecord]:
        items = self._scan_dir_records(include_archived=False)
        active = [r for r in items if r.status == "active" and not r.expired(now)]
        if len(active) <= self.max_active:
            return []
        active_sorted = sorted(active, key=lambda rec: (retention_score(rec, now), rec.updated_at or ""))
        evict_count = len(active) - self.max_active
        evicted: list[MemoryRecord] = []
        for rec in active_sorted[:evict_count]:
            old_path = Path(rec.file_path) if rec.file_path else None
            archived = replace(rec, status="archived", updated_at=now.isoformat())
            archived = self._write_record_locked(archived, old_file=old_path)
            evicted.append(archived)
        self._append_archive_log(evicted)
        return evicted

    def upsert(
        self,
        key: str,
        *,
        value: str,
        source: str = "用户显式设置",
        kind: MemoryKind = "semantic",
        status: MemoryStatus = "active",
        tags: tuple[str, ...] = (),
        importance: float | None = None,
        confidence: float | None = None,
        ttl_days: int | None = None,
        local_only: bool | None = None,
        supersedes: str | None = None,
        now: datetime | None = None,
        allow_secrets: bool = False,
    ) -> MemoryRecord:
        clean_key = _clean_text(key, "key")
        clean_val = _clean_text(value, "value", allow_multiline=True)
        clean_src = _clean_text(source, "source")
        if not allow_secrets and (contains_secret(clean_key) or contains_secret(clean_val)):
            raise ValueError("检测到疑似密钥或访问令牌，已拒绝写入长期记忆。")
        if kind not in _VALID_KINDS or status not in _VALID_STATUSES:
            raise ValueError("无效的记忆 kind 或 status。")
        if ttl_days is not None and (type(ttl_days) is not int or not 0 <= ttl_days <= MAX_TTL_DAYS):
            raise ValueError(f"记忆有效期必须是 0 至 {MAX_TTL_DAYS} 天。")

        self._maybe_migrate_legacy_json()
        current_time = now or datetime.now(UTC)
        ts = current_time.isoformat()
        self._ensure_dirs()
        with lock_session(self.lock_target):
            existing = self._scan_dir_records(include_archived=False)
            previous = next(
                (r for r in existing if r.key.casefold() == clean_key.casefold() and r.status in {"active", "pending"}),
                None,
            )
            expires = previous.expires_at if previous else None
            if ttl_days is not None:
                expires = (current_time + timedelta(days=ttl_days)).isoformat() if ttl_days else None
            sensitive = previous.local_only if local_only is None and previous else bool(local_only)
            rec_id = previous.id if previous and supersedes is None else _stable_id(self.scope, clean_key, ts)
            record = MemoryRecord(
                id=rec_id,
                key=clean_key,
                value=clean_val,
                source=clean_src,
                scope=self.scope,
                kind=kind,
                status=status,
                tags=_clean_tags(tags) or (previous.tags if previous else ()),
                importance=_clamp_unit(importance, "importance", previous.importance if previous else 0.7),
                confidence=_clamp_unit(confidence, "confidence", previous.confidence if previous else 0.85),
                access_count=previous.access_count if previous else 0,
                last_accessed_at=previous.last_accessed_at if previous else None,
                created_at=previous.created_at if previous and supersedes is None else ts,
                updated_at=ts,
                expires_at=expires,
                supersedes=supersedes or (previous.supersedes if previous else None),
                local_only=sensitive,
            )
            old_file = Path(previous.file_path) if previous and previous.file_path else None
            if previous is not None and supersedes is not None:
                # Preserve superseded old record in archive/*.md instead of deleting it!
                archived_prev = replace(previous, status="superseded", updated_at=ts)
                archived_prev = self._write_record_locked(archived_prev, old_file=old_file)
                self._append_archive_log([archived_prev])
                old_file = None

            saved = self._write_record_locked(record, old_file=old_file)
            self._enforce_soft_capacity_locked(now=current_time)
            self._rebuild_index_md_locked(now=current_time)
            return saved

    def set_status(
        self,
        identifier: str,
        *,
        status: MemoryStatus,
        now: datetime | None = None,
    ) -> MemoryRecord:
        self._maybe_migrate_legacy_json()
        current_time = now or datetime.now(UTC)
        ts = current_time.isoformat()
        self._ensure_dirs()
        with lock_session(self.lock_target):
            existing = self._scan_dir_records(include_archived=False)
            target = next(
                (r for r in existing if r.id == identifier or r.key.casefold() == identifier.casefold()),
                None,
            )
            if target is None:
                raise ValueError(f"找不到记忆：{identifier!r}。")
            old_file = Path(target.file_path) if target.file_path else None
            updated = replace(target, status=status, updated_at=ts)
            saved = self._write_record_locked(updated, old_file=old_file)
            if status in {"archived", "superseded"}:
                self._append_archive_log([saved])
            self._rebuild_index_md_locked(now=current_time)
            return saved

    def confirm_all_pending(self, *, now: datetime | None = None) -> list[MemoryRecord]:
        self._maybe_migrate_legacy_json()
        current_time = now or datetime.now(UTC)
        ts = current_time.isoformat()
        self._ensure_dirs()
        with lock_session(self.lock_target):
            existing = self._scan_dir_records(include_archived=False)
            confirmed: list[MemoryRecord] = []
            for rec in existing:
                if rec.status == "pending":
                    old_file = Path(rec.file_path) if rec.file_path else None
                    promoted = replace(rec, status="active", updated_at=ts)
                    confirmed.append(self._write_record_locked(promoted, old_file=old_file))
            if confirmed:
                self._enforce_soft_capacity_locked(now=current_time)
                self._rebuild_index_md_locked(now=current_time)
            return confirmed

    def forget(self, identifier: str, *, now: datetime | None = None) -> MemoryRecord:
        return self.set_status(identifier, status="archived", now=now)

    def record_access(self, record_ids: tuple[str, ...], *, now: datetime | None = None) -> None:
        if not record_ids:
            return
        self._maybe_migrate_legacy_json()
        wanted = set(record_ids)
        current_time = now or datetime.now(UTC)
        ts = current_time.isoformat()
        self._ensure_dirs()
        with lock_session(self.lock_target):
            existing = self._scan_dir_records(include_archived=False)
            changed = False
            for rec in existing:
                if rec.id in wanted:
                    old_file = Path(rec.file_path) if rec.file_path else None
                    updated = replace(rec, access_count=rec.access_count + 1, last_accessed_at=ts)
                    self._write_record_locked(updated, old_file=old_file)
                    changed = True
            if changed:
                self._rebuild_index_md_locked(now=current_time)
