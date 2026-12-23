"""Incremental SQLite session summary index with sliding-window chunking, temporal metadata, and noise gating.

Covers User goals, Assistant conclusions (including long-message chunks without silent tail truncation),
modified files, and session timestamps. SQLite remains a strictly disposable derived cache that can be
deleted and rebuilt cleanly from persisted session JSON files.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from stat import S_ISREG

from ..context import RetrievedReference, clip_text, split_turns
from ..embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingError, EmbeddingProvider
from ..retrieval import MAX_EXCERPT_CHARS, MAX_REFERENCES, MAX_SESSION_BYTES, lexical_terms
from ..session import AssistantMessage, ToolResultMessage, UserMessage
from ..session_persistence import SessionPersistenceError, load_session
from .index import cosine_similarity, pack_vector, unpack_vector

DEFAULT_ENHANCED_CHUNK_CHARS = 800
DEFAULT_ENHANCED_CHUNK_OVERLAP = 120
DEFAULT_ENHANCED_EXCERPT_CHARS = 1600
DEFAULT_ENHANCED_CHUNKS_PER_SESSION = 2

_SESSION_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS session_files (
    rel_path TEXT PRIMARY KEY,
    mtime_ns INTEGER NOT NULL,
    file_size INTEGER NOT NULL,
    local_only INTEGER NOT NULL,
    session_date TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS session_turns (
    rel_path TEXT NOT NULL,
    turn_index INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL DEFAULT 0,
    local_only INTEGER NOT NULL,
    session_date TEXT NOT NULL DEFAULT '',
    user_goal TEXT NOT NULL,
    assistant_conclusion TEXT NOT NULL,
    modified_files_json TEXT NOT NULL,
    excerpt_text TEXT NOT NULL,
    model_name TEXT,
    vector_blob BLOB,
    PRIMARY KEY (rel_path, turn_index, chunk_index)
);
CREATE INDEX IF NOT EXISTS idx_session_turns_local
    ON session_turns (local_only);
"""


@dataclass(frozen=True, slots=True)
class SessionRetrievalHit:
    """Structured cross-session retrieval hit with relevance score and temporal metadata."""

    source: str
    excerpt: str
    score: float
    semantic_score: float
    lexical_score: float
    session_date: str
    local_only: bool = False

    def to_reference(self) -> RetrievedReference:
        return RetrievedReference(self.source, self.excerpt, kind="session_summary")


def _sliding_chunks(text: str, *, chunk_chars: int, overlap: int, max_chunks: int = 12) -> list[str]:
    clean = text.strip()
    if not clean:
        return []
    if len(clean) <= chunk_chars:
        return [clean]
    chunks: list[str] = []
    start = 0
    while start < len(clean) and len(chunks) < max_chunks:
        end = min(len(clean), start + chunk_chars)
        if end < len(clean):
            ws = clean.rfind(" ", start + chunk_chars // 2, end)
            nl = clean.rfind("\n", start + chunk_chars // 2, end)
            cut = max(ws, nl)
            if cut > start:
                end = cut
        chunk = clean[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(clean):
            break
        start = max(start + 1, end - overlap)
    return chunks


def _extract_turn_summaries(
    session_path: Path,
    *,
    chunk_chars: int = DEFAULT_ENHANCED_CHUNK_CHARS,
    chunk_overlap: int = DEFAULT_ENHANCED_CHUNK_OVERLAP,
    max_excerpt_chars: int = DEFAULT_ENHANCED_EXCERPT_CHARS,
    chunk_long_messages: bool = True,
) -> tuple[bool, str, list[dict[str, object]]]:
    session = load_session(session_path, max_bytes=max(MAX_SESSION_BYTES, 4_194_304))
    session_date = (session.created_at or "").strip()
    if not session_date and session.last_checkpoint:
        session_date = session.last_checkpoint.strip()[:19]
    if not session.messages:
        return session.local_only, session_date, []
    try:
        turns = split_turns(session.messages)
    except ValueError:
        return session.local_only, session_date, []

    rows: list[dict[str, object]] = []
    for idx, turn in enumerate(turns):
        raw_user = turn[0].content.strip()
        raw_assistant = ""
        for msg in reversed(turn):
            if isinstance(msg, AssistantMessage) and msg.content.strip():
                raw_assistant = msg.content.strip()
                break
        modified: list[str] = []
        for msg in turn:
            if (
                isinstance(msg, ToolResultMessage)
                and not msg.is_error
                and msg.receipt is not None
                and msg.receipt.effect == "workspace_write"
                and msg.receipt.path
            ):
                p = Path(msg.receipt.path).name
                if p not in modified:
                    modified.append(p)
        mod_suffix = f" | 修改文件：{', '.join(modified[:6])}" if modified else ""
        date_prefix = f"[日期：{session_date}] " if session_date else ""

        if not chunk_long_messages:
            user_goal = clip_text(raw_user, 220)
            assistant_conclusion = clip_text(raw_assistant, 260) if raw_assistant else ""
            parts = [f"目标：{user_goal}"]
            if assistant_conclusion:
                parts.append(f"结论：{assistant_conclusion}")
            if modified:
                parts.append(f"修改文件：{', '.join(modified[:6])}")
            excerpt = clip_text(date_prefix + " | ".join(parts), max_excerpt_chars)
            rows.append({
                "turn_index": idx,
                "chunk_index": 0,
                "user_goal": user_goal,
                "assistant_conclusion": assistant_conclusion,
                "modified_files": modified,
                "excerpt_text": excerpt,
            })
            continue

        # Sliding-window chunking: preserve full user & assistant body without silent tail truncation.
        user_chunks = _sliding_chunks(raw_user, chunk_chars=chunk_chars, overlap=chunk_overlap) or [""]
        asst_chunks = _sliding_chunks(raw_assistant, chunk_chars=chunk_chars, overlap=chunk_overlap)
        user_head = clip_text(raw_user, 220)
        chunk_idx = 0

        if len(user_chunks) == 1 and len(asst_chunks) <= 1:
            parts = [f"User: {user_chunks[0]}"]
            if asst_chunks:
                parts.append(f"Assistant: {asst_chunks[0]}")
            excerpt = clip_text(date_prefix + " | ".join(parts) + mod_suffix, max_excerpt_chars)
            rows.append({
                "turn_index": idx,
                "chunk_index": 0,
                "user_goal": user_head,
                "assistant_conclusion": clip_text(raw_assistant, 400),
                "modified_files": modified,
                "excerpt_text": excerpt,
            })
            continue

        for u_part in user_chunks:
            excerpt = clip_text(f"{date_prefix}User: {u_part}{mod_suffix}", max_excerpt_chars)
            rows.append({
                "turn_index": idx,
                "chunk_index": chunk_idx,
                "user_goal": clip_text(u_part, 220),
                "assistant_conclusion": "",
                "modified_files": modified,
                "excerpt_text": excerpt,
            })
            chunk_idx += 1

        for a_part in asst_chunks:
            excerpt = clip_text(
                f"{date_prefix}User: {user_head} | Assistant: {a_part}{mod_suffix}",
                max_excerpt_chars,
            )
            rows.append({
                "turn_index": idx,
                "chunk_index": chunk_idx,
                "user_goal": user_head,
                "assistant_conclusion": clip_text(a_part, 400),
                "modified_files": modified,
                "excerpt_text": excerpt,
            })
            chunk_idx += 1

    return session.local_only, session_date, rows


class SessionSummaryIndex:
    """Incrementally index workspace sessions into SQLite for fast hybrid cross-session retrieval.

    Defaults to the empirically validated enhanced configuration (sliding-window chunking,
    temporal metadata preservation, and Small-to-Big Top-2 chunk expansion per session).
    """

    def __init__(
        self,
        db_path: Path,
        *,
        chunk_long_messages: bool = True,
        chunk_chars: int = DEFAULT_ENHANCED_CHUNK_CHARS,
        chunk_overlap: int = DEFAULT_ENHANCED_CHUNK_OVERLAP,
        max_excerpt_chars: int = DEFAULT_ENHANCED_EXCERPT_CHARS,
        max_chunks_per_session: int = DEFAULT_ENHANCED_CHUNKS_PER_SESSION,
    ) -> None:
        self.db_path = db_path
        self.chunk_long_messages = chunk_long_messages
        self.chunk_chars = chunk_chars
        self.chunk_overlap = chunk_overlap
        self.max_excerpt_chars = max_excerpt_chars
        self.max_chunks_per_session = max(1, max_chunks_per_session)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if self.db_path.parent.is_symlink() or self.db_path.is_symlink():
            raise ValueError("会话索引文件或目录不允许是符号链接。")
        existed = self.db_path.exists()
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        if not existed:
            os.chmod(self.db_path, 0o600)
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            cols = {
                row[1]
                for row in conn.execute("PRAGMA table_info(session_turns)").fetchall()
            }
            if cols and ("chunk_index" not in cols or "session_date" not in cols):
                conn.executescript("DROP TABLE IF EXISTS session_turns; DROP TABLE IF EXISTS session_files;")
            conn.executescript(_SESSION_SCHEMA_SQL)

    def sync(
        self,
        session_dir: Path,
        *,
        provider: EmbeddingProvider | None = None,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
    ) -> dict[str, int]:
        """Incrementally parse only added or modified session JSON files."""
        if not session_dir.exists():
            return {"indexed_files": 0, "skipped_files": 0}

        seen: set[str] = set()
        indexed = skipped = 0
        with self._connect() as conn:
            existing_files = {
                row[0]: (row[1], row[2])
                for row in conn.execute("SELECT rel_path, mtime_ns, file_size FROM session_files").fetchall()
            }

            for folder, subdirs, filenames in session_dir.walk(follow_symlinks=False):
                subdirs.sort()
                for name in sorted(filenames):
                    path = folder / name
                    if path.suffix.casefold() != ".json":
                        continue
                    try:
                        st = path.stat(follow_symlinks=False)
                        if not S_ISREG(st.st_mode):
                            continue
                    except OSError:
                        continue

                    rel = path.relative_to(session_dir).as_posix()
                    seen.add(rel)
                    prev = existing_files.get(rel)
                    if prev == (st.st_mtime_ns, st.st_size):
                        skipped += 1
                        continue

                    try:
                        local_only, session_date, rows = _extract_turn_summaries(
                            path,
                            chunk_chars=self.chunk_chars,
                            chunk_overlap=self.chunk_overlap,
                            max_excerpt_chars=self.max_excerpt_chars,
                            chunk_long_messages=self.chunk_long_messages,
                        )
                    except (OSError, SessionPersistenceError, RecursionError, UnicodeError):
                        continue

                    conn.execute("DELETE FROM session_turns WHERE rel_path = ?", (rel,))
                    conn.execute(
                        "INSERT OR REPLACE INTO session_files (rel_path, mtime_ns, file_size, local_only, session_date) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (rel, st.st_mtime_ns, st.st_size, int(local_only), session_date),
                    )
                    for row in rows:
                        conn.execute(
                            "INSERT INTO session_turns "
                            "(rel_path, turn_index, chunk_index, local_only, session_date, user_goal, "
                            "assistant_conclusion, modified_files_json, excerpt_text, model_name, vector_blob) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)",
                            (
                                rel,
                                row["turn_index"],
                                row["chunk_index"],
                                int(local_only),
                                session_date,
                                row["user_goal"],
                                row["assistant_conclusion"],
                                json.dumps(row["modified_files"], ensure_ascii=False),
                                row["excerpt_text"],
                            ),
                        )
                    indexed += 1

            for stale_rel in set(existing_files) - seen:
                conn.execute("DELETE FROM session_turns WHERE rel_path = ?", (stale_rel,))
                conn.execute("DELETE FROM session_files WHERE rel_path = ?", (stale_rel,))

            if provider is not None:
                missing = conn.execute(
                    "SELECT rel_path, turn_index, chunk_index, excerpt_text FROM session_turns "
                    "WHERE vector_blob IS NULL OR model_name != ?",
                    (model_name,),
                ).fetchall()
                for start in range(0, len(missing), 32):
                    batch = missing[start : start + 32]
                    try:
                        vecs = provider.embed(tuple(item[3] for item in batch))
                    except EmbeddingError:
                        break
                    for (rel, t_idx, c_idx, _text), vec in zip(batch, vecs, strict=True):
                        conn.execute(
                            "UPDATE session_turns SET model_name = ?, vector_blob = ? "
                            "WHERE rel_path = ? AND turn_index = ? AND chunk_index = ?",
                            (model_name, pack_vector(tuple(float(v) for v in vec)), rel, t_idx, c_idx),
                        )
            conn.commit()
        return {"indexed_files": indexed, "skipped_files": skipped}

    def retrieve_scored(
        self,
        session_dir: Path,
        prompt: str,
        *,
        current_session: str | None = None,
        allow_local: bool = False,
        provider: EmbeddingProvider | None = None,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        limit: int = MAX_REFERENCES,
        min_score: float = 0.28,
        min_top_score: float = 0.0,
        relative_score_ratio: float = 0.0,
        chronological: bool = False,
        on_local_reference: Callable[[], None] | None = None,
    ) -> tuple[SessionRetrievalHit, ...]:
        """Hybrid retrieve scored cross-session hits with optional noise gating & chronological ordering."""
        query_terms = lexical_terms(prompt)
        if not query_terms and not prompt.strip():
            return ()

        self.sync(session_dir, provider=provider, model_name=model_name)

        current_rel: str | None = None
        if current_session is not None:
            try:
                current_rel = Path(current_session).expanduser().resolve().relative_to(session_dir.resolve()).as_posix()
            except ValueError:
                current_rel = None

        query_vec: tuple[float, ...] | None = None
        if provider is not None:
            try:
                query_vec = tuple(float(v) for v in provider.embed((prompt.strip(),))[0])
            except EmbeddingError:
                query_vec = None

        with self._connect() as conn:
            sql = (
                "SELECT rel_path, turn_index, chunk_index, local_only, session_date, excerpt_text, model_name, vector_blob "
                "FROM session_turns"
            )
            if not allow_local:
                sql += " WHERE local_only = 0"
            rows = conn.execute(sql).fetchall()

        per_file_hits: dict[str, list[tuple[float, float, float, int, int, str, str, bool]]] = {}
        for rel_path, turn_idx, chunk_idx, local_only_int, session_date, excerpt, row_model, blob in rows:
            if current_rel is not None and rel_path == current_rel:
                continue
            terms = lexical_terms(excerpt)
            lex = (len(query_terms & terms) / max(1, len(query_terms))) if query_terms else 0.0
            sem = 0.0
            if query_vec is not None and blob is not None and row_model == model_name:
                sem = max(0.0, cosine_similarity(query_vec, unpack_vector(blob)))
            score = (0.72 * sem + 0.28 * lex) if query_vec is not None else lex
            if score < min_score:
                continue
            per_file_hits.setdefault(rel_path, []).append(
                (score, sem, lex, int(turn_idx), int(chunk_idx), str(session_date or ""), excerpt, bool(local_only_int))
            )

        ranked_files: list[SessionRetrievalHit] = []
        for rel_path, chunk_hits in per_file_hits.items():
            chunk_hits.sort(key=lambda item: (-item[0], item[3], item[4]))
            best = chunk_hits[0]
            top_chunks = sorted(chunk_hits[: self.max_chunks_per_session], key=lambda item: (item[3], item[4]))
            combined_excerpt = "\n...\n".join(c[6] for c in top_chunks)
            is_local = any(c[7] for c in top_chunks)
            ranked_files.append(
                SessionRetrievalHit(
                    source=rel_path,
                    excerpt=combined_excerpt,
                    score=round(best[0], 4),
                    semantic_score=round(best[1], 4),
                    lexical_score=round(best[2], 4),
                    session_date=best[5],
                    local_only=is_local,
                )
            )

        ranked_files.sort(key=lambda h: (-h.score, h.source))
        if not ranked_files:
            return ()

        top_score = ranked_files[0].score
        if min_top_score > 0.0 and top_score < min_top_score:
            return ()

        if relative_score_ratio > 0.0:
            floor = max(min_score, top_score * relative_score_ratio)
            ranked_files = [h for h in ranked_files if h.score >= floor]

        selected = ranked_files[:limit]
        if chronological:
            selected = sorted(selected, key=lambda h: (h.session_date or "9999", h.source))

        if on_local_reference is not None and any(h.local_only for h in selected):
            on_local_reference()
        return tuple(selected)

    def retrieve(
        self,
        session_dir: Path,
        prompt: str,
        *,
        current_session: str | None = None,
        allow_local: bool = False,
        provider: EmbeddingProvider | None = None,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        limit: int = MAX_REFERENCES,
        min_score: float = 0.28,
        min_top_score: float = 0.0,
        relative_score_ratio: float = 0.0,
        chronological: bool = False,
        on_local_reference: Callable[[], None] | None = None,
    ) -> tuple[RetrievedReference, ...]:
        """Hybrid retrieve cross-session summaries (goals + conclusions + chunks + timestamps)."""
        hits = self.retrieve_scored(
            session_dir,
            prompt,
            current_session=current_session,
            allow_local=allow_local,
            provider=provider,
            model_name=model_name,
            limit=limit,
            min_score=min_score,
            min_top_score=min_top_score,
            relative_score_ratio=relative_score_ratio,
            chronological=chronological,
            on_local_reference=on_local_reference,
        )
        return tuple(h.to_reference() for h in hits)
