"""SQLite-backed local embedding vector cache for long-term memory."""

from __future__ import annotations

import array
import math
import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from ..embeddings import EmbeddingError, EmbeddingProvider
from .schema import MemoryRecord

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS memory_vectors (
    record_id TEXT NOT NULL,
    scope TEXT NOT NULL,
    model_name TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    local_only INTEGER NOT NULL,
    dim INTEGER NOT NULL,
    vector_blob BLOB NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (record_id, scope, model_name)
);
CREATE INDEX IF NOT EXISTS idx_memory_vectors_scope_model
    ON memory_vectors (scope, model_name);
"""


def pack_vector(vector: tuple[float, ...]) -> bytes:
    arr = array.array("f", vector)
    return arr.tobytes()


def unpack_vector(blob: bytes) -> tuple[float, ...]:
    arr = array.array("f")
    arr.frombytes(blob)
    return tuple(arr)


def cosine_similarity(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (left_norm * right_norm)))


class MemoryVectorIndex:
    """Persist and incrementally refresh embedding vectors in a local SQLite database."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if self.db_path.parent.is_symlink() or self.db_path.is_symlink():
            raise ValueError("记忆索引文件或目录不允许是符号链接。")
        existed = self.db_path.exists()
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        if not existed:
            os.chmod(self.db_path, 0o600)
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    def ensure_vectors(
        self,
        records: list[MemoryRecord],
        *,
        provider: EmbeddingProvider,
        model_name: str,
    ) -> dict[tuple[str, str], tuple[float, ...]]:
        """Return vectors for all records, computing embeddings only for new/changed hashes."""
        if not records:
            return {}

        vectors: dict[tuple[str, str], tuple[float, ...]] = {}
        stale: list[MemoryRecord] = []
        with self._connect() as conn:
            for rec in records:
                row = conn.execute(
                    "SELECT content_hash, vector_blob FROM memory_vectors "
                    "WHERE record_id = ? AND scope = ? AND model_name = ?",
                    (rec.id, rec.scope, model_name),
                ).fetchone()
                if row is not None and row[0] == rec.content_hash():
                    vectors[(rec.scope, rec.id)] = unpack_vector(row[1])
                else:
                    stale.append(rec)

            if stale:
                now = datetime.now(UTC).isoformat(timespec="seconds")
                for start in range(0, len(stale), 32):
                    batch = stale[start : start + 32]
                    texts = tuple(rec.embedding_text() for rec in batch)
                    computed = provider.embed(texts)
                    if len(computed) != len(batch):
                        raise EmbeddingError("记忆向量数量与请求条目数不匹配。")
                    for rec, vec in zip(batch, computed, strict=True):
                        clean_vec = tuple(float(v) for v in vec)
                        vectors[(rec.scope, rec.id)] = clean_vec
                        conn.execute(
                            "INSERT OR REPLACE INTO memory_vectors "
                            "(record_id, scope, model_name, content_hash, local_only, dim, vector_blob, updated_at) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                            (
                                rec.id,
                                rec.scope,
                                model_name,
                                rec.content_hash(),
                                int(rec.local_only),
                                len(clean_vec),
                                pack_vector(clean_vec),
                                now,
                            ),
                        )
                conn.commit()
        return vectors

    def clear(self) -> None:
        """Drop all cached vectors; SQLite is strictly a disposable cache rebuilt from .md files."""
        with self._connect() as conn:
            conn.execute("DELETE FROM memory_vectors")
            conn.commit()

    def prune_stale(self, active_ids_by_scope: dict[str, set[str]], *, model_name: str) -> int:
        """Remove cached vectors whose backing Markdown memory was deleted or archived."""
        removed = 0
        with self._connect() as conn:
            for scope, valid_ids in active_ids_by_scope.items():
                rows = conn.execute(
                    "SELECT record_id FROM memory_vectors WHERE scope = ? AND model_name = ?",
                    (scope, model_name),
                ).fetchall()
                stale_ids = [row[0] for row in rows if row[0] not in valid_ids]
                for rid in stale_ids:
                    conn.execute(
                        "DELETE FROM memory_vectors WHERE record_id = ? AND scope = ? AND model_name = ?",
                        (rid, scope, model_name),
                    )
                    removed += 1
            conn.commit()
        return removed

    def rebuild(
        self,
        records: list[MemoryRecord],
        *,
        provider: EmbeddingProvider,
        model_name: str,
    ) -> dict[tuple[str, str], tuple[float, ...]]:
        """Clear cache and rebuild all vectors cleanly from Markdown source-of-truth records."""
        self.clear()
        return self.ensure_vectors(records, provider=provider, model_name=model_name)

    def stats(self) -> dict[str, int]:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM memory_vectors").fetchone()[0]
            local_only = conn.execute("SELECT COUNT(*) FROM memory_vectors WHERE local_only = 1").fetchone()[0]
        return {"cached_vectors": int(total), "local_only_vectors": int(local_only)}
