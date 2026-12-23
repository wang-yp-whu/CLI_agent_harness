"""Comprehensive tests for long-term memory v3, SQLite vector cache, consolidation, /memory, and promotion."""

from __future__ import annotations

import io
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from harness.chat_commands import ChatInspection, handle_chat_command
from harness.context import ModelContext
from harness.embeddings import EmbeddingError
from harness.evolution.reviser import SkillReviser
from harness.memory_engine import (
    DualTrackMemoryRetriever,
    HybridMemoryRetriever,
    MemoryCandidate,
    MemoryConsolidator,
    MemoryExtractor,
    MemoryStoreV3,
    MemoryVectorIndex,
    SessionSummaryIndex,
    draft_skill_from_episodic,
    find_promotable_clusters,
    register_memory_tools,
)
from harness.session import AssistantMessage, Session, ToolCall, ToolReceipt, ToolResultMessage, UserMessage
from harness.session_persistence import save_session
from harness.tools import ToolRegistry


class _FakeEmbedder:
    """Deterministic toy embedder mapping concept keywords to orthogonal dimensions."""

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls = 0
        self.vocab = (
            ("auth", "jwt", "鉴权", "登录", "认证", "middleware"),
            ("python", "version", "py_ver", "3.11", "3.13", "版本", "环境"),
            ("docker", "compose", "容器", "沙箱"),
            ("sql", "database", "orm", "原生", "数据库"),
            ("edit", "indent", "缩进", "冲突", "read_file"),
        )

    def embed(self, texts):
        self.calls += 1
        if self.fail:
            raise EmbeddingError("simulated ollama offline")
        out = []
        for text in texts:
            low = text.casefold()
            vec = [0.05] * len(self.vocab)
            for idx, group in enumerate(self.vocab):
                if any(tok in low for tok in group):
                    vec[idx] += 1.0
            out.append(tuple(vec))
        return tuple(out)


def test_v1_v2_backward_compat_and_cold_archive(tmp_path: Path) -> None:
    mem_file = tmp_path / ".harness" / "memory.json"
    mem_file.parent.mkdir(parents=True)
    mem_file.write_text(
        json.dumps({
            "version": 2,
            "entries": [
                {
                    "key": "python_version",
                    "value": "项目运行在 Python 3.13",
                    "source": "用户显式设置",
                    "scope": "project",
                    "created_at": "2026-12-01T00:00:00+00:00",
                    "updated_at": "2026-12-01T00:00:00+00:00",
                    "expires_at": None,
                    "confidence": 0.9,
                    "confirmed": True,
                    "local_only": False,
                },
                {
                    "key": "unconfirmed_note",
                    "value": "待确认条目",
                    "source": "draft",
                    "scope": "project",
                    "created_at": "2026-12-01T00:00:00+00:00",
                    "updated_at": "2026-12-01T00:00:00+00:00",
                    "expires_at": None,
                    "confidence": 0.5,
                    "confirmed": False,
                    "local_only": False,
                },
            ],
        }),
        encoding="utf-8",
    )

    store = MemoryStoreV3.project(tmp_path, max_active=3)
    assert len(store.active_records()) == 1
    assert len(store.pending_records()) == 1

    # Soft-capacity cold archiving: insert 3 more active memories -> oldest/least important archived without raising!
    now = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
    store.upsert("k1", value="冷记忆", importance=0.1, now=now - timedelta(days=120))
    store.upsert("k2", value="热记忆1", importance=0.9, now=now)
    store.upsert("k3", value="热记忆2", importance=0.95, now=now)
    assert len(store.active_records(now=now)) == 3
    assert store.archive_path.is_file()
    archived_keys = [json.loads(line)["key"] for line in store.archive_path.read_text().splitlines() if line.strip()]
    assert "k1" in archived_keys


def test_secret_filtering_blocks_api_keys(tmp_path: Path) -> None:
    store = MemoryStoreV3.project(tmp_path)
    with pytest.raises(ValueError, match="密钥"):
        store.upsert("deepseek", value="my key is sk-1234567890abcdefghij")


def test_sqlite_vector_cache_hybrid_retrieval_decay_and_privacy(tmp_path: Path) -> None:
    now = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
    store = MemoryStoreV3.project(tmp_path)
    store.upsert("auth_middleware", value="JWT 校验位于 middleware/auth.py", tags=("auth",), now=now)
    store.upsert("old_auth_note", value="旧版 auth 文档", tags=("auth",), importance=0.3, now=now - timedelta(days=180))
    store.upsert("secret_token_hint", value="本地私有 auth 调试路径 /private/secret", local_only=True, now=now)
    store.upsert("expired_item", value="过期 auth 条目", ttl_days=1, now=now - timedelta(days=5))

    embedder = _FakeEmbedder()
    index = MemoryVectorIndex(tmp_path / ".harness" / "memory_index.sqlite3")
    retriever = HybridMemoryRetriever(provider=embedder, index=index, mode="hybrid")

    # Cross-language/synonym query ("登录鉴权在哪") has zero lexical overlap with "auth_middleware: JWT..."
    res_cloud = retriever.retrieve("登录鉴权逻辑在哪里？", store, allow_local=False, now=now)
    assert res_cloud.used_mode == "hybrid"
    assert len(res_cloud.hits) >= 1
    assert res_cloud.hits[0].record.key == "auth_middleware"
    assert all(not h.record.local_only for h in res_cloud.hits)
    assert all(h.record.key != "expired_item" for h in res_cloud.hits)

    # Vector cache check: second query should only call embed once (for query), not re-embed records!
    calls_before = embedder.calls
    retriever.retrieve("登录认证中间件", store, allow_local=False, now=now)
    assert embedder.calls == calls_before + 1

    # Graceful fallback to lexical when Ollama embedding is unavailable.
    offline_retriever = HybridMemoryRetriever(provider=_FakeEmbedder(fail=True), index=index, mode="hybrid")
    res_fb = offline_retriever.retrieve("auth_middleware", store, allow_local=True, now=now)
    assert res_fb.used_mode == "lexical_fallback"
    assert any(h.record.key == "auth_middleware" for h in res_fb.hits)


def test_semantic_conflict_consolidation_all_actions(tmp_path: Path) -> None:
    store = MemoryStoreV3.project(tmp_path)
    embedder = _FakeEmbedder()
    index = MemoryVectorIndex(tmp_path / ".harness" / "memory_index.sqlite3")
    consolidator = MemoryConsolidator(provider=embedder, index=index)

    # 1. ADD
    r1 = consolidator.consolidate(store, MemoryCandidate(key="python_version", value="项目使用 Python 3.11"))
    assert r1.action == "ADD" and r1.record is not None

    # 2. Renamed-key version conflict -> UPDATE + supersedes old record!
    r2 = consolidator.consolidate(store, MemoryCandidate(key="py_ver", value="运行环境已升级到 Python 3.13"))
    assert r2.action == "UPDATE"
    assert r2.superseded_id == r1.record.id
    active_keys = [r.key for r in store.active_records()]
    assert active_keys == ["py_ver"]

    # 3. Exact duplicate -> NOOP
    r3 = consolidator.consolidate(store, MemoryCandidate(key="py_ver", value="运行环境已升级到 Python 3.13"))
    assert r3.action == "NOOP"

    # 4. MERGE complementary info
    r_sql = consolidator.consolidate(store, MemoryCandidate(key="db_rule", value="项目禁用 ORM，仅使用原生 SQL"))
    assert r_sql.action == "ADD"
    r_merge = consolidator.consolidate(
        store,
        MemoryCandidate(key="sql_style", value="所有原生 SQL 查询必须使用参数化占位符", action_hint="MERGE"),
    )
    assert r_merge.action == "MERGE"
    assert "参数化占位符" in r_merge.record.value

    # 5. INVALIDATE deprecated fact
    r_doc = consolidator.consolidate(store, MemoryCandidate(key="docker_env", value="本地调试使用 Docker Compose"))
    assert r_doc.action == "ADD"
    r_inv = consolidator.consolidate(
        store,
        MemoryCandidate(key="docker_deprecated", value="项目已弃用 Docker Compose，不再使用", action_hint="INVALIDATE"),
    )
    assert r_inv.action == "INVALIDATE"
    assert all(r.key != "docker_env" for r in store.active_records())


def test_incremental_session_summary_index_retrieves_assistant_conclusions(tmp_path: Path) -> None:
    session_dir = tmp_path / ".harness" / "sessions"
    session_dir.mkdir(parents=True)

    s1 = Session()
    s1.append(UserMessage("排查线上登录报错"))
    s1.append(AssistantMessage("", (ToolCall("t1", "edit_file", {"path": "middleware/auth.py"}),)))
    s1.append(ToolResultMessage("t1", "ok", False, ToolReceipt("runtime", "ok", "workspace_write", "/repo/middleware/auth.py")))
    s1.append(AssistantMessage("根因是 JWT 过期时间未按 UTC 计算，已修复 middleware/auth.py。"))
    save_session(s1, session_dir / "s1.json")

    s_priv = Session()
    s_priv.local_only = True
    s_priv.append(UserMessage("本地私有 auth 密码排查"))
    s_priv.append(AssistantMessage("本地 JWT 私有密钥配置修复完成。"))
    save_session(s_priv, session_dir / "s_priv.json")

    idx = SessionSummaryIndex(tmp_path / ".harness" / "session_index.sqlite3")
    embedder = _FakeEmbedder()
    refs = idx.retrieve(session_dir, "JWT UTC 修复结论", allow_local=False, provider=embedder)
    assert len(refs) == 1
    assert refs[0].source == "s1.json"
    assert "JWT" in refs[0].excerpt and "auth.py" in refs[0].excerpt

    # Second sync skips unchanged files!
    sync_stats = idx.sync(session_dir, provider=embedder)
    assert sync_stats == {"indexed_files": 0, "skipped_files": 2}


def test_memory_tools_chat_commands_and_episodic_promotion(tmp_path: Path) -> None:
    store = MemoryStoreV3.project(tmp_path)
    embedder = _FakeEmbedder()
    index = MemoryVectorIndex(tmp_path / ".harness" / "memory_index.sqlite3")
    retriever = HybridMemoryRetriever(provider=embedder, index=index, mode="hybrid")
    consolidator = MemoryConsolidator(provider=embedder, index=index)

    registry = ToolRegistry()
    register_memory_tools(
        registry,
        project_store=store,
        global_store=None,
        retriever=retriever,
        consolidator=consolidator,
        allow_local=True,
    )

    # Agent proposes episodic memory -> lands in pending pool
    prop_res = registry.execute(ToolCall(
        "p1", "memory_propose",
        {"key": "edit_indent_rule", "value": "二次 edit_file 前必须 read_file 复核缩进", "kind": "episodic", "tags": ["edit_conflict"]},
    ))
    assert not prop_res.is_error
    assert len(store.pending_records()) == 1
    assert len(store.active_records()) == 0

    # Chat /memory commands: pending -> confirm -> search -> stats
    inspection = ChatInspection(
        session=Session(), tools=registry, provider="fake", model="fake", strategy="recent5",
        max_rounds=4, token_budget=None, context_budget_bytes=None, workspace_root=tmp_path,
        session_path=None, permissions=None, skill_catalog=None, explicit_skills=(), skill_matching=None,
        memory_store=store, memory_retriever=retriever, memory_consolidator=consolidator,
    )
    out, err = io.StringIO(), io.StringIO()
    handle_chat_command("/memory pending", inspection, out=out, err=err)
    assert "edit_indent_rule" in out.getvalue()

    handle_chat_command("/memory confirm all", inspection, out=out, err=err)
    assert len(store.active_records()) == 1

    # Add a second episodic lesson with same tag -> promotable to SKILL.md!
    store.upsert(
        "edit_exact_match",
        value="edit_file old_text 必须逐字匹配当前文件内容",
        kind="episodic",
        tags=("edit_conflict",),
    )
    clusters = find_promotable_clusters(store, min_records=2)
    assert len(clusters) == 1
    assert clusters[0].category == "edit_conflict"

    def fake_reviser_model(_ctx: ModelContext) -> AssistantMessage:
        return AssistantMessage(json.dumps({
            "description": "Prevent edit_file mismatch and indentation errors in Python edits.",
            "instructions": "1. Always read_file before edit_file.\n2. Copy old_text verbatim with exact indentation.",
            "rationale": "Distilled from recurring episodic edit_conflict memories.",
        }))

    proposal = draft_skill_from_episodic(clusters[0], SkillReviser(fake_reviser_model))
    assert proposal.skill_name == "mem-edit-conflict-skill"
    assert "read_file" in proposal.instructions

    # Extractor test
    def fake_extractor_model(_ctx: ModelContext) -> AssistantMessage:
        return AssistantMessage(json.dumps([
            {"key": "test_runner", "value": "该项目使用 pytest 执行单测", "kind": "semantic", "tags": ["testing"]},
            {"key": "leaked_secret", "value": "sk-1234567890abcdefghijklmnop", "kind": "semantic"},
        ], ensure_ascii=False))

    extracted = MemoryExtractor(fake_extractor_model).extract(
        user_prompt="我们用 pytest 跑测试", assistant_reply="好的，已用 pytest 运行通过。"
    )
    assert len(extracted) == 1
    assert extracted[0].key == "test_runner"


def test_markdown_first_layout_manual_edit_and_disposable_sqlite_rebuild(tmp_path: Path) -> None:
    """Verify MEMORY.md + topic .md layout, human direct edit auto-refresh, and SQLite delete-rebuild."""
    store = MemoryStoreV3.project(tmp_path)
    rec = store.upsert(
        "auth_middleware",
        value="JWT 校验位于 middleware/auth.py",
        kind="semantic",
        tags=("auth",),
    )
    store.upsert("local_secret_note", value="私有本地调试笔记", kind="semantic", local_only=True)

    # 1. Markdown-First file tree & MEMORY.md index must exist on disk
    assert store.index_md_path.is_file()
    assert rec.file_path is not None and Path(rec.file_path).is_file()
    assert Path(rec.file_path).parent == store.semantic_dir
    index_text_cloud = store.render_index_markdown(allow_local=False)
    assert "auth_middleware" in index_text_cloud
    assert "local_secret_note" not in index_text_cloud

    # 2. Human manually edits the .md file & drops in a hand-written minimal .md without front-matter
    md_path = Path(rec.file_path)
    edited_md = md_path.read_text(encoding="utf-8").replace(
        "JWT 校验位于 middleware/auth.py",
        "SQL 原生查询位于 db/raw_sql.py（手工改写测试）",
    )
    md_path.write_text(edited_md, encoding="utf-8")
    manual_md = store.semantic_dir / "manual_docker_rule.md"
    manual_md.write_text("# manual_docker_rule\n\n容器沙箱必须开启 --network=none 隔离。\n", encoding="utf-8")

    embedder = _FakeEmbedder()
    db_path = tmp_path / ".harness" / "memory_index.sqlite3"
    index = MemoryVectorIndex(db_path)
    retriever = HybridMemoryRetriever(provider=embedder, index=index, mode="hybrid")

    res_sql = retriever.retrieve("原生 SQL 数据库查询在哪", store, allow_local=False, update_access=False)
    assert res_sql.hits and res_sql.hits[0].record.key == "auth_middleware"
    assert "raw_sql.py" in res_sql.hits[0].record.value

    res_manual = retriever.retrieve("容器沙箱网络隔离", store, allow_local=False, update_access=False)
    assert any(h.record.key == "manual_docker_rule" for h in res_manual.hits)

    # 3. Delete SQLite cache completely -> rebuild seamlessly from Markdown source of truth!
    db_path.unlink()
    assert not db_path.exists()
    rebuilt_index = MemoryVectorIndex(db_path)
    rebuilt_retriever = HybridMemoryRetriever(provider=embedder, index=rebuilt_index, mode="hybrid")
    res_after_rebuild = rebuilt_retriever.retrieve("容器沙箱网络隔离", store, allow_local=False, update_access=False)
    assert any(h.record.key == "manual_docker_rule" for h in res_after_rebuild.hits)
    assert rebuilt_index.stats()["cached_vectors"] >= 2

    # 4. /memory index and /memory reindex commands work cleanly
    inspection = ChatInspection(
        session=Session(), tools=ToolRegistry(), provider="fake", model="fake", strategy="recent5",
        max_rounds=4, token_budget=None, context_budget_bytes=None, workspace_root=tmp_path,
        session_path=None, permissions=None, skill_catalog=None, explicit_skills=(), skill_matching=None,
        memory_store=store, memory_retriever=rebuilt_retriever, allow_local_memory=False,
    )
    out, err = io.StringIO(), io.StringIO()
    handle_chat_command("/memory index", inspection, out=out, err=err)
    assert "Long-Term Memory Index" in out.getvalue()
    assert "local_secret_note" not in out.getvalue()

    handle_chat_command("/memory reindex", inspection, out=out, err=err)
    assert "重建 SQLite 向量缓存" in out.getvalue()


def test_session_sliding_chunks_and_temporal_metadata(tmp_path: Path) -> None:
    session_dir = tmp_path / ".harness" / "sessions"
    session_dir.mkdir(parents=True)

    long_tail_reply = (
        ("Here is background context on various topics. " * 35)
        + "Final critical finding: the study published in Music and Medicine included 38 subjects with JWT auth."
    )
    s1 = Session()
    s1.created_at = "2023/05/20 (Sat) 10:00"
    s1.append(UserMessage("Summarize the study details and auth configuration."))
    s1.append(AssistantMessage(long_tail_reply))
    save_session(s1, session_dir / "s_long.json")

    idx = SessionSummaryIndex(
        tmp_path / ".harness" / "session_index.sqlite3",
        chunk_long_messages=True,
        chunk_chars=600,
        chunk_overlap=100,
        max_excerpt_chars=1200,
        max_chunks_per_session=2,
    )
    embedder = _FakeEmbedder()
    refs = idx.retrieve(session_dir, "Music and Medicine 38 subjects JWT", allow_local=True, provider=embedder)
    assert len(refs) == 1
    assert refs[0].source == "s_long.json"
    assert "38 subjects" in refs[0].excerpt
    assert "2023/05/20" in refs[0].excerpt


def test_dual_track_retriever_chronological_distillation_and_noise_gate(tmp_path: Path) -> None:
    store = MemoryStoreV3.project(tmp_path)
    store.upsert("auth_rule", value="Always verify JWT tokens with RS256.", tags=("auth",), kind="semantic")

    session_dir = tmp_path / ".harness" / "sessions"
    session_dir.mkdir(parents=True)

    # Session A (older) and Session B (newer) saved out of order; verify chronological sorting!
    s_new = Session()
    s_new.created_at = "2024-06-10T10:00:00Z"
    s_new.append(UserMessage("Update: JWT auth middleware now runs on python 3.13."))
    s_new.append(AssistantMessage("Noted, JWT auth upgraded to python 3.13."))
    save_session(s_new, session_dir / "a_newer.json")

    s_old = Session()
    s_old.created_at = "2024-01-05T10:00:00Z"
    s_old.append(UserMessage("Initial setup: JWT auth middleware runs on python 3.11."))
    s_old.append(AssistantMessage("Recorded initial JWT auth on python 3.11."))
    save_session(s_old, session_dir / "z_older.json")

    # Auto created_at populated on save_session when omitted
    s_auto = Session()
    s_auto.append(UserMessage("Unrelated docker networking question."))
    s_auto.append(AssistantMessage("Use --network=none for sandbox containers."))
    save_session(s_auto, session_dir / "m_auto.json")
    assert s_auto.created_at is not None

    embedder = _FakeEmbedder()
    mem_idx = MemoryVectorIndex(tmp_path / ".harness" / "memory_index.sqlite3")
    mem_ret = HybridMemoryRetriever(provider=embedder, index=mem_idx, mode="hybrid")
    sess_idx = SessionSummaryIndex(tmp_path / ".harness" / "session_index.sqlite3")

    class _DistillModel:
        def __call__(self, context):
            return AssistantMessage("- 2024-01-05: python 3.11\n- 2024-06-10 (LATEST): upgraded to python 3.13")

    dual = DualTrackMemoryRetriever(
        memory_retriever=mem_ret,
        project_store=store,
        session_index=sess_idx,
        session_dir=session_dir,
        embedding_provider=embedder,
        distill_model=_DistillModel(),
        relative_score_ratio=0.72,
        chronological_sessions=True,
    )
    res = dual.retrieve("JWT auth python version", allow_local=False, update_access=False)
    assert res.distilled_note is not None and "3.13" in res.distilled_note
    # Track 2 sessions must be chronologically ordered: 2024-01-05 before 2024-06-10
    sess_sources = [h.source for h in res.session_hits]
    assert sess_sources == ["z_older.json", "a_newer.json"]
    # Distilled timeline note is injected first, followed by Markdown memory and chronological sessions
    assert res.references[0].source == "memory:distilled_timeline"
    assert any(r.kind == "memory" and "RS256" in r.excerpt for r in res.references)



