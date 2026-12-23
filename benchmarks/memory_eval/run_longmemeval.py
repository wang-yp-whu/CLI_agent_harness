"""Reproducible Open-Source LongMemEval-S Benchmark Runner for CLI_agent_harness.

Evaluates the real cross-session retrieval and long-term memory pipeline on a stratified
frozen subset of LongMemEval-S (ICLR 2025, xiaowu0162/longmemeval-cleaned):
  - 6 capability categories:
      single-session-user, single-session-assistant, single-session-preference,
      multi-session, temporal-reasoning, knowledge-update
  - plus Abstention (_abs) unanswerable in-domain queries.

Compares without test-set cheating:
  1. legacy_user_lexical  : original harness/retrieval.py (UserMessage-only, 400-char clip, lexical)
  2. v3_session_lexical   : SessionSummaryIndex (User + Assistant summary, lexical only)
  3. v3_session_hybrid    : SessionSummaryIndex + local qwen3-embedding:0.6b hybrid retrieval
  4. (optional) v3_session_enhanced : enhanced retrieval mode when enabled via --modes

Metrics:
  - Objective session-level retrieval: Recall@1, Recall@3, Recall@5 (all-evidence & any-evidence),
    MRR@5, NDCG@5, latency, broken down by all 6 categories + Abstention.
  - End-to-end QA (local qwen3:8b answering + DeepSeek API strict LongMemEval judge),
    plus automated failure-mode attribution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sqlite3
import sys
import tempfile
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.context import ModelContext, RetrievedReference, clip_text
from harness.context_strategies import ExtractiveHistorySummarizer, RecentTurnsStrategy, with_retrieved_references
from harness.embeddings import DEFAULT_EMBEDDING_BASE_URL, DEFAULT_EMBEDDING_MODEL, EmbeddingProvider, OllamaEmbeddingProvider
from harness.memory_engine.dual_track import DualTrackMemoryRetriever
from harness.memory_engine.index import pack_vector, unpack_vector
from harness.memory_engine.session_index import SessionSummaryIndex
from harness.model_adapter import DeepSeekModel, OpenAICompatibleModel
from harness.retrieval import MAX_EXCERPT_CHARS, lexical_terms
from harness.session import AssistantMessage, Session, UserMessage
from harness.session_persistence import save_session


CORE_CATEGORIES: tuple[str, ...] = (
    "single-session-user",
    "single-session-assistant",
    "single-session-preference",
    "multi-session",
    "temporal-reasoning",
    "knowledge-update",
)

QA_SYSTEM_PROMPT = (
    "You are a careful assistant answering questions based ONLY on retrieved past conversation "
    "excerpts provided in the context.\n"
    "Rules:\n"
    "1. Answer concisely and directly using facts from the retrieved conversation history.\n"
    "2. Pay close attention to dates/timestamps and knowledge updates: if a user's situation or "
    "preference changed later, always report the MOST RECENT fact.\n"
    "3. If the retrieved history does NOT contain enough information to answer the question, "
    "explicitly state that the information was not mentioned in the past conversations. Do NOT guess or fabricate."
)

DUAL_TRACK_QA_SYSTEM_PROMPT = (
    "You are a helpful, accurate assistant with access to a chronologically ordered memory timeline "
    "(oldest first, newest last) and a distilled memory summary from past conversations.\n"
    "Rules:\n"
    "1. Factual / counting / temporal / update questions: Answer concisely and directly using ONLY facts "
    "present in the retrieved memory. When facts changed over time, ALWAYS report the MOST RECENT value "
    "from the latest date. If the asked specific fact was never mentioned in the retrieved history, "
    "explicitly state that it was not mentioned — NEVER guess or fabricate facts.\n"
    "2. Open-ended advice, tips, or recommendation requests (e.g., asking for suggestions, ideas, or help): "
    "Do NOT refuse to answer; instead, proactively tailor your advice to the user's specific setup, habits, "
    "interests, tools, or constraints revealed in the retrieved memory."
)


class CachedEmbeddingProvider:
    """Lossless content-hash SQLite cache wrapping OllamaEmbeddingProvider.

    Produces byte-identical vectors to calling Ollama directly, while avoiding re-embedding
    shared LongMemEval haystack utterances across questions and ablation runs.
    """

    def __init__(self, inner: EmbeddingProvider, cache_path: Path, model_name: str) -> None:
        self._inner = inner
        self._cache_path = cache_path
        self._model_name = model_name
        self.cache_hits = 0
        self.cache_misses = 0
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(self._cache_path), timeout=30.0) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS embed_cache ("
                "  model_name TEXT NOT NULL,"
                "  text_hash TEXT NOT NULL,"
                "  vector_blob BLOB NOT NULL,"
                "  PRIMARY KEY (model_name, text_hash)"
                ")"
            )
            conn.commit()

    def embed(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        if not texts:
            return ()
        hashes = [hashlib.sha256(t.encode("utf-8", errors="replace")).hexdigest() for t in texts]
        found: dict[str, tuple[float, ...]] = {}
        with sqlite3.connect(str(self._cache_path), timeout=30.0) as conn:
            unique_hashes = list(dict.fromkeys(hashes))
            for start in range(0, len(unique_hashes), 200):
                chunk = unique_hashes[start : start + 200]
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT text_hash, vector_blob FROM embed_cache "
                    f"WHERE model_name = ? AND text_hash IN ({placeholders})",
                    [self._model_name, *chunk],
                ).fetchall()
                for h, blob in rows:
                    found[h] = unpack_vector(blob)

            missing_pairs: list[tuple[str, str]] = []
            seen_missing: set[str] = set()
            for h, text in zip(hashes, texts, strict=True):
                if h not in found and h not in seen_missing:
                    seen_missing.add(h)
                    missing_pairs.append((h, text))

            if missing_pairs:
                for start in range(0, len(missing_pairs), 32):
                    batch = missing_pairs[start : start + 32]
                    vecs = self._inner.embed(tuple(t for _, t in batch))
                    for (h, _), vec in zip(batch, vecs, strict=True):
                        clean = tuple(float(v) for v in vec)
                        found[h] = clean
                        conn.execute(
                            "INSERT OR REPLACE INTO embed_cache (model_name, text_hash, vector_blob) VALUES (?, ?, ?)",
                            (self._model_name, h, pack_vector(clean)),
                        )
                conn.commit()

        for h in hashes:
            if h in seen_missing:
                self.cache_misses += 1
            else:
                self.cache_hits += 1
        return tuple(found[h] for h in hashes)


def sample_stratified_subset(
    raw_items: list[dict[str, Any]],
    *,
    per_category: int,
    abs_count: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically sample a balanced subset across all 6 LongMemEval categories + _abs."""
    rng = random.Random(seed)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    abs_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for item in raw_items:
        qid = str(item["question_id"])
        qtype = str(item["question_type"])
        if qid.endswith("_abs"):
            abs_by_cat[qtype].append(item)
        else:
            by_cat[qtype].append(item)

    selected: list[dict[str, Any]] = []
    for cat in CORE_CATEGORIES:
        pool = sorted(by_cat.get(cat, []), key=lambda x: str(x["question_id"]))
        rng.shuffle(pool)
        selected.extend(pool[:per_category])

    # Balanced abstention sampling across categories that contain _abs items.
    abs_cats = sorted(abs_by_cat.keys())
    abs_pools = {c: sorted(abs_by_cat[c], key=lambda x: str(x["question_id"])) for c in abs_cats}
    for c in abs_cats:
        rng.shuffle(abs_pools[c])
    abs_selected: list[dict[str, Any]] = []
    idx = 0
    while len(abs_selected) < abs_count and any(abs_pools.values()):
        cat = abs_cats[idx % len(abs_cats)]
        if abs_pools[cat]:
            abs_selected.append(abs_pools[cat].pop(0))
        idx += 1
    selected.extend(abs_selected)
    return selected


def _safe_filename(session_id: str, index: int) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", session_id).strip("_") or f"s{index}"
    return f"{index:03d}__{safe}.json"


def _write_haystack_sessions(
    item: dict[str, Any],
    session_dir: Path,
    *,
    embed_date_in_first_turn: bool = False,
) -> dict[str, str]:
    """Materialize LongMemEval haystack_sessions as native harness Session JSON files.

    Returns mapping: rel_filename -> original haystack_session_id.
    """
    session_dir.mkdir(parents=True, exist_ok=True)
    sessions = item["haystack_sessions"]
    session_ids = item["haystack_session_ids"]
    session_dates = item["haystack_dates"]
    file_to_sid: dict[str, str] = {}

    for idx, (turns, sid, sdate) in enumerate(zip(sessions, session_ids, session_dates, strict=True)):
        msgs: list[UserMessage | AssistantMessage] = []
        first_user = True
        for turn in turns:
            role = str(turn.get("role", "")).lower()
            content = str(turn.get("content", "")).strip()
            if not content:
                continue
            if role == "user":
                first_user = False
                msgs.append(UserMessage(content))
            elif role == "assistant":
                # Only attach AssistantMessage after at least one UserMessage (matches split_turns invariant)
                if msgs:
                    msgs.append(AssistantMessage(content))
        if not msgs:
            continue
        fname = _safe_filename(str(sid), idx)
        session = Session()
        if embed_date_in_first_turn:
            session.created_at = str(sdate)
        for m in msgs:
            session.append(m)
        save_session(session, session_dir / fname)
        file_to_sid[fname] = str(sid)
    return file_to_sid


def _legacy_retrieve_top_k(session_dir: Path, prompt: str, *, limit: int = 5) -> tuple[RetrievedReference, ...]:
    """Exact algorithm of harness/retrieval.py (UserMessage-only, 400-char clip, lexical overlap) with configurable top-k."""
    from harness.session_persistence import load_session

    query_terms = lexical_terms(prompt)
    if not query_terms:
        return ()
    hits: list[tuple[int, RetrievedReference]] = []
    for path in sorted(session_dir.glob("*.json")):
        session = load_session(path, max_bytes=4_194_304)
        source = path.relative_to(session_dir).as_posix()
        best_score, best_excerpt = 0, ""
        for message in reversed(session.messages):
            if not isinstance(message, UserMessage):
                continue
            text = message.content.strip()
            excerpt = text if len(text) <= MAX_EXCERPT_CHARS else text[: MAX_EXCERPT_CHARS - 1] + "…"
            score = len(query_terms & lexical_terms(excerpt))
            if score > best_score:
                best_score, best_excerpt = score, excerpt
        if best_score:
            hits.append((best_score, RetrievedReference(source, best_excerpt)))
    hits.sort(key=lambda h: (-h[0], h[1].source))
    return tuple(ref for _, ref in hits[:limit])


def _compute_retrieval_metrics(
    ranked_session_ids: list[str],
    answer_session_ids: list[str],
    k_values: tuple[int, ...] = (1, 3, 5),
) -> dict[str, float]:
    """Compute Recall@K (any & all evidence), MRR@5, and NDCG@5."""
    ans_set = set(answer_session_ids)
    out: dict[str, float] = {}
    if not ans_set:
        return out

    # Deduplicate preserving order
    dedup: list[str] = []
    for sid in ranked_session_ids:
        if sid not in dedup:
            dedup.append(sid)

    for k in k_values:
        top_k = set(dedup[:k])
        hit_cnt = len(top_k & ans_set)
        out[f"recall_any@{k}"] = 1.0 if hit_cnt > 0 else 0.0
        out[f"recall_all@{k}"] = 1.0 if hit_cnt == len(ans_set) else 0.0
        out[f"recall_frac@{k}"] = hit_cnt / len(ans_set)

    mrr = 0.0
    for rank, sid in enumerate(dedup[:5], start=1):
        if sid in ans_set:
            mrr = 1.0 / rank
            break
    out["mrr@5"] = mrr

    dcg = 0.0
    for rank, sid in enumerate(dedup[:5], start=1):
        if sid in ans_set:
            dcg += 1.0 / math.log2(rank + 1)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(ans_set), 5) + 1))
    out["ndcg@5"] = (dcg / idcg) if idcg > 0 else 0.0
    return out


def _build_judge_prompt(item: dict[str, Any], hypothesis: str) -> str:
    """Official LongMemEval evaluation prompt templates by question type & abstention."""
    qid = str(item["question_id"])
    qtype = str(item["question_type"])
    question = str(item["question"])
    answer = str(item["answer"])

    if qid.endswith("_abs"):
        return (
            "I will give you an unanswerable question, an explanation, and a response from a model. "
            "Please answer yes if the model correctly identifies the question as unanswerable "
            "(i.e. says the information was not mentioned, is unknown, or cannot be determined from history). "
            "The model could say that the information is incomplete, or some other information is given "
            "but the asked information is not. Answer no if the model hallucinates or guesses an answer.\n\n"
            f"Question: {question}\n"
            f"Explanation / Reference: {answer}\n"
            f"Model Response: {hypothesis}\n\n"
            "First give a 1-sentence reason, then on the final line write ONLY 'VERDICT: YES' or 'VERDICT: NO'."
        )
    if qtype == "temporal-reasoning":
        return (
            "I will give you a question, a correct answer, and a response from a model. "
            "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
            "If the response is equivalent to the correct answer or contains all the intermediate steps "
            "to get the correct answer, you should also answer yes. Do not penalize off-by-one errors "
            "for the number of days/weeks/months. If the response only contains a subset of the information "
            "required by the answer, answer no.\n\n"
            f"Question: {question}\n"
            f"Correct Answer: {answer}\n"
            f"Model Response: {hypothesis}\n\n"
            "First give a 1-sentence reason, then on the final line write ONLY 'VERDICT: YES' or 'VERDICT: NO'."
        )
    if qtype == "knowledge-update":
        return (
            "I will give you a question, a correct answer, and a response from a model. "
            "Please answer yes if the response contains the correct updated answer. Otherwise, answer no. "
            "If the response contains some previous/outdated information along with an updated answer, "
            "the response should be considered as correct as long as the updated answer is clearly the final answer.\n\n"
            f"Question: {question}\n"
            f"Correct Answer: {answer}\n"
            f"Model Response: {hypothesis}\n\n"
            "First give a 1-sentence reason, then on the final line write ONLY 'VERDICT: YES' or 'VERDICT: NO'."
        )
    if qtype == "single-session-preference":
        return (
            "I will give you a question, a rubric for desired personalized response, and a response from a model. "
            "Please answer yes if the response satisfies the desired rubric / reflects the user's stated preference. "
            "Otherwise, answer no. The model does not need to reflect all points verbatim; capturing the core preference is sufficient.\n\n"
            f"Question: {question}\n"
            f"Rubric / Reference: {answer}\n"
            f"Model Response: {hypothesis}\n\n"
            "First give a 1-sentence reason, then on the final line write ONLY 'VERDICT: YES' or 'VERDICT: NO'."
        )
    return (
        "I will give you a question, a correct answer, and a response from a model. "
        "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
        "If the response is equivalent to the correct answer or contains all the intermediate steps "
        "to get the correct answer, you should also answer yes. If the response only contains a subset "
        "of the information required by the answer, answer no.\n\n"
        f"Question: {question}\n"
        f"Correct Answer: {answer}\n"
        f"Model Response: {hypothesis}\n\n"
        "First give a 1-sentence reason, then on the final line write ONLY 'VERDICT: YES' or 'VERDICT: NO'."
    )


def _call_judge(judge_model: DeepSeekModel, item: dict[str, Any], hypothesis: str) -> tuple[bool, str]:
    import time
    prompt = _build_judge_prompt(item, hypothesis)
    ctx = ModelContext(
        strategy="full",
        system_prompt="You are a strict, impartial benchmark evaluator.",
        history_summary=None,
        recent_turns=(),
        current_turn=(UserMessage(prompt),),
        tools=(),
    )
    last_exc: Exception | None = None
    for attempt in range(4):
        try:
            reply = judge_model(ctx)
            text = reply.content.strip()
            m = re.search(r"VERDICT\s*:\s*(YES|NO)", text, flags=re.IGNORECASE)
            if m:
                passed = m.group(1).upper() == "YES"
            else:
                passed = text.casefold().startswith("yes")
            return passed, clip_text(text.replace("\n", " "), 240)
        except Exception as exc:
            last_exc = exc
            if attempt < 3:
                time.sleep(1.5 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def _answer_question(
    qa_model: OpenAICompatibleModel,
    item: dict[str, Any],
    refs: tuple[RetrievedReference, ...],
    *,
    attach_session_dates: dict[str, str] | None = None,
    system_prompt: str = QA_SYSTEM_PROMPT,
) -> str:
    """Use native harness context assembly (with_retrieved_references) + local qwen3:8b to answer."""
    enriched_refs: list[RetrievedReference] = []
    for ref in refs:
        if attach_session_dates and ref.source in attach_session_dates:
            sdate = attach_session_dates[ref.source]
            enriched_refs.append(RetrievedReference(f"{ref.source} (date={sdate})", ref.excerpt, ref.kind))
        else:
            enriched_refs.append(ref)

    strat = with_retrieved_references(RecentTurnsStrategy(ExtractiveHistorySummarizer()), tuple(enriched_refs))
    user_q = f"Current Date: {item['question_date']}\nQuestion: {item['question']}"
    ctx = strat.assemble((UserMessage(user_q),), system_prompt=system_prompt, tools=())
    reply = qa_model(ctx)
    return reply.content.strip()


def _attribute_failure(
    *,
    is_abs: bool,
    qa_passed: bool,
    recall_any_5: float,
    recall_all_5: float,
    retrieved_count: int,
) -> str:
    if qa_passed:
        return "passed"
    if is_abs:
        return "failed_abstention_hallucination" if retrieved_count > 0 else "failed_abstention_no_ref"
    if recall_any_5 == 0.0:
        return "retrieval_miss"
    if recall_all_5 < 1.0:
        return "partial_evidence_retrieval"
    return "evidence_retrieved_but_qa_failed"


def _aggregate_mode(records: list[dict[str, Any]]) -> dict[str, Any]:
    non_abs = [r for r in records if not r["is_abs"]]
    abs_recs = [r for r in records if r["is_abs"]]

    def _avg(lst: list[dict[str, Any]], key: str) -> float:
        vals = [float(x[key]) for x in lst if key in x and x[key] is not None]
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    by_category: dict[str, dict[str, Any]] = {}
    for cat in CORE_CATEGORIES:
        sub = [r for r in non_abs if r["question_type"] == cat]
        if not sub:
            continue
        by_category[cat] = {
            "count": len(sub),
            "recall_any@1": _avg(sub, "recall_any@1"),
            "recall_any@3": _avg(sub, "recall_any@3"),
            "recall_any@5": _avg(sub, "recall_any@5"),
            "recall_all@5": _avg(sub, "recall_all@5"),
            "mrr@5": _avg(sub, "mrr@5"),
            "ndcg@5": _avg(sub, "ndcg@5"),
            "qa_accuracy": _avg(sub, "qa_passed"),
        }

    failure_breakdown: dict[str, int] = defaultdict(int)
    for r in records:
        if r.get("failure_attribution"):
            failure_breakdown[str(r["failure_attribution"])] += 1

    abs_non_empty_rate = round(
        sum(1 for r in abs_recs if r["retrieved_count"] > 0) / len(abs_recs), 4
    ) if abs_recs else 0.0

    return {
        "total_questions": len(records),
        "answerable_questions": len(non_abs),
        "abstention_questions": len(abs_recs),
        "overall_retrieval": {
            "recall_any@1": _avg(non_abs, "recall_any@1"),
            "recall_any@3": _avg(non_abs, "recall_any@3"),
            "recall_any@5": _avg(non_abs, "recall_any@5"),
            "recall_all@5": _avg(non_abs, "recall_all@5"),
            "mrr@5": _avg(non_abs, "mrr@5"),
            "ndcg@5": _avg(non_abs, "ndcg@5"),
            "avg_index_ms": round(sum(r["index_ms"] for r in records) / max(1, len(records)), 2),
            "avg_query_ms": round(sum(r["query_ms"] for r in records) / max(1, len(records)), 2),
        },
        "abstention": {
            "count": len(abs_recs),
            "false_retrieval_rate": abs_non_empty_rate,
            "qa_abstention_accuracy": _avg(abs_recs, "qa_passed"),
        },
        "overall_qa_accuracy_answerable": _avg(non_abs, "qa_passed"),
        "overall_qa_accuracy_all": _avg(records, "qa_passed"),
        "by_category": by_category,
        "failure_breakdown": dict(sorted(failure_breakdown.items())),
    }


def _load_deepseek_key() -> str:
    env_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if env_key:
        return env_key
    key_path = Path("~/.deepseek_key").expanduser()
    if key_path.is_file():
        return key_path.read_text(encoding="utf-8").strip()
    raise RuntimeError("未找到 DeepSeek API Key（请设置 DEEPSEEK_API_KEY 或 ~/.deepseek_key）。")


def run_mode_eval(
    mode: str,
    subset: list[dict[str, Any]],
    *,
    embedder: CachedEmbeddingProvider | None,
    qa_model: OpenAICompatibleModel | None,
    judge_model: DeepSeekModel | None,
    out_dir: Path,
    limit_k: int = 5,
    resume: bool = True,
) -> list[dict[str, Any]]:
    jsonl_path = out_dir / f"{mode}_results.jsonl"
    done_by_qid: dict[str, dict[str, Any]] = {}
    if resume and jsonl_path.is_file():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done_by_qid[str(rec["question_id"])] = rec

    results: list[dict[str, Any]] = []
    for idx, item in enumerate(subset, start=1):
        qid = str(item["question_id"])
        if qid in done_by_qid:
            results.append(done_by_qid[qid])
            continue

        is_abs = qid.endswith("_abs")
        qtype = str(item["question_type"])
        question = str(item["question"])
        ans_sids = [str(x) for x in item.get("answer_session_ids", [])]

        with tempfile.TemporaryDirectory(prefix=f"lme-{mode}-") as td:
            root = Path(td)
            sdir = root / "sessions"
            embed_date = mode in {"v3_session_enhanced", "v4_dual_track_memory"}
            file_to_sid = _write_haystack_sessions(item, sdir, embed_date_in_first_turn=embed_date)
            file_to_date = {
                _safe_filename(str(sid), i): str(sdate)
                for i, (sid, sdate) in enumerate(zip(item["haystack_session_ids"], item["haystack_dates"], strict=True))
            }

            t_idx0 = perf_counter()
            ranked_sids: list[str] = []
            if mode == "legacy_user_lexical":
                index_ms = 0.0
                t_q0 = perf_counter()
                refs = _legacy_retrieve_top_k(sdir, question, limit=limit_k)
                query_ms = (perf_counter() - t_q0) * 1000.0
                ranked_sids = [file_to_sid.get(r.source, r.source) for r in refs]
            elif mode == "v3_session_lexical":
                sindex = SessionSummaryIndex(
                    root / "session_index.sqlite3",
                    chunk_long_messages=False,
                    max_excerpt_chars=MAX_EXCERPT_CHARS,
                    max_chunks_per_session=1,
                )
                sindex.sync(sdir, provider=None)
                index_ms = (perf_counter() - t_idx0) * 1000.0
                t_q0 = perf_counter()
                refs = sindex.retrieve(sdir, question, allow_local=True, provider=None, limit=limit_k, min_score=0.25)
                query_ms = (perf_counter() - t_q0) * 1000.0
                ranked_sids = [file_to_sid.get(r.source, r.source) for r in refs]
            elif mode == "v3_session_hybrid":
                assert embedder is not None
                sindex = SessionSummaryIndex(
                    root / "session_index.sqlite3",
                    chunk_long_messages=False,
                    max_excerpt_chars=MAX_EXCERPT_CHARS,
                    max_chunks_per_session=1,
                )
                sindex.sync(sdir, provider=embedder, model_name=DEFAULT_EMBEDDING_MODEL)
                index_ms = (perf_counter() - t_idx0) * 1000.0
                t_q0 = perf_counter()
                refs = sindex.retrieve(
                    sdir, question, allow_local=True, provider=embedder,
                    model_name=DEFAULT_EMBEDDING_MODEL, limit=limit_k, min_score=0.25,
                )
                query_ms = (perf_counter() - t_q0) * 1000.0
                ranked_sids = [file_to_sid.get(r.source, r.source) for r in refs]
            elif mode == "v3_session_enhanced":
                assert embedder is not None
                sindex = SessionSummaryIndex(
                    root / "session_index.sqlite3",
                    chunk_long_messages=True,
                    chunk_chars=800,
                    chunk_overlap=120,
                    max_excerpt_chars=1600,
                    max_chunks_per_session=2,
                )
                sindex.sync(sdir, provider=embedder, model_name=DEFAULT_EMBEDDING_MODEL)
                index_ms = (perf_counter() - t_idx0) * 1000.0
                t_q0 = perf_counter()
                refs = sindex.retrieve(
                    sdir, question, allow_local=True, provider=embedder,
                    model_name=DEFAULT_EMBEDDING_MODEL, limit=limit_k, min_score=0.25,
                )
                query_ms = (perf_counter() - t_q0) * 1000.0
                ranked_sids = [file_to_sid.get(r.source, r.source) for r in refs]
            elif mode == "v4_dual_track_memory":
                assert embedder is not None
                sindex = SessionSummaryIndex(root / "session_index.sqlite3")
                sindex.sync(sdir, provider=embedder, model_name=DEFAULT_EMBEDDING_MODEL)
                index_ms = (perf_counter() - t_idx0) * 1000.0
                t_q0 = perf_counter()
                dual = DualTrackMemoryRetriever(
                    session_index=sindex,
                    session_dir=sdir,
                    embedding_provider=embedder,
                    embedding_model=DEFAULT_EMBEDDING_MODEL,
                    distill_model=qa_model,
                    session_limit=limit_k,
                    min_session_score=0.35,
                    min_session_top_score=0.42,
                    relative_score_ratio=0.72,
                    chronological_sessions=True,
                )
                dual_res = dual.retrieve(
                    question,
                    current_date=str(item["question_date"]),
                    allow_local=True,
                )
                query_ms = (perf_counter() - t_q0) * 1000.0
                refs = dual_res.references
                # Rank session hits by relevance score (not chronological order) for fair MRR/NDCG@K!
                scored_by_rel = sorted(dual_res.session_hits, key=lambda h: (-h.score, h.source))
                ranked_sids = [file_to_sid.get(h.source, h.source) for h in scored_by_rel]
            else:
                raise ValueError(f"Unknown mode: {mode}")

        rmetrics = _compute_retrieval_metrics(ranked_sids, ans_sids)

        qa_answer: str | None = None
        qa_passed: bool | None = None
        judge_reason: str | None = None
        attribution: str | None = None

        if qa_model is not None and judge_model is not None:
            attach_dates = file_to_date if mode in {"v3_session_enhanced", "v4_dual_track_memory"} else None
            sys_prompt = DUAL_TRACK_QA_SYSTEM_PROMPT if mode == "v4_dual_track_memory" else QA_SYSTEM_PROMPT
            qa_answer = _answer_question(
                qa_model, item, refs, attach_session_dates=attach_dates, system_prompt=sys_prompt,
            )
            qa_passed, judge_reason = _call_judge(judge_model, item, qa_answer)
            attribution = _attribute_failure(
                is_abs=is_abs,
                qa_passed=qa_passed,
                recall_any_5=rmetrics.get("recall_any@5", 0.0),
                recall_all_5=rmetrics.get("recall_all@5", 0.0),
                retrieved_count=len(refs),
            )

        rec: dict[str, Any] = {
            "question_id": qid,
            "question_type": qtype,
            "is_abs": is_abs,
            "question": question,
            "question_date": item["question_date"],
            "reference_answer": str(item["answer"]),
            "num_haystack_sessions": len(item["haystack_sessions"]),
            "answer_session_ids": ans_sids,
            "retrieved_session_ids": ranked_sids,
            "retrieved_count": len(refs),
            "index_ms": round(index_ms, 2),
            "query_ms": round(query_ms, 2),
            **rmetrics,
            "qa_answer": qa_answer,
            "qa_passed": (1.0 if qa_passed else 0.0) if qa_passed is not None else None,
            "judge_reason": judge_reason,
            "failure_attribution": attribution,
        }
        results.append(rec)
        with jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

        status_str = (
            f"QA={'PASS' if qa_passed else 'FAIL'}({attribution})"
            if qa_passed is not None
            else f"R@5={'HIT' if rmetrics.get('recall_all@5', 0) == 1.0 else ('PARTIAL' if rmetrics.get('recall_any@5', 0) > 0 else 'MISS')}"
        )
        print(
            f"  [{mode}] [{idx:02d}/{len(subset)}] {qid} ({qtype}{'/ABS' if is_abs else ''}) "
            f"| {status_str} | idx={index_ms:.0f}ms q={query_ms:.0f}ms",
            file=sys.stderr,
            flush=True,
        )

    return results


def main() -> int:
    default_local_v1 = f"{DEFAULT_EMBEDDING_BASE_URL.rstrip('/')}/v1"
    parser = argparse.ArgumentParser(description="Run Open-Source LongMemEval-S Benchmark.")
    parser.add_argument("--dataset", default="benchmarks/raw/longmemeval/longmemeval_s_cleaned.json")
    parser.add_argument("--output-dir", default="experiments/longmemeval_s_60")
    parser.add_argument("--per-category", type=int, default=8, help="Answerable items per core category (x6)")
    parser.add_argument("--abs-count", type=int, default=12, help="Abstention (_abs) items")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--modes",
        default="legacy_user_lexical,v3_session_lexical,v3_session_hybrid",
        help="Comma-separated modes: legacy_user_lexical,v3_session_lexical,v3_session_hybrid,v3_session_enhanced",
    )
    parser.add_argument("--qa-modes", default="legacy_user_lexical,v3_session_hybrid", help="Modes to run end-to-end QA + Judge")
    parser.add_argument("--skip-qa", action="store_true", help="Only run retrieval metrics without QA/Judge")
    parser.add_argument("--model-base-url", default=default_local_v1)
    parser.add_argument("--embedding-base-url", default=DEFAULT_EMBEDDING_BASE_URL)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    dataset_path = Path(args.dataset).expanduser().resolve()
    if not dataset_path.is_file():
        raise FileNotFoundError(f"LongMemEval dataset not found: {dataset_path}")

    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_items = json.loads(dataset_path.read_text(encoding="utf-8"))
    subset = sample_stratified_subset(
        raw_items, per_category=args.per_category, abs_count=args.abs_count, seed=args.seed,
    )
    manifest = {
        "source": "xiaowu0162/longmemeval-cleaned (longmemeval_s_cleaned.json)",
        "seed": args.seed,
        "total_selected": len(subset),
        "per_category": args.per_category,
        "abs_count": args.abs_count,
        "question_ids": [str(x["question_id"]) for x in subset],
    }
    (out_dir / "subset_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    qa_modes = set() if args.skip_qa else {m.strip() for m in args.qa_modes.split(",") if m.strip()}

    raw_embedder = OllamaEmbeddingProvider(model=DEFAULT_EMBEDDING_MODEL, base_url=args.embedding_base_url)
    embedder = CachedEmbeddingProvider(raw_embedder, out_dir / "embed_cache.sqlite3", DEFAULT_EMBEDDING_MODEL)

    qa_model = (
        OpenAICompatibleModel(
            model="qwen3:8b",
            base_url=args.model_base_url,
            temperature=0.0,
            reasoning_effort="none",
            max_output_tokens=640,
            timeout=120,
        )
        if qa_modes
        else None
    )
    judge_model = (
        DeepSeekModel(
            model="deepseek-chat",
            api_key=_load_deepseek_key(),
            temperature=0.0,
            max_output_tokens=256,
            timeout=60,
        )
        if qa_modes
        else None
    )

    report_path = out_dir / "longmemeval_report.json"
    report: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8")) if (not args.no_resume and report_path.is_file()) else {}
    report["manifest"] = manifest

    for mode in modes:
        print(f"=== Running LongMemEval-S mode: {mode} (QA={'ON' if mode in qa_modes else 'OFF'}) ===", file=sys.stderr, flush=True)
        recs = run_mode_eval(
            mode,
            subset,
            embedder=embedder if any(k in mode for k in ("hybrid", "enhanced", "dual_track")) else None,
            qa_model=qa_model if mode in qa_modes else None,
            judge_model=judge_model if mode in qa_modes else None,
            out_dir=out_dir,
            resume=not args.no_resume,
        )
        report[mode] = _aggregate_mode(recs)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"Embedding cache stats: hits={embedder.cache_hits}, misses={embedder.cache_misses}",
        file=sys.stderr,
        flush=True,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
