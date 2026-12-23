"""Dual-Track Long-Term Memory Engine combining Markdown-First structured memory and chronological session chunks.

Track 1: Structured Markdown long-term memory (MemoryStoreV3 + HybridMemoryRetriever).
Track 2: Fine-grained sliding-window cross-session evidence (SessionSummaryIndex),
         filtered by adaptive score-margin gating and ordered chronologically (oldest -> newest).
Optional Timeline Distillation: synthesizes explicit timeline updates, multi-session item lists,
and implicit user preferences from retrieved chronological session excerpts without fabrication.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..agent_loop import Model
from ..context import ModelContext, RetrievedReference, clip_text
from ..embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingProvider
from ..session import UserMessage
from .retriever import HybridMemoryResult, HybridMemoryRetriever
from .schema import MemoryStoreV3, contains_secret
from .session_index import SessionRetrievalHit, SessionSummaryIndex

_DISTILL_SYSTEM_PROMPT = """You are a precise memory timeline synthesizer.
Given a user's current query, optional current date, and chronologically ordered excerpts from past conversations (oldest first, newest last), extract ONLY the concrete facts, latest state updates, dated events, or user preferences explicitly present in the excerpts that are relevant to the query.

Strict Rules:
1. Chronological updates: If a fact/count/preference changed across dates, explicitly note the earlier value and clearly mark the LATEST value from the most recent date.
2. Multi-session aggregation: If relevant items or events appear across multiple sessions, list each item with its source date and exact count/details clearly.
3. User preferences & context: If the query asks for recommendations, advice, or tips, extract the user's relevant existing setup, habits, likes/dislikes, or constraints from the excerpts so the assistant can personalize its advice.
4. Zero hallucination: NEVER invent facts not present in the excerpts. If NONE of the excerpts contain information relevant to the query (even indirectly for personalization), output ONLY the exact token: NO_RELEVANT_MEMORY
5. Keep output concise (at most 8 bullet points, plain text)."""


@dataclass(frozen=True, slots=True)
class DualTrackRetrievalResult:
    """Unified retrieval output fusing structured Markdown memory and chronological session evidence."""

    references: tuple[RetrievedReference, ...]
    memory_result: HybridMemoryResult | None
    session_hits: tuple[SessionRetrievalHit, ...]
    distilled_note: str | None = None
    local_only: bool = False


class DualTrackMemoryRetriever:
    """Coordinate Track 1 (Markdown structured memory) and Track 2 (chronological session chunks)."""

    def __init__(
        self,
        *,
        memory_retriever: HybridMemoryRetriever | None = None,
        project_store: MemoryStoreV3 | None = None,
        global_store: MemoryStoreV3 | None = None,
        session_index: SessionSummaryIndex | None = None,
        session_dir: Path | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        distill_model: Model | None = None,
        memory_limit: int = 4,
        session_limit: int = 5,
        min_session_score: float = 0.28,
        min_session_top_score: float = 0.0,
        relative_score_ratio: float = 0.72,
        chronological_sessions: bool = True,
    ) -> None:
        self.memory_retriever = memory_retriever
        self.project_store = project_store
        self.global_store = global_store
        self.session_index = session_index
        self.session_dir = session_dir
        self.embedding_provider = embedding_provider
        self.embedding_model = embedding_model
        self.distill_model = distill_model
        self.memory_limit = memory_limit
        self.session_limit = session_limit
        self.min_session_score = min_session_score
        self.min_session_top_score = min_session_top_score
        self.relative_score_ratio = relative_score_ratio
        self.chronological_sessions = chronological_sessions

    def _distill_timeline(
        self,
        query: str,
        hits: tuple[SessionRetrievalHit, ...],
        *,
        current_date: str | None = None,
    ) -> str | None:
        if self.distill_model is None or not hits:
            return None
        blocks: list[str] = []
        for idx, hit in enumerate(hits, start=1):
            date_tag = f"date={hit.session_date}" if hit.session_date else "date=unknown"
            blocks.append(f"[Session {idx} | {date_tag} | {hit.source}]\n{hit.excerpt}")
        header = f"Current Date: {current_date}\n" if current_date else ""
        user_msg = f"{header}Current Query: {query}\n\nChronological Past Excerpts:\n" + "\n\n".join(blocks)
        ctx = ModelContext(
            strategy="single_shot",
            system_prompt=_DISTILL_SYSTEM_PROMPT,
            tools=(),
            history_summary=None,
            recent_turns=(),
            current_turn=(UserMessage(user_msg),),
        )
        try:
            reply = self.distill_model(ctx)
        except Exception:
            return None
        cleaned = re.sub(r"<think>.*?</think>", "", reply.content, flags=re.DOTALL).strip()
        if not cleaned or "NO_RELEVANT_MEMORY" in cleaned or contains_secret(cleaned):
            return None
        return clip_text(cleaned, 1200)

    def retrieve(
        self,
        prompt: str,
        *,
        current_session: str | None = None,
        current_date: str | None = None,
        allow_local: bool = False,
        on_local_reference: Callable[[], None] | None = None,
        update_access: bool = True,
    ) -> DualTrackRetrievalResult:
        mem_res: HybridMemoryResult | None = None
        mem_refs: list[RetrievedReference] = []
        used_local = False

        # Track 1: Structured Markdown-First Long-Term Memory
        if self.memory_retriever is not None and (self.project_store is not None or self.global_store is not None):
            mem_res = self.memory_retriever.retrieve(
                prompt,
                self.project_store,
                self.global_store,
                allow_local=allow_local,
                limit=self.memory_limit,
                update_access=update_access,
            )
            mem_refs.extend(mem_res.references)
            if mem_res.local_only:
                used_local = True

        # Track 2: Fine-grained Chronological Cross-Session Evidence with Adaptive Noise Gate
        session_hits: tuple[SessionRetrievalHit, ...] = ()
        if self.session_index is not None and self.session_dir is not None:
            session_hits = self.session_index.retrieve_scored(
                self.session_dir,
                prompt,
                current_session=current_session,
                allow_local=allow_local,
                provider=self.embedding_provider,
                model_name=self.embedding_model,
                limit=self.session_limit,
                min_score=self.min_session_score,
                min_top_score=self.min_session_top_score,
                relative_score_ratio=self.relative_score_ratio,
                chronological=self.chronological_sessions,
            )
            if any(h.local_only for h in session_hits):
                used_local = True

        # Optional Timeline Distillation fusing chronological updates, multi-session counts & preferences
        distilled_note = self._distill_timeline(prompt, session_hits, current_date=current_date)

        combined: list[RetrievedReference] = []
        if distilled_note:
            combined.append(
                RetrievedReference("memory:distilled_timeline", distilled_note, kind="memory")
            )
        combined.extend(mem_refs)
        combined.extend(h.to_reference() for h in session_hits)

        if used_local and on_local_reference is not None:
            on_local_reference()

        return DualTrackRetrievalResult(
            references=tuple(combined),
            memory_result=mem_res,
            session_hits=session_hits,
            distilled_note=distilled_note,
            local_only=used_local,
        )
