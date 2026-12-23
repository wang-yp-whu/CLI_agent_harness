"""Controlled agent tools for on-demand long-term memory search and pending proposals."""

from __future__ import annotations

from ..session import JSONValue
from ..tools import ToolDefinition, ToolRegistry
from .consolidator import MemoryConsolidator
from .extractor import MemoryCandidate
from .retriever import HybridMemoryRetriever
from .schema import MemoryKind, MemoryStoreV3


def register_memory_tools(
    registry: ToolRegistry,
    *,
    project_store: MemoryStoreV3,
    global_store: MemoryStoreV3 | None,
    retriever: HybridMemoryRetriever,
    consolidator: MemoryConsolidator,
    allow_local: bool,
    auto_confirm_proposals: bool = False,
) -> None:
    """Register read-only memory_search and guarded memory_propose tools."""

    def memory_search(arguments: dict[str, JSONValue]) -> JSONValue:
        query = str(arguments["query"])
        kind_raw = arguments.get("kind")
        kinds: frozenset[MemoryKind] | None = None
        if kind_raw in {"semantic", "episodic"}:
            kinds = frozenset({kind_raw})  # type: ignore[arg-type]
        limit = int(arguments.get("limit", 4))
        limit = max(1, min(8, limit))
        result = retriever.retrieve(
            query,
            project_store,
            global_store,
            allow_local=allow_local,
            limit=limit,
            kinds=kinds,
        )
        return {
            "mode": result.used_mode,
            "withheld": result.withheld,
            "hits": [
                {
                    "id": h.record.id,
                    "key": h.record.key,
                    "value": h.record.value,
                    "kind": h.record.kind,
                    "scope": h.record.scope,
                    "score": h.score,
                    "semantic_score": h.semantic_score,
                    "lexical_score": h.lexical_score,
                }
                for h in result.hits
            ],
        }

    def memory_propose(arguments: dict[str, JSONValue]) -> JSONValue:
        key = str(arguments["key"])
        value = str(arguments["value"])
        kind_raw = str(arguments.get("kind", "semantic"))
        kind: MemoryKind = "episodic" if kind_raw == "episodic" else "semantic"
        tags_raw = arguments.get("tags", [])
        tags = tuple(str(t) for t in tags_raw) if isinstance(tags_raw, list) else ()
        local_only = bool(arguments.get("local_only", False))
        candidate = MemoryCandidate(
            key=key,
            value=value,
            kind=kind,
            tags=tags,
            source="agent_proposal",
            local_only=local_only,
        )
        decision = consolidator.consolidate(
            project_store,
            candidate,
            target_status="active" if auto_confirm_proposals else "pending",
        )
        return {
            "action": decision.action,
            "status": decision.record.status if decision.record else "none",
            "record_id": decision.record.id if decision.record else None,
            "superseded_id": decision.superseded_id,
            "similarity": decision.similarity,
            "reason": decision.reason,
        }

    registry.register(
        ToolDefinition(
            name="memory_search",
            description="检索项目与全局长期记忆（包含语义事实规范与历史情景排障经验）。",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "要查询的问题、概念或技术关键词。"},
                    "kind": {"type": "string", "enum": ["semantic", "episodic"], "description": "可选，限定记忆类型。"},
                    "limit": {"type": "integer", "description": "返回条数上限（1-8，默认 4）。"},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        ),
        memory_search,
        effect="none",
    )
    registry.register(
        ToolDefinition(
            name="memory_propose",
            description="提议写入一条跨会话长期记忆（默认进入待确认池，经冲突消解后等待用户 /memory confirm）。",
            parameters={
                "type": "object",
                "properties": {
                    "key": {"type": "string", "description": "简短规范的主题键。"},
                    "value": {"type": "string", "description": "精炼的项目事实、偏好或可复用排障经验。"},
                    "kind": {"type": "string", "enum": ["semantic", "episodic"], "description": "记忆类型。"},
                    "tags": {"type": "array", "items": {"type": "string"}, "description": "可选标签数组。"},
                    "local_only": {"type": "boolean", "description": "若包含仅本地可见的隐私信息则设为 true。"},
                },
                "required": ["key", "value"],
                "additionalProperties": False,
            },
        ),
        memory_propose,
        requires_approval=False,
        effect="workspace_write",
    )
