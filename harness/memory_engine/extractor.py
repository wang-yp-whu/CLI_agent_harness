"""Turn-end and task-end long-term memory extraction with secret filtering."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from ..agent_loop import Model
from ..context import ModelContext
from ..session import UserMessage
from .schema import MemoryKind, contains_secret

_EXTRACTOR_SYSTEM_PROMPT = """你是一位资深的 Coding Agent 记忆管理器，负责从一次用户对话或编程任务摘要中提取真正具有**跨会话长期复用价值**的记忆条目。

提取规则：
1. 只提取两类高价值记忆：
   - `semantic`：稳定的项目规范、架构位置、环境版本、用户偏好或约束（如“该项目使用 Python 3.13 和 pytest”、“鉴权中间件位于 auth/jwt.py”）。
   - `episodic`：可复用的排障教训或调试经验（如“遇到编辑冲突时需先 read_file 复核最新缩进”），绝对禁止记录一次性闲聊或具体题目答案。
2. 若本轮无任何值得长期记住的新信息，直接返回空数组 `[]`。
3. 严禁提取任何 API Key、密码、Token 等敏感凭据。
4. 仅输出合法 JSON 数组（最多 3 条），每项格式：
[
  {
    "key": "简短规范主题键（中英均可，<=60字）",
    "value": "精炼事实或可复用经验（<=300字）",
    "kind": "semantic 或 episodic",
    "tags": ["tag1", "tag2"],
    "importance": 0.75,
    "confidence": 0.85,
    "action_hint": "ADD 或 UPDATE 或 INVALIDATE"
  }
]
"""


@dataclass(frozen=True, slots=True)
class MemoryCandidate:
    """Extracted memory candidate before conflict consolidation."""

    key: str
    value: str
    kind: MemoryKind = "semantic"
    tags: tuple[str, ...] = ()
    importance: float = 0.7
    confidence: float = 0.8
    source: str = "auto_extract"
    local_only: bool = False
    action_hint: str = "ADD"


def _extract_json_array(text: str) -> list[dict[str, object]]:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    fenced = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", cleaned, flags=re.DOTALL)
    if fenced:
        cleaned = fenced.group(1)
    else:
        start = cleaned.find("[")
        end = cleaned.rfind("]")
        if start >= 0 and end > start:
            cleaned = cleaned[start : end + 1]
    parsed = json.loads(cleaned)
    if not isinstance(parsed, list):
        raise ValueError("MemoryExtractor 输出必须是 JSON 数组。")
    return [dict(item) for item in parsed if isinstance(item, dict)]


class MemoryExtractor:
    """Extract reusable semantic facts and episodic lessons from completed interactions."""

    def __init__(self, model: Model, *, max_items: int = 3) -> None:
        self.model = model
        self.max_items = max(1, max_items)

    def extract(
        self,
        *,
        user_prompt: str,
        assistant_reply: str,
        modified_files: tuple[str, ...] = (),
        verifier_summary: str = "",
        source: str = "auto_extract",
        local_only: bool = False,
    ) -> tuple[MemoryCandidate, ...]:
        parts = [f"用户输入：\n{user_prompt.strip()[:800]}"]
        if assistant_reply.strip():
            parts.append(f"助手结论：\n{assistant_reply.strip()[:800]}")
        if modified_files:
            parts.append(f"修改文件：{', '.join(modified_files[:8])}")
        if verifier_summary.strip():
            parts.append(f"验证摘要：\n{verifier_summary.strip()[:500]}")

        context = ModelContext(
            strategy="single_shot",
            system_prompt=_EXTRACTOR_SYSTEM_PROMPT,
            tools=(),
            history_summary=None,
            recent_turns=(),
            current_turn=(UserMessage("\n\n".join(parts)),),
        )
        reply = self.model(context)
        try:
            raw_items = _extract_json_array(reply.content)
        except (ValueError, json.JSONDecodeError):
            return ()

        results: list[MemoryCandidate] = []
        for item in raw_items[: self.max_items]:
            key = str(item.get("key", "")).strip()
            value = str(item.get("value", "")).strip()
            if not key or not value or contains_secret(key) or contains_secret(value):
                continue
            kind = str(item.get("kind", "semantic")).strip().lower()
            if kind not in {"semantic", "episodic"}:
                kind = "semantic"
            raw_tags = item.get("tags", [])
            tags = tuple(str(t).strip() for t in raw_tags if str(t).strip())[:6] if isinstance(raw_tags, list) else ()
            importance = min(1.0, max(0.1, float(item.get("importance", 0.7))))
            confidence = min(1.0, max(0.1, float(item.get("confidence", 0.8))))
            hint = str(item.get("action_hint", "ADD")).strip().upper()
            if hint not in {"ADD", "UPDATE", "MERGE", "INVALIDATE"}:
                hint = "ADD"
            results.append(
                MemoryCandidate(
                    key=key[:100],
                    value=value[:800],
                    kind=kind,  # type: ignore[arg-type]
                    tags=tags,
                    importance=round(importance, 4),
                    confidence=round(confidence, 4),
                    source=source,
                    local_only=local_only,
                    action_hint=hint,
                )
            )
        return tuple(results)
