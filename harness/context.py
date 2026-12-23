"""Provider-independent context types and extension points."""

import json
from dataclasses import dataclass, fields, is_dataclass, replace
from typing import Literal, Protocol

from .session import AssistantMessage, Message, ToolResultMessage, UserMessage
from .system_prompt import load_system_prompt
from .tools import ToolDefinition


DEFAULT_SYSTEM_PROMPT = load_system_prompt()
DEFAULT_CONTEXT_STRATEGY = "recent5"
RECENT_TURN_LIMIT = 5
SUMMARY_TURN_LIMIT = 8
SUMMARY_EXCERPT_LIMIT = 120
TOOL_OUTPUT_LIMIT = 2000
TRUNCATION_MARKER = "\n…[已截断]…\n"


type Turn = tuple[Message, ...]


@dataclass(frozen=True, slots=True)
class TurnExcerpt:
    user: str
    assistant: str
    user_truncated: bool


@dataclass(frozen=True, slots=True)
class HistorySummary:
    """Old history as structured excerpts or free-form text from a summarizer."""

    excerpts: tuple[TurnExcerpt, ...] = ()
    omitted_turns: int = 0
    content: str | None = None


@dataclass(frozen=True, slots=True)
class RetrievedReference:
    source: str
    excerpt: str
    kind: Literal["session", "memory", "task_state"] = "session"


@dataclass(frozen=True, slots=True)
class ModelContext:
    strategy: str
    system_prompt: str
    tools: tuple[ToolDefinition, ...]
    history_summary: HistorySummary | None
    recent_turns: tuple[Turn, ...]
    current_turn: Turn
    retrieved_references: tuple[RetrievedReference, ...] = ()
    project_rules: str | None = None
    turn_skills: tuple[str, ...] = ()
    dynamic_layers_placement: Literal["before_history", "before_current_turn"] = "before_history"
    stable_tool_order: bool = False


class HistorySummarizer(Protocol):
    """Replaceable boundary for extractive or model-generated old-history summaries."""

    def summarize(self, turns: tuple[Turn, ...]) -> HistorySummary:
        """Summarize older turns in chronological order, with tool results clipped."""
        ...


class ContextStrategy(Protocol):
    """A replaceable policy for arranging history in a model context."""

    @property
    def name(self) -> str: ...

    def assemble(
        self,
        messages: tuple[Message, ...],
        *,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        tools: tuple[ToolDefinition, ...] = (),
    ) -> ModelContext: ...


def split_turns(messages: tuple[Message, ...]) -> tuple[Turn, ...]:
    """Group messages by user turn, keeping tool calls and results together."""
    starts = [index for index, message in enumerate(messages) if isinstance(message, UserMessage)]
    if not starts or starts[0] != 0:
        raise ValueError("对话必须从用户消息开始。")
    boundaries = (*starts, len(messages))
    return tuple(
        messages[boundaries[index]:boundaries[index + 1]]
        for index in range(len(starts))
    )


def clip_tool_results(turn: Turn) -> Turn:
    """Clip a model-facing copy; the original session output stays unchanged."""
    return tuple(
        replace(message, content=clip_text(message.content, TOOL_OUTPUT_LIMIT))
        if isinstance(message, ToolResultMessage) and len(message.content) > TOOL_OUTPUT_LIMIT
        else message
        for message in turn
    )


def clip_text(content: str, limit: int) -> str:
    if len(content) <= limit:
        return content
    if limit <= len(TRUNCATION_MARKER):
        return TRUNCATION_MARKER[:limit]
    remaining = limit - len(TRUNCATION_MARKER)
    head = (remaining + 1) // 2
    tail = remaining // 2
    return content[:head] + TRUNCATION_MARKER + content[len(content) - tail:]


def context_json_fields(value: object) -> dict[str, object]:
    """Serialize model-facing dataclasses, including each message's role."""
    if not is_dataclass(value) or isinstance(value, type):
        raise TypeError(f"无法序列化上下文字段：{type(value).__name__}")
    values = {field.name: getattr(value, field.name) for field in fields(value)}
    if isinstance(value, ModelContext) and not value.retrieved_references:
        del values["retrieved_references"]
    if isinstance(value, ModelContext) and value.project_rules is None:
        del values["project_rules"]
    if isinstance(value, ModelContext) and not value.turn_skills:
        del values["turn_skills"]
    if isinstance(value, ModelContext) and value.dynamic_layers_placement == "before_history":
        del values["dynamic_layers_placement"]
    if isinstance(value, ModelContext) and not value.stable_tool_order:
        del values["stable_tool_order"]
    if isinstance(value, RetrievedReference) and value.kind == "session":
        del values["kind"]
    if isinstance(value, ToolResultMessage):
        del values["receipt"]
    if isinstance(value, (UserMessage, AssistantMessage, ToolResultMessage)):
        return {"role": value.role, **values}
    return values


def context_input_json(value: object) -> bytes:
    """Encode the provider-independent input, excluding the strategy display label."""
    if isinstance(value, ModelContext):
        value = context_json_fields(value)
        del value["strategy"]
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=context_json_fields).encode("utf-8")
