"""Provider-independent messages and in-memory conversation history."""

from dataclasses import dataclass
from typing import ClassVar, Literal
from uuid import uuid4


type JSONValue = None | bool | int | float | str | list[JSONValue] | dict[str, JSONValue]
type ToolEffect = Literal["none", "workspace_write", "external", "external_read", "unknown"]


@dataclass(frozen=True, slots=True)
class ToolReceipt:
    """Local execution evidence, not part of the model's tool-result protocol."""

    source: Literal["runtime", "human"]
    status: str
    effect: ToolEffect = "unknown"
    path: str | None = None
    verified: bool = False


@dataclass(frozen=True, slots=True)
class UserMessage:
    role: ClassVar[str] = "user"

    content: str


@dataclass(frozen=True, slots=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, JSONValue]


@dataclass(frozen=True, slots=True)
class AssistantMessage:
    role: ClassVar[str] = "assistant"

    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()


@dataclass(frozen=True, slots=True)
class ToolResultMessage:
    role: ClassVar[str] = "tool"

    tool_call_id: str
    content: str
    is_error: bool = False
    receipt: ToolReceipt | None = None


type Message = UserMessage | AssistantMessage | ToolResultMessage


class Session:
    """Store messages in the order they occurred within one CLI process."""

    def __init__(self) -> None:
        self._messages: list[Message] = []
        self.id = uuid4().hex
        self.last_checkpoint: str | None = None
        self.created_at: str | None = None
        self.local_only = False

    @property
    def messages(self) -> tuple[Message, ...]:
        return tuple(self._messages)

    def append(self, message: Message) -> None:
        self._messages.append(message)
