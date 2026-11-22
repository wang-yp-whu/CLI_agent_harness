"""Provider-independent messages and in-memory conversation history."""

from dataclasses import dataclass
from typing import ClassVar


type JSONValue = None | bool | int | float | str | list[JSONValue] | dict[str, JSONValue]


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


type Message = UserMessage | AssistantMessage | ToolResultMessage


class Session:
    """Store messages in the order they occurred within one CLI process."""

    def __init__(self) -> None:
        self._messages: list[Message] = []

    @property
    def messages(self) -> tuple[Message, ...]:
        return tuple(self._messages)

    def append(self, message: Message) -> None:
        self._messages.append(message)
