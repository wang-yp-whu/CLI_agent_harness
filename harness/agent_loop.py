"""Provider-independent model/tool orchestration loop."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from .context import ContextStrategy, ModelContext
from .session import AssistantMessage, Session, UserMessage
from .tools import ToolRegistry


Model = Callable[[ModelContext], AssistantMessage]
ContextObserver = Callable[[ModelContext, int], None]
StopReason = Literal["final_answer", "max_rounds"]


@dataclass(frozen=True, slots=True)
class AgentRunResult:
    """Summary of one user turn driven by the agent loop."""

    stop_reason: StopReason
    model_calls: int
    tool_calls: int
    final_message: AssistantMessage | None

    @property
    def completed(self) -> bool:
        return self.stop_reason == "final_answer"


@dataclass(frozen=True, slots=True)
class AgentLoop:
    """Call a model repeatedly, executing its tool requests between calls."""

    model: Model
    tools: ToolRegistry
    strategy: ContextStrategy
    max_rounds: int = 8

    def __post_init__(self) -> None:
        if self.max_rounds < 1:
            raise ValueError("max_rounds 必须是正整数。")

    def run(
        self,
        session: Session,
        *,
        on_context: ContextObserver | None = None,
    ) -> AgentRunResult:
        """Run the current user turn until a final assistant message or limit."""
        if not session.messages or not isinstance(session.messages[-1], UserMessage):
            raise ValueError("Agent Loop 必须从一条新的用户消息开始。")

        tool_call_count = 0
        for round_number in range(1, self.max_rounds + 1):
            context = self.strategy.assemble(session.messages, tools=self.tools.definitions)
            if on_context is not None:
                on_context(context, round_number)

            reply = self.model(context)
            if not isinstance(reply, AssistantMessage):
                raise TypeError("模型必须返回 AssistantMessage。")
            session.append(reply)

            if not reply.tool_calls:
                return AgentRunResult(
                    stop_reason="final_answer",
                    model_calls=round_number,
                    tool_calls=tool_call_count,
                    final_message=reply,
                )

            for call in reply.tool_calls:
                session.append(self.tools.execute(call))
                tool_call_count += 1

        return AgentRunResult(
            stop_reason="max_rounds",
            model_calls=self.max_rounds,
            tool_calls=tool_call_count,
            final_message=None,
        )
