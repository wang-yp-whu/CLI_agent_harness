"""Provider-independent model/tool orchestration loop."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

from .context import DEFAULT_SYSTEM_PROMPT, ContextStrategy, ModelContext
from .hooks import HookEvent, Hooks
from .permissions import ApprovalCallback, PermissionAction, PermissionPolicy, denied_tool_result
from .session import AssistantMessage, Session, ToolResultMessage, UserMessage
from .tools import ToolRegistry


Model = Callable[[ModelContext], AssistantMessage]
ContextObserver = Callable[[ModelContext, int], None]
RunFields = dict[str, str | int | bool | None]
RunObserver = Callable[[str, RunFields], None]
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
    hooks: Hooks | None = None
    permissions: PermissionPolicy | None = None
    approve_tool: ApprovalCallback | None = None
    system_prompt: str = DEFAULT_SYSTEM_PROMPT

    def __post_init__(self) -> None:
        if self.max_rounds < 1:
            raise ValueError("max_rounds 必须是正整数。")

    def run(
        self,
        session: Session,
        *,
        on_context: ContextObserver | None = None,
        on_event: RunObserver | None = None,
    ) -> AgentRunResult:
        """Run the current user turn until a final assistant message or limit."""
        if not session.messages or not isinstance(session.messages[-1], UserMessage):
            raise ValueError("Agent Loop 必须从一条新的用户消息开始。")

        def emit(event: str, **fields: str | int | bool | None) -> None:
            if on_event is not None:
                on_event(event, fields)

        model_calls = tool_calls = 0
        stop_reason = "error"
        started = perf_counter()
        emit("run_start", max_rounds=self.max_rounds)
        try:
            for round_number in range(1, self.max_rounds + 1):
                definitions = self.tools.definitions
                context = self.strategy.assemble(
                    session.messages, system_prompt=self.system_prompt, tools=definitions,
                )
                if on_context is not None:
                    on_context(context, round_number)

                model_calls += 1
                stop_reason = "model_error"
                with _observe_call(on_event, "model", {"round": round_number}):
                    reply = self.model(context)
                    if not isinstance(reply, AssistantMessage):
                        raise TypeError("模型必须返回 AssistantMessage。")
                stop_reason = "error"
                session.append(reply)

                if not reply.tool_calls:
                    stop_reason = "final_answer"
                    return AgentRunResult("final_answer", model_calls, tool_calls, reply)

                # Unknown names originate from the model and may contain arbitrary text.
                registered_names = {tool.name for tool in definitions}
                for call in reply.tool_calls:
                    tool_calls += 1
                    tool_name = call.name if call.name in registered_names else None
                    fields: RunFields = {
                        "round": round_number,
                        "index": tool_calls,
                        "tool": tool_name,
                    }
                    with _observe_call(on_event, "tool", fields) as outcome:
                        status = "error"
                        try:
                            if self.hooks is not None and not self.hooks.before_tool(tool_name):
                                tool_result = ToolResultMessage(
                                    tool_call_id=call.id,
                                    content=f"工具 {tool_name} 已被 Hook 拦截。",
                                    is_error=True,
                                )
                                status = "blocked"
                            else:
                                permission = self.permissions.check(call) if self.permissions else None
                                if permission is not None and permission.action is PermissionAction.DENY:
                                    content, is_error = denied_tool_result(call, permission.reason or "权限策略拒绝。")
                                    tool_result = ToolResultMessage(
                                        tool_call_id=call.id, content=content, is_error=is_error,
                                    )
                                    status = "denied"
                                elif permission is not None and permission.action is PermissionAction.APPROVE:
                                    approved = self.approve_tool(call) if self.approve_tool else False
                                    if not approved:
                                        content, is_error = denied_tool_result(call, "审批未通过：用户未批准。")
                                        tool_result = ToolResultMessage(
                                            tool_call_id=call.id, content=content, is_error=is_error,
                                        )
                                        status = "approval_denied"
                                    else:
                                        tool_result = self.tools.execute(call)
                                        status = "error" if tool_result.is_error else "ok"
                                else:
                                    tool_result = self.tools.execute(call)
                                    status = "error" if tool_result.is_error else "ok"
                            outcome.update(is_error=tool_result.is_error, status=status)
                            session.append(tool_result)
                        except KeyboardInterrupt:
                            status = "cancelled"
                            raise
                        finally:
                            if self.hooks is not None:
                                self.hooks.emit(HookEvent.POST_TOOL, tool=tool_name, status=status)

            stop_reason = "max_rounds"
            return AgentRunResult("max_rounds", model_calls, tool_calls, None)
        except KeyboardInterrupt:
            stop_reason = "cancelled"
            raise
        finally:
            emit(
                "run_end", stop_reason=stop_reason, model_calls=model_calls,
                tool_calls=tool_calls, duration_ms=_elapsed_ms(started),
            )


def _elapsed_ms(started: float) -> int:
    return round((perf_counter() - started) * 1000)


@contextmanager
def _observe_call(observer: RunObserver | None, kind: str, fields: RunFields) -> Iterator[RunFields]:
    outcome: RunFields = {}
    if observer is None:
        yield outcome
        return

    started = perf_counter()
    observer(f"{kind}_start", fields)
    status = "error"
    try:
        yield outcome
        status = outcome.get("status", "ok")
    except KeyboardInterrupt:
        status = "cancelled"
        raise
    finally:
        observer(f"{kind}_end", {**fields, **outcome, "status": status, "duration_ms": _elapsed_ms(started)})
