"""Provider-independent model/tool orchestration loop."""

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

from .context import DEFAULT_SYSTEM_PROMPT, ContextStrategy, ModelContext
from .hooks import HookEvent, Hooks
from .permissions import ApprovalCallback, PermissionAction, PermissionPolicy, denied_tool_result
from .session import AssistantMessage, JSONValue, Session, ToolCall, ToolReceipt, ToolResultMessage, UserMessage
from .task_state import CheckpointError, pending_tools, settled_effectful_calls
from .tools import ToolRegistry


Model = Callable[[ModelContext], AssistantMessage]
ContextObserver = Callable[[ModelContext, int], None]
RunFields = dict[str, JSONValue]
RunObserver = Callable[[str, RunFields], None]
CheckpointWriter = Callable[[Session], None]
StopReason = Literal["final_answer", "max_rounds", "loop_stalled"]


def _call_key(call: ToolCall) -> tuple[str, str]:
    return call.name, json.dumps(call.arguments, sort_keys=True, separators=(",", ":"))


def has_resumable_turn(session: Session) -> bool:
    """A turn can continue only at a model-call boundary."""
    if pending_tools(session):
        raise CheckpointError(
            "有工具请求缺少已保存的结果，执行状态未知。请用 --pending-tools 查看，核对后用 "
            "--resolve-tool 记录结果；不会自动重跑。"
        )
    return bool(session.messages) and not (
        isinstance(session.messages[-1], AssistantMessage) and not session.messages[-1].tool_calls
    )


@dataclass(frozen=True, slots=True)
class AgentRunResult:
    """Summary of one user turn driven by the agent loop."""

    stop_reason: StopReason
    model_calls: int
    tool_calls: int
    final_message: AssistantMessage | None
    repeated_blocks: int = 0
    tool_errors: int = 0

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
    before_context: Callable[[], None] | None = None
    max_repeated_calls: int = 0
    max_consecutive_tool_errors: int = 0

    def __post_init__(self) -> None:
        if self.max_rounds < 1:
            raise ValueError("max_rounds 必须是正整数。")
        if self.max_repeated_calls < 0:
            raise ValueError("max_repeated_calls 不能为负数。")
        if self.max_consecutive_tool_errors < 0:
            raise ValueError("max_consecutive_tool_errors 不能为负数。")

    def run(
        self,
        session: Session,
        *,
        on_context: ContextObserver | None = None,
        on_event: RunObserver | None = None,
        on_checkpoint: CheckpointWriter | None = None,
        resume: bool = False,
    ) -> AgentRunResult:
        """Run the current user turn until a final assistant message or limit."""
        if resume:
            if not has_resumable_turn(session):
                raise CheckpointError("没有可恢复的未完成回合。")
        elif not session.messages or not isinstance(session.messages[-1], UserMessage):
            raise ValueError("Agent Loop 必须从一条新的用户消息开始。")
        settled = {_call_key(call) for call in settled_effectful_calls(session)} if resume else set()

        def checkpoint() -> None:
            if on_checkpoint is not None:
                on_checkpoint(session)

        def emit(event: str, **fields: JSONValue) -> None:
            if on_event is not None:
                on_event(event, fields)

        model_calls = tool_calls = repeated_blocks = tool_errors = consecutive_errors = 0
        call_counts: dict[tuple[str, str], int] = {}
        stop_reason = "error"
        stage = "checkpoint"
        round_number = 0
        started = perf_counter()
        emit("run_start", max_rounds=self.max_rounds, resumed=resume)
        try:
            if not resume:
                checkpoint()
            for round_number in range(1, self.max_rounds + 1):
                stage = "context"
                if self.before_context is not None:
                    self.before_context()
                definitions = tuple(
                    definition for definition in self.tools.definitions
                    if self.permissions is None or self.permissions.check(
                        ToolCall("definition", definition.name, {}),
                    ).action is not PermissionAction.DENY
                )
                context = self.strategy.assemble(
                    session.messages, system_prompt=self.system_prompt, tools=definitions,
                )
                if on_context is not None:
                    on_context(context, round_number)

                model_calls += 1
                stage = "model"
                stop_reason = "model_error"
                with _observe_call(on_event, "model", {"round": round_number}) as outcome:
                    reply = self.model(context)
                    if not isinstance(reply, AssistantMessage):
                        raise TypeError("模型必须返回 AssistantMessage。")
                    if len({call.id for call in reply.tool_calls}) != len(reply.tool_calls):
                        raise CheckpointError("模型回复包含重复的工具调用 ID，未执行本批工具。")
                    outcome.update(reply_chars=len(reply.content), requested_tools=len(reply.tool_calls))
                stop_reason = "error"
                stage = "checkpoint"
                session.append(reply)
                checkpoint()

                if not reply.tool_calls:
                    stop_reason = "final_answer"
                    return AgentRunResult("final_answer", model_calls, tool_calls, reply, repeated_blocks, tool_errors)

                # Unknown names originate from the model and may contain arbitrary text.
                registered_names = set(self.tools.names)
                visible_names = {tool.name for tool in definitions}
                for call in reply.tool_calls:
                    stage = "tool"
                    tool_calls += 1
                    tool_name = call.name if call.name in registered_names else None
                    hook_name = call.name if call.name in visible_names else None
                    call_key = _call_key(call)
                    fields: RunFields = {
                        "round": round_number,
                        "index": tool_calls,
                        "tool": tool_name,
                        "tool_call_id": call.id,
                    }
                    with _observe_call(on_event, "tool", fields) as outcome:
                        status = "error"
                        try:
                            if resume and call_key in settled:
                                status = "duplicate_skipped"
                                outcome["decision_source"] = "checkpoint"
                                tool_result = ToolResultMessage(
                                    call.id, "恢复时跳过与检查点完全相同的操作，请参考已保存的结果。", True,
                                    ToolReceipt("runtime", status, "none"),
                                )
                            elif self.max_repeated_calls > 0 and call_counts.get(call_key, 0) >= self.max_repeated_calls:
                                status = "repeated_blocked"
                                repeated_blocks += 1
                                outcome["decision_source"] = "loop_guard"
                                tool_result = ToolResultMessage(
                                    call.id,
                                    f"检测到重复工具调用（{call.name} 相同参数已执行 {call_counts[call_key]} 次）。"
                                    "请根据已有结果调整方案、修改参数或直接给出最终答复。",
                                    True,
                                    ToolReceipt("runtime", status, "none"),
                                )
                            elif self.hooks is not None and not self.hooks.before_tool(hook_name):
                                tool_result = ToolResultMessage(
                                    tool_call_id=call.id,
                                    content=f"工具 {hook_name} 已被 Hook 拦截。",
                                    is_error=True,
                                    receipt=ToolReceipt("runtime", "blocked", "none"),
                                )
                                status = "blocked"
                                outcome["decision_source"] = "hook"
                            else:
                                permission = self.permissions.check(call) if self.permissions else None
                                if permission is not None and permission.reason_code is not None:
                                    outcome["permission_reason"] = permission.reason_code
                                if permission is not None and permission.action is PermissionAction.DENY:
                                    content, is_error = denied_tool_result(call, permission.reason or "权限策略拒绝。")
                                    tool_result = ToolResultMessage(
                                        tool_call_id=call.id, content=content, is_error=is_error,
                                        receipt=ToolReceipt("runtime", "denied", "none"),
                                    )
                                    status = "denied"
                                    outcome["decision_source"] = "permission_policy"
                                    outcome["permission"] = "deny"
                                else:
                                    require_approval = permission is not None and permission.action is PermissionAction.APPROVE
                                    outcome["permission"] = permission.action.value if permission else "default"
                                    outcome["decision_source"] = (
                                        "permission_policy" if require_approval else "tool_definition"
                                        if self.tools.requires_approval(call.name) else "dispatch"
                                    )

                                    def observe_approval(decision: str) -> None:
                                        emit("tool_approval", **fields, decision=decision,
                                             decision_source=outcome["decision_source"])

                                    execution = self.tools.dispatch(
                                        call, approve=self.approve_tool,
                                        require_approval=require_approval,
                                        on_approval=observe_approval if on_event is not None else None,
                                    )
                                    tool_result, status = execution.result, execution.status
                                    if execution.log_fields is not None:
                                        outcome.update(execution.log_fields)
                                    receipt = tool_result.receipt
                                    if (on_checkpoint is not None and receipt is not None and receipt.status == "error"
                                            and receipt.effect in {"workspace_write", "external", "unknown"}):
                                        outcome.update(is_error=True, status=status, effect=receipt.effect,
                                                       result_chars=len(tool_result.content))
                                        raise CheckpointError(
                                            f"工具 {tool_name} 执行报错，副作用可能已发生。请用 --pending-tools 查看并人工核对。"
                                        )
                            if status != "repeated_blocked":
                                call_counts[call_key] = call_counts.get(call_key, 0) + 1
                            if tool_result.is_error:
                                tool_errors += 1
                                consecutive_errors += 1
                            else:
                                consecutive_errors = 0
                            outcome.update(is_error=tool_result.is_error, status=status,
                                           result_chars=len(tool_result.content))
                            if tool_result.receipt is not None:
                                outcome["effect"] = tool_result.receipt.effect
                            stage = "checkpoint"
                            session.append(tool_result)
                            checkpoint()
                        except KeyboardInterrupt:
                            status = "cancelled"
                            raise
                        finally:
                            if self.hooks is not None:
                                self.hooks.emit(HookEvent.POST_TOOL, tool=hook_name, status=status)

                if self.max_consecutive_tool_errors > 0 and consecutive_errors >= self.max_consecutive_tool_errors:
                    stop_reason = "loop_stalled"
                    return AgentRunResult("loop_stalled", model_calls, tool_calls, None, repeated_blocks, tool_errors)

            stop_reason = "max_rounds"
            return AgentRunResult("max_rounds", model_calls, tool_calls, None, repeated_blocks, tool_errors)
        except KeyboardInterrupt:
            stop_reason = "cancelled"
            raise
        except Exception as exc:
            emit("run_error", round=round_number, stage=stage, error_type=type(exc).__name__)
            raise
        finally:
            emit(
                "run_end", stop_reason=stop_reason, model_calls=model_calls,
                tool_calls=tool_calls, repeated_blocks=repeated_blocks,
                tool_errors=tool_errors, duration_ms=_elapsed_ms(started),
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
