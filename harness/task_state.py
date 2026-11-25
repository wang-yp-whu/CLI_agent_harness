"""Structured view of the latest task, derived from the checkpoint evidence."""

import json
from dataclasses import asdict, dataclass

from .context import RetrievedReference, clip_text
from .session import AssistantMessage, Session, ToolCall, ToolResultMessage, UserMessage


class CheckpointError(ValueError):
    """The saved turn cannot safely continue."""


@dataclass(frozen=True, slots=True)
class TaskStep:
    call_id: str
    tool: str
    source: str
    status: str
    effect: str
    path: str | None = None


@dataclass(frozen=True, slots=True)
class TaskState:
    goal: str
    status: str
    completed: tuple[TaskStep, ...]
    verified: tuple[TaskStep, ...]
    pending: tuple[TaskStep, ...]
    blocked: tuple[TaskStep, ...]
    modified_files: tuple[str, ...]
    external_operations: tuple[TaskStep, ...]
    next_step: str
    last_checkpoint: str | None

    def reference(self) -> RetrievedReference:
        # Include compact execution evidence, not raw arguments or tool output.
        def compact(step: TaskStep) -> list[str | None]:
            return [clip_text(step.tool, 48), step.status, step.source,
                    clip_text(step.path, 120) if step.path else None]

        excerpt = json.dumps({
            "status": self.status,
            "recent_completed": [compact(step) for step in self.completed[-3:]],
            "last_verification": compact(self.verified[-1]) if self.verified else None,
            "next_step": self.next_step,
        }, ensure_ascii=False, separators=(",", ":"))
        return RetrievedReference("checkpoint", excerpt, "task_state")

    def as_json(self) -> str:
        document = json.dumps(asdict(self), ensure_ascii=False, indent=2)
        return "".join(char if char.isprintable() or char == "\n" else json.dumps(char)[1:-1]
                       for char in document)


def _latest_turn(session: Session) -> tuple[str, list[tuple[ToolCall, ToolResultMessage | None]], bool]:
    messages = session.messages
    if not messages:
        return "", [], False
    if not isinstance(messages[0], UserMessage):
        raise CheckpointError("对话必须从用户消息开始。")
    start = next(index for index in range(len(messages) - 1, -1, -1)
                 if isinstance(messages[index], UserMessage))
    turn = messages[start:]
    steps = []
    cursor = 1
    while cursor < len(turn):
        reply = turn[cursor]
        cursor += 1
        if not isinstance(reply, AssistantMessage):
            raise CheckpointError("最近一轮的消息顺序无效。")
        if not reply.tool_calls:
            if cursor != len(turn):
                raise CheckpointError("最终答复后存在意外消息。")
            return turn[0].content, steps, True
        if len({call.id for call in reply.tool_calls}) != len(reply.tool_calls):
            raise CheckpointError("检查点包含重复的工具调用 ID，无法安全恢复。")
        for call in reply.tool_calls:
            if cursor == len(turn):
                steps.append((call, None))
                continue
            result = turn[cursor]
            if not isinstance(result, ToolResultMessage) or result.tool_call_id != call.id:
                raise CheckpointError("工具结果与请求不匹配，无法安全恢复。")
            steps.append((call, result))
            cursor += 1
    return turn[0].content, steps, False


def pending_tools(session: Session) -> tuple[ToolCall, ...]:
    return tuple(call for call, result in _latest_turn(session)[1] if result is None)


def settled_effectful_calls(session: Session) -> tuple[ToolCall, ...]:
    return tuple(call for call, result in _latest_turn(session)[1]
                 if result is not None and (result.receipt is None or result.receipt.effect != "none"))


def task_state(session: Session) -> TaskState:
    goal, entries, final = _latest_turn(session)
    completed, pending, external = [], [], []
    verified: list[TaskStep] = []
    modified: dict[str, None] = {}
    for call, result in entries:
        if result is None:
            step = TaskStep(call.id, call.name, "checkpoint", "unconfirmed", "unknown")
            pending.append(step)
            continue
        receipt = result.receipt
        step = (TaskStep(call.id, call.name, receipt.source, receipt.status, receipt.effect, receipt.path)
                if receipt is not None else
                TaskStep(call.id, call.name, "legacy", "error" if result.is_error else "ok", "unknown"))
        completed.append(step)
        if step.effect in {"external", "external_read", "unknown"}:
            external.append(step)
        if not result.is_error and receipt is not None and step.path:
            if step.effect == "workspace_write":
                modified[step.path] = None
                verified = [previous for previous in verified if previous.path != step.path]
            if receipt.verified:
                verified.append(step)

    if pending:
        status, next_step = "blocked", "按顺序人工核对待确认的工具调用。"
    elif final:
        status, next_step = "answered", "本轮已答复；单独检查验证记录。"
    elif session.messages:
        status, next_step = "resumable", "根据已保存的结果继续当前回合，不要重复执行已记录的操作。"
    else:
        status, next_step = "empty", "开始新任务。"
    return TaskState(goal, status, tuple(completed), tuple(verified), tuple(pending), tuple(pending),
                     tuple(modified), tuple(external), next_step, session.last_checkpoint)
