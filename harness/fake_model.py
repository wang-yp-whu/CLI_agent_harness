"""Deterministic replies for exercising assembled context locally."""

from .context import ModelContext
from .session import AssistantMessage


def respond(context: ModelContext) -> AssistantMessage:
    """Recall a name from the assembled history or echo the current input."""
    prompt = context.current_turn[0].content
    if prompt.rstrip("？?") == "我叫什么":
        previous_inputs = [turn[0].content for turn in reversed(context.recent_turns)]
        if context.history_summary is not None:
            previous_inputs.extend(
                excerpt.user for excerpt in reversed(context.history_summary.excerpts)
                if not excerpt.user_truncated
            )
        for text in previous_inputs:
            if text.startswith("我叫"):
                name = text.removeprefix("我叫").strip().rstrip("。！？.!?")
                if name and name != "什么":
                    return AssistantMessage(f"你叫{name}。")
        return AssistantMessage("你还没告诉我你的名字。")
    return AssistantMessage(f"收到：{prompt}")
