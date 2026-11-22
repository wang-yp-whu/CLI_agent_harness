"""Deterministic replies for exercising assembled context locally."""

import json
import re

from .context import ModelContext
from .session import AssistantMessage, ToolCall, ToolResultMessage, UserMessage


_ADDITION_PROMPT = re.compile(r"\s*(?:请)?计算\s*(-?\d+)\s*(?:\+|加)\s*(-?\d+)\s*[。?？]?\s*")


def respond(context: ModelContext) -> AssistantMessage:
    """Recall a name, exercise the add tool, or echo the current input."""
    prompt = next(
        message.content for message in context.current_turn if isinstance(message, UserMessage)
    )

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

    latest_result = next(
        (message for message in reversed(context.current_turn)
         if isinstance(message, ToolResultMessage)),
        None,
    )
    if latest_result is not None:
        if latest_result.is_error:
            return AssistantMessage(f"工具执行失败：{latest_result.content}")
        try:
            result = json.loads(latest_result.content)
        except json.JSONDecodeError:
            result = latest_result.content
        return AssistantMessage(f"计算结果：{result}")

    match = _ADDITION_PROMPT.fullmatch(prompt)
    if match and any(tool.name == "add" for tool in context.tools):
        prior_turn_count = len(context.recent_turns)
        if context.history_summary is not None:
            prior_turn_count += (
                len(context.history_summary.excerpts)
                + context.history_summary.omitted_turns
            )
        return AssistantMessage(
            tool_calls=(
                ToolCall(
                    id=f"fake-add-call-{prior_turn_count + 1}",
                    name="add",
                    arguments={"a": int(match.group(1)), "b": int(match.group(2))},
                ),
            ),
        )
    return AssistantMessage(f"收到：{prompt}")
