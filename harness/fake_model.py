"""Deterministic replies for exercising conversation history locally."""

from .session import AssistantMessage, Message, UserMessage


def respond(prompt: UserMessage, history: tuple[Message, ...]) -> AssistantMessage:
    """Recall a name from earlier user messages or echo the current input."""
    if prompt.content.rstrip("？?") == "我叫什么":
        for message in reversed(history):
            if isinstance(message, UserMessage) and message.content.startswith("我叫"):
                name = message.content.removeprefix("我叫").strip().rstrip("。！？.!?")
                if name and name != "什么":
                    return AssistantMessage(f"你叫{name}。")
        return AssistantMessage("你还没告诉我你的名字。")
    return AssistantMessage(f"收到：{prompt.content}")
