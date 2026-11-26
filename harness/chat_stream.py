"""Decode an OpenAI-compatible chat completion sent as server-sent events."""

import json
import math
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any


class ChatStreamError(ValueError):
    """The server did not send a complete, supported chat stream."""

    def __init__(self, message: str, *, reason: str = "invalid_response") -> None:
        super().__init__(message)
        self.reason = reason


@dataclass
class _ToolDelta:
    id: str = ""
    name: str = ""
    arguments: list[str] = field(default_factory=list)

    def merge(self, delta: dict[str, Any]) -> None:
        call_type = delta.get("type")
        if call_type is not None and call_type != "function":
            raise ChatStreamError("流式响应的工具类型必须是 function。", reason="invalid_tool_call")
        self.id = _merge_metadata(self.id, delta.get("id"), "id")

        function = delta.get("function")
        if function is None:
            return
        if not isinstance(function, dict):
            raise ChatStreamError("流式响应的工具 function 必须是 JSON object。", reason="invalid_tool_call")
        self.name = _merge_metadata(self.name, function.get("name"), "name")
        arguments = function.get("arguments")
        if arguments is not None:
            if not isinstance(arguments, str):
                raise ChatStreamError("流式响应的工具 arguments 分片必须是字符串。", reason="invalid_tool_call")
            self.arguments.append(arguments)

    def build(self) -> dict[str, Any]:
        if not self.arguments:
            raise ChatStreamError("流式响应缺少工具 arguments。", reason="invalid_tool_call")
        return {
            "id": self.id,
            "function": {"name": self.name, "arguments": "".join(self.arguments)},
        }


def _merge_metadata(current: str, value: object, key: str) -> str:
    if value is None or value == "":
        return current
    if not isinstance(value, str) or (current and value != current):
        raise ChatStreamError(f"流式响应的工具 {key} 不一致或格式无效。", reason="invalid_tool_call")
    return value


def decode_model_json(data: bytes | str) -> Any:
    """Accept unambiguous JSON, including when used for nested tool arguments."""
    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("JSON 对象含重复键。")
            result[key] = value
        return result

    def finite_number(text: str) -> float:
        number = float(text)
        if not math.isfinite(number):
            raise ValueError("JSON 数值超出有限范围。")
        return number

    text = data.decode("utf-8") if isinstance(data, bytes) else data
    return json.loads(text, object_pairs_hook=unique_object, parse_float=finite_number, parse_constant=finite_number)


def _event_data(lines: Iterable[bytes]) -> Iterator[bytes]:
    parts: list[bytes] = []
    for line in lines:
        line = line.rstrip(b"\r\n")
        if not line:
            if parts:
                yield b"\n".join(parts)
                parts.clear()
            continue
        key, _, value = line.partition(b":")
        if key == b"data":
            parts.append(value.removeprefix(b" "))


def read_chat_stream(
    lines: Iterable[bytes],
    on_text: Callable[[str], None],
    *,
    on_usage: Callable[[object], None] | None = None,
) -> dict[str, Any]:
    """Emit text deltas; expose a complete message only after a successful end."""
    content: list[str] = []
    calls: dict[int, _ToolDelta] = {}
    finished = False
    length_limited = False
    usage = None

    for data in _event_data(lines):
        if data == b"[DONE]":
            if not finished:
                break
            if length_limited:
                break
            if sorted(calls) != list(range(len(calls))):
                raise ChatStreamError("流式工具调用 index 必须从 0 连续编号。", reason="invalid_tool_call")
            return {
                "content": "".join(content),
                "tool_calls": [calls[index].build() for index in sorted(calls)],
                **({"usage": usage} if usage is not None else {}),
            }

        try:
            chunk = decode_model_json(data)
        except (ValueError, RecursionError) as exc:
            raise ChatStreamError("流式响应的 data 不是有效的 UTF-8 JSON。") from exc
        if not isinstance(chunk, dict):
            raise ChatStreamError("流式响应的 data 必须是 JSON object。")
        if chunk.get("error") is not None:
            raise ChatStreamError("模型服务返回了流式错误事件。")
        if chunk.get("usage") is not None:
            usage = chunk["usage"]
            if on_usage is not None:
                on_usage(usage)
        choices = chunk.get("choices")
        if choices == []:  # Usage-only event.
            continue
        if finished or not isinstance(choices, list) or len(choices) != 1:
            raise ChatStreamError("流式响应的 choices 无效。")
        choice = choices[0]
        if not isinstance(choice, dict) or not isinstance(delta := choice.get("delta"), dict):
            raise ChatStreamError("流式响应缺少有效的 delta。")

        text = delta.get("content")
        if text is not None:
            if not isinstance(text, str):
                raise ChatStreamError("流式响应的 content 必须是字符串或 null。")
            if text:
                try:
                    text.encode("utf-8")
                except UnicodeError as exc:
                    raise ChatStreamError("流式响应的 content 含无效 Unicode。") from exc
                content.append(text)
                on_text(text)
        tool_deltas = delta.get("tool_calls")
        if tool_deltas is not None:
            _merge_tool_deltas(calls, tool_deltas)

        reason = choice.get("finish_reason")
        if reason is not None:
            if reason == "length":
                length_limited = finished = True
                continue
            if reason not in ("stop", "tool_calls"):
                raise ChatStreamError("模型未完整生成流式回复。")
            if reason == "tool_calls" and not calls:
                raise ChatStreamError("流式响应未包含工具调用。", reason="invalid_tool_call")
            finished = True

    if length_limited:
        raise ChatStreamError("模型达到生成上限，未完整回复；检查点不会保存半截答复。",
                              reason="output_limit")
    raise ChatStreamError("流式响应提前结束，缺少完整的结束事件。", reason="incomplete_stream")


def _merge_tool_deltas(calls: dict[int, _ToolDelta], deltas: object) -> None:
    if not isinstance(deltas, list):
        raise ChatStreamError("流式响应的 tool_calls 必须是数组。", reason="invalid_tool_call")
    seen: set[int] = set()
    for delta in deltas:
        if not isinstance(delta, dict):
            raise ChatStreamError("流式响应的工具调用分片必须是 JSON object。", reason="invalid_tool_call")
        index = delta.get("index")
        if type(index) is not int or index < 0 or index in seen:
            raise ChatStreamError("流式工具调用 index 须为非负整数，且同一事件中不能重复。", reason="invalid_tool_call")
        seen.add(index)
        calls.setdefault(index, _ToolDelta()).merge(delta)
