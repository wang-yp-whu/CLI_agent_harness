"""Opt-in lifecycle hooks for dialogue sessions."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path


class HookEvent(StrEnum):
    USER_INPUT = "user_input"
    PRE_TOOL = "pre_tool"
    POST_TOOL = "post_tool"
    SESSION_END = "session_end"


class HookConfigError(ValueError):
    """The requested hook configuration could not be loaded."""


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise HookConfigError(f"Hook 配置包含重复字段 {key!r}。")
        result[key] = value
    return result


def _read_names(config: dict[str, object], key: str) -> frozenset[str]:
    values = config.get(key, [])
    if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
        raise HookConfigError(f"{key} 必须是字符串数组。")
    return frozenset(values)


@dataclass(frozen=True, slots=True)
class Hooks:
    trace: frozenset[str]
    block_tools: frozenset[str]
    write_trace: Callable[[str], None]

    @classmethod
    def load(
        cls, path: str, *, tool_names: set[str], write_trace: Callable[[str], None],
        accepts_tool_name: Callable[[str], bool] | None = None,
    ) -> "Hooks":
        try:
            config = json.loads(
                Path(path).expanduser().read_text(encoding="utf-8"),
                object_pairs_hook=_unique_keys,
            )
        except (OSError, UnicodeError, RuntimeError, json.JSONDecodeError) as exc:
            raise HookConfigError(f"无法读取 Hook 配置（{exc}）。") from exc
        if not isinstance(config, dict) or config.keys() - {"trace", "block_tools"}:
            raise HookConfigError("Hook 配置必须是 JSON 对象，支持 trace 和 block_tools 字段。")

        trace = _read_names(config, "trace")
        if unknown_events := trace - set(HookEvent):
            raise HookConfigError(f"未知 Hook 事件：{sorted(unknown_events)!r}。")
        block_tools = _read_names(config, "block_tools")
        if unknown_tools := {name for name in block_tools - tool_names
                             if accepts_tool_name is None or not accepts_tool_name(name)}:
            raise HookConfigError(f"未知 Hook 拦截工具：{sorted(unknown_tools)!r}。")
        return cls(trace, block_tools, write_trace)

    def emit(self, event: HookEvent, **fields: str | None) -> None:
        if event in self.trace:
            self.write_trace(json.dumps({"event": event, **fields}, ensure_ascii=False))

    def before_tool(self, tool_name: str | None) -> bool:
        """Emit the decision and return whether the request can proceed."""
        blocked = tool_name in self.block_tools
        self.emit(HookEvent.PRE_TOOL, tool=tool_name, decision="block" if blocked else "allow")
        return not blocked
