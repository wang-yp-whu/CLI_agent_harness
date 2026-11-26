"""Tool permission policies and approval decisions."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from .session import JSONValue, ToolCall


class PermissionConfigError(ValueError):
    """The requested tool permission configuration is invalid."""


class PermissionAction(StrEnum):
    ALLOW = "allow"
    DENY = "deny"
    APPROVE = "approve"


@dataclass(frozen=True, slots=True)
class PermissionCheck:
    action: PermissionAction
    reason: str | None = None
    reason_code: str | None = None


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise PermissionConfigError(f"权限配置包含重复字段 {key!r}。")
        result[key] = value
    return result


def _read_tool_names(config: dict[str, object], key: str) -> frozenset[str] | None:
    if key not in config:
        return None
    values = config[key]
    if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
        raise PermissionConfigError(f"{key} 必须是字符串数组。")
    return frozenset(values)


@dataclass(frozen=True, slots=True)
class PermissionPolicy:
    """Decide whether a model-requested tool may execute."""

    allow_tools: frozenset[str] | None = None
    deny_tools: frozenset[str] = frozenset()
    approval_tools: frozenset[str] = frozenset()

    @classmethod
    def load(cls, path: str, *, tool_names: set[str],
             accepts_tool_name: Callable[[str], bool] | None = None) -> "PermissionPolicy":
        try:
            config = json.loads(
                Path(path).expanduser().read_text(encoding="utf-8"),
                object_pairs_hook=_unique_keys,
            )
        except (OSError, UnicodeError, RuntimeError, json.JSONDecodeError) as exc:
            raise PermissionConfigError(f"无法读取权限配置（{exc}）。") from exc
        policy = cls.from_config(config)
        if unknown := {name for name in policy.configured_tools - tool_names
                       if accepts_tool_name is None or not accepts_tool_name(name)}:
            raise PermissionConfigError(f"未知工具权限项：{sorted(unknown)!r}。")
        return policy

    @classmethod
    def from_config(cls, config: object) -> "PermissionPolicy":
        if not isinstance(config, dict) or config.keys() - {"allow", "deny", "require_approval"}:
            raise PermissionConfigError(
                "权限配置必须是 JSON 对象，支持 allow、deny 和 require_approval 字段。"
            )

        allow = _read_tool_names(config, "allow")
        deny = _read_tool_names(config, "deny") or frozenset()
        approval = _read_tool_names(config, "require_approval") or frozenset()
        if overlap := deny & approval:
            raise PermissionConfigError(f"工具不能同时 deny 和 require_approval：{sorted(overlap)!r}。")
        return cls(allow, deny, approval)

    @property
    def configured_tools(self) -> frozenset[str]:
        return (self.allow_tools or frozenset()) | self.deny_tools | self.approval_tools

    def check(self, call: ToolCall) -> PermissionCheck:
        return self.check_name(call.name)

    def check_name(self, name: str) -> PermissionCheck:
        if name in self.deny_tools:
            return PermissionCheck(PermissionAction.DENY, "权限策略拒绝：工具在 deny 列表中。", "deny_list")
        if self.allow_tools is not None and name not in self.allow_tools:
            return PermissionCheck(PermissionAction.DENY, "权限策略拒绝：工具不在 allow 列表中。", "outside_allow_list")
        if name in self.approval_tools:
            return PermissionCheck(PermissionAction.APPROVE, "工具需要用户审批。", "approval_list")
        return PermissionCheck(PermissionAction.ALLOW)


ApprovalCallback = Callable[[ToolCall, str | None], bool]


def denied_tool_result(call: ToolCall, reason: str) -> tuple[JSONValue, bool]:
    """Return the structured payload used when a tool request is denied."""
    return (f"工具 {call.name} 未执行：{reason}", True)
