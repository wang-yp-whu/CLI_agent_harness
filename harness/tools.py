"""Tool definitions, JSON-schema validation, and safe dispatch."""

from collections.abc import Callable
from dataclasses import dataclass
import json

from .permissions import ApprovalCallback, denied_tool_result
from .session import JSONValue, ToolCall, ToolEffect, ToolReceipt, ToolResultMessage


ToolHandler = Callable[[dict[str, JSONValue]], JSONValue]
_JSON_TYPES = {"null", "boolean", "integer", "number", "string", "object", "array"}


class ToolUnavailable(ValueError):
    """A handler declined the call before attempting its operation."""


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    name: str
    description: str
    parameters: dict[str, JSONValue]


@dataclass(frozen=True, slots=True)
class PreparedTool:
    """A preview and the exact action it describes, with no side effects until apply."""

    preview: str
    apply: Callable[[], JSONValue]
    log_fields: dict[str, str | int | bool | None]


PrepareTool = Callable[[dict[str, JSONValue]], PreparedTool]


@dataclass(frozen=True, slots=True)
class RegisteredTool:
    definition: ToolDefinition
    handler: ToolHandler | None
    requires_approval: bool = False
    prepare: PrepareTool | None = None
    effect: ToolEffect = "unknown"
    verifies_file: bool = False


@dataclass(frozen=True, slots=True)
class ToolExecution:
    result: ToolResultMessage
    status: str
    log_fields: dict[str, str | int | bool | None] | None = None


class ToolRegistry:
    """Own the available tool definitions and execute calls after validation."""

    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._tools)

    @property
    def definitions(self) -> tuple[ToolDefinition, ...]:
        return tuple(tool.definition for tool in self._tools.values())

    def register(
        self, definition: ToolDefinition, handler: ToolHandler | None = None, *,
        requires_approval: bool = False, prepare: PrepareTool | None = None,
        effect: ToolEffect = "unknown", verifies_file: bool = False,
    ) -> None:
        if (handler is None) == (prepare is None):
            raise ValueError("工具须注册执行函数或审批预览函数，二选一。")
        if not definition.name or definition.name.strip() != definition.name:
            raise ValueError("工具名称必须是非空且不含首尾空格的字符串。")
        if definition.name in self._tools:
            raise ValueError(f"工具已注册：{definition.name}")
        self._validate_schema(definition.parameters, path=f"工具 {definition.name} 参数 schema")
        if definition.parameters.get("type") != "object":
            raise ValueError("工具参数 schema 的顶层 type 必须是 object。")
        self._tools[definition.name] = RegisteredTool(
            definition, handler, requires_approval or prepare is not None, prepare, effect, verifies_file,
        )

    def requires_approval(self, name: str) -> bool:
        tool = self._tools.get(name)
        return tool is not None and tool.requires_approval

    def merge(self, discovered: "ToolRegistry") -> None:
        """Publish a validated catalog as a unit after checking for collisions."""
        self.replace_catalog((), discovered)

    def replace_catalog(self, previous: tuple[str, ...], discovered: "ToolRegistry") -> None:
        """Replace only the caller's published names, leaving other tools intact."""
        owned = set(previous)
        if (self._tools.keys() - owned) & discovered._tools.keys():
            raise ValueError("工具清单与已注册的工具名称冲突。")
        if not owned:
            self._tools.update(discovered._tools)
            return
        self._tools = {name: tool for name, tool in self._tools.items() if name not in owned} | discovered._tools

    def execute(self, call: ToolCall, *, approve: ApprovalCallback | None = None) -> ToolResultMessage:
        return self.dispatch(call, approve=approve).result

    def dispatch(
        self, call: ToolCall, *, approve: ApprovalCallback | None = None, require_approval: bool = False,
        on_approval: Callable[[str], None] | None = None,
    ) -> ToolExecution:
        tool = self._tools.get(call.name)
        if tool is None:
            return self._failure(call, ValueError("未知工具。请从已提供的工具定义中选择。"), "unknown_tool")

        try:
            self._validate_arguments(tool.definition.parameters, call.arguments)
        except Exception as exc:
            return self._failure(call, exc, "invalid_arguments")

        try:
            prepared = tool.prepare(call.arguments) if tool.prepare is not None else None
        except Exception as exc:
            return self._failure(call, exc, "preparation_failed")

        if tool.requires_approval or require_approval:
            preview = prepared.preview if prepared is not None else None
            try:
                approved = approve is not None and approve(call, preview)
            except KeyboardInterrupt:
                if on_approval is not None:
                    on_approval("cancelled")
                raise
            if on_approval is not None:
                on_approval("approved" if approved else "unavailable" if approve is None else "rejected")
            if not approved:
                content, _ = denied_tool_result(call, "审批未通过：用户未批准。")
                return ToolExecution(self._error(call, content, "approval_denied"), "approval_denied")

        try:
            if prepared is not None:
                result = prepared.apply()
            else:
                assert tool.handler is not None
                result = tool.handler(call.arguments)
            self._ensure_json_value(result, path="工具结果")
            content = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        except ToolUnavailable as exc:
            return self._failure(call, exc, "unavailable")
        except Exception as exc:  # Keep tool failures inside the structured tool-result channel.
            return self._failure(call, exc, "execution_failed", effect=tool.effect)

        raw_path = (result.get("absolute_path", result.get("path"))
                    if isinstance(result, dict) and (tool.effect == "workspace_write" or tool.verifies_file) else None)
        path = raw_path if isinstance(raw_path, str) else None
        if tool.verifies_file and isinstance(result, dict) and result.get("cleanup_unconfirmed"):
            return self._failure(call, ValueError(f"无法确认验证容器已清理：{result['cleanup_unconfirmed']}"),
                                 "execution_failed", effect=tool.effect)
        verified = bool(tool.verifies_file and path and isinstance(result, dict) and result.get("matched") is True
                        and result.get("exit_code") == 0 and result.get("status") == "exited")
        return ToolExecution(
            ToolResultMessage(call.id, content, receipt=ToolReceipt("runtime", "ok", tool.effect, path, verified)),
            "ok", prepared.log_fields if prepared is not None else None,
        )

    @classmethod
    def _failure(
        cls, call: ToolCall, exc: Exception, reason: str, *, effect: ToolEffect = "none",
    ) -> ToolExecution:
        message = str(exc) if isinstance(exc, (TypeError, ValueError)) else f"工具 {call.name!r} 执行失败：{exc}"
        return ToolExecution(cls._error(call, message, "error", effect), "error", {"failure_reason": reason})

    @staticmethod
    def _error(call: ToolCall, message: str, status: str, effect: ToolEffect = "none") -> ToolResultMessage:
        return ToolResultMessage(call.id, message, True, ToolReceipt("runtime", status, effect))

    @classmethod
    def _validate_schema(cls, schema: object, *, path: str) -> None:
        if not isinstance(schema, dict):
            raise ValueError(f"{path} 必须是 JSON object。")
        value_type = schema.get("type")
        if not isinstance(value_type, str) or value_type not in _JSON_TYPES:
            raise ValueError(f"{path}.type 必须是支持的 JSON 类型。")
        if "enum" in schema and not isinstance(schema["enum"], list):
            raise ValueError(f"{path}.enum 必须是数组。")
        if value_type == "object":
            properties = schema.get("properties", {})
            if not isinstance(properties, dict):
                raise ValueError(f"{path}.properties 必须是 object。")
            required = schema.get("required", [])
            if not isinstance(required, list) or any(not isinstance(name, str) for name in required):
                raise ValueError(f"{path}.required 必须是字符串数组。")
            if any(name not in properties for name in required):
                raise ValueError(f"{path}.required 中的字段必须定义在 properties 中。")
            if not isinstance(schema.get("additionalProperties", True), bool):
                raise ValueError(f"{path}.additionalProperties 必须是 boolean。")
            for name, child in properties.items():
                cls._validate_schema(child, path=f"{path}.properties.{name}")
        elif value_type == "array":
            cls._validate_schema(schema.get("items"), path=f"{path}.items")

    @classmethod
    def _validate_arguments(cls, schema: dict[str, JSONValue], arguments: object) -> None:
        if not isinstance(arguments, dict):
            raise ValueError("工具参数必须是 JSON object。")
        cls._ensure_json_value(arguments, path="参数")
        cls._validate_value(schema, arguments, path="参数")

    @classmethod
    def _ensure_json_value(cls, value: object, *, path: str) -> None:
        if value is None or isinstance(value, (bool, int, str)):
            return
        if isinstance(value, float):
            if value != value or value in (float("inf"), float("-inf")):
                raise ValueError(f"{path} 必须是有效 JSON 数值。")
            return
        if isinstance(value, list):
            for index, item in enumerate(value):
                cls._ensure_json_value(item, path=f"{path}[{index}]")
            return
        if isinstance(value, dict):
            for key, item in value.items():
                if not isinstance(key, str):
                    raise ValueError(f"{path} 的对象键必须是字符串。")
                cls._ensure_json_value(item, path=f"{path}.{key}")
            return
        raise ValueError(f"{path} 包含非 JSON 类型：{type(value).__name__}。")

    @classmethod
    def _validate_value(cls, schema: dict[str, JSONValue], value: object, *, path: str) -> None:
        value_type = schema["type"]
        matches = {
            "null": value is None,
            "boolean": isinstance(value, bool),
            "integer": isinstance(value, int) and not isinstance(value, bool),
            "number": isinstance(value, (int, float)) and not isinstance(value, bool),
            "string": isinstance(value, str),
            "object": isinstance(value, dict),
            "array": isinstance(value, list),
        }[value_type]
        if not matches:
            raise ValueError(f"{path} 必须是 {value_type}，实际收到 {type(value).__name__}。")
        if "enum" in schema and value not in schema["enum"]:
            choices = ", ".join(repr(choice) for choice in schema["enum"])
            raise ValueError(f"{path} 必须是以下值之一：{choices}。")

        if value_type == "object":
            properties = schema.get("properties", {})
            required = schema.get("required", [])
            missing = [name for name in required if name not in value]
            if missing:
                raise ValueError(f"缺少必需参数：{', '.join(missing)}。")
            for name in value.keys() - properties.keys():
                if schema.get("additionalProperties", True) is False:
                    raise ValueError(f"不接受未知参数：{name}。")
            for name, child_schema in properties.items():
                if name in value:
                    cls._validate_value(child_schema, value[name], path=f"参数 {name}")
        elif value_type == "array":
            for index, item in enumerate(value):
                cls._validate_value(schema["items"], item, path=f"{path}[{index}]")


def build_default_tool_registry() -> ToolRegistry:
    """Register side-effect-free tools that operate only on their arguments."""
    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="add",
            description="将两个整数相加并返回总和。",
            parameters={
                "type": "object",
                "properties": {
                    "a": {"type": "integer", "description": "第一个加数"},
                    "b": {"type": "integer", "description": "第二个加数"},
                },
                "required": ["a", "b"],
                "additionalProperties": False,
            },
        ),
        lambda arguments: arguments["a"] + arguments["b"], effect="none",
    )
    registry.register(
        ToolDefinition(
            name="text_stats",
            description="统计文本的 Unicode 码点数、按空白分隔的词段数和行数。",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string", "description": "要统计的文本"}},
                "required": ["text"],
                "additionalProperties": False,
            },
        ),
        _text_stats, effect="none",
    )
    registry.register(
        ToolDefinition(
            name="sort_numbers",
            description="排序数字数组，可选降序和去重。",
            parameters={
                "type": "object",
                "properties": {
                    "values": {"type": "array", "items": {"type": "number"}},
                    "options": {
                        "type": "object",
                        "properties": {
                            "order": {
                                "type": "string",
                                "enum": ["asc", "desc"],
                                "description": "排序方向，默认 asc（升序）。",
                            },
                            "unique": {"type": "boolean", "description": "是否去重，默认 false。"},
                        },
                        "additionalProperties": False,
                    },
                },
                "required": ["values"],
                "additionalProperties": False,
            },
        ),
        _sort_numbers, effect="none",
    )
    return registry


def _text_stats(arguments: dict[str, JSONValue]) -> JSONValue:
    text = arguments["text"]
    return {
        "characters": len(text),
        "words": len(text.split()),
        "lines": len(text.splitlines()),
    }


def _sort_numbers(arguments: dict[str, JSONValue]) -> JSONValue:
    values = arguments["values"]
    options = arguments.get("options", {})
    if options.get("unique", False):
        values = list(dict.fromkeys(values))
    return sorted(values, reverse=options.get("order", "asc") == "desc")
