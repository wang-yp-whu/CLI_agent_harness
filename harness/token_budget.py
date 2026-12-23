"""Optional request budget, independent of the history selection policy."""

import json
from collections.abc import Callable
from dataclasses import dataclass, replace

from .context import (
    DEFAULT_SYSTEM_PROMPT,
    ContextStrategy,
    HistorySummary,
    ModelContext,
    clip_text,
)
from .context_pipeline import FOLDED_TOOL_PREFIX, fold_oldest_unfolded_tool, strip_turn_tools
from .model_adapter import OpenAICompatibleModel
from .session import Message, ToolResultMessage, UserMessage
from .tools import ToolDefinition


ESTIMATOR = "request_utf8_bytes_plus_margin_v1"
type BudgetReport = dict[str, int | bool | str]


class TokenBudgetError(ValueError):
    def __init__(self, message: str, report: BudgetReport | None = None) -> None:
        super().__init__(message)
        self.report = report


@dataclass(frozen=True, slots=True)
class TokenBudget:
    window: int
    output: int
    bytes_per_token: float = 1.0

    def __post_init__(self) -> None:
        if not 0 < self.output < self.window:
            raise TokenBudgetError("需要 0 < --reserve-output-tokens < --context-window。")
        if self.bytes_per_token <= 0:
            raise TokenBudgetError("bytes_per_token 必须为正数。")

    @property
    def input_limit(self) -> int:
        return self.window - self.output

    def estimate_parts(self, context: ModelContext) -> dict[str, int]:
        raw = self.breakdown(context)
        if self.bytes_per_token == 1.0:
            return raw
        return {
            group: (int((value + self.bytes_per_token - 1e-9) // self.bytes_per_token) if value > 0 else 0)
            for group, value in raw.items()
        }

    @staticmethod
    def estimate(context: ModelContext) -> int:
        return sum(TokenBudget.breakdown(context).values())

    @staticmethod
    def breakdown(context: ModelContext) -> dict[str, int]:
        """Attribute the same compact API message/tool bytes used by the estimator."""
        payload = OpenAICompatibleModel.build_payload(context, model="estimate")
        messages = payload["messages"]
        groups = ["system"]
        if context.history_summary is not None:
            groups.append("summary")
        dynamic_groups: list[str] = []
        if context.turn_skills:
            dynamic_groups.append("turn_skills")
        if context.retrieved_references:
            dynamic_groups.append("references")
        if context.dynamic_layers_placement == "before_current_turn":
            groups.extend("history" for turn in context.recent_turns for _ in turn)
            groups.extend(dynamic_groups)
        else:
            groups.extend(dynamic_groups)
            groups.extend("history" for turn in context.recent_turns for _ in turn)
        groups.extend(
            "current_input" if isinstance(message, UserMessage) else
            "current_tool_results" if isinstance(message, ToolResultMessage) else "current_assistant"
            for message in context.current_turn
        )
        parts = dict.fromkeys(("system", "project_rules", "tools", "turn_skills", "current_input",
                               "current_assistant", "current_tool_results", "summary", "history", "references"), 0)
        for group, message in zip(groups, messages, strict=True):
            parts[group] += _json_size(message) + 8
        if context.project_rules is not None:
            base = {**messages[0], "content": context.system_prompt}
            parts["project_rules"] = parts["system"] - (_json_size(base) + 8)
            parts["system"] -= parts["project_rules"]
        parts["tools"] = _json_size(payload.get("tools", [])) - 2
        parts["overhead"] = 128 + 7 + max(0, len(messages) - 1)  # Array framing and commas.
        return parts

    def fit(self, context: ModelContext) -> tuple[ModelContext, BudgetReport]:
        parts = self.estimate_parts(context)
        initial = sum(parts.values())
        original = context
        folded_by_budget = 0

        def over_budget() -> bool:
            return sum(parts.values()) > self.input_limit

        def apply(candidate: ModelContext) -> None:
            nonlocal context, parts
            context = candidate
            parts = self.estimate_parts(context)

        while context.retrieved_references and over_budget():
            drop_index = _reference_to_drop(context)
            if drop_index is None:
                break
            apply(replace(
                context,
                retrieved_references=tuple(
                    reference for index, reference in enumerate(context.retrieved_references)
                    if index != drop_index
                ),
            ))

        # Before dropping entire recent turns, strip tool traces from older history turns first.
        if context.recent_turns and over_budget():
            turns_list = list(context.recent_turns)
            for idx, turn in enumerate(turns_list):
                if not over_budget():
                    break
                stripped = strip_turn_tools(turn)
                if stripped != turn:
                    turns_list[idx] = stripped
                    apply(replace(context, recent_turns=tuple(turns_list)))

        while context.recent_turns and over_budget():
            apply(replace(context, recent_turns=context.recent_turns[1:]))

        # Fold older current-turn tool results first to protect the most recent tool output.
        while parts["current_tool_results"] and over_budget():
            next_turn = fold_oldest_unfolded_tool(context.current_turn, original.current_turn)
            if next_turn is None:
                break
            folded_by_budget += 1
            apply(replace(context, current_turn=next_turn))

        for limit in (1000, 500, 200, 80, 24) if parts["current_tool_results"] else ():
            if not over_budget():
                break
            apply(replace(context, current_turn=tuple(
                replace(message, content=clip_text(orig.content, limit))
                if (
                    isinstance(message, ToolResultMessage)
                    and isinstance(orig, ToolResultMessage)
                    and not message.content.startswith(FOLDED_TOOL_PREFIX)
                )
                else message
                for message, orig in zip(context.current_turn, original.current_turn, strict=True)
            )))
        if context.history_summary is not None and over_budget():
            fitted_summary = _fit_summary_in_context(context, self.input_limit, bytes_per_token=self.bytes_per_token)
            if fitted_summary is not None:
                apply(fitted_summary)
        final = sum(parts.values())
        summary_preserved = original.history_summary is None or context.history_summary is not None
        report: BudgetReport = {
            "estimator": ESTIMATOR if self.bytes_per_token == 1.0 else f"calibrated_utf8_bytes_div_{self.bytes_per_token}",
            "status": "rejected" if over_budget() else "fit",
            "estimated_before": initial, "estimated_input": final, "input_limit": self.input_limit,
            "context_window": self.window, "reserved_output": self.output,
            "dropped_turns": len(original.recent_turns) - len(context.recent_turns),
            # Kept for report consumers from P0; summaries are never dropped now.
            "dropped_summary": False,
            "summary_preserved": summary_preserved,
            "summary_clipped": original.history_summary is not None and original.history_summary != context.history_summary,
            "summary_content_chars": len(context.history_summary.content or "")
            if context.history_summary is not None else 0,
            "summary_omitted_turns": context.history_summary.omitted_turns
            if context.history_summary is not None else 0,
            "dropped_references": len(original.retrieved_references) - len(context.retrieved_references),
            "clipped_results": sum(a != b for a, b in zip(original.current_turn, context.current_turn)),
            "folded_results": folded_by_budget,
            **{f"estimate_{group}": value for group, value in parts.items()},
        }
        if over_budget():
            raise TokenBudgetError(
                f"必要输入估算 {final} tokens，超过输入预算 {self.input_limit}；"
                f"系统指令 {parts['system']}、项目规则 {parts['project_rules']}、"
                f"工具定义 {parts['tools']}、当前输入 {parts['current_input']}、"
                f"当轮助手/工具调用 {parts['current_assistant']}、工具结果 {parts['current_tool_results']}、"
                f"摘要 {parts['summary']}、固定余量和外层结构 {parts['overhead']}。"
                "摘要不会被静默删除；请缩短当前输入、减少工具定义或使用与服务匹配的更大窗口。",
                report,
            )
        return context, report


def _reference_to_drop(context: ModelContext) -> int | None:
    """Drop ordinary references first while retaining recovery checkpoints."""
    for index in range(len(context.retrieved_references) - 1, -1, -1):
        if context.retrieved_references[index].kind != "task_state":
            return index
    return None


def _fit_summary_in_context(
    context: ModelContext, limit: int, *, bytes_per_token: float = 1.0,
) -> ModelContext | None:
    """Compress a summary to the available request space without removing it."""
    summary = context.history_summary
    if summary is None:
        return context

    def candidate(content: str) -> ModelContext:
        return replace(context, history_summary=replace(summary, content=content, excerpts=()))

    source = summary.content
    if source is None:
        lines = []
        for excerpt in summary.excerpts:
            lines.append(f"用户：{excerpt.user}")
            if excerpt.assistant:
                lines.append(f"助手：{excerpt.assistant}")
        source = "\n".join(lines)
    if not source:
        return None

    low, high = 1, len(source)
    best: ModelContext | None = None
    probe = TokenBudget(window=max(limit + 1, 2), output=1, bytes_per_token=bytes_per_token)
    while low <= high:
        middle = (low + high) // 2
        clipped = clip_text(source, middle)
        trial = candidate(clipped)
        if sum(probe.estimate_parts(trial).values()) <= limit:
            best = trial
            low = middle + 1
        else:
            high = middle - 1
    return best


def _json_size(value: object) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


@dataclass(frozen=True, slots=True)
class BudgetedContext:
    strategy: ContextStrategy
    budget: TokenBudget
    report: Callable[[BudgetReport], None]

    @property
    def name(self) -> str:
        return self.strategy.name

    def assemble(
        self, messages: tuple[Message, ...], *, system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        tools: tuple[ToolDefinition, ...] = (),
    ) -> ModelContext:
        context = self.strategy.assemble(messages, system_prompt=system_prompt, tools=tools)
        try:
            fitted, report = self.budget.fit(context)
        except TokenBudgetError as exc:
            if exc.report is not None:
                self.report(exc.report)
            raise
        self.report(report)
        return fitted
