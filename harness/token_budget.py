"""Optional request budget, independent of the history selection policy."""

import json
from collections.abc import Callable
from dataclasses import dataclass, replace

from .context import DEFAULT_SYSTEM_PROMPT, ContextStrategy, ModelContext, clip_text
from .model_adapter import OpenAICompatibleModel
from .session import Message, ToolResultMessage
from .tools import ToolDefinition


class TokenBudgetError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class TokenBudget:
    window: int
    output: int

    def __post_init__(self) -> None:
        if not 0 < self.output < self.window:
            raise TokenBudgetError("需要 0 < --reserve-output-tokens < --context-window。")

    @property
    def input_limit(self) -> int:
        return self.window - self.output

    @staticmethod
    def estimate(context: ModelContext) -> int:
        payload = OpenAICompatibleModel.build_payload(context, model="estimate")
        encoded = json.dumps(
            [payload["messages"], payload.get("tools", [])], ensure_ascii=False, separators=(",", ":"),
        ).encode("utf-8")
        # Deliberately charge one token per byte, plus a template margin; not a tokenizer.
        return len(encoded) + 128 + 8 * len(payload["messages"])

    def fit(self, context: ModelContext) -> tuple[ModelContext, dict[str, int | bool]]:
        initial = self.estimate(context)
        original = context

        def fits() -> bool:
            return self.estimate(context) <= self.input_limit

        if context.history_summary is not None and not fits():
            context = replace(context, history_summary=None)
        while context.recent_turns and not fits():
            context = replace(context, recent_turns=context.recent_turns[1:])
        while context.retrieved_references and not fits():
            context = replace(context, retrieved_references=context.retrieved_references[:-1])
        for limit in (1000, 500, 200, 80, 24):
            if fits():
                break
            context = replace(context, current_turn=tuple(
                replace(message, content=clip_text(message.content, limit))
                if isinstance(message, ToolResultMessage) else message
                for message in original.current_turn
            ))
        final = self.estimate(context)
        if final > self.input_limit:
            raise TokenBudgetError(
                f"必要输入估算 {final} tokens，超过输入预算 {self.input_limit}；"
                "请缩短当前输入、减少工具定义或增大窗口。"
            )
        return context, {
            "estimated_before": initial, "estimated_input": final, "input_limit": self.input_limit,
            "reserved_output": self.output,
            "dropped_turns": len(original.recent_turns) - len(context.recent_turns),
            "dropped_summary": original.history_summary != context.history_summary,
            "dropped_references": len(original.retrieved_references) - len(context.retrieved_references),
            "clipped_results": sum(a != b for a, b in zip(original.current_turn, context.current_turn)),
        }


@dataclass(frozen=True, slots=True)
class BudgetedContext:
    strategy: ContextStrategy
    budget: TokenBudget
    report: Callable[[dict[str, int | bool]], None]

    @property
    def name(self) -> str:
        return self.strategy.name

    def assemble(
        self, messages: tuple[Message, ...], *, system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        tools: tuple[ToolDefinition, ...] = (),
    ) -> ModelContext:
        context, report = self.budget.fit(self.strategy.assemble(messages, system_prompt=system_prompt, tools=tools))
        self.report(report)
        return context
