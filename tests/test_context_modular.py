"""Comprehensive tests for modular context pipeline, token-saving presets, and prefix-cache stability."""

from __future__ import annotations

import io
import json
from dataclasses import replace

import pytest

from harness.chat_commands import ChatInspection, handle_chat_command
from harness.cli import main as cli_main
from harness.context import DEFAULT_SYSTEM_PROMPT, RetrievedReference, context_input_json
from harness.context_pipeline import (
    FOLDED_TOOL_PREFIX,
    ModularContextStrategy,
    build_context_strategy,
    decay_turn_tools,
    strip_turn_tools,
)
from harness.context_strategies import (
    ExtractiveHistorySummarizer,
    context_strategies,
    with_project_rules,
    with_retrieved_references,
    with_turn_skills,
)
from harness.model_adapter import OpenAICompatibleModel
from harness.run_log import describe_context
from harness.session import AssistantMessage, Session, ToolCall, ToolReceipt, ToolResultMessage, UserMessage
from harness.token_budget import TokenBudget
from harness.tools import ToolDefinition, ToolRegistry


def _make_tool_turn(turn_idx: int, *, tool_steps: int = 2, payload_chars: int = 1200) -> list:
    msgs: list = [UserMessage(f"第 {turn_idx} 轮问题：请排查 module_{turn_idx}.py 的问题")]
    for step in range(1, tool_steps + 1):
        call_id = f"t{turn_idx}_c{step}"
        msgs.append(AssistantMessage(
            content="",
            tool_calls=(ToolCall(call_id, "read_file", {"path": f"src/module_{turn_idx}_s{step}.py"}),),
        ))
        msgs.append(ToolResultMessage(
            tool_call_id=call_id,
            content=f"file_content_turn{turn_idx}_step{step}_" + ("x" * payload_chars),
            is_error=(step == 1 and turn_idx == 99),
            receipt=ToolReceipt("runtime", "ok", "none", path=f"src/module_{turn_idx}_s{step}.py"),
        ))
    msgs.append(AssistantMessage(f"第 {turn_idx} 轮结论：已定位并修复 module_{turn_idx}.py。"))
    return msgs


def _build_multi_turn_messages(completed_turns: int = 6, current_tool_steps: int = 4) -> tuple:
    messages: list = []
    for i in range(1, completed_turns + 1):
        messages.extend(_make_tool_turn(i, tool_steps=2, payload_chars=900))
    messages.append(UserMessage("当前任务：请继续修复测试失败"))
    for step in range(1, current_tool_steps + 1):
        call_id = f"cur_c{step}"
        is_err = step == 2
        messages.append(AssistantMessage(
            content="",
            tool_calls=(ToolCall(call_id, "run_tests" if is_err else "read_file", {"path": f"cur_{step}.py"}),),
        ))
        body = (
            "AssertionError: expected 42 got 0\n" + ("traceback line\n" * 60)
            if is_err
            else f"current_output_{step}_" + ("y" * 1200)
        )
        messages.append(ToolResultMessage(tool_call_id=call_id, content=body, is_error=is_err))
    return tuple(messages)


def test_registry_contains_core_presets() -> None:
    names = set(context_strategies.names)
    for expected in ("default", "recent5", "full", "budget", "dialogue_only", "tool_decay", "cache_friendly"):
        assert expected in names


def test_dialogue_only_strips_history_tools_and_saves_bytes() -> None:
    messages = _build_multi_turn_messages(completed_turns=6, current_tool_steps=2)
    summarizer = ExtractiveHistorySummarizer()

    baseline = build_context_strategy("default", summarizer=summarizer).assemble(messages)
    dialogue = build_context_strategy("dialogue_only", summarizer=summarizer).assemble(messages)

    assert dialogue.history_summary is None
    assert len(dialogue.recent_turns) == 5
    for turn in dialogue.recent_turns:
        assert len(turn) == 2
        assert isinstance(turn[0], UserMessage)
        assert isinstance(turn[1], AssistantMessage) and not turn[1].tool_calls
    # Current turn keeps all tool calls intact.
    assert sum(isinstance(m, ToolResultMessage) for m in dialogue.current_turn) == 2

    baseline_bytes = len(context_input_json(baseline))
    dialogue_bytes = len(context_input_json(dialogue))
    assert dialogue_bytes < baseline_bytes * 0.55

    meta = describe_context(dialogue, messages)
    assert meta["history_tools_stripped"] == 20  # 5 turns * 4 tool messages each
    assert meta["tool_results_folded"] == 0


def test_tool_decay_folds_older_current_tools_and_keeps_latest_k_intact() -> None:
    messages = _build_multi_turn_messages(completed_turns=5, current_tool_steps=5)
    summarizer = ExtractiveHistorySummarizer()

    baseline = build_context_strategy("default", summarizer=summarizer).assemble(messages)
    decayed = build_context_strategy("tool_decay", summarizer=summarizer).assemble(messages)

    assert len(decayed.recent_turns) == 3
    tool_msgs = [m for m in decayed.current_turn if isinstance(m, ToolResultMessage)]
    assert len(tool_msgs) == 5
    # Oldest 3 folded, latest 2 intact.
    for old_msg in tool_msgs[:3]:
        assert old_msg.content.startswith(FOLDED_TOOL_PREFIX)
        assert "原长" in old_msg.content
    # Error tool message preserves error hint in folded summary.
    assert "status=error" in tool_msgs[1].content
    assert "AssertionError" in tool_msgs[1].content
    # Latest 2 kept intact.
    for recent_msg in tool_msgs[3:]:
        assert not recent_msg.content.startswith(FOLDED_TOOL_PREFIX)
        assert "current_output_" in recent_msg.content

    # Protocol integrity: every tool_call_id matches an assistant tool call.
    # History turns preserve tool_calls skeleton while folding all historical tool outputs.
    hist_tool_msgs = [m for turn in decayed.recent_turns for m in turn if isinstance(m, ToolResultMessage)]
    assert len(hist_tool_msgs) == 6  # 3 turns * 2 tools each
    assert all(m.content.startswith(FOLDED_TOOL_PREFIX) for m in hist_tool_msgs)

    payload = OpenAICompatibleModel.build_payload(decayed, model="test")
    assert len(context_input_json(decayed)) < len(context_input_json(baseline)) * 0.55
    assert payload["messages"][-1]["role"] == "tool"

    meta = describe_context(decayed, messages)
    assert meta["tool_results_folded"] == 9  # 6 historical + 3 current older tools


def test_cache_friendly_keeps_exact_byte_prefix_across_turns_and_dynamic_layers() -> None:
    summarizer = ExtractiveHistorySummarizer()
    strategy = build_context_strategy(
        "cache_friendly",
        summarizer=summarizer,
        project_rules="Always run pytest before finishing.",
        watermark_bytes=200_000,  # Keep well above watermark during append-only phase.
    )
    tools_a = (
        ToolDefinition("z_tool", "last", {"type": "object", "properties": {}}),
        ToolDefinition("a_tool", "first", {"type": "object", "properties": {}}),
    )
    tools_b = (tools_a[1], tools_a[0])  # Reversed registration order should produce identical payload["tools"].

    # Turn 1 with dynamic auto-skill #1 and memory ref #1
    msgs_t1 = (UserMessage("第一轮问题"),)
    strat_t1 = with_turn_skills(
        with_retrieved_references(strategy, (RetrievedReference("project:mem", "偏好中文", kind="memory"),)),
        ('<skill name="skill_a">\n规则 A\n</skill>',),
    )
    ctx_t1 = strat_t1.assemble(msgs_t1, system_prompt=DEFAULT_SYSTEM_PROMPT, tools=tools_a)
    pay_t1 = OpenAICompatibleModel.build_payload(ctx_t1, model="deepseek-chat")

    # Turn 2 with DIFFERENT auto-skill #2, DIFFERENT references, and reversed tool order!
    msgs_t2 = (*msgs_t1, AssistantMessage("第一轮答复"), UserMessage("第二轮问题"))
    strat_t2 = with_turn_skills(
        with_retrieved_references(strategy, (RetrievedReference("sess.json", "旧会话片段", kind="session"),)),
        ('<skill name="skill_b">\n规则 B\n</skill>',),
    )
    ctx_t2 = strat_t2.assemble(msgs_t2, system_prompt=DEFAULT_SYSTEM_PROMPT, tools=tools_b)
    pay_t2 = OpenAICompatibleModel.build_payload(ctx_t2, model="deepseek-chat")

    # Turn 3 with NO auto-skills and NO references
    msgs_t3 = (*msgs_t2, AssistantMessage("第二轮答复"), UserMessage("第三轮问题"))
    strat_t3 = with_turn_skills(with_retrieved_references(strategy, ()), ())
    ctx_t3 = strat_t3.assemble(msgs_t3, system_prompt=DEFAULT_SYSTEM_PROMPT, tools=tools_a)
    pay_t3 = OpenAICompatibleModel.build_payload(ctx_t3, model="deepseek-chat")

    # 1. tools[] must be byte-identical regardless of input order.
    assert json.dumps(pay_t1["tools"], ensure_ascii=False) == json.dumps(pay_t2["tools"], ensure_ascii=False)
    assert [t["function"]["name"] for t in pay_t1["tools"]] == ["a_tool", "z_tool"]

    # 2. messages[0] (system) must be 100% byte-identical across all 3 turns!
    assert pay_t1["messages"][0] == pay_t2["messages"][0] == pay_t3["messages"][0]

    # 3. Prefix from messages[0] through turn 1 history must be 100% identical between Turn 2 and Turn 3!
    # In Turn 2: [0]=system, [1]=user1, [2]=assistant1, [3]=dynamic_skills, [4]=dynamic_refs, [5]=user2
    # In Turn 3: [0]=system, [1]=user1, [2]=assistant1, [3]=user2, [4]=assistant2, [5]=user3
    assert pay_t2["messages"][:3] == pay_t3["messages"][:3]
    assert pay_t2["messages"][3]["content"].startswith("本轮自动启用的技能指令")
    assert pay_t2["messages"][4]["content"].startswith("跨会话检索参考资料")
    assert pay_t2["messages"][5]["content"] == "第二轮问题"

    # 4. TokenBudget.breakdown must account cleanly for before_current_turn layout.
    parts = TokenBudget.breakdown(ctx_t2)
    assert parts["turn_skills"] > 0
    assert parts["references"] > 0
    assert parts["history"] > 0


def test_cache_friendly_freezes_compaction_on_watermark_and_manual_compact() -> None:
    summarizer = ExtractiveHistorySummarizer()
    strategy = build_context_strategy(
        "cache_friendly",
        summarizer=summarizer,
        watermark_bytes=200_000,
    )
    assert isinstance(strategy, ModularContextStrategy)
    assert strategy.checkpoint_state is not None

    # Build 4 completed turns + current turn -> still below watermark, no compaction yet.
    msgs = []
    for i in range(1, 5):
        msgs.extend([UserMessage(f"问题 {i}"), AssistantMessage(f"回答 {i}")])
    msgs.append(UserMessage("问题 5"))

    ctx_before = strategy.assemble(tuple(msgs))
    assert ctx_before.history_summary is None
    assert strategy.checkpoint_state.compacted_until_turn == 0

    # Trigger manual compact -> compacts turns 1..2 (keeping tail 2 turns: 3, 4).
    assert strategy.request_compact() is True
    ctx_after = strategy.assemble(tuple(msgs))
    assert ctx_after.history_summary is not None
    assert strategy.checkpoint_state.compacted_until_turn == 2
    assert strategy.checkpoint_state.compaction_count == 1
    assert len(ctx_after.recent_turns) == 2

    # Next turn appends cleanly without changing frozen_summary or anchor!
    msgs_next = (*msgs, AssistantMessage("回答 5"), UserMessage("问题 6"))
    ctx_next = strategy.assemble(msgs_next)
    assert ctx_next.history_summary == ctx_after.history_summary
    assert strategy.checkpoint_state.compacted_until_turn == 2
    assert len(ctx_next.recent_turns) == 3

    pay_after = OpenAICompatibleModel.build_payload(ctx_after, model="m")
    pay_next = OpenAICompatibleModel.build_payload(ctx_next, model="m")
    # Prefix [system, frozen_summary, turn3(u,a), turn4(u,a)] is 100% byte-identical!
    assert pay_after["messages"][:6] == pay_next["messages"][:6]


def test_token_budget_protects_latest_tool_result_by_folding_older_tools_first() -> None:
    messages = _build_multi_turn_messages(completed_turns=1, current_tool_steps=4)
    ctx = build_context_strategy("default", summarizer=ExtractiveHistorySummarizer()).assemble(messages)
    # Budget tight enough to require pruning older current-turn tools, while keeping the latest tool intact.
    before_bytes = TokenBudget.estimate(ctx)
    target_window = int(before_bytes * 0.55) + 400
    budget = TokenBudget(window=target_window, output=400)
    fitted, report = budget.fit(ctx)

    assert report["status"] == "fit"
    assert report["folded_results"] >= 1
    tool_msgs = [m for m in fitted.current_turn if isinstance(m, ToolResultMessage)]
    # Older tool(s) folded, latest tool remains completely intact!
    assert tool_msgs[0].content.startswith(FOLDED_TOOL_PREFIX)
    assert not tool_msgs[-1].content.startswith(FOLDED_TOOL_PREFIX)
    assert "current_output_4_" in tool_msgs[-1].content


def test_task_state_preserved_across_all_core_presets() -> None:
    messages = _build_multi_turn_messages(completed_turns=4, current_tool_steps=3)
    task_ref = RetrievedReference("checkpoint", '{"status":"resumable","next_step":"continue"}', kind="task_state")
    for name in ("default", "dialogue_only", "tool_decay", "cache_friendly"):
        strategy = build_context_strategy(name, summarizer=ExtractiveHistorySummarizer())
        strategy = with_retrieved_references(strategy, (task_ref,))
        ctx = strategy.assemble(messages)
        assert any(ref.kind == "task_state" for ref in ctx.retrieved_references)


def test_chat_command_context_list_mode_and_compact() -> None:
    summarizer = ExtractiveHistorySummarizer()
    holder = [build_context_strategy("default", summarizer=summarizer)]
    inspection = ChatInspection(
        session=Session(),
        tools=ToolRegistry(),
        provider="fake",
        model="fake",
        strategy=holder[0].name,
        max_rounds=8,
        token_budget=None,
        context_budget_bytes=None,
        workspace_root=None,
        session_path=None,
        permissions=None,
        skill_catalog=None,
        explicit_skills=(),
        skill_matching=None,
    )

    def switch(target: str) -> str:
        if target not in context_strategies.names:
            raise ValueError(f"未知策略 {target}")
        holder[0] = build_context_strategy(target, summarizer=summarizer)
        inspection.strategy = holder[0].name
        return f"已切换为 {target}"

    def compact() -> str:
        cur = holder[0]
        if isinstance(cur, ModularContextStrategy) and cur.request_compact():
            return "已安排归档"
        return "不支持归档"

    inspection.switch_strategy = switch
    inspection.compact_context = compact

    out, err = io.StringIO(), io.StringIO()
    assert handle_chat_command("/context list", inspection, out=out, err=err) == "handled"
    assert "dialogue_only" in out.getvalue() and "cache_friendly" in out.getvalue()

    out, err = io.StringIO(), io.StringIO()
    assert handle_chat_command("/context mode cache_friendly", inspection, out=out, err=err) == "handled"
    assert inspection.strategy == "cache_friendly"
    assert err.getvalue() == ""

    out, err = io.StringIO(), io.StringIO()
    assert handle_chat_command("/context compact", inspection, out=out, err=err) == "handled"
    assert "已安排归档" in out.getvalue()


def test_cli_compare_context_includes_new_presets(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = cli_main(["--compare-context", "检查所有策略对比"])
    assert exit_code == 0
    report = json.loads(capsys.readouterr().out)
    names = {row["strategy"] for row in report["strategies"]}
    assert {"default", "recent5", "full", "budget", "dialogue_only", "tool_decay", "cache_friendly"} <= names


def test_overrides_history_turns_zero_and_keep_recent_tools() -> None:
    messages = _build_multi_turn_messages(completed_turns=4, current_tool_steps=4)
    strategy = build_context_strategy(
        "default",
        summarizer=ExtractiveHistorySummarizer(),
        history_turns=0,
        no_history_summary=True,
        keep_recent_tools=1,
    )
    ctx = strategy.assemble(messages)
    assert ctx.recent_turns == ()
    assert ctx.history_summary is None
    tool_msgs = [m for m in ctx.current_turn if isinstance(m, ToolResultMessage)]
    assert sum(m.content.startswith(FOLDED_TOOL_PREFIX) for m in tool_msgs) == 3
    assert not tool_msgs[-1].content.startswith(FOLDED_TOOL_PREFIX)
