"""Backward-compatibility tests for existing CLI Agent Harness core modules."""

from __future__ import annotations

from pathlib import Path

import pytest

from harness.agent_loop import AgentLoop, has_resumable_turn
from harness.context import DEFAULT_SYSTEM_PROMPT, ModelContext
from harness.context_strategies import BudgetHistoryStrategy, ExtractiveHistorySummarizer, RecentTurnsStrategy
from harness.file_tools import register_file_tools
from harness.session import AssistantMessage, Session, ToolCall, ToolReceipt, ToolResultMessage, UserMessage
from harness.session_persistence import load_session, save_session
from harness.skills import SkillCatalog
from harness.task_state import CheckpointError, pending_tools, task_state
from harness.token_budget import TokenBudget
from harness.tools import ToolDefinition, ToolRegistry, build_default_tool_registry
from harness.workspace import Workspace


def test_default_agent_loop_backward_compat() -> None:
    calls = 0

    def model(_ctx: ModelContext) -> AssistantMessage:
        nonlocal calls
        calls += 1
        if calls == 1:
            return AssistantMessage("", (ToolCall("c1", "add", {"a": 2, "b": 3}),))
        return AssistantMessage("结果是 5")

    session = Session()
    session.append(UserMessage("计算 2+3"))
    result = AgentLoop(
        model=model,
        tools=build_default_tool_registry(),
        strategy=RecentTurnsStrategy(ExtractiveHistorySummarizer()),
    ).run(session)
    assert result.completed
    assert result.stop_reason == "final_answer"
    assert result.model_calls == 2
    assert result.tool_calls == 1
    assert result.repeated_blocks == 0
    assert result.final_message is not None and "5" in result.final_message.content


def test_skills_legacy_and_versioned_frontmatter(tmp_path: Path) -> None:
    legacy_dir = tmp_path / "legacy-skill"
    legacy_dir.mkdir()
    (legacy_dir / "SKILL.md").write_text(
        "---\nname: legacy-skill\ndescription: Fix python bugs.\n---\nAlways inspect tests first.\n",
        encoding="utf-8",
    )

    versioned_dir = tmp_path / "versioned-skill"
    versioned_dir.mkdir()
    (versioned_dir / "SKILL.md").write_text(
        "---\n"
        "name: versioned-skill\n"
        "description: Refactor multi-file modules safely.\n"
        "version: 2.1.0\n"
        "task_types: [refactor, bugfix]\n"
        "status: active\n"
        "parent_version: 2.0.0\n"
        "---\n"
        "Check all call sites before changing function signatures.\n",
        encoding="utf-8",
    )

    draft_dir = tmp_path / "draft-skill"
    draft_dir.mkdir()
    (draft_dir / "SKILL.md").write_text(
        "---\nname: draft-skill\ndescription: Draft only.\nversion: 0.1.0\nstatus: draft\n---\nWIP\n",
        encoding="utf-8",
    )

    active_catalog = SkillCatalog.discover((str(tmp_path),))
    assert active_catalog.names() == ("legacy-skill", "versioned-skill")
    by_name = {skill.name: skill for skill in active_catalog.skills}
    assert by_name["legacy-skill"].version == "1.0.0"
    assert by_name["legacy-skill"].status == "active"
    assert by_name["versioned-skill"].version == "2.1.0"
    assert by_name["versioned-skill"].task_types == ("refactor", "bugfix")
    assert by_name["versioned-skill"].parent_version == "2.0.0"

    all_catalog = SkillCatalog.discover((str(tmp_path),), include_statuses=None)
    assert "draft-skill" in all_catalog.names()


def test_checkpoint_recovery_zero_duplicate_side_effects(tmp_path: Path) -> None:
    """Fault injection: after a settled workspace write + crash, resume must never re-execute it."""
    ws = Workspace.open(str(tmp_path / "ws"), create=True)
    ws.initialize()
    session_file = ws.session_dir / "recover.json"

    exec_counter = {"writes": 0}
    registry = ToolRegistry()
    register_file_tools(registry, ws)

    def side_effect_write(arguments: dict[str, object]) -> dict[str, object]:
        exec_counter["writes"] += 1
        target = ws.root / str(arguments["filename"])
        target.write_text(str(arguments["content"]), encoding="utf-8")
        return {"absolute_path": str(target), "written": True}

    registry.register(
        ToolDefinition(
            name="write_note",
            description="写入工作区文件",
            parameters={
                "type": "object",
                "properties": {
                    "filename": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["filename", "content"],
                "additionalProperties": False,
            },
        ),
        side_effect_write,
        effect="workspace_write",
    )

    # First run: executes write_note once, saves checkpoint, then simulates crash on round 2.
    round_num = 0

    def crashing_model(_ctx: ModelContext) -> AssistantMessage:
        nonlocal round_num
        round_num += 1
        if round_num == 1:
            return AssistantMessage("", (ToolCall("w1", "write_note", {"filename": "a.txt", "content": "v1"}),))
        raise RuntimeError("simulated network outage")

    session = Session()
    session.append(UserMessage("创建 a.txt"))
    with pytest.raises(RuntimeError, match="simulated network outage"):
        AgentLoop(
            model=crashing_model,
            tools=registry,
            strategy=BudgetHistoryStrategy(ExtractiveHistorySummarizer()),
        ).run(session, on_checkpoint=lambda s: save_session(s, session_file))

    assert exec_counter["writes"] == 1
    reloaded = load_session(session_file)
    assert has_resumable_turn(reloaded)
    assert pending_tools(reloaded) == ()
    assert len(task_state(reloaded).modified_files) == 1

    # Resume run: model mistakenly tries the exact same write_note call again -> must be skipped!
    resume_round = 0

    def retry_model(_ctx: ModelContext) -> AssistantMessage:
        nonlocal resume_round
        resume_round += 1
        if resume_round == 1:
            return AssistantMessage("", (ToolCall("w2", "write_note", {"filename": "a.txt", "content": "v1"}),))
        return AssistantMessage("已确认 a.txt 创建完成。")

    resumed_result = AgentLoop(
        model=retry_model,
        tools=registry,
        strategy=BudgetHistoryStrategy(ExtractiveHistorySummarizer()),
    ).run(reloaded, on_checkpoint=lambda s: save_session(s, session_file), resume=True)

    assert resumed_result.completed
    assert exec_counter["writes"] == 1  # Zero duplicate side-effect execution!
    last_tool_msg = [m for m in reloaded.messages if isinstance(m, ToolResultMessage)][-1]
    assert last_tool_msg.receipt is not None and last_tool_msg.receipt.status == "duplicate_skipped"


def test_pending_effectful_tool_blocks_blind_resume() -> None:
    session = Session()
    session.append(UserMessage("执行有副作用的操作"))
    session.append(AssistantMessage("", (ToolCall("ext1", "run_python", {"path": "a.py"}),)))
    assert len(pending_tools(session)) == 1
    with pytest.raises(CheckpointError):
        has_resumable_turn(session)


def test_token_budget_preserves_summary() -> None:
    strategy = RecentTurnsStrategy(ExtractiveHistorySummarizer(), recent_turn_limit=1)
    messages = (
        UserMessage("第一轮长问题 " + "甲" * 300),
        AssistantMessage("第一轮回答 " + "乙" * 300),
        UserMessage("第二轮问题 " + "丙" * 300),
        AssistantMessage("第二轮回答 " + "丁" * 300),
        UserMessage("当前问题"),
    )
    ctx = strategy.assemble(messages, system_prompt=DEFAULT_SYSTEM_PROMPT, tools=())
    budget = TokenBudget(window=1000, output=300)
    fitted, report = budget.fit(ctx)
    assert fitted.history_summary is not None
    assert report["summary_preserved"] is True
