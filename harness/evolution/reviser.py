"""LLM-assisted Skill revision with anti-overfitting and length guards."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from ..agent_loop import Model
from ..context import ModelContext
from ..session import UserMessage
from ..skills import Skill
from .failure_analysis import FailureCluster

MAX_SKILL_INSTRUCTIONS_CHARS = 650
MAX_SKILL_DESCRIPTION_CHARS = 220

_REVISER_SYSTEM_PROMPT = """你是一位资深的 Coding Agent Harness 工程专家（Teacher），负责分析本地 8B 代码模型（Executor）在特定类别任务上的失败轨迹与报错，起草或修订极简高密度的 `SKILL.md` 调试指南。

严格要求：
1. 必须**可泛化到同类所有编程任务**，绝对禁止硬编码任何具体题号、特定函数名、具体测试数值或答案。
2. **严禁编造不存在的工具或命令行参数**：Executor 仅拥有 6 个真实工具：`list_dir`、`search_text`、`read_file`、`create_file`、`edit_file`、`run_tests`（无 shell、无 `-diff` 参数、无外部日志工具）。
3. **高区分度 description**：description 必须精准聚焦当前任务类别的核心技术关键词（中英结合，<=180 字符），避免使用过于宽泛的词导致误匹配到无关类别。
4. **极度精炼高杠杆 instructions（<=480 字符）**：用 3~4 条短小、直接、命令式英文或中文步骤，直击 8B 模型在该类失败轨迹暴露的具体短板（如跳过无用 `list_dir` 直接 `read_file`、二次 `edit_file` 须严格复核当前行与缩进、修复此类逻辑/边界/算法状态的核心检查点、通过 `run_tests` 后必须再自查一轮边界输入再结束）。
5. 仅输出合法 JSON 对象，格式如下：
{
  "description": "聚焦当前类别的高区分度中英检索摘要（<=180字符）",
  "instructions": "3~4条极简可执行清单（<=480字符）",
  "rationale": "简述针对轨迹中哪类失败做了什么改进"
}
"""


@dataclass(frozen=True, slots=True)
class RevisionProposal:
    """Structured candidate revision produced by the SkillReviser."""

    skill_name: str
    description: str
    instructions: str
    rationale: str
    task_types: tuple[str, ...]


def _extract_json_object(text: str) -> dict[str, object]:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fenced:
        cleaned = fenced.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            cleaned = cleaned[start : end + 1]
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Reviser 输出必须是 JSON 对象。")
    return parsed


def _sanitize_proposal(
    raw: dict[str, object],
    *,
    skill_name: str,
    cluster: FailureCluster,
    current_skill: Skill | None,
) -> RevisionProposal:
    description = str(raw.get("description") or (current_skill.description if current_skill else "")).strip()
    raw_instructions = raw.get("instructions")
    if isinstance(raw_instructions, list):
        instructions = "\n".join(
            f"{idx}. {str(item).strip()}" for idx, item in enumerate(raw_instructions, start=1) if str(item).strip()
        )
    else:
        instructions = str(raw_instructions or "").strip()
    rationale = str(raw.get("rationale") or f"针对 {cluster.dominant_failure} 修订排查策略").strip()

    if not description or not instructions:
        raise ValueError("Reviser 返回的 description 或 instructions 为空。")

    # Anti-overfitting guard: reject explicit task IDs leaked into instructions.
    for task_id in cluster.failed_task_ids:
        if task_id in instructions:
            instructions = instructions.replace(task_id, "同类任务")

    description = " ".join(description.splitlines())[:MAX_SKILL_DESCRIPTION_CHARS].strip()
    if len(instructions) > MAX_SKILL_INSTRUCTIONS_CHARS:
        instructions = instructions[:MAX_SKILL_INSTRUCTIONS_CHARS].rstrip()

    return RevisionProposal(
        skill_name=skill_name,
        description=description,
        instructions=instructions,
        rationale=rationale,
        task_types=(cluster.category,),
    )


class SkillReviser:
    """Draft candidate SKILL.md revisions from clustered failure evidence."""

    def __init__(self, model: Model, *, max_attempts: int = 2) -> None:
        self.model = model
        self.max_attempts = max(1, max_attempts)

    def propose(
        self,
        *,
        skill_name: str,
        cluster: FailureCluster,
        current_skill: Skill | None = None,
    ) -> RevisionProposal:
        evidence_lines = []
        for idx, ev in enumerate(cluster.evidences, start=1):
            trace_line = f"\n工具轨迹: {ev.tool_trace}" if ev.tool_trace else ""
            evidence_lines.append(
                f"样本 {idx}（难度={ev.difficulty}, 失败类={ev.failure_category}, "
                f"stop={ev.stop_reason}, agent自报完成={ev.agent_completed}, "
                f"公开测试通过={ev.public_verified}, 轮次={ev.model_calls}, "
                f"工具错误={ev.tool_errors}, 重复拦截={ev.repeated_blocks}）:{trace_line}\n"
                f"Verifier 报错摘要:\n{ev.verifier_excerpt}"
            )
        current_block = (
            f"当前技能版本 {current_skill.version}:\n"
            f"description: {current_skill.description}\n"
            f"instructions:\n{current_skill.instructions}"
            if current_skill is not None
            else "当前尚无该类任务的既有技能，请从零起草一份高复用排查指南。"
        )
        user_prompt = (
            f"目标技能名称：{skill_name}\n"
            f"任务类别：{cluster.category}\n"
            f"本轮统计：共 {cluster.total_evaluated} 题，失败 {cluster.failed_count} 题，"
            f"通过率 {cluster.pass_rate:.1%}，失败分布：{json.dumps(cluster.failure_counts, ensure_ascii=False)}\n\n"
            f"{current_block}\n\n"
            f"典型失败证据：\n" + "\n\n".join(evidence_lines) + "\n\n"
            "请分析这些失败背后的共性工程原因，给出修订后的通用技能 JSON。"
        )

        last_error: Exception | None = None
        for _attempt in range(self.max_attempts):
            context = ModelContext(
                strategy="single_shot",
                system_prompt=_REVISER_SYSTEM_PROMPT,
                tools=(),
                history_summary=None,
                recent_turns=(),
                current_turn=(UserMessage(user_prompt),),
            )
            reply = self.model(context)
            try:
                raw = _extract_json_object(reply.content)
                return _sanitize_proposal(
                    raw,
                    skill_name=skill_name,
                    cluster=cluster,
                    current_skill=current_skill,
                )
            except (ValueError, json.JSONDecodeError) as exc:
                last_error = exc
        raise ValueError(f"SkillReviser 连续 {self.max_attempts} 次未能产出合法修订 JSON：{last_error}")
