from __future__ import annotations

import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from harness.cli import main
from harness.context import ModelContext
from harness.session import AssistantMessage
from harness.skills import Skill, SkillCatalog


class SkillSelectionTests(unittest.TestCase):
    def test_skill_description_selects_relevant_skill_and_injects_instructions(self) -> None:
        skills = SkillCatalog((
            Skill("files", "读取、编辑和搜索工作区文件", "文件技能指令", Path("files/SKILL.md")),
            Skill("math", "执行数学计算和数值推导", "数学技能指令", Path("math/SKILL.md")),
        ))
        selected = skills.select_relevant("请读取工作区里的配置文件")
        self.assertEqual([skill.name for skill in selected], ["files"])
        prompt = SkillCatalog.system_prompt(selected, base="基础指令")
        self.assertIn('<skill name="files">', prompt)
        self.assertIn("文件技能指令", prompt)
        self.assertNotIn("数学技能指令", prompt)

    def test_no_relevant_skill_is_not_injected(self) -> None:
        skills = SkillCatalog((
            Skill("file-tools", "管理个人日历", "读取和编辑工作区文件", Path("files/SKILL.md")),
        ))
        self.assertEqual(skills.select_relevant("请写一首诗"), ())

    def test_automatic_selection_is_capped_and_keeps_catalog_order_for_ties(self) -> None:
        skills = SkillCatalog(tuple(
            Skill(f"skill-{index}", "读取、编辑和搜索工作区文件", "指令", Path(f"{index}/SKILL.md"))
            for index in range(4)
        ))
        selected = skills.select_relevant("请读取工作区里的配置文件", max_skills=3)
        self.assertEqual([skill.name for skill in selected], ["skill-0", "skill-1", "skill-2"])

    def test_auto_skill_selection_is_injected_into_actual_model_context(self) -> None:
        with TemporaryDirectory() as directory:
            skill_dir = Path(directory) / "files"
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text(
                "---\nname: files\ndescription: 读取、编辑和搜索工作区文件\n---\n读取文件技能指令",
                encoding="utf-8",
            )
            contexts: list[ModelContext] = []

            def model(context: ModelContext) -> AssistantMessage:
                contexts.append(context)
                return AssistantMessage("已检查文件技能上下文。")

            with (patch("harness.cli.respond", side_effect=model),
                  redirect_stdout(StringIO()), redirect_stderr(StringIO())):
                code = main([
                    "--skills-dir", directory, "--auto-skills", "--skill-matching", "lexical", "--no-turn-stats",
                    "请读取工作区里的配置文件",
                ])

        self.assertEqual(code, 0)
        self.assertEqual(len(contexts), 1)
        self.assertIn('<skill name="files">', contexts[0].system_prompt)
        self.assertIn("读取文件技能指令", contexts[0].system_prompt)

    def test_auto_selection_is_opt_in_even_when_skill_catalog_is_present(self) -> None:
        with TemporaryDirectory() as directory:
            skill_dir = Path(directory) / "files"
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text(
                "---\nname: files\ndescription: 读取、编辑和搜索工作区文件\n---\n读取文件技能指令",
                encoding="utf-8",
            )
            contexts: list[ModelContext] = []

            def model(context: ModelContext) -> AssistantMessage:
                contexts.append(context)
                return AssistantMessage("没有自动启用技能。")

            with (patch("harness.cli.respond", side_effect=model),
                  redirect_stdout(StringIO()), redirect_stderr(StringIO())):
                code = main([
                    "--skills-dir", directory, "--no-turn-stats",
                    "请读取工作区里的配置文件",
                ])

        self.assertEqual(code, 0)
        self.assertNotIn("<skill ", contexts[0].system_prompt)


if __name__ == "__main__":
    unittest.main()
