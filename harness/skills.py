"""Discover and activate local SKILL.md instruction bundles."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .context import DEFAULT_SYSTEM_PROMPT


class SkillError(ValueError):
    """A skill directory or SKILL.md file is invalid."""


@dataclass(frozen=True, slots=True)
class Skill:
    name: str
    description: str
    instructions: str
    path: Path


@dataclass(frozen=True, slots=True)
class SkillCatalog:
    skills: tuple[Skill, ...]

    @classmethod
    def discover(cls, directories: tuple[str, ...]) -> "SkillCatalog":
        found: list[Skill] = []
        seen: set[str] = set()
        for raw_directory in directories:
            directory = Path(raw_directory).expanduser()
            if not directory.is_dir():
                raise SkillError(f"技能目录不存在或不是目录：{directory}")
            try:
                entries = sorted(directory.iterdir(), key=lambda path: path.name)
            except OSError as exc:
                raise SkillError(f"无法读取技能目录 {directory}（{exc}）。") from exc
            for entry in entries:
                skill_file = entry / "SKILL.md"
                if not entry.is_dir() or not skill_file.is_file():
                    continue
                skill = _parse_skill(skill_file, fallback_name=entry.name)
                if skill.name in seen:
                    raise SkillError(f"发现重复技能名称：{skill.name!r}。")
                seen.add(skill.name)
                found.append(skill)
        return cls(tuple(found))

    def names(self) -> tuple[str, ...]:
        return tuple(skill.name for skill in self.skills)

    def select(self, names: tuple[str, ...]) -> tuple[Skill, ...]:
        if not names:
            return ()
        by_name = {skill.name: skill for skill in self.skills}
        unknown = [name for name in names if name not in by_name]
        if unknown:
            raise SkillError(f"未知技能：{unknown!r}。可用技能：{sorted(by_name)!r}。")
        return tuple(by_name[name] for name in names)

    @staticmethod
    def system_prompt(
        active: tuple[Skill, ...], *, base: str = DEFAULT_SYSTEM_PROMPT,
    ) -> str:
        if not active:
            return base
        sections = [base, "\n\n以下是本轮启用的技能指令，请在不违反系统指令的前提下遵循："]
        for skill in active:
            sections.append(f"\n\n<skill name=\"{skill.name}\">\n{skill.instructions}\n</skill>")
        return "".join(sections)


def _parse_skill(path: Path, *, fallback_name: str) -> Skill:
    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise SkillError(f"无法读取技能文件 {path}（{exc}）。") from exc
    if not content.strip():
        raise SkillError(f"技能文件不能为空：{path}。")

    name = fallback_name
    description = ""
    instructions = content
    if content.startswith("---\n"):
        end = content.find("\n---\n", 4)
        if end < 0:
            raise SkillError(f"技能文件的 front matter 未闭合：{path}。")
        metadata = content[4:end].splitlines()
        for line in metadata:
            if ":" not in line:
                raise SkillError(f"技能文件元数据格式错误：{path}。")
            key, value = line.split(":", 1)
            key, value = key.strip(), value.strip()
            if key == "name":
                name = value
            elif key == "description":
                description = value
            else:
                raise SkillError(f"技能文件包含未知元数据字段 {key!r}：{path}。")
        instructions = content[end + len("\n---\n"):]

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise SkillError(f"技能名称必须是 ASCII 标识符：{name!r}。")
    if not instructions.strip():
        raise SkillError(f"技能指令不能为空：{path}。")
    if not description:
        first_heading = next(
            (line.removeprefix("#").strip() for line in instructions.splitlines() if line.startswith("#")),
            "",
        )
        description = first_heading or "无描述"
    return Skill(name, description, instructions.strip(), path)
