"""Discover and activate local SKILL.md instruction bundles."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .context import DEFAULT_SYSTEM_PROMPT


class SkillError(ValueError):
    """A skill directory or SKILL.md file is invalid."""


_HAN = "\u3400-\u9fff"
_TERM_RUNS = re.compile(fr"[{_HAN}]+|[^\W_{_HAN}]+")
_LOW_SIGNAL_TERMS = {
    "请问", "请你", "请帮", "帮我", "我想", "想要", "一下", "现在", "如何", "什么",
    "可以", "能够", "需要", "这个", "那个", "一个", "进行", "以及", "并且", "工作",
    "the", "a", "an", "to", "and", "of", "please", "can", "could", "would", "me", "my",
    "you", "it", "this", "that", "help", "need",
}


def _description_terms(text: str) -> set[str]:
    """Extract deterministic Chinese bigrams and English words for skill matching."""
    terms: set[str] = set()
    for run in _TERM_RUNS.findall(text.casefold()):
        if "\u3400" <= run[0] <= "\u9fff" and len(run) > 1:
            terms.update(run[index:index + 2] for index in range(len(run) - 1))
        else:
            terms.add(run)
    return terms - _LOW_SIGNAL_TERMS


_VALID_STATUSES = frozenset({"draft", "candidate", "active", "archived"})


@dataclass(frozen=True, slots=True)
class Skill:
    name: str
    description: str
    instructions: str
    path: Path
    version: str = "1.0.0"
    task_types: tuple[str, ...] = ()
    status: str = "active"
    parent_version: str | None = None


@dataclass(frozen=True, slots=True)
class LexicalSkillMatch:
    skill: Skill
    overlap: int
    coverage: float
    eligible: bool


@dataclass(frozen=True, slots=True)
class SkillCatalog:
    skills: tuple[Skill, ...]

    @classmethod
    def discover(
        cls,
        directories: tuple[str, ...],
        *,
        include_statuses: frozenset[str] | None = frozenset({"active"}),
    ) -> "SkillCatalog":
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
                if include_statuses is not None and skill.status not in include_statuses:
                    continue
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

    def select_relevant(self, prompt: str, *, max_skills: int = 3) -> tuple[Skill, ...]:
        """Select up to ``max_skills`` by lexical overlap with each skill description.

        This deliberately avoids an extra model request. The description is the only
        skill metadata used for matching; instructions and names do not affect ranking.
        """
        if max_skills < 1:
            raise ValueError("max_skills 必须是正整数。")
        return tuple(match.skill for match in self.rank_relevance(prompt) if match.eligible)[:max_skills]

    def rank_relevance(self, prompt: str) -> tuple[LexicalSkillMatch, ...]:
        prompt_terms = _description_terms(prompt)
        if not prompt_terms:
            return ()

        ranked = []
        for skill in self.skills:
            description_terms = _description_terms(skill.description)
            overlap = prompt_terms & description_terms
            # Two Chinese bigrams reduce accidental matches. A single distinctive
            # English word is still enough to support short English prompts.
            distinctive_english = any(
                len(term) >= 4 and not ("\u3400" <= term[0] <= "\u9fff")
                for term in overlap
            )
            ranked.append(LexicalSkillMatch(
                skill, len(overlap), len(overlap) / len(description_terms) if description_terms else 0.0,
                len(overlap) >= 2 or distinctive_english,
            ))

        ranked.sort(key=lambda match: (-match.overlap, -match.coverage))
        return tuple(ranked)

    @staticmethod
    def system_prompt(
        active: tuple[Skill, ...], *, base: str = DEFAULT_SYSTEM_PROMPT,
    ) -> str:
        if not active:
            return base
        sections = [base, "\n\n以下是本轮启用的技能指令，请在不违反系统指令和项目规则的前提下遵循："]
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
    version = "1.0.0"
    task_types: tuple[str, ...] = ()
    status = "active"
    parent_version: str | None = None
    instructions = content
    if content.startswith("---\n"):
        end = content.find("\n---\n", 4)
        if end < 0:
            raise SkillError(f"技能文件的 front matter 未闭合：{path}。")
        metadata = content[4:end].splitlines()
        for line in metadata:
            if not line.strip():
                continue
            if ":" not in line:
                raise SkillError(f"技能文件元数据格式错误：{path}。")
            key, value = line.split(":", 1)
            key, value = key.strip(), value.strip()
            if key == "name":
                name = value
            elif key == "description":
                description = value
            elif key == "version":
                if not value:
                    raise SkillError(f"技能版本号不能为空：{path}。")
                version = value
            elif key == "task_types":
                cleaned = value.strip("[]")
                task_types = tuple(part.strip().strip("'\"") for part in cleaned.split(",") if part.strip())
            elif key == "status":
                if value not in _VALID_STATUSES:
                    raise SkillError(f"技能状态无效 {value!r}，支持 {sorted(_VALID_STATUSES)!r}：{path}。")
                status = value
            elif key == "parent_version":
                parent_version = value or None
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
    return Skill(
        name, description, instructions.strip(), path,
        version=version, task_types=task_types, status=status, parent_version=parent_version,
    )
