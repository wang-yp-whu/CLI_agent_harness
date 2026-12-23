"""Versioned Skill registry with atomic promotion, rollback, and audit trail."""

from __future__ import annotations

import difflib
import json
import re
import shutil
import tempfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from ..skills import Skill, SkillCatalog


@dataclass(frozen=True, slots=True)
class StagedCandidate:
    """A candidate skill revision placed in an isolated directory for gate evaluation."""

    skill_name: str
    version: str
    parent_version: str | None
    description: str
    instructions: str
    task_types: tuple[str, ...]
    staging_skills_dir: Path
    motivation: str
    source_task_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AuditEntry:
    """Immutable audit log entry for every skill publish, reject, or rollback event."""

    timestamp: str
    action: str
    skill_name: str
    version: str
    parent_version: str | None
    motivation: str
    source_task_ids: tuple[str, ...]
    metrics: dict[str, object]
    diff_summary: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def render_skill_markdown(
    *,
    name: str,
    description: str,
    instructions: str,
    version: str = "1.0.0",
    task_types: tuple[str, ...] = (),
    status: str = "active",
    parent_version: str | None = None,
) -> str:
    """Render a SKILL.md document compatible with harness.skills.SkillCatalog."""
    clean_desc = " ".join(description.splitlines()).strip()
    lines = [
        "---",
        f"name: {name}",
        f"description: {clean_desc}",
        f"version: {version}",
        f"status: {status}",
    ]
    if task_types:
        lines.append(f"task_types: [{', '.join(task_types)}]")
    if parent_version is not None:
        lines.append(f"parent_version: {parent_version}")
    lines.append("---")
    lines.append(instructions.strip())
    lines.append("")
    return "\n".join(lines)


def _bump_minor(version: str | None) -> str:
    if not version:
        return "1.0.0"
    match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", version.strip())
    if not match:
        return f"{version}.1"
    major, minor, _patch = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
    return f"{major}.{minor + 1}.0"


def _unified_diff(old_text: str, new_text: str, *, max_chars: int = 1200) -> str:
    diff = "\n".join(
        difflib.unified_diff(
            old_text.splitlines(),
            new_text.splitlines(),
            fromfile="before",
            tofile="after",
            lineterm="",
        )
    )
    if len(diff) > max_chars:
        return diff[:max_chars] + "\n...[diff truncated]"
    return diff


class SkillRegistryStore:
    """Manage active skills, immutable version archives, and gate audit logs."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.active_dir = self.root / "active"
        self.versions_dir = self.root / "versions"
        self.staging_root = self.root / "staging"
        self.audit_path = self.root / "audit.jsonl"
        self.active_dir.mkdir(parents=True, exist_ok=True)
        self.versions_dir.mkdir(parents=True, exist_ok=True)
        self.staging_root.mkdir(parents=True, exist_ok=True)

    def active_catalog(self) -> SkillCatalog:
        return SkillCatalog.discover((str(self.active_dir),))

    def get_active(self, skill_name: str) -> Skill | None:
        for skill in self.active_catalog().skills:
            if skill.name == skill_name:
                return skill
        return None

    def seed_skill(
        self,
        *,
        name: str,
        description: str,
        instructions: str,
        task_types: tuple[str, ...] = (),
        version: str = "1.0.0",
        overwrite: bool = False,
    ) -> Skill:
        active_file = self.active_dir / name / "SKILL.md"
        if active_file.exists() and not overwrite:
            existing = self.get_active(name)
            assert existing is not None
            return existing
        content = render_skill_markdown(
            name=name,
            description=description,
            instructions=instructions,
            version=version,
            task_types=task_types,
            status="active",
        )
        self._write_version_and_activate(name, version, content)
        self._append_audit(
            AuditEntry(
                timestamp=datetime.now(UTC).isoformat(timespec="seconds"),
                action="seeded",
                skill_name=name,
                version=version,
                parent_version=None,
                motivation="initial baseline skill",
                source_task_ids=(),
                metrics={},
                diff_summary="(initial seed)",
            )
        )
        skill = self.get_active(name)
        assert skill is not None
        return skill

    def stage_candidate(
        self,
        *,
        skill_name: str,
        description: str,
        instructions: str,
        task_types: tuple[str, ...],
        motivation: str,
        source_task_ids: tuple[str, ...],
    ) -> StagedCandidate:
        current = self.get_active(skill_name)
        parent_version = current.version if current is not None else None
        next_version = self._next_available_version(skill_name, parent_version)

        stage_dir = Path(tempfile.mkdtemp(prefix=f"{skill_name}-v{next_version}-", dir=self.staging_root))
        # Copy all currently active skills into staging, then replace/add the candidate skill.
        for child in self.active_dir.iterdir():
            if child.is_dir() and (child / "SKILL.md").is_file():
                shutil.copytree(child, stage_dir / child.name, dirs_exist_ok=True)

        cand_dir = stage_dir / skill_name
        cand_dir.mkdir(parents=True, exist_ok=True)
        # Keep status='active' inside staging so SkillCatalog.discover activates it during gate eval.
        cand_md = render_skill_markdown(
            name=skill_name,
            description=description,
            instructions=instructions,
            version=next_version,
            task_types=task_types,
            status="active",
            parent_version=parent_version,
        )
        (cand_dir / "SKILL.md").write_text(cand_md, encoding="utf-8")

        # Validate immediately with SkillCatalog to catch syntax/schema bugs early.
        SkillCatalog.discover((str(stage_dir),))
        return StagedCandidate(
            skill_name=skill_name,
            version=next_version,
            parent_version=parent_version,
            description=description,
            instructions=instructions,
            task_types=task_types,
            staging_skills_dir=stage_dir,
            motivation=motivation,
            source_task_ids=source_task_ids,
        )

    def publish_candidate(self, candidate: StagedCandidate, *, metrics: dict[str, object]) -> Skill:
        old_file = self.active_dir / candidate.skill_name / "SKILL.md"
        old_text = old_file.read_text(encoding="utf-8") if old_file.is_file() else ""
        new_text = render_skill_markdown(
            name=candidate.skill_name,
            description=candidate.description,
            instructions=candidate.instructions,
            version=candidate.version,
            task_types=candidate.task_types,
            status="active",
            parent_version=candidate.parent_version,
        )
        self._write_version_and_activate(candidate.skill_name, candidate.version, new_text)
        self._append_audit(
            AuditEntry(
                timestamp=datetime.now(UTC).isoformat(timespec="seconds"),
                action="published",
                skill_name=candidate.skill_name,
                version=candidate.version,
                parent_version=candidate.parent_version,
                motivation=candidate.motivation,
                source_task_ids=candidate.source_task_ids,
                metrics=metrics,
                diff_summary=_unified_diff(old_text, new_text),
            )
        )
        self.cleanup_staging(candidate)
        skill = self.get_active(candidate.skill_name)
        assert skill is not None
        return skill

    def reject_candidate(self, candidate: StagedCandidate, *, reason: str, metrics: dict[str, object]) -> None:
        old_file = self.active_dir / candidate.skill_name / "SKILL.md"
        old_text = old_file.read_text(encoding="utf-8") if old_file.is_file() else ""
        archived_text = render_skill_markdown(
            name=candidate.skill_name,
            description=candidate.description,
            instructions=candidate.instructions,
            version=candidate.version,
            task_types=candidate.task_types,
            status="archived",
            parent_version=candidate.parent_version,
        )
        ver_dir = self.versions_dir / candidate.skill_name / candidate.version
        ver_dir.mkdir(parents=True, exist_ok=True)
        (ver_dir / "SKILL.md").write_text(archived_text, encoding="utf-8")
        self._append_audit(
            AuditEntry(
                timestamp=datetime.now(UTC).isoformat(timespec="seconds"),
                action="rejected",
                skill_name=candidate.skill_name,
                version=candidate.version,
                parent_version=candidate.parent_version,
                motivation=f"{candidate.motivation} | gate_reason={reason}",
                source_task_ids=candidate.source_task_ids,
                metrics=metrics,
                diff_summary=_unified_diff(old_text, archived_text),
            )
        )
        self.cleanup_staging(candidate)

    def rollback(self, skill_name: str, target_version: str, *, reason: str = "manual rollback") -> Skill:
        ver_file = self.versions_dir / skill_name / target_version / "SKILL.md"
        if not ver_file.is_file():
            raise FileNotFoundError(f"找不到技能 {skill_name} 的历史版本 {target_version}。")
        current = self.get_active(skill_name)
        old_text = (self.active_dir / skill_name / "SKILL.md").read_text(encoding="utf-8") if current else ""
        restored = ver_file.read_text(encoding="utf-8").replace("status: archived", "status: active", 1)
        target_dir = self.active_dir / skill_name
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / "SKILL.md").write_text(restored, encoding="utf-8")
        self._append_audit(
            AuditEntry(
                timestamp=datetime.now(UTC).isoformat(timespec="seconds"),
                action="rolled_back",
                skill_name=skill_name,
                version=target_version,
                parent_version=current.version if current else None,
                motivation=reason,
                source_task_ids=(),
                metrics={},
                diff_summary=_unified_diff(old_text, restored),
            )
        )
        skill = self.get_active(skill_name)
        assert skill is not None
        return skill

    def cleanup_staging(self, candidate: StagedCandidate) -> None:
        if candidate.staging_skills_dir.exists():
            shutil.rmtree(candidate.staging_skills_dir, ignore_errors=True)

    def audit_entries(self) -> tuple[dict[str, object], ...]:
        if not self.audit_path.exists():
            return ()
        return tuple(
            json.loads(line)
            for line in self.audit_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )

    def _next_available_version(self, skill_name: str, parent_version: str | None) -> str:
        candidate = _bump_minor(parent_version)
        skill_versions = self.versions_dir / skill_name
        while (skill_versions / candidate).exists():
            candidate = _bump_minor(candidate)
        return candidate

    def _write_version_and_activate(self, skill_name: str, version: str, content: str) -> None:
        ver_dir = self.versions_dir / skill_name / version
        ver_dir.mkdir(parents=True, exist_ok=True)
        (ver_dir / "SKILL.md").write_text(content, encoding="utf-8")

        target_dir = self.active_dir / skill_name
        target_dir.mkdir(parents=True, exist_ok=True)
        tmp = target_dir / f".SKILL.{version}.tmp"
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(target_dir / "SKILL.md")

    def _append_audit(self, entry: AuditEntry) -> None:
        with self.audit_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")
