"""Read the root workspace instruction file with bounded input."""

import os
import stat
from dataclasses import dataclass
from pathlib import Path


PROJECT_RULES_FILENAME = "AGENTS.md"
PROJECT_RULES_MAX_BYTES = 16_384


class ProjectRulesError(ValueError):
    """A present project rules file could not safely be loaded."""


@dataclass(frozen=True, slots=True)
class ProjectRules:
    path: Path
    content: str
    byte_size: int


def load_project_rules(root: Path) -> ProjectRules | None:
    """Read only a regular root-level AGENTS.md, without following symlinks."""
    path = root / PROJECT_RULES_FILENAME
    if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
        if not os.path.lexists(path):
            return None
        raise ProjectRulesError(f"此平台不支持安全打开项目规则：{path}")
    root_fd = None
    rule_fd = None
    try:
        root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            rule_fd = os.open(
                PROJECT_RULES_FILENAME,
                os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                dir_fd=root_fd,
            )
        except FileNotFoundError:
            return None
        info = os.fstat(rule_fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_dev != os.fstat(root_fd).st_dev:
            raise ProjectRulesError(f"项目规则须为工作区文件系统内无硬链接的普通文件：{path}")
        with os.fdopen(rule_fd, "rb") as stream:
            rule_fd = None
            raw = stream.read(PROJECT_RULES_MAX_BYTES + 1)
    except OSError as exc:
        raise ProjectRulesError(f"无法读取项目规则 {path}（{exc.strerror}）。") from exc
    finally:
        if rule_fd is not None:
            os.close(rule_fd)
        if root_fd is not None:
            os.close(root_fd)
    if len(raw) > PROJECT_RULES_MAX_BYTES:
        raise ProjectRulesError(f"项目规则超过 {PROJECT_RULES_MAX_BYTES} 字节：{path}")
    try:
        content = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ProjectRulesError(f"项目规则必须使用 UTF-8：{path}") from exc
    if "\0" in content:
        raise ProjectRulesError(f"项目规则含空字符：{path}")
    if not content.strip():
        raise ProjectRulesError(f"项目规则为空：{path}")
    return ProjectRules(path, content, len(raw))
