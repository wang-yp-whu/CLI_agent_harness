"""Project workspace layout and safe path resolution."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path


WORKSPACE_FORMAT_VERSION = 1
DEFAULT_SKILLS_DIR = "skills"
DEFAULT_SESSION_DIR = ".harness/sessions"
DEFAULT_RUN_LOG_DIR = ".harness/logs"


class WorkspaceError(ValueError):
    """A workspace is missing, malformed, or attempts to escape its root."""


@dataclass(frozen=True, slots=True)
class Workspace:
    root: Path
    name: str
    skills_dir: Path
    session_dir: Path
    run_log_dir: Path
    config_path: Path

    @classmethod
    def open(cls, raw_root: str, *, create: bool = False) -> "Workspace":
        try:
            if not raw_root.strip():
                raise WorkspaceError("--workspace 必须是非空路径。")
            root = Path(raw_root).expanduser().resolve()
            if root.exists() and not root.is_dir():
                raise WorkspaceError(f"工作区路径不是目录：{root}")
            if not root.exists():
                if not create:
                    raise WorkspaceError(f"工作区目录不存在：{root}（可使用 --workspace-init 创建）。")
                root.mkdir(parents=True, exist_ok=True)
            config_path = _inside(root, Path(".harness/workspace.json"), "工作区配置文件")
            values = _read_config(config_path)
        except (OSError, RuntimeError, ValueError) as exc:
            if isinstance(exc, WorkspaceError):
                raise
            raise WorkspaceError(f"无法打开工作区 {raw_root}（{exc}）。") from exc

        name = values.get("name", root.name or root.anchor)
        if not isinstance(name, str) or not name.strip():
            raise WorkspaceError("工作区配置的 name 必须是非空字符串。")
        return cls(
            root=root,
            name=name,
            skills_dir=_config_dir(root, values.get("skills_dir", DEFAULT_SKILLS_DIR), "skills_dir"),
            session_dir=_config_dir(root, values.get("session_dir", DEFAULT_SESSION_DIR), "session_dir"),
            run_log_dir=_config_dir(root, values.get("run_log_dir", DEFAULT_RUN_LOG_DIR), "run_log_dir"),
            config_path=config_path,
        )

    def initialize(self) -> None:
        """Create the standard workspace metadata and runtime directories."""
        try:
            self.skills_dir.mkdir(parents=True, exist_ok=True)
            self.session_dir.mkdir(parents=True, exist_ok=True)
            self.run_log_dir.mkdir(parents=True, exist_ok=True)
            if self.config_path.exists():
                return
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            values = {
                "version": WORKSPACE_FORMAT_VERSION,
                "name": self.name,
                "skills_dir": str(self.skills_dir.relative_to(self.root)),
                "session_dir": str(self.session_dir.relative_to(self.root)),
                "run_log_dir": str(self.run_log_dir.relative_to(self.root)),
            }
            with tempfile.TemporaryDirectory(dir=self.config_path.parent) as staging:
                draft = Path(staging) / self.config_path.name
                draft.write_text(json.dumps(values, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                try:
                    os.link(draft, self.config_path)
                except FileExistsError:
                    # Another initialization already published the configuration.
                    pass
        except (OSError, UnicodeError) as exc:
            raise WorkspaceError(f"无法初始化工作区 {self.root}（{exc}）。") from exc

    def resolve_root_path(self, raw_path: str, *, flag: str) -> str:
        return str(_resolve_cli_path(self.root, raw_path, flag))

    def resolve_session_path(self, raw_path: str) -> str:
        return str(_resolve_cli_path(self.session_dir, raw_path, "--session"))

    def resolve_run_log_path(self, raw_path: str) -> str:
        return str(_resolve_cli_path(self.run_log_dir, raw_path, "--run-log"))

    def info(self) -> dict[str, str | int]:
        return {
            "version": WORKSPACE_FORMAT_VERSION,
            "name": self.name,
            "root": str(self.root),
            "config": str(self.config_path),
            "skills_dir": str(self.skills_dir),
            "session_dir": str(self.session_dir),
            "run_log_dir": str(self.run_log_dir),
        }


def _read_config(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise WorkspaceError(f"无法读取工作区配置 {path}（{exc}）。") from exc
    if not isinstance(value, dict):
        raise WorkspaceError("工作区配置必须是 JSON object。")
    version = value.get("version", WORKSPACE_FORMAT_VERSION)
    if type(version) is not int or version != WORKSPACE_FORMAT_VERSION:
        raise WorkspaceError("不支持的工作区配置版本。")
    unknown = set(value) - {"version", "name", "skills_dir", "session_dir", "run_log_dir"}
    if unknown:
        raise WorkspaceError(f"工作区配置包含未知字段：{sorted(unknown)!r}。")
    return value


def _config_dir(root: Path, raw_path: object, label: str) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise WorkspaceError(f"工作区配置的 {label} 必须是非空相对路径。")
    path = Path(raw_path)
    if path.is_absolute():
        raise WorkspaceError(f"工作区配置的 {label} 必须是相对路径。")
    return _inside(root, path, f"工作区配置的 {label}")


def _inside(base: Path, path: Path, label: str) -> Path:
    try:
        resolved = (base / path).resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise WorkspaceError(f"无法解析 {label} 路径 {path}（{exc}）。") from exc
    if not resolved.is_relative_to(base):
        raise WorkspaceError(f"{label} 不能超出目录 {base}。")
    return resolved


def _resolve_cli_path(base: Path, raw_path: str, flag: str) -> Path:
    if not raw_path.strip() or "\0" in raw_path:
        raise WorkspaceError(f"{flag} 必须是有效的非空路径。")
    try:
        path = Path(raw_path).expanduser()
    except RuntimeError as exc:
        raise WorkspaceError(f"无法解析 {flag} 路径 {raw_path}（{exc}）。") from exc
    return path if path.is_absolute() else _inside(base, path, flag)
