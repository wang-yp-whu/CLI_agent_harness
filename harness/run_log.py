"""Write opt-in JSON Lines containing only agent run metadata."""

import json
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO
from uuid import uuid4

from .agent_loop import RunFields, RunObserver


class RunLogError(ValueError):
    """The requested log file could not be created."""


class JsonlRunLog:
    def __init__(self, stream: TextIO, warn: Callable[[str], None]) -> None:
        self._stream = stream
        self._warn = warn
        self._failed = False

    def for_turn(self, *, provider: str, strategy: str) -> RunObserver:
        run_id = uuid4().hex

        def emit(event: str, fields: RunFields) -> None:
            if self._failed:
                return
            record = {
                "event": event,
                "run_id": run_id,
                "timestamp": datetime.now(UTC).isoformat(timespec="milliseconds"),
                "provider": provider,
                "strategy": strategy,
                **fields,
            }
            try:
                self._stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            except OSError as exc:
                self._report_failure(exc)

        return emit

    def _report_failure(self, error: OSError) -> None:
        if not self._failed:
            self._failed = True
            self._warn(f"运行日志写入失败（{error}）。")

    def close(self) -> None:
        try:
            self._stream.close()
        except OSError as exc:
            self._report_failure(exc)


@contextmanager
def open_run_log(
    path: str,
    *,
    session_path: str | None,
    warn: Callable[[str], None],
) -> Iterator[JsonlRunLog]:
    """Create a fresh private log file, preserving any existing file at the path."""
    try:
        target = Path(path).expanduser()
        if session_path is not None and target.resolve() == Path(session_path).expanduser().resolve():
            raise RunLogError("--run-log 与 --session 必须使用不同路径。")
        stream = open(target, "x", encoding="utf-8", buffering=1, opener=_private_open)
    except FileExistsError as exc:
        raise RunLogError(f"日志文件 {target} 已存在，请指定一个新路径。") from exc
    except (OSError, RuntimeError) as exc:
        raise RunLogError(f"无法创建日志文件 {path}（{exc}）。") from exc

    log = JsonlRunLog(stream, warn)
    try:
        yield log
    finally:
        log.close()


def _private_open(path: str, flags: int) -> int:
    return os.open(path, flags, 0o600)
