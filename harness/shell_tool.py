"""Run allowlisted read-only commands against one approved workspace snapshot."""

import json
import os
import selectors
import signal
import stat
import subprocess
import tempfile
from hashlib import sha256
from pathlib import Path
from time import monotonic
from uuid import uuid4

from .file_tools import WorkspaceFiles
from .session import JSONValue
from .tools import PreparedTool, ToolDefinition, ToolRegistry
from .workspace import Workspace


IMAGE = "python:3.13-slim"
TIME_LIMIT = 10
OUTPUT_LIMIT = 4096
_OPERATIONS = {
    "count_lines": ("/usr/bin/wc", "-l"),
    "count_bytes": ("/usr/bin/wc", "-c"),
    "sha256": ("/usr/bin/sha256sum",),
}


def _local_docker_host() -> str:
    for path in (Path("/var/run/docker.sock"), Path.home() / ".docker/run/docker.sock"):
        try:
            if stat.S_ISSOCK(path.stat().st_mode):
                return f"unix://{path}"
        except FileNotFoundError:
            continue
    raise ValueError("本地 Docker 套接字不可用。请启动 Docker。")


def _remove(docker: list[str], name: str, env: dict[str, str]) -> None:
    try:
        result = subprocess.run(
            [*docker, "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=env, timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError(f"无法确认只读容器已清理（{name}）。") from exc
    if result.returncode != 0 and b"No such container" not in result.stderr:
        raise ValueError(f"无法确认只读容器已清理（{name}）。")


def _collect(process: subprocess.Popen[bytes], output: bytearray) -> str:
    deadline = monotonic() + TIME_LIMIT
    assert process.stdout is not None
    with selectors.DefaultSelector() as selector:
        selector.register(process.stdout, selectors.EVENT_READ)
        while (remaining := deadline - monotonic()) > 0 and selector.select(remaining):
            chunk = os.read(process.stdout.fileno(), OUTPUT_LIMIT + 1 - len(output))
            if not chunk:
                break
            output.extend(chunk)
            if len(output) > OUTPUT_LIMIT:
                return "output_limit"
        else:
            return "timeout"
    try:
        process.wait(timeout=max(0, deadline - monotonic()))
    except subprocess.TimeoutExpired:
        return "timeout"
    return "exited" if process.returncode == 0 else "command_error"


def _run(operation: str, content: bytes) -> dict[str, JSONValue]:
    host = _local_docker_host()
    env = {"PATH": os.environ.get("PATH", os.defpath)}
    name = f"harness-shell-{uuid4().hex}"
    executable, *flags = _OPERATIONS[operation]
    output = bytearray()
    status = "interrupted"
    with tempfile.TemporaryDirectory(prefix="harness-docker-") as config, tempfile.TemporaryFile() as stdin:
        # Ignore the user's Docker contexts and client proxy configuration.
        docker = ["docker", "--config", config, "--host", host]
        command = [
            *docker, "run", "--rm", "--init", "--name", name, "--pull=never", "--interactive",
            "--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "--user=65534:65534", "--pids-limit=16", "--memory=64m", "--memory-swap=64m",
            "--cpus=1", "--log-driver=none", "--entrypoint", executable, IMAGE, *flags,
        ]
        stdin.write(content)
        stdin.seek(0)
        try:
            process = subprocess.Popen(command, stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       start_new_session=True, env=env)
        except OSError as exc:
            raise ValueError("无法启动本地 Docker 客户端。") from exc
        try:
            status = _collect(process, output)
        finally:
            try:
                if process.poll() is None:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait(timeout=2)
            finally:
                try:
                    if status != "exited":
                        _remove(docker, name, env)
                finally:
                    if process.stdout is not None:
                        process.stdout.close()
    exit_code = process.returncode if status in {"exited", "command_error"} else None
    return {"status": status, "exit_code": exit_code,
            "output": output[:OUTPUT_LIMIT].decode("utf-8", errors="replace").strip()}


def register_shell_tool(registry: ToolRegistry, workspace: Workspace) -> None:
    files = WorkspaceFiles(workspace)

    def prepare(arguments: dict[str, JSONValue]) -> PreparedTool:
        operation, path = arguments["operation"], arguments["path"]
        assert isinstance(operation, str) and isinstance(path, str)
        text, location = files.text_snapshot(path)
        content = text.encode("utf-8")
        # Approval and execution refer to the same in-memory bytes.
        preview = "\n".join((
            f"工作区文件快照 {json.dumps(location['absolute_path'])}",
            f"容器命令 {' '.join(_OPERATIONS[operation])}",
            f"输入 {len(content)} 字节，SHA-256 {sha256(content).hexdigest()}",
            "本地 Docker，网络关闭，文件系统只读。",
        ))

        def run() -> JSONValue:
            return {**location, "operation": operation, **_run(operation, content)}

        return PreparedTool(preview, run, {"operation": operation, "snapshot_bytes": len(content)})

    registry.register(ToolDefinition("run_shell", "审批后在本地离线容器对一个工作区文本文件计算行数、字节数或 SHA-256。", {
        "type": "object", "properties": {
            "operation": {"type": "string", "enum": list(_OPERATIONS),
                          "description": "count_lines 统计换行符，count_bytes 统计字节，sha256 计算哈希。"},
            "path": {"type": "string", "description": "工作区内一个 UTF-8 文本文件。"},
        }, "required": ["operation", "path"], "additionalProperties": False,
    }), prepare=prepare, effect="external_read")
