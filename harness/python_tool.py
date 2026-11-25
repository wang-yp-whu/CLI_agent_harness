"""Opt-in validation of one workspace Python file in a disposable container."""

import json
import os
import selectors
import subprocess
import tempfile
from time import monotonic, sleep
from uuid import uuid4

from .file_tools import WorkspaceFiles
from .session import JSONValue
from .tools import ToolDefinition, ToolRegistry
from .workspace import Workspace


IMAGE = "python:3.13-slim"
TIME_LIMIT = 15
OUTPUT_LIMIT = 4096
_VERIFY = """
import json, sys
job = json.load(sys.stdin)
scope = {'__name__': 'validation_target', '__file__': '/validation/target.py'}
exec(compile(job['source'], scope['__file__'], 'exec'), scope)
result = scope[job['function']](*job['args'])
actual = json.dumps(result, ensure_ascii=False, allow_nan=False, sort_keys=True)
print('actual:', actual, flush=True)
expected = json.dumps(job['expected'], ensure_ascii=False, allow_nan=False, sort_keys=True)
if actual != expected:
    print('expected:', expected, flush=True)
    sys.exit(1)
print('validation: matched', flush=True)
"""


def _remove_container(name: str) -> bool:
    deadline = monotonic() + 5
    while (remaining := deadline - monotonic()) > 0:
        try:
            removal = subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=remaining)
        except (OSError, subprocess.TimeoutExpired):
            return False
        if removal.returncode == 0 or b"No such container" in removal.stderr:
            return True
        # --rm may already be removing the container after the client disconnects.
        if b"is already in progress" not in removal.stderr:
            return False
        sleep(0.1)
    return False


def _run(job: dict[str, JSONValue]) -> dict[str, JSONValue]:
    name = f"harness-python-{uuid4().hex}"
    command = [
        "docker", "run", "--rm", "--name", name, "--pull=never", "--interactive",
        "--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
        "--user=65534:65534", "--pids-limit=32", "--memory=128m", "--memory-swap=128m",
        "--cpus=1", "--log-driver=none", "--entrypoint=python3", IMAGE,
        "-I", "-B", "-S", "-u", "-c", _VERIFY,
    ]
    output = bytearray()
    status = "exited"
    cleanup_ok = True
    with tempfile.TemporaryFile() as stdin:
        stdin.write(json.dumps(job, ensure_ascii=False, allow_nan=False).encode("utf-8"))
        stdin.seek(0)
        try:
            process = subprocess.Popen(command, stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        except OSError as exc:
            raise ValueError("Docker 不可用；未在宿主机执行 Python。") from exc
        try:
            deadline = monotonic() + TIME_LIMIT
            with selectors.DefaultSelector() as selector:
                assert process.stdout is not None
                selector.register(process.stdout, selectors.EVENT_READ)
                while monotonic() < deadline and selector.select(max(0, deadline - monotonic())):
                    chunk = os.read(process.stdout.fileno(), OUTPUT_LIMIT + 1 - len(output))
                    if not chunk:
                        break
                    output.extend(chunk)
                    if len(output) > OUTPUT_LIMIT:
                        status = "output_limit"
                        break
                else:
                    status = "timeout"
            if status == "exited":
                try:
                    process.wait(timeout=max(0, deadline - monotonic()))
                except subprocess.TimeoutExpired:
                    status = "timeout"
        finally:
            if status != "exited" or process.poll() is None:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                cleanup_ok = _remove_container(name)
            if process.stdout is not None:
                process.stdout.close()
    exit_code = process.returncode if status == "exited" else None
    if exit_code == 125:
        status = "docker_error"
    result: dict[str, JSONValue] = {
        "status": status, "exit_code": exit_code,
        "output": output[:OUTPUT_LIMIT].decode("utf-8", errors="replace"),
        "matched": exit_code == 0 and output.endswith(b"validation: matched\n"),
    }
    if not cleanup_ok:
        result["cleanup_unconfirmed"] = name
    return result


def register_python_tool(registry: ToolRegistry, workspace: Workspace) -> None:
    files = WorkspaceFiles(workspace)

    def run_python(arguments: dict[str, JSONValue]) -> JSONValue:
        path, function = arguments["path"], arguments["function"]
        assert isinstance(path, str) and isinstance(function, str)
        if not function.isidentifier() or function.startswith("_") or len(function) > 100:
            raise ValueError("function 必须是公开的 Python 函数名。")
        job = {key: arguments[key] for key in ("function", "args", "expected")}
        if len(json.dumps(job, ensure_ascii=False).encode("utf-8")) > 8192:
            raise ValueError("测试参数与预期结果不能超过 8 KiB。")
        source, location = files.python_source(path)
        return {**location, **_run({**job, "source": source})}

    # A JSON string supports mixed or nested arguments without extending the schema subset.
    def validate(arguments: dict[str, JSONValue]) -> JSONValue:
        raw = arguments["case_json"]
        assert isinstance(raw, str)
        if len(raw.encode("utf-8")) > 8192:
            raise ValueError("case_json 不能超过 8 KiB。")
        case = json.loads(raw)
        if not isinstance(case, dict) or set(case) != {"args", "expected"} or not isinstance(case["args"], list):
            raise ValueError("case_json 必须是包含 args 数组和 expected 的 JSON 对象。")
        return run_python({"path": arguments["path"], "function": arguments["function"], **case})

    registry.register(ToolDefinition("run_python", "在隔离容器中调用一个 Python 函数，核对返回值。需用户审批。", {
        "type": "object", "properties": {
            "path": {"type": "string", "description": "工作区内的 .py 文件。"},
            "function": {"type": "string", "description": "要调用的公开函数名。"},
            "case_json": {"type": "string", "description": '例如 {"args":[[2,1]],"expected":[1,2]}。'},
        }, "required": ["path", "function", "case_json"], "additionalProperties": False,
    }), validate, requires_approval=True, effect="external", verifies_file=True)
