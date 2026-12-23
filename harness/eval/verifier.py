"""Isolated workspace test verifier with Docker and restricted-subprocess backends."""

from __future__ import annotations

import os
import re
import resource
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from time import monotonic, perf_counter
from typing import Literal
from uuid import uuid4

from ..session import JSONValue
from ..tools import ToolDefinition, ToolRegistry
from ..workspace import Workspace
from .schema import VerifierResult

VerifierBackend = Literal["auto", "docker", "subprocess"]

DEFAULT_DOCKER_IMAGE = "python:3.13-slim"
OUTPUT_LIMIT_BYTES = 32 * 1024
FEEDBACK_CHAR_LIMIT = 1800
_SENSITIVE_ENV_PREFIXES = ("DEEPSEEK_", "OPENAI_", "ANTHROPIC_", "BRAVE_", "AWS_", "GITHUB_", "HF_")
_PASSED_RE = re.compile(r"(\d+)\s+passed")
_FAILED_RE = re.compile(r"(\d+)\s+(?:failed|error|errors)")


def detect_verifier_backend(image: str = DEFAULT_DOCKER_IMAGE) -> Literal["docker", "subprocess"]:
    """Prefer disposable Docker when local daemon and image are available."""
    if shutil.which("docker") is None:
        return "subprocess"
    try:
        probe = subprocess.run(
            ["docker", "image", "inspect", image],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3,
            check=False,
        )
        if probe.returncode == 0:
            return "docker"
    except (OSError, subprocess.TimeoutExpired):
        pass
    return "subprocess"


def compress_verifier_output(raw_output: str, *, max_chars: int = FEEDBACK_CHAR_LIMIT) -> str:
    """Compress pytest/unittest output into compact structured verifier feedback."""
    text = raw_output.strip()
    if not text:
        return "(无输出)"
    lines = text.splitlines()
    selected: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if (
            stripped.startswith(("FAILED ", "ERROR ", "E   ", "AssertionError", "Traceback", "File \"", "short test summary"))
            or re.search(r"(Error|Exception):", stripped)
            or re.search(r"\b(passed|failed|error|errors)\b", stripped)
            and ("===" in stripped or stripped.startswith("Ran "))
        ):
            selected.append(line)
    if not selected:
        selected = lines[-20:]
    summary = "\n".join(selected)
    if len(summary) > max_chars:
        head = max_chars // 2
        tail = max_chars - head - 24
        summary = f"{summary[:head]}\n...[已压缩中间输出]...\n{summary[-tail:]}"
    return summary


def _parse_test_counts(output: str) -> tuple[int, int]:
    passed_match = _PASSED_RE.search(output)
    failed_match = _FAILED_RE.search(output)
    passed = int(passed_match.group(1)) if passed_match else 0
    failed = int(failed_match.group(1)) if failed_match else 0
    if not passed and not failed:
        ran = re.search(r"Ran (\d+) test", output)
        if ran:
            total = int(ran.group(1))
            if "OK" in output and "FAILED" not in output:
                passed = total
            else:
                failed = max(1, total)
    return passed, failed


def _safe_copy_workspace(src: Path, dst: Path) -> None:
    """Copy workspace code into an isolated temp directory, skipping harness internals."""
    def ignore(_dir: str, names: list[str]) -> set[str]:
        return {name for name in names if name in {".harness", ".git", "__pycache__", ".pytest_cache"}}

    shutil.copytree(src, dst, ignore=ignore, dirs_exist_ok=True, symlinks=False)


def _write_test_files(root: Path, test_files: dict[str, str]) -> list[str]:
    paths: list[str] = []
    resolved_root = root.resolve()
    for rel_path, content in test_files.items():
        target = (resolved_root / rel_path).resolve()
        if not target.is_relative_to(resolved_root):
            raise ValueError(f"测试路径越界：{rel_path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        paths.append(rel_path)
    return sorted(paths)


def _collect_process(process: subprocess.Popen[bytes], timeout_seconds: int) -> tuple[str, bytes]:
    output = bytearray()
    deadline = monotonic() + timeout_seconds
    status = "exited"
    assert process.stdout is not None
    with selectors.DefaultSelector() as selector:
        selector.register(process.stdout, selectors.EVENT_READ)
        while True:
            remaining = deadline - monotonic()
            if remaining <= 0:
                status = "timeout"
                break
            events = selector.select(remaining)
            if not events:
                status = "timeout"
                break
            chunk = os.read(process.stdout.fileno(), OUTPUT_LIMIT_BYTES + 1 - len(output))
            if not chunk:
                break
            output.extend(chunk)
            if len(output) > OUTPUT_LIMIT_BYTES:
                status = "output_limit"
                break
    if status == "exited":
        try:
            process.wait(timeout=max(0.1, deadline - monotonic()))
        except subprocess.TimeoutExpired:
            status = "timeout"
    return status, bytes(output[:OUTPUT_LIMIT_BYTES])


def _kill_process_group(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            process.kill()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass


def _subprocess_preexec(timeout_seconds: int) -> None:
    cpu_limit = max(2, timeout_seconds)
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit + 1))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024 * 1024, 16 * 1024 * 1024))
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
    except (ValueError, OSError):
        pass


def _sanitized_env(workdir: Path) -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(_SENSITIVE_ENV_PREFIXES)
        and key not in {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"}
    }
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(workdir)
    env["HOME"] = str(workdir)
    env["TMPDIR"] = str(workdir / ".tmp")
    return env


def _build_subprocess_command(workdir: Path, test_targets: list[str]) -> list[str]:
    has_pytest = subprocess.run(
        [sys.executable, "-c", "import pytest"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode == 0
    if has_pytest:
        cmd = [
            sys.executable, "-I", "-B", "-m", "pytest", "-q",
            "--tb=short", "--no-header", "-o", "cache_dir=.tmp/pytest_cache",
            *test_targets,
        ]
    else:
        cmd = [sys.executable, "-I", "-B", "-m", "unittest", "discover", "-s", ".", "-p", "test_*.py"]

    # On macOS, deny all network access via sandbox-exec if available.
    if sys.platform == "darwin" and shutil.which("sandbox-exec") is not None:
        profile = "(version 1)(allow default)(deny network*)"
        return ["sandbox-exec", "-p", profile, *cmd]
    return cmd


def _run_subprocess_verifier(workdir: Path, test_targets: list[str], timeout_seconds: int) -> VerifierResult:
    started = perf_counter()
    (workdir / ".tmp").mkdir(parents=True, exist_ok=True)
    cmd = _build_subprocess_command(workdir, test_targets)
    env = _sanitized_env(workdir)

    process = subprocess.Popen(
        cmd,
        cwd=str(workdir),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        preexec_fn=lambda: _subprocess_preexec(timeout_seconds),
    )
    try:
        status, raw_bytes = _collect_process(process, timeout_seconds)
    finally:
        _kill_process_group(process)
        if process.stdout is not None:
            process.stdout.close()

    raw_output = raw_bytes.decode("utf-8", errors="replace")
    exit_code = process.returncode if status == "exited" else None
    passed = status == "exited" and exit_code == 0
    passed_count, failed_count = _parse_test_counts(raw_output)
    duration_ms = round((perf_counter() - started) * 1000)
    summary = compress_verifier_output(raw_output)
    if status == "timeout":
        summary = f"测试执行超时（>{timeout_seconds}s）。\n{summary}"
    elif status == "output_limit":
        summary = f"测试输出超过 {OUTPUT_LIMIT_BYTES} 字节上限。\n{summary}"
    return VerifierResult(
        passed=passed,
        exit_code=exit_code,
        status=status,
        backend="subprocess",
        duration_ms=duration_ms,
        summary=summary,
        raw_output=raw_output,
        passed_count=passed_count,
        failed_count=failed_count,
    )


def _run_docker_verifier(
    workdir: Path, test_targets: list[str], timeout_seconds: int, *, image: str = DEFAULT_DOCKER_IMAGE,
) -> VerifierResult:
    started = perf_counter()
    name = f"harness-verify-{uuid4().hex}"
    script = (
        "import importlib.util, subprocess, sys\n"
        "targets = sys.argv[1:]\n"
        "if importlib.util.find_spec('pytest'):\n"
        "    cmd = [sys.executable, '-B', '-m', 'pytest', '-q', '--tb=short', '--no-header', '-o', 'cache_dir=/tmp/pc', *targets]\n"
        "else:\n"
        "    cmd = [sys.executable, '-B', '-m', 'unittest', 'discover', '-s', '.', '-p', 'test_*.py']\n"
        "raise SystemExit(subprocess.call(cmd))\n"
    )
    cmd = [
        "docker", "run", "--rm", "--init", "--name", name, "--pull=never",
        "--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
        "--user=65534:65534", "--pids-limit=64", "--memory=256m", "--memory-swap=256m",
        "--cpus=1", "--log-driver=none",
        "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
        "-e", "HOME=/tmp", "-e", "PYTHONPATH=/workspace", "-e", "PYTHONDONTWRITEBYTECODE=1",
        "-v", f"{workdir.resolve()}:/workspace:ro", "-w", "/workspace",
        "--entrypoint=python3", image, "-I", "-B", "-c", script, *test_targets,
    ]
    process = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        status, raw_bytes = _collect_process(process, timeout_seconds)
    finally:
        _kill_process_group(process)
        if status != "exited":
            subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
        if process.stdout is not None:
            process.stdout.close()

    raw_output = raw_bytes.decode("utf-8", errors="replace")
    exit_code = process.returncode if status == "exited" else None
    passed = status == "exited" and exit_code == 0
    passed_count, failed_count = _parse_test_counts(raw_output)
    duration_ms = round((perf_counter() - started) * 1000)
    return VerifierResult(
        passed=passed,
        exit_code=exit_code,
        status=status,
        backend="docker",
        duration_ms=duration_ms,
        summary=compress_verifier_output(raw_output),
        raw_output=raw_output,
        passed_count=passed_count,
        failed_count=failed_count,
    )


def verify_workspace(
    workspace_root: Path,
    test_files: dict[str, str],
    *,
    backend: VerifierBackend = "auto",
    timeout_seconds: int = 15,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
) -> VerifierResult:
    """Verify a workspace snapshot against test_files in an isolated sandbox copy."""
    resolved_backend = detect_verifier_backend(docker_image) if backend == "auto" else backend
    with tempfile.TemporaryDirectory(prefix="harness-verify-") as temp_dir:
        sandbox_dir = Path(temp_dir) / "work"
        _safe_copy_workspace(workspace_root, sandbox_dir)
        test_targets = _write_test_files(sandbox_dir, test_files)
        if not test_targets:
            return VerifierResult(True, 0, "exited", resolved_backend, 0, "无测试用例。", "", 0, 0)
        if resolved_backend == "docker":
            return _run_docker_verifier(sandbox_dir, test_targets, timeout_seconds, image=docker_image)
        return _run_subprocess_verifier(sandbox_dir, test_targets, timeout_seconds)


def register_test_tool(
    registry: ToolRegistry,
    workspace: Workspace,
    public_tests: dict[str, str],
    *,
    backend: VerifierBackend = "auto",
    timeout_seconds: int = 15,
    requires_approval: bool = False,
) -> None:
    """Expose only public tests to the agent as structured verifier feedback."""

    def run_tests(arguments: dict[str, JSONValue]) -> JSONValue:
        selected_file = arguments.get("test_file")
        tests_to_run = public_tests
        if selected_file is not None:
            assert isinstance(selected_file, str)
            if selected_file not in public_tests:
                raise ValueError(f"未知公开测试文件：{selected_file!r}。可用：{sorted(public_tests)!r}")
            tests_to_run = {selected_file: public_tests[selected_file]}
        result = verify_workspace(
            workspace.root,
            tests_to_run,
            backend=backend,
            timeout_seconds=timeout_seconds,
        )
        return {
            "path": str(workspace.root),
            "passed": result.passed,
            "matched": result.passed,
            "status": result.status,
            "exit_code": result.exit_code,
            "backend": result.backend,
            "passed_count": result.passed_count,
            "failed_count": result.failed_count,
            "duration_ms": result.duration_ms,
            "feedback": result.summary,
        }

    registry.register(
        ToolDefinition(
            name="run_tests",
            description="在隔离沙箱中运行当前工作区的公开单元测试，返回压缩后的测试结果与报错摘要。",
            parameters={
                "type": "object",
                "properties": {
                    "test_file": {
                        "type": "string",
                        "description": "可选，指定运行单个公开测试文件；留空运行全部公开测试。",
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
        ),
        run_tests,
        requires_approval=requires_approval,
        effect="external_read",
        verifies_file=True,
    )
