"""Verifier-driven evaluation subsystem for CLI Agent Harness."""

from .schema import (
    BenchmarkTask,
    EvalSummary,
    FailureCategory,
    RunManifest,
    TaskEvalResult,
    VerifierResult,
    classify_failure,
    load_benchmark_tasks,
    load_eval_results,
)
from .telemetry import RunTelemetry, analyze_run_log
from .verifier import (
    VerifierBackend,
    compress_verifier_output,
    detect_verifier_backend,
    register_test_tool,
    verify_workspace,
)
from .runner import EvalConfig, EvalRunner

__all__ = [
    "BenchmarkTask",
    "EvalConfig",
    "EvalRunner",
    "EvalSummary",
    "FailureCategory",
    "RunManifest",
    "RunTelemetry",
    "TaskEvalResult",
    "VerifierBackend",
    "VerifierResult",
    "analyze_run_log",
    "classify_failure",
    "compress_verifier_output",
    "detect_verifier_backend",
    "load_benchmark_tasks",
    "load_eval_results",
    "register_test_tool",
    "verify_workspace",
]
