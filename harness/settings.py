"""Explicit, non-secret runtime settings with per-layer precedence."""

from argparse import Namespace
from collections.abc import Mapping
import json
import math
from pathlib import Path

from .context import DEFAULT_CONTEXT_STRATEGY
from .context_strategies import context_strategies


CONFIG_ENV = "HARNESS_CONFIG"
MAX_CONFIG_BYTES = 64 * 1024
DEFAULTS = {
    "provider": "fake", "model": None, "base_url": None, "max_rounds": 8,
    "context_strategy": DEFAULT_CONTEXT_STRATEGY, "context_budget": None,
    "context_window": None, "reserve_output_tokens": None,
    "history_turns": None, "no_history_summary": False, "keep_recent_tools": None,
    "summary_model": None, "summary_base_url": None,
    "auto_skills": False, "skill_matching": None, "skill_embedding_model": None,
    "skill_embedding_url": None, "skill_threshold": None, "stream": False,
}
_CHOICES = {
    "provider": ("fake", "openai-compatible", "deepseek"),
    "context_strategy": context_strategies.names,
    "skill_matching": ("semantic", "lexical", "hybrid"),
}
_INTEGERS = {"max_rounds", "context_budget", "context_window", "reserve_output_tokens"}
_NON_NEGATIVE_INTEGERS = {"history_turns", "keep_recent_tools"}
_BOOLEANS = {"auto_skills", "stream", "no_history_summary"}
_EMBEDDING_KEYS = ("skill_embedding_model", "skill_embedding_url", "skill_threshold")


def _reject_constant(_value: str) -> None:
    raise ValueError("invalid JSON constant")


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result


def _read_config(path: str) -> dict[str, object]:
    try:
        source = Path(path).expanduser()
        if not source.is_file():
            raise ValueError("not a regular file")
        with source.open("rb") as file:
            raw = file.read(MAX_CONFIG_BYTES + 1)
        if len(raw) > MAX_CONFIG_BYTES:
            raise ValueError("too large")
        fields = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_keys, parse_constant=_reject_constant)
    except (OSError, UnicodeError, ValueError, RecursionError, RuntimeError):
        raise ValueError("无法读取 --config：需要可读的 UTF-8 JSON 文件（无重复字段，最多 64 KiB）。") from None
    if not isinstance(fields, dict) or fields.keys() - DEFAULTS.keys():
        raise ValueError("--config 必须是 JSON object，且只能包含受支持的运行设置；不接受凭据、路径或工具开关。")
    return fields


def _convert(key: str, value: object, source: str) -> object:
    error = f"配置项 {key}（{source}）的类型或取值无效。"
    if source == "env":
        assert isinstance(value, str)
        try:
            if key in _INTEGERS or key in _NON_NEGATIVE_INTEGERS:
                value = int(value)
            elif key == "skill_threshold":
                value = float(value)
            elif key in _BOOLEANS:
                value = {"1": True, "true": True, "0": False, "false": False}[value.strip().lower()]
        except (ValueError, KeyError):
            raise ValueError(error) from None
    if key in _INTEGERS:
        valid = type(value) is int and value > 0
    elif key in _NON_NEGATIVE_INTEGERS:
        valid = type(value) is int and value >= 0
    elif key in _BOOLEANS:
        valid = type(value) is bool
    elif key == "skill_threshold":
        valid = type(value) in (int, float) and 0 <= value <= 1 and math.isfinite(value)
    else:
        valid = isinstance(value, str) and bool(value.strip()) and value.isprintable()
        if valid and key in _CHOICES:
            valid = value.strip() in _CHOICES[key]
        if valid:
            value = value.strip()
    if not valid:
        raise ValueError(error)
    return value


def apply_runtime_settings(args: Namespace, environ: Mapping[str, str], *, enabled: bool) -> dict[str, str]:
    """Merge explicit CLI > env > file > built-ins; never load ambient files for admin modes."""
    cli = {key: getattr(args, key) for key in DEFAULTS if getattr(args, key) is not None}
    if not enabled and args.config is not None:
        raise ValueError("--config 适用于模型运行、--compare-context、--show-config 或 --doctor。")
    path = (args.config if args.config is not None else environ.get(CONFIG_ENV)) if enabled else None
    if path is not None and not path.strip():
        raise ValueError("--config 或 HARNESS_CONFIG 不能为空。")
    from_env = {key: environ[env_key] for key in DEFAULTS
                if enabled and (env_key := f"HARNESS_{key.upper()}") in environ}
    values = DEFAULTS.copy()
    sources = dict.fromkeys(DEFAULTS, "default")
    for label, layer in (("file", _read_config(path) if path is not None else {}), ("env", from_env), ("cli", cli)):
        overrides = {key: _convert(key, value, label) for key, value in layer.items()}
        reset = ()
        if "provider" in overrides and (overrides["provider"] == "fake" or overrides["provider"] != values["provider"]):
            # A model ID or endpoint for one provider must not follow a provider switch.
            reset += ("model", "base_url")
        if overrides.get("auto_skills") is False:
            reset += ("skill_matching", *_EMBEDDING_KEYS)
        elif overrides.get("skill_matching") == "lexical":
            reset += _EMBEDDING_KEYS
        for key in reset:
            values[key] = DEFAULTS[key]
            sources[key] = "default"
        values.update(overrides)
        sources.update(dict.fromkeys(overrides, label))
    for key, value in values.items():
        setattr(args, key, value)
    return sources
