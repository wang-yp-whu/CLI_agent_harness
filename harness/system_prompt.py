"""Load the default system prompt from a UTF-8 text file."""

from pathlib import Path


DEFAULT_SYSTEM_PROMPT_PATH = Path(__file__).with_name("system_prompt.md")


def load_system_prompt() -> str:
    """Load a non-empty UTF-8 prompt at process startup."""
    try:
        prompt = DEFAULT_SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError) as exc:
        raise RuntimeError(f"无法读取默认 system prompt 文件 {DEFAULT_SYSTEM_PROMPT_PATH}（{exc}）。") from exc
    if not prompt:
        raise RuntimeError(f"默认 system prompt 文件不能为空：{DEFAULT_SYSTEM_PROMPT_PATH}。")
    return prompt
