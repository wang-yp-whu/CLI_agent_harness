"""Runtime settings shared by the CLI and the harness."""

from dataclasses import dataclass
from urllib.parse import urlsplit

from .context import DEFAULT_CONTEXT_STRATEGY


@dataclass(frozen=True)
class RuntimeConfig:
    model: str | None
    base_url: str | None
    max_rounds: int
    context_strategy: str = DEFAULT_CONTEXT_STRATEGY

    def __post_init__(self) -> None:
        if self.model is not None and not self.model.strip():
            raise ValueError("--model 不能为空。")
        if self.base_url is not None:
            validate_base_url(self.base_url)
        if self.max_rounds < 1:
            raise ValueError("--max-rounds 必须是正整数。")
        if not self.context_strategy.strip():
            raise ValueError("--context-strategy 不能为空。")


def validate_base_url(value: str) -> None:
    error = "--base-url 必须是带主机名的 HTTP(S) 服务地址，可包含端口和路径。"
    if any(
        character.isspace() or ord(character) < 32 or ord(character) == 127
        for character in value
    ):
        raise ValueError(error)

    try:
        url = urlsplit(value)
        port = url.port
    except ValueError as exc:
        raise ValueError(error) from exc

    if url.scheme not in ("http", "https") or not url.hostname or port == 0:
        raise ValueError(error)
    if url.username is not None or "?" in value or "#" in value:
        raise ValueError("--base-url 不能包含凭据、查询参数或片段。")
