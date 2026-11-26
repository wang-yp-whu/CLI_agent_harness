"""Runtime settings shared by the CLI and the harness."""

from dataclasses import dataclass
from ipaddress import ip_address
from urllib.parse import urlsplit

from .context import DEFAULT_CONTEXT_STRATEGY


DEFAULT_MODEL_BASE_URL = "http://localhost:11434/v1"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_DEEPSEEK_MODEL = "deepseek-flash"


@dataclass(frozen=True)
class RuntimeConfig:
    model: str | None
    base_url: str | None
    max_rounds: int
    context_strategy: str = DEFAULT_CONTEXT_STRATEGY
    provider: str = "fake"

    def __post_init__(self) -> None:
        if self.provider not in {"fake", "openai-compatible", "deepseek"}:
            raise ValueError("--provider 必须是 fake、openai-compatible 或 deepseek。")
        if self.model is not None and not self.model.strip():
            raise ValueError("--model 不能为空。")
        if self.base_url is not None:
            validate_base_url(self.base_url)
        if self.provider == "deepseek":
            if self.base_url is not None:
                raise ValueError("--provider deepseek 使用官方端点，不能指定 --base-url。")
            object.__setattr__(self, "base_url", DEEPSEEK_BASE_URL)
            if self.model is None:
                object.__setattr__(self, "model", DEFAULT_DEEPSEEK_MODEL)
        elif self.provider == "openai-compatible":
            if self.model is None:
                raise ValueError("--provider openai-compatible 需要 --model。")
            if self.base_url is None:
                object.__setattr__(self, "base_url", DEFAULT_MODEL_BASE_URL)
        elif self.model is not None or self.base_url is not None:
            raise ValueError("指定 --model 或 --base-url 时，还需要 --provider openai-compatible 或 deepseek。")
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


def is_loopback_url(value: str | None) -> bool:
    if value is None:
        return False
    host = urlsplit(value).hostname
    if host == "localhost":
        return True
    try:
        return host is not None and ip_address(host).is_loopback
    except ValueError:
        return False


def openai_compatible_endpoint(base_url: str, route: str) -> str:
    parsed = urlsplit(base_url)
    path = parsed.path.rstrip("/")
    prefix = path if path.endswith("/v1") else f"{path}/v1"
    return parsed._replace(path=f"{prefix}/{route}").geturl()
