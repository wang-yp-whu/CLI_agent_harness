"""Small local-only Ollama embeddings client for semantic skill matching."""

from __future__ import annotations

import ipaddress
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from http.client import HTTPResponse
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


DEFAULT_EMBEDDING_MODEL = "qwen3-embedding:0.6b"
DEFAULT_EMBEDDING_BASE_URL = "http://127.0.0.1:11435"
MAX_EMBEDDING_BATCH = 64
MAX_EMBEDDING_TEXT_BYTES = 8192
MAX_EMBEDDING_REQUEST_BYTES = 600_000
MAX_EMBEDDING_RESPONSE_BYTES = 16 * 1024 * 1024
DEFAULT_EMBEDDING_TIMEOUT = 120


class EmbeddingError(RuntimeError):
    """The local embedding service failed or returned malformed vectors."""


class EmbeddingProvider(Protocol):
    def embed(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        """Return one finite, non-empty vector per input text."""
        ...


@dataclass(frozen=True, slots=True)
class OllamaEmbeddingProvider:
    """Call Ollama's native /api/embed endpoint on the local machine only."""

    model: str = DEFAULT_EMBEDDING_MODEL
    base_url: str = DEFAULT_EMBEDDING_BASE_URL
    timeout: int = DEFAULT_EMBEDDING_TIMEOUT

    def __post_init__(self) -> None:
        if not self.model.strip():
            raise ValueError("Skill Embedding 模型名称不能为空。")
        if self.timeout < 1:
            raise ValueError("Embedding 请求超时必须是正整数。")
        _validate_local_base_url(self.base_url)

    def embed(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        if not texts:
            return ()
        if len(texts) > MAX_EMBEDDING_BATCH:
            raise EmbeddingError(f"单批 Embedding 最多支持 {MAX_EMBEDDING_BATCH} 条文本。")
        normalized: list[str] = []
        for text in texts:
            if not isinstance(text, str) or not text.strip():
                raise EmbeddingError("Embedding 输入必须是非空字符串。")
            if len(text.encode("utf-8")) > MAX_EMBEDDING_TEXT_BYTES:
                raise EmbeddingError(f"单条 Embedding 文本不能超过 {MAX_EMBEDDING_TEXT_BYTES} 字节。")
            normalized.append(text)

        request_body = json.dumps(
            {"model": self.model, "input": normalized, "truncate": False},
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
        if len(request_body) > MAX_EMBEDDING_REQUEST_BYTES:
            raise EmbeddingError("Embedding 请求超过大小限制。")

        request = Request(
            self.base_url.rstrip("/") + "/api/embed",
            data=request_body,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            with _local_opener().open(request, timeout=self.timeout) as response:
                body = response.read(MAX_EMBEDDING_RESPONSE_BYTES + 1)
        except HTTPError as exc:
            raise EmbeddingError(
                f"本地 Embedding 服务返回 HTTP {exc.code}；请确认模型已下载且服务地址正确。"
            ) from None
        except (URLError, OSError, TimeoutError, ValueError):
            raise EmbeddingError(
                f"无法连接本地 Embedding 服务 {self.base_url}；请确认 Ollama 已在该地址运行。"
            ) from None

        if len(body) > MAX_EMBEDDING_RESPONSE_BYTES:
            raise EmbeddingError("Embedding 服务响应超过大小限制。")
        try:
            payload = json.loads(body.decode("utf-8"), parse_constant=_reject_json_constant)
        except (UnicodeDecodeError, ValueError):
            raise EmbeddingError("Embedding 服务返回的内容不是有效 UTF-8 JSON。") from None
        return _parse_embeddings(payload, expected=len(normalized))


def _validate_local_base_url(value: str) -> None:
    error = "--skill-embedding-url 必须是本机 Ollama 的 HTTP 地址（localhost 或 loopback IP）。"
    if not isinstance(value, str) or not value.strip() or any(
        character.isspace() or ord(character) < 32 or ord(character) == 127
        for character in value
    ):
        raise ValueError(error)
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError as exc:
        raise ValueError(error) from exc
    host = parsed.hostname
    is_local = host == "localhost"
    if host is not None and not is_local:
        try:
            is_local = ipaddress.ip_address(host).is_loopback
        except ValueError:
            is_local = False
    if (
        parsed.scheme != "http" or not is_local or port == 0
        or parsed.username is not None or parsed.password is not None
        or parsed.query or parsed.fragment or parsed.path not in {"", "/"}
    ):
        raise ValueError(error)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req: Request, fp: HTTPResponse, code: int, msg: str,
                         headers: Any, newurl: str) -> None:
        return None


def _local_opener():
    return build_opener(ProxyHandler({}), _NoRedirect())


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"不允许 JSON 常量 {value}。")


def _parse_embeddings(payload: object, *, expected: int) -> tuple[tuple[float, ...], ...]:
    if not isinstance(payload, dict):
        raise EmbeddingError("Embedding 响应顶层必须是 JSON object。")
    raw_vectors = payload.get("embeddings")
    if not isinstance(raw_vectors, list) or len(raw_vectors) != expected:
        raise EmbeddingError("Embedding 响应中的向量数量与输入数量不匹配。")

    vectors: list[tuple[float, ...]] = []
    dimensions: int | None = None
    for index, raw_vector in enumerate(raw_vectors):
        if not isinstance(raw_vector, list) or not raw_vector:
            raise EmbeddingError(f"Embedding 响应第 {index + 1} 个向量为空或格式无效。")
        vector: list[float] = []
        for value in raw_vector:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise EmbeddingError("Embedding 向量必须只包含有限数值。")
            try:
                number = float(value)
            except (OverflowError, ValueError):
                raise EmbeddingError("Embedding 向量必须只包含有限数值。") from None
            if not math.isfinite(number):
                raise EmbeddingError("Embedding 向量必须只包含有限数值。")
            vector.append(number)
        if dimensions is None:
            dimensions = len(vector)
        elif len(vector) != dimensions:
            raise EmbeddingError("Embedding 响应中的向量维度不一致。")
        vectors.append(tuple(vector))
    return tuple(vectors)
