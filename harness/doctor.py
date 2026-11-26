"""Opt-in protocol diagnostics; never send a conversation or start tools."""

from http.client import HTTPException
from time import monotonic
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from .chat_stream import decode_model_json
from .config import DEEPSEEK_BASE_URL, RuntimeConfig, is_loopback_url, openai_compatible_endpoint
from .embeddings import EmbeddingError, OllamaEmbeddingProvider
from .model_adapter import validate_deepseek_api_key


MODEL_TIMEOUT = 5
EMBEDDING_TIMEOUT = 15
MAX_MODELS_BYTES = 256 * 1024


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _probe_models(name: str, endpoint: str, model: str, *, api_key: str | None = None) -> dict:
    result = {"check": name, "status": "error", "model": model}
    start = monotonic()
    request = Request(endpoint, headers={"Accept": "application/json"})
    if api_key is not None:
        request.add_unredirected_header("Authorization", f"Bearer {api_key}")
    handlers = [ProxyHandler({}), _NoRedirect()] if is_loopback_url(endpoint) else [_NoRedirect()]
    try:
        with build_opener(*handlers).open(request, timeout=MODEL_TIMEOUT) as response:
            body = response.read(MAX_MODELS_BYTES + 1)
        if len(body) > MAX_MODELS_BYTES:
            raise ValueError("model list limit")
        payload = decode_model_json(body)
        models = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(models, list) or any(not isinstance(item, dict) or not isinstance(item.get("id"), str)
                                                for item in models):
            raise ValueError("invalid model list")
        if any(item["id"] == model for item in models):
            result["status"] = "ok"
        else:
            result.update(reason="model_not_listed", hint="请核对服务地址和模型名；本地模型需先安装。")
    except HTTPError as exc:
        with exc:
            result.update(reason="http_error", http_status=exc.code,
                          hint="请检查服务配置、认证以及服务是否支持模型清单接口。")
    except (OSError, URLError, HTTPException):
        result.update(reason="connection_failed", hint="无法读取模型清单，请检查服务是否已启动及地址是否可达。")
    except (ValueError, RecursionError):
        result.update(reason="invalid_response", hint="模型清单不是有效响应或超过 256 KiB。")
    result["elapsed_ms"] = round((monotonic() - start) * 1000)
    return result


def check_services(config: RuntimeConfig, *, deepseek_api_key: str, summary: tuple[str, str] | None,
                   embedding: OllamaEmbeddingProvider | None) -> list[dict]:
    if config.provider == "fake":
        checks = [{"check": "model", "status": "skipped", "reason": "offline_provider"}]
    elif config.provider == "deepseek":
        assert config.model is not None
        try:
            validate_deepseek_api_key(deepseek_api_key)
        except ValueError as exc:
            checks = [{"check": "model", "status": "error", "reason": "credentials_missing_or_invalid",
                       "hint": str(exc)}]
        else:
            checks = [_probe_models("model", f"{DEEPSEEK_BASE_URL}/models", config.model, api_key=deepseek_api_key)]
    else:
        assert config.base_url is not None and config.model is not None
        checks = [_probe_models("model", openai_compatible_endpoint(config.base_url, "models"), config.model)]
    if summary is not None:
        model, url = summary
        checks.append(_probe_models("summary", openai_compatible_endpoint(url, "models"), model))
    if embedding is not None:
        start = monotonic()
        try:
            vectors = embedding.embed(("harness diagnostic",))
        except (EmbeddingError, HTTPException, RecursionError):
            result = {"status": "error", "reason": "embedding_failed",
                      "hint": "请检查本地 Ollama 地址、模型是否已安装、是否支持 Embedding。"}
        else:
            result = {"status": "ok", "dimensions": len(vectors[0])}
        checks.append({"check": "embedding", "model": embedding.model, **result,
                       "elapsed_ms": round((monotonic() - start) * 1000)})
    return checks
