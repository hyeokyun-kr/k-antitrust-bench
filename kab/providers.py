import http.client
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from functools import partial

from .models import ModelSpec


ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2026-10-21"
OPENAI_BASE_URL = "https://api.openai.com/v1"
TIMEOUT_S = 900
RETRY_DELAYS_S = (2, 4, 8)
MAX_TOKENS = 16000


@dataclass(frozen=True)
class Prompt:
    system: str
    cached_prefix: str
    question: str


@dataclass(frozen=True)
class Completion:
    text: str
    served_model: str
    stop_reason: str
    input_tokens: int  # Uncached input on both APIs.
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    latency_s: float
    cost_usd: float
    effort: str | None = None
    retries: int = 0
    billable_retries: int = 0  # Earlier attempts whose charges are unknown.
    reasoning_tokens: int | None = None


@dataclass(frozen=True)
class Usage:
    input_tokens: int | None  # Uncached input on both APIs.
    output_tokens: int | None
    cache_read_tokens: int | None
    cache_write_tokens: int | None
    total_input_tokens: int | None = None  # Reported separately by the Chat Completions API.
    reasoning_tokens: int | None = None


class _CallError(Exception):
    """Keep reported usage and the cost when the usage supports a calculation."""

    def __init__(self, message: str = "", *, usage: Usage | None = None, cost_usd: float | None = None,
                 may_be_billed: bool | None = None, http_status: int | None = None,
                 connection_error: bool = False):
        super().__init__(message)
        self.usage = usage
        self.cost_usd = cost_usd
        self.may_be_billed = may_be_billed
        self.http_status = http_status
        self.connection_error = connection_error
        self.retries = 0
        self.billable_retries = 0
        self.latency_s: float | None = None
        self.served_model: str | None = None


class ModelMismatch(_CallError):
    pass


class ProviderError(_CallError):
    pass


def _anthropic_body(spec: ModelSpec, prompt: Prompt, max_tokens: int) -> dict:
    body = {
        "model": spec.model_id,
        "max_tokens": max_tokens,
        "system": prompt.system,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt.cached_prefix, "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": prompt.question},
        ]}],
    }
    if spec.effort is not None:
        body["output_config"] = {"effort": spec.effort}
    return body


def uses_explicit_chat_cache(spec: ModelSpec) -> bool:
    return spec.provider == "openai" and spec.model_id.startswith("gpt-6.1-")


def _chat_body(spec: ModelSpec, prompt: Prompt, max_tokens: int) -> dict:
    body = {
        "model": spec.model_id,
        "max_completion_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": prompt.system},
            {"role": "user", "content": f"{prompt.cached_prefix}\n\n{prompt.question}"},
        ],
    }
    if uses_explicit_chat_cache(spec):
        # Cache only through the reusable prefix. The question changes between requests.
        body["prompt_cache_options"] = {"mode": "explicit"}
        if prompt.cached_prefix:
            body["messages"][1]["content"] = [
                {"type": "text", "text": prompt.cached_prefix, "prompt_cache_breakpoint": {"mode": "explicit"}},
                {"type": "text", "text": f"\n\n{prompt.question}"},
            ]
    if spec.effort is not None:
        body["reasoning_effort"] = spec.effort
    return body


def _redact(text: str, key: str, key_env: str) -> str:
    return text.replace(key_env, "[가림]").replace(key, "[가림]")


def _http_error(error: urllib.error.HTTPError, key: str, key_env: str) -> ProviderError:
    try:
        body = error.read().decode("utf-8", errors="replace") if error.fp is not None else ""
    except (OSError, http.client.HTTPException):
        body = ""
    # Mask before truncating so a credential crossing the limit is masked too.
    detail = _redact(body, key, key_env)[:300]
    return ProviderError(f"HTTP {error.code} {detail}".rstrip(), may_be_billed=not 400 <= error.code < 500,
                         http_status=error.code)


def _failed_attempt(error: ProviderError, start: float, retries: int, billable_retries: int) -> ProviderError:
    error.latency_s = time.monotonic() - start
    error.retries = retries
    error.billable_retries = billable_retries
    return error


def _post(request: urllib.request.Request, key: str, key_env: str, retry: bool) -> tuple[bytes, float, int, int]:
    billable_retries = 0
    delays = RETRY_DELAYS_S if retry else ()
    for retries, delay in enumerate((*delays, None)):
        start = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
                raw = response.read()
            return raw, time.monotonic() - start, retries, billable_retries
        except urllib.error.HTTPError as error:
            try:
                if delay is None or not (error.code == 429 or 500 <= error.code < 600):
                    failure = _http_error(error, key, key_env)
                    raise _failed_attempt(failure, start, retries, billable_retries) from None
                if error.code != 429:
                    billable_retries += 1
            finally:
                if error.fp is not None:
                    error.close()
        except (OSError, http.client.HTTPException):
            if delay is None:
                failure = ProviderError("API 연결에 실패했습니다.", may_be_billed=True, connection_error=True)
                raise _failed_attempt(failure, start, retries, billable_retries) from None
            billable_retries += 1
        except ValueError:
            failure = ProviderError("API 요청을 보낼 수 없습니다.", may_be_billed=False)
            raise _failed_attempt(failure, start, retries, billable_retries) from None
        time.sleep(delay)


def _response_json(raw: bytes) -> dict:
    try:
        result = json.loads(raw)
    except (ValueError, RecursionError):
        raise ProviderError("API 응답을 JSON으로 읽을 수 없습니다.") from None
    if not isinstance(result, dict):
        raise ProviderError("API 응답이 JSON 객체가 아닙니다.")
    return result


def _token_count(usage: dict, field: str, *, cache: bool = False) -> int | None:
    count = usage.get(field)
    if cache and count is None:
        return 0
    return count if type(count) is int and count >= 0 else None


def _anthropic_usage(usage: dict) -> Usage:
    return Usage(
        input_tokens=_token_count(usage, "input_tokens"),
        output_tokens=_token_count(usage, "output_tokens"),
        cache_read_tokens=_token_count(usage, "cache_read_input_tokens", cache=True),
        cache_write_tokens=_token_count(usage, "cache_creation_input_tokens", cache=True),
        reasoning_tokens=_token_count(usage, "reasoning_tokens"),
    )


def _chat_usage(usage: dict, *, cache_writes: bool) -> Usage:
    details = usage.get("prompt_tokens_details")
    if details is None:
        details = {}
    if isinstance(details, dict):
        cached = _token_count(details, "cached_tokens", cache=True)
        written = _token_count(details, "cache_write_tokens", cache=True) if cache_writes else 0
    else:
        cached = written = None
    total = _token_count(usage, "prompt_tokens")
    output_tokens = _token_count(usage, "completion_tokens")
    cache_tokens = cached + written if cached is not None and written is not None else None
    uncached = None
    if total is not None and cache_tokens is not None and cache_tokens <= total:
        uncached = total - cache_tokens
    completion_details = usage.get("completion_tokens_details")
    reasoning = _token_count(completion_details, "reasoning_tokens") if isinstance(completion_details, dict) else None
    tokens = Usage(uncached, output_tokens, cached, written, total_input_tokens=total, reasoning_tokens=reasoning)
    if not isinstance(details, dict):
        raise ProviderError("API 응답의 캐시 사용량을 읽을 수 없습니다.", usage=tokens)
    if total is not None and cache_tokens is not None and cache_tokens > total:
        raise ProviderError("API 응답의 캐시 토큰이 전체 입력 토큰보다 많습니다.", usage=tokens)
    return tokens


def _anthropic_result(result: dict) -> tuple[str, str]:
    blocks = result.get("content", [])
    if not isinstance(blocks, list) or any(not isinstance(block, dict) for block in blocks):
        raise ProviderError("API 응답에서 답변을 읽을 수 없습니다.")
    texts = [block.get("text") for block in blocks if block.get("type") == "text"]
    if any(not isinstance(text, str) for text in texts):
        raise ProviderError("API 응답에서 답변을 읽을 수 없습니다.")
    return "".join(texts), result.get("stop_reason") or ""


def _chat_result(result: dict) -> tuple[str, str]:
    try:
        choice = result["choices"][0]
        message = choice["message"]
        text = message.get("content")
        stop = choice.get("finish_reason") or ""
    except (AttributeError, IndexError, KeyError, TypeError):
        raise ProviderError("API 응답에서 답변을 읽을 수 없습니다.") from None
    if message.get("refusal") or stop == "content_filter":
        stop = "refusal"
    return "" if text is None else text, stop


def _served_model_matches(spec: ModelSpec, served: object) -> bool:
    if served == spec.model_id:
        return True
    return (spec.provider in ("openai", "openai_compat") and isinstance(served, str)
            and re.fullmatch(rf"{re.escape(spec.model_id)}-\d{{4}}-\d{{2}}-\d{{2}}", served) is not None)


def cost_usd(spec: ModelSpec, input_tokens: int | float, output_tokens: int | float, cache_read_tokens: int = 0,
             cache_write_tokens: int = 0) -> float:
    price_in, price_out = spec.price_in, spec.price_out
    price_read, price_write = spec.price_cache_read, spec.price_cache_write
    total_input = input_tokens + cache_read_tokens + cache_write_tokens
    if spec.long_price is not None and total_input > spec.long_threshold:
        price_in, price_out, price_read, price_write = spec.long_price
    return (input_tokens * price_in + output_tokens * price_out
            + cache_read_tokens * price_read + cache_write_tokens * price_write) / 1_000_000


def call(spec: ModelSpec, prompt: Prompt, max_tokens: int = MAX_TOKENS, *, retry: bool = True) -> Completion:
    key = os.environ.get(spec.key_env)
    if not key:
        raise ProviderError("모델을 호출할 인증 정보가 없습니다.", may_be_billed=False)

    headers = {"Content-Type": "application/json"}
    if spec.provider == "anthropic":
        url = ANTHROPIC_URL
        headers["anthropic-version"] = ANTHROPIC_VERSION
        auth_header = ("x-api-key", key)
        body = _anthropic_body(spec, prompt, max_tokens)
        read_usage = _anthropic_usage
        read_result = _anthropic_result
    elif spec.provider in ("openai", "openai_compat"):
        base_url = spec.base_url or (OPENAI_BASE_URL if spec.provider == "openai" else None)
        if not base_url:
            raise ProviderError("API 주소가 설정되지 않았습니다.", may_be_billed=False)
        url = base_url.rstrip("/") + "/chat/completions"
        auth_header = ("Authorization", f"Bearer {key}")
        body = _chat_body(spec, prompt, max_tokens)
        read_usage = partial(_chat_usage, cache_writes=uses_explicit_chat_cache(spec))
        read_result = _chat_result
    else:
        raise ProviderError("지원하지 않는 API 제공자입니다.", may_be_billed=False)

    try:
        request = urllib.request.Request(url, data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                                         headers=headers, method="POST")
    except ValueError:
        raise ProviderError("API 요청을 만들 수 없습니다.", may_be_billed=False) from None
    request.add_unredirected_header(*auth_header)
    raw, latency_s, retries, billable_retries = _post(request, key, spec.key_env, retry)

    try:
        result = _response_json(raw)
        text, served, stop, usage, cost = _read_completion(spec, result, read_usage, read_result)
    except (ModelMismatch, ProviderError) as error:
        error.may_be_billed = True
        error.latency_s = latency_s
        error.retries = retries
        error.billable_retries = billable_retries
        raise
    return Completion(
        text=text,
        served_model=served,
        stop_reason=_redact(stop, key, spec.key_env),
        input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
        cache_read_tokens=usage.cache_read_tokens, cache_write_tokens=usage.cache_write_tokens,
        latency_s=latency_s, cost_usd=cost, effort=spec.effort, retries=retries,
        billable_retries=billable_retries, reasoning_tokens=usage.reasoning_tokens,
    )


def _read_completion(spec, result, read_usage, read_result):
    raw_usage = result.get("usage")
    if not isinstance(raw_usage, dict):
        raise ProviderError("API 응답의 사용량을 읽을 수 없습니다.")
    usage = read_usage(raw_usage)
    input_tokens, output_tokens = usage.input_tokens, usage.output_tokens
    cache_read_tokens, cache_write_tokens = usage.cache_read_tokens, usage.cache_write_tokens
    if input_tokens is None or output_tokens is None or cache_read_tokens is None or cache_write_tokens is None:
        raise ProviderError("API 응답의 토큰 수를 읽을 수 없습니다.", usage=usage)
    cost = cost_usd(spec, input_tokens, output_tokens, cache_read_tokens, cache_write_tokens)

    served = result.get("model")
    try:
        if not _served_model_matches(spec, served):
            raise ModelMismatch("API가 요청한 모델과 같은 ID를 돌려주지 않았습니다.")
        text, stop = read_result(result)
        if not isinstance(text, str) or not isinstance(stop, str):
            raise ProviderError("API 응답에서 답변이나 종료 사유를 읽을 수 없습니다.")
    except (ModelMismatch, ProviderError) as error:
        error.usage = usage
        error.cost_usd = cost
        error.served_model = served if isinstance(served, str) else None
        raise
    return text, served, stop, usage, cost
