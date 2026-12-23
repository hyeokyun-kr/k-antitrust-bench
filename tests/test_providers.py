import io
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import replace

import pytest

from kab.models import REGISTRY, available
from kab.providers import ModelMismatch, Prompt, ProviderError, call


PROMPT = Prompt(system="짧게 답해.", cached_prefix="공통으로 읽을 내용.", question="무엇이 적혀 있니?")
TEST_KEY = "test-key"


def fake_response(spec, *, served=None, stop_reason=None, text="답", usage=None, refusal=None):
    served = spec.model_id if served is None else served
    if spec.provider == "anthropic":
        if usage is None:
            usage = {"input_tokens": 100, "output_tokens": 10,
                     "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
        result = {"model": served, "usage": usage, "stop_reason": stop_reason or "end_turn",
                  "content": [{"type": "text", "text": text}]}
    else:
        if usage is None:
            usage = {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110,
                     "prompt_tokens_details": {"cached_tokens": 0}}
        result = {"model": served, "usage": usage, "choices": [{"finish_reason": stop_reason or "stop",
                  "message": {"role": "assistant", "content": text, "refusal": refusal}}]}
    return io.BytesIO(json.dumps(result).encode())


def call_with_fake(monkeypatch, spec, *, body=None, requests=None, **response):
    monkeypatch.setenv(spec.key_env, TEST_KEY)

    def urlopen(request, timeout):
        if body is not None:
            body.update(json.loads(request.data))
        if requests is not None:
            requests.append(request)
        return fake_response(spec, **response)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return call(spec, PROMPT)


def capture_anthropic_body(monkeypatch, *, served):
    body = {}
    call_with_fake(monkeypatch, REGISTRY["claude-sonnet-5-5"], served=served, body=body)
    return body


def http_error_message(monkeypatch, *, status):
    spec = REGISTRY["claude-sonnet-5-5"]

    def urlopen(request, timeout):
        response = io.BytesIO(f"키 오류 {os.environ[spec.key_env]}".encode())
        raise urllib.error.HTTPError(request.full_url, status, "키 오류", {}, response)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    with pytest.raises(ProviderError) as error:
        call(spec, PROMPT)
    return str(error.value)


def test_anthropic_body_has_cache_breakpoint_and_no_fallback(monkeypatch):
    body = capture_anthropic_body(monkeypatch, served="claude-sonnet-5-5")
    blocks = body["messages"][0]["content"]
    assert blocks[0]["text"] == PROMPT.cached_prefix and blocks[0]["cache_control"] == {"type": "ephemeral"}
    assert blocks[1]["text"] == PROMPT.question
    assert "fallbacks" not in body and "temperature" not in body and "thinking" not in body
    assert body["output_config"] == {"effort": "medium"}


def test_served_model_mismatch_is_rejected(monkeypatch):
    with pytest.raises(ModelMismatch):
        call_with_fake(monkeypatch, REGISTRY["claude-sonnet-5-5"], served="claude-opus-5-5")


def test_refusal_is_returned_not_raised(monkeypatch):
    c = call_with_fake(monkeypatch, REGISTRY["claude-sonnet-5-5"], stop_reason="refusal", text="")
    assert c.stop_reason == "refusal"


def test_cost_counts_cache_reads(monkeypatch):
    c = call_with_fake(monkeypatch, REGISTRY["claude-opus-5-5"], usage=dict(input_tokens=1000, output_tokens=200,
                       cache_read_input_tokens=10000, cache_creation_input_tokens=0))
    assert abs(c.cost_usd - (1000*4.0 + 200*20.0 + 10000*0.20) / 1e6) < 1e-9


def test_key_never_in_error(monkeypatch):
    monkeypatch.setenv("KAB_ANTHROPIC_API_KEY", "sk-SECRET-123")
    err = http_error_message(monkeypatch, status=401)
    assert "sk-SECRET-123" not in err


def test_retries_transient_errors_without_response_body(monkeypatch):
    spec = REGISTRY["claude-sonnet-5-5"]
    failures = iter([None, 429, 500, 503])
    waits = []

    def urlopen(request, timeout):
        status = next(failures)
        if status is None:
            raise urllib.error.URLError("연결 실패")
        raise urllib.error.HTTPError(request.full_url, status, "", {}, None)

    monkeypatch.setenv(spec.key_env, "test-key")
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(time, "sleep", waits.append)
    with pytest.raises(ProviderError, match=r"^HTTP 503$"):
        call(spec, PROMPT)
    assert waits == [2, 4, 8]


@pytest.mark.parametrize(("model_id", "required", "present"), [
    ("claude-sonnet-5-5", "input_tokens", "output_tokens"),
    ("claude-sonnet-5-5", "output_tokens", "input_tokens"),
    ("gpt-6.1-sol", "prompt_tokens", "completion_tokens"),
    ("gpt-6.1-sol", "completion_tokens", "prompt_tokens"),
])
def test_missing_required_usage_is_rejected(monkeypatch, model_id, required, present):
    spec = REGISTRY[model_id]
    for usage in ({present: 10}, {present: 10, required: None}):
        with pytest.raises(ProviderError) as error:
            call_with_fake(monkeypatch, spec, usage=usage)
        field = "output_tokens" if present.endswith(("output_tokens", "completion_tokens")) else "input_tokens"
        assert getattr(error.value.usage, field) == 10
        assert error.value.cost_usd is None


@pytest.mark.parametrize(("model_id", "usage"), [
    ("claude-sonnet-5-5", {"input_tokens": 100, "output_tokens": 10,
                           "cache_read_input_tokens": None, "cache_creation_input_tokens": None}),
    ("gpt-6.1-sol", {"prompt_tokens": 100, "completion_tokens": 10,
                     "prompt_tokens_details": {"cached_tokens": None}}),
    ("gpt-6.1-sol", {"prompt_tokens": 100, "completion_tokens": 10, "prompt_tokens_details": None}),
])
def test_null_cache_usage_counts_as_zero(monkeypatch, model_id, usage):
    c = call_with_fake(monkeypatch, REGISTRY[model_id], usage=usage)
    assert (c.input_tokens, c.output_tokens, c.cache_read_tokens, c.cache_write_tokens) == (100, 10, 0, 0)
    assert c.cost_usd == pytest.approx((100 * 2 + 10 * 10) / 1_000_000)


def test_model_mismatch_keeps_usage_and_cost(monkeypatch):
    spec = REGISTRY["claude-sonnet-5-5"]
    usage = {"input_tokens": 100, "output_tokens": 10,
             "cache_read_input_tokens": 200, "cache_creation_input_tokens": 300}
    with pytest.raises(ModelMismatch) as error:
        call_with_fake(monkeypatch, spec, served=spec.model_id + "-2026-11-25", usage=usage)
    tokens = error.value.usage
    assert (tokens.input_tokens, tokens.output_tokens, tokens.cache_read_tokens, tokens.cache_write_tokens) == (
        100, 10, 200, 300,
    )
    assert error.value.cost_usd == pytest.approx((100 * 2 + 10 * 10 + 200 * 0.1 + 300 * 2.5) / 1_000_000)


@pytest.mark.parametrize("model_id", ["claude-sonnet-5-5", "gpt-6.1-sol"])
def test_malformed_answer_keeps_usage_and_cost(monkeypatch, model_id):
    spec = REGISTRY[model_id]
    with pytest.raises(ProviderError) as error:
        call_with_fake(monkeypatch, spec, text=["문자열이 아닌 답"])
    tokens = error.value.usage
    assert (tokens.input_tokens, tokens.output_tokens, tokens.cache_read_tokens, tokens.cache_write_tokens) == (
        100, 10, 0, 0,
    )
    assert error.value.cost_usd == pytest.approx((100 * 2 + 10 * 10) / 1_000_000)


@pytest.fixture(params=["openai", "openai_compat"])
def chat_spec(request):
    spec = REGISTRY["gpt-6.1-sol"]
    if request.param == "openai_compat":
        return replace(spec, model_id="upstage-solar", provider="openai_compat",
                       base_url="https://example.test/v1/")
    return spec


def test_chat_dated_snapshot_is_accepted(monkeypatch, chat_spec):
    served = f"{chat_spec.model_id}-2026-11-25"
    c = call_with_fake(monkeypatch, chat_spec, served=served)
    assert c.served_model == served


@pytest.mark.parametrize("suffix", ["-mini", "-2026-11-25-mini"])
def test_chat_sibling_model_is_rejected(monkeypatch, chat_spec, suffix):
    with pytest.raises(ModelMismatch):
        call_with_fake(monkeypatch, chat_spec, served=chat_spec.model_id + suffix)


@pytest.mark.parametrize(("total_input", "prices"), [
    (99_999, (0.10, 0.50, 0.01, 0.125)),
    (100_000, (0.10, 0.50, 0.01, 0.125)),
    (100_001, (0.50, 2.50, 0.05, 0.625)),
])
def test_haiku_long_input_price_boundary(monkeypatch, total_input, prices):
    reads, writes, output = 10_000, 1_000, 200
    uncached = total_input - reads - writes
    usage = {"input_tokens": uncached, "output_tokens": output,
             "cache_read_input_tokens": reads, "cache_creation_input_tokens": writes}
    c = call_with_fake(monkeypatch, REGISTRY["claude-haiku-5-5"], usage=usage)
    price_in, price_out, price_read, price_write = prices
    expected = (uncached * price_in + output * price_out + reads * price_read + writes * price_write) / 1_000_000
    assert c.cost_usd == pytest.approx(expected)


def test_cost_counts_cache_writes_at_1_25_times_input(monkeypatch):
    spec = REGISTRY["claude-opus-5-5"]
    usage = {"input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 1000}
    c = call_with_fake(monkeypatch, spec, usage=usage)
    assert c.cache_write_tokens == 1000
    assert c.cost_usd == pytest.approx(1000 * 4.0 * 1.25 / 1_000_000)


def test_chat_request_and_cache_usage(monkeypatch, chat_spec):
    body, requests = {}, []
    spec = replace(chat_spec, effort="medium")
    usage = {"prompt_tokens": 100, "completion_tokens": 10, "prompt_tokens_details": {"cached_tokens": 40}}
    c = call_with_fake(monkeypatch, spec, body=body, requests=requests, usage=usage)
    assert body["model"] == spec.model_id
    assert body["max_completion_tokens"] == 16000
    assert body["reasoning_effort"] == "medium"
    if spec.provider == "openai_compat":
        assert "prompt_cache_options" not in body
        assert body["messages"] == [
            {"role": "system", "content": PROMPT.system},
            {"role": "user", "content": f"{PROMPT.cached_prefix}\n\n{PROMPT.question}"},
        ]
    request, = requests
    base_url = "https://api.openai.com/v1" if spec.provider == "openai" else "https://example.test/v1"
    assert request.full_url == base_url + "/chat/completions"
    assert request.get_header("Authorization") == f"Bearer {TEST_KEY}"
    assert (c.input_tokens, c.output_tokens, c.cache_read_tokens, c.cache_write_tokens) == (60, 10, 40, 0)
    assert c.cost_usd == pytest.approx((60 * 2 + 10 * 10 + 40 * spec.price_cache_read) / 1_000_000)


@pytest.mark.parametrize(("model_id", "input_rate", "output_rate"), [
    ("gpt-6.1-sol", 2.0, 10.0), ("gpt-6.1-terra", 1.0, 5.0),
])
def test_gpt_61_uses_explicit_prefix_and_counts_cache_write_cost(monkeypatch, model_id, input_rate, output_rate):
    spec = REGISTRY[model_id]
    usage = {"prompt_tokens": 2500, "completion_tokens": 10,
             "prompt_tokens_details": {"cached_tokens": 1000, "cache_write_tokens": 1200}}
    body = {}
    c = call_with_fake(monkeypatch, spec, body=body, usage=usage)
    assert body["prompt_cache_options"] == {"mode": "explicit"}
    assert "prompt_cache_key" not in body and "prompt_cache_retention" not in body
    assert body["messages"] == [
        {"role": "system", "content": PROMPT.system},
        {"role": "user", "content": [
            {"type": "text", "text": PROMPT.cached_prefix, "prompt_cache_breakpoint": {"mode": "explicit"}},
            {"type": "text", "text": f"\n\n{PROMPT.question}"},
        ]},
    ]
    assert (c.input_tokens, c.output_tokens, c.cache_read_tokens, c.cache_write_tokens) == (300, 10, 1000, 1200)
    expected = 300 * input_rate + 10 * output_rate + 1000 * input_rate * 0.05 + 1200 * input_rate * 1.25
    assert c.cost_usd == pytest.approx(expected / 1_000_000)


def test_gpt_61_rejects_combined_cache_tokens_above_prompt_tokens(monkeypatch):
    spec = REGISTRY["gpt-6.1-sol"]
    usage = {"prompt_tokens": 100, "completion_tokens": 10,
             "prompt_tokens_details": {"cached_tokens": 40, "cache_write_tokens": 61}}
    with pytest.raises(ProviderError, match="캐시 토큰이 전체 입력 토큰보다 많습니다") as error:
        call_with_fake(monkeypatch, spec, usage=usage)
    assert error.value.usage.cache_write_tokens == 61
    assert error.value.cost_usd is None


def test_chat_rejects_cache_tokens_above_prompt_tokens(monkeypatch, chat_spec):
    usage = {"prompt_tokens": 100, "completion_tokens": 10, "prompt_tokens_details": {"cached_tokens": 101}}
    with pytest.raises(ProviderError, match="캐시 토큰이 전체 입력 토큰보다 많습니다") as error:
        call_with_fake(monkeypatch, chat_spec, usage=usage)
    tokens = error.value.usage
    assert (tokens.input_tokens, tokens.total_input_tokens, tokens.output_tokens, tokens.cache_read_tokens) == (
        None, 100, 10, 101,
    )
    assert error.value.cost_usd is None


@pytest.mark.parametrize(("stop_reason", "refusal"), [("stop", "거부"), ("content_filter", None)])
def test_chat_normalizes_refusal_and_content_filter(monkeypatch, chat_spec, stop_reason, refusal):
    c = call_with_fake(monkeypatch, chat_spec, stop_reason=stop_reason, refusal=refusal, text=None)
    assert c.stop_reason == "refusal"
    assert c.text == ""
    assert c.cost_usd > 0


def test_anthropic_headers_and_default_max_tokens(monkeypatch):
    body, requests = {}, []
    call_with_fake(monkeypatch, REGISTRY["claude-sonnet-5-5"], body=body, requests=requests)
    request, = requests
    assert request.get_header("Anthropic-version") == "2026-10-21"
    assert request.get_header("X-api-key") == TEST_KEY
    assert body["max_tokens"] == 16000


def test_http_400_is_not_retried(monkeypatch):
    spec = REGISTRY["claude-sonnet-5-5"]
    calls, waits = [], []

    def urlopen(request, timeout):
        calls.append(request)
        raise urllib.error.HTTPError(request.full_url, 400, "", {}, None)

    monkeypatch.setenv(spec.key_env, TEST_KEY)
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(time, "sleep", waits.append)
    with pytest.raises(ProviderError, match=r"^HTTP 400$"):
        call(spec, PROMPT)
    assert len(calls) == 1
    assert waits == []


def test_call_can_disable_internal_retries(monkeypatch):
    spec = REGISTRY["claude-sonnet-5-5"]
    attempts = []

    def urlopen(request, timeout):
        attempts.append(request)
        raise urllib.error.HTTPError(request.full_url, 503, "", {}, None)

    monkeypatch.setenv(spec.key_env, TEST_KEY)
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(time, "sleep", lambda _: pytest.fail("내부 재시도"))
    with pytest.raises(ProviderError, match=r"^HTTP 503$"):
        call(spec, PROMPT, retry=False)
    assert len(attempts) == 1


def test_retry_then_success_returns_result_and_times_last_attempt(monkeypatch):
    spec = REGISTRY["claude-sonnet-5-5"]
    waits = []
    clock = 0.0

    def sleep(delay):
        nonlocal clock
        waits.append(delay)
        clock += delay

    def urlopen(request, timeout):
        nonlocal clock
        if not waits:
            clock += 3.0
            raise urllib.error.HTTPError(request.full_url, 429, "", {}, None)
        clock += 0.25
        return fake_response(spec)

    monkeypatch.setenv(spec.key_env, TEST_KEY)
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(time, "sleep", sleep)
    monkeypatch.setattr(time, "monotonic", lambda: clock)
    c = call(spec, PROMPT)
    assert c.text == "답"
    assert waits == [2]
    assert c.latency_s == pytest.approx(0.25)
    assert c.retries == 1


def test_completion_text_is_unchanged(monkeypatch):
    spec = REGISTRY["claude-sonnet-5-5"]
    text = f"  {spec.key_env} {TEST_KEY}\n"
    c = call_with_fake(monkeypatch, spec, text=text)
    assert c.text == text
    assert c.retries == 0


def test_available_requires_key_and_configured_prices(monkeypatch):
    for spec in REGISTRY.values():
        monkeypatch.delenv(spec.key_env, raising=False)
    assert available() == []

    anthropic = [spec for spec in REGISTRY.values() if spec.provider == "anthropic"]
    compat = REGISTRY["upstage-solar"]
    monkeypatch.setenv(anthropic[0].key_env, TEST_KEY)
    monkeypatch.setenv(compat.key_env, TEST_KEY)
    compat = replace(compat, base_url="https://example.test/v1", context_tokens=1000)
    monkeypatch.setitem(REGISTRY, compat.model_id, compat)
    assert available() == anthropic

    compat = replace(compat, price_in=1.0, price_out=2.0)
    monkeypatch.setitem(REGISTRY, compat.model_id, compat)
    assert available() == [*anthropic, compat]


@pytest.mark.parametrize("model_id", ["gpt-6.1-sol", "gpt-6.1-terra"])
def test_gpt_61_requests_medium_and_reads_reasoning_tokens(monkeypatch, model_id):
    body = {}
    usage = {"prompt_tokens": 100, "completion_tokens": 25,
             "completion_tokens_details": {"reasoning_tokens": 20}}
    result = call_with_fake(monkeypatch, REGISTRY[model_id], body=body, usage=usage)
    assert body["reasoning_effort"] == "medium"
    assert (result.output_tokens, result.reasoning_tokens) == (25, 20)


@pytest.mark.parametrize("reported", [0, 7, None])
def test_anthropic_reasoning_tokens_are_optional(monkeypatch, reported):
    usage = {"input_tokens": 100, "output_tokens": 10}
    if reported is not None:
        usage["reasoning_tokens"] = reported
    result = call_with_fake(monkeypatch, REGISTRY["claude-haiku-5-5"], usage=usage)
    assert result.reasoning_tokens == reported
