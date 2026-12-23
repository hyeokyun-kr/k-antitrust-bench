import os
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    provider: str
    label: str
    key_env: str
    base_url: str | None
    price_in: float
    price_out: float
    price_cache_read: float
    price_cache_write: float
    effort: str | None
    context_tokens: int
    long_price: tuple[float, float, float, float] | None = None  # Input, output, cache read, cache write.
    long_threshold: int = 0  # The long tier applies strictly above this total input count.
    training_cutoff: str | None = None  # YYYY-MM-DD, or YYYY-MM for the last day of that month.


_ANTHROPIC_KEY_ENV = "KAB_ANTHROPIC_API_KEY"
_OPENAI_KEY_ENV = "KAB_OPENAI_API_KEY"

# 0 means an unconfirmed context limit or an unfilled input/output price.
# The Haiku cache-read prices are provisional.
# Claude training data cutoffs: https://platform.claude.com/docs/en/models/overview
REGISTRY: dict[str, ModelSpec] = {
    "claude-opus-5-5": ModelSpec(
        "claude-opus-5-5", "anthropic", "Claude Opus 5.5", _ANTHROPIC_KEY_ENV, None,
        4.0, 20.0, 0.20, 5.0, "medium", 1_000_000,
        training_cutoff="2026-06",
    ),
    "claude-sonnet-5-5": ModelSpec(
        "claude-sonnet-5-5", "anthropic", "Claude Sonnet 5.5", _ANTHROPIC_KEY_ENV, None,
        2.0, 10.0, 0.10, 2.5, "medium", 1_000_000,
        training_cutoff="2026-06",
    ),
    "claude-haiku-5-5": ModelSpec(
        "claude-haiku-5-5", "anthropic", "Claude Haiku 5.5", _ANTHROPIC_KEY_ENV, None,
        0.10, 0.50, 0.01, 0.125, "medium", 1_000_000,
        long_price=(0.50, 2.50, 0.05, 0.625),  # Cache read is provisionally 10% of the long input price.
        long_threshold=100_000,
        training_cutoff="2026-06",
    ),
    "gpt-6.1-sol": ModelSpec(
        "gpt-6.1-sol", "openai", "GPT-6.1 Sol", _OPENAI_KEY_ENV, None,
        2.0, 10.0, 0.10, 2.50, "medium", 0,
        training_cutoff="2026-04-30",  # https://developers.openai.com/api/docs/models/gpt-6.1-sol
    ),
    "gpt-6.1-terra": ModelSpec(
        "gpt-6.1-terra", "openai", "GPT-6.1 Terra", _OPENAI_KEY_ENV, None,
        1.0, 5.0, 0.05, 1.25, "medium", 0,
        training_cutoff="2026-06-01",  # https://developers.openai.com/api/docs/models/gpt-6.1-terra
    ),
}

for model_id, label, key_env in (
    ("upstage-solar", "Upstage Solar", "KAB_UPSTAGE_API_KEY"),
    ("lg-exaone", "LG EXAONE", "KAB_LG_API_KEY"),
    ("naver-hyperclova-x-seed", "네이버 HyperCLOVA X SEED", "KAB_NAVER_API_KEY"),
    ("kakao-kanana", "카카오 Kanana", "KAB_KAKAO_API_KEY"),
    ("qwen", "Qwen", "KAB_QWEN_API_KEY"),
):
    REGISTRY[model_id] = ModelSpec(
        model_id, "openai_compat", label, key_env, None, 0.0, 0.0, 0.0, 0.0, None, 0,
    )


def available() -> list[ModelSpec]:
    return [spec for spec in REGISTRY.values()
            if os.environ.get(spec.key_env) and spec.price_in > 0 and spec.price_out > 0
            and (spec.provider != "openai_compat" or spec.base_url and spec.context_tokens > 0)]
