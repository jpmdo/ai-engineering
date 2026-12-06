from types import SimpleNamespace
from unittest.mock import patch

import fakeredis
import pytest

from app.services.cache import EstimationCache
from app.services.llm_wrapper import FALLBACK_GROUP, PRIMARY_GROUP, LLMWrapper, _estimate_cost


def _fake_completion(model: str, content: str = "the answer", input_tokens: int = 100, output_tokens: int = 50):
    """Build a SimpleNamespace shaped like a litellm.ModelResponse."""
    return SimpleNamespace(
        model=model,
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=input_tokens,
            completion_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
        ),
    )


@pytest.fixture
def wrapper() -> LLMWrapper:
    cache = EstimationCache(fakeredis.FakeRedis(decode_responses=True), ttl=60)
    return LLMWrapper(
        openai_api_key="fake-openai",
        anthropic_api_key="fake-anthropic",
        primary_model="gpt-4o-mini",
        fallback_model="claude-haiku-4-5-20251001",
        timeout=30,
        num_retries=2,
        cache=cache,
    )


def test_estimate_cost_uses_pricing_table() -> None:
    cost = _estimate_cost("gpt-4o-mini", 1_000_000, 1_000_000)
    # 1M input * 0.15 + 1M output * 0.60 = 0.75 USD
    assert cost == pytest.approx(0.75)


def test_complete_returns_normalised_dict_and_caches(wrapper: LLMWrapper) -> None:
    fake = _fake_completion(model="gpt-4o-mini", content="hello world")
    with patch.object(wrapper.router, "completion", return_value=fake) as mocked:
        result = wrapper.complete(
            system_prompt="sys",
            user_message="usr",
            model_override=None,
            max_tokens=4000,
            thinking_budget=None,
        )
    assert mocked.call_count == 1
    assert result["estimation"] == "hello world"
    assert result["model"] == "gpt-4o-mini"
    assert result["provider"] == "openai"
    assert result["finish_reason"] == "stop"
    assert result["usage"]["input_tokens"] == 100
    assert result["usage"]["output_tokens"] == 50
    assert result["cache_hit"] is False
    assert result["cost_usd"] > 0

    # Second call with the same inputs should hit the cache without invoking the router.
    with patch.object(wrapper.router, "completion") as mocked_again:
        cached = wrapper.complete(
            system_prompt="sys",
            user_message="usr",
            model_override=None,
            max_tokens=4000,
            thinking_budget=None,
        )
    assert mocked_again.call_count == 0
    assert cached["cache_hit"] is True
    assert cached["estimation"] == "hello world"


def test_complete_with_model_override_bypasses_router(wrapper: LLMWrapper) -> None:
    fake = _fake_completion(model="gpt-4o", content="overridden")
    with patch("app.services.llm_wrapper.litellm.completion", return_value=fake) as direct, \
        patch.object(wrapper.router, "completion") as router_call:
        result = wrapper.complete(
            system_prompt="sys",
            user_message="usr",
            model_override="gpt-4o",
            max_tokens=4000,
            thinking_budget=None,
        )
    assert direct.call_count == 1
    assert router_call.call_count == 0
    assert direct.call_args.kwargs["model"] == "gpt-4o"
    assert result["model"] == "gpt-4o"


def test_thinking_budget_passed_for_anthropic_fallback(wrapper: LLMWrapper) -> None:
    fake = _fake_completion(model="claude-haiku-4-5-20251001", content="ok")
    with patch.object(wrapper.router, "completion", return_value=fake) as mocked:
        wrapper.complete(
            system_prompt="sys",
            user_message="usr",
            model_override=None,
            max_tokens=4000,
            thinking_budget=2048,
        )
    # primary is OpenAI (gpt-4o-mini), so thinking budget is *ignored* in kwargs.
    assert "thinking" not in mocked.call_args.kwargs


def test_thinking_budget_pads_max_tokens_when_anthropic_override(wrapper: LLMWrapper) -> None:
    fake = _fake_completion(model="claude-haiku-4-5-20251001", content="ok")
    with patch("app.services.llm_wrapper.litellm.completion", return_value=fake) as direct:
        wrapper.complete(
            system_prompt="sys",
            user_message="usr",
            model_override="claude-haiku-4-5-20251001",
            max_tokens=1000,
            thinking_budget=4096,
        )
    kwargs = direct.call_args.kwargs
    assert kwargs["thinking"] == {"type": "enabled", "budget_tokens": 4096}
    assert kwargs["max_tokens"] == 4096 + 1024


def test_complete_stream_yields_chunks_and_caches(wrapper: LLMWrapper) -> None:
    chunks = [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Hello "))]),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="world"))]),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None))]),
    ]
    with patch.object(wrapper.router, "completion", return_value=iter(chunks)):
        emitted = list(
            wrapper.complete_stream(
                system_prompt="sys",
                user_message="usr",
                model_override=None,
                max_tokens=4000,
            )
        )
    assert "".join(emitted) == "Hello world"

    # Now the same request hits the cache and replays the full text as one chunk.
    with patch.object(wrapper.router, "completion") as router_call:
        replayed = list(
            wrapper.complete_stream(
                system_prompt="sys",
                user_message="usr",
                model_override=None,
                max_tokens=4000,
            )
        )
    assert router_call.call_count == 0
    assert "".join(replayed) == "Hello world"


def _drain(gen):
    """Consume a generator, returning (yielded items, return value)."""
    items = []
    while True:
        try:
            items.append(next(gen))
        except StopIteration as stop:
            return items, stop.value


def test_complete_stream_returns_metrics_from_usage_chunk(wrapper: LLMWrapper) -> None:
    """Fallback case: the Router answered with Anthropic, and usage arrives on a
    final chunk with no choices (OpenAI-style include_usage)."""
    model = "anthropic/claude-haiku-4-5-20251001"
    chunks = [
        SimpleNamespace(
            model=model, choices=[SimpleNamespace(delta=SimpleNamespace(content="Hi"))]
        ),
        SimpleNamespace(
            model=model,
            choices=[],
            usage=SimpleNamespace(prompt_tokens=1200, completion_tokens=300),
        ),
    ]
    with patch.object(wrapper.router, "completion", return_value=iter(chunks)) as mocked:
        emitted, metrics = _drain(
            wrapper.complete_stream(system_prompt="sys", user_message="usr", max_tokens=4000)
        )
    assert mocked.call_args.kwargs["stream_options"] == {"include_usage": True}
    assert emitted == ["Hi"]
    assert metrics["model"] == "claude-haiku-4-5-20251001"
    assert metrics["provider"] == "anthropic"
    assert metrics["input_tokens"] == 1200
    assert metrics["output_tokens"] == 300
    assert metrics["cache_hit"] is False
    assert isinstance(metrics["latency_ms"], int)

    # The cache hit replays the text and reports the original call's tokens.
    with patch.object(wrapper.router, "completion") as router_call:
        replayed, cached_metrics = _drain(
            wrapper.complete_stream(system_prompt="sys", user_message="usr", max_tokens=4000)
        )
    assert router_call.call_count == 0
    assert replayed == ["Hi"]
    assert cached_metrics["cache_hit"] is True
    assert cached_metrics["model"] == "claude-haiku-4-5-20251001"
    assert cached_metrics["input_tokens"] == 1200
    assert cached_metrics["output_tokens"] == 300


def test_complete_stream_metrics_tokens_are_none_without_usage(wrapper: LLMWrapper) -> None:
    chunks = [SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Hi"))])]
    with patch.object(wrapper.router, "completion", return_value=iter(chunks)):
        _, metrics = _drain(
            wrapper.complete_stream(system_prompt="sys", user_message="usr", max_tokens=4000)
        )
    assert metrics["model"] == "gpt-4o-mini"
    assert metrics["input_tokens"] is None
    assert metrics["output_tokens"] is None


# ---------------------------------------------------------------------------
# Router configuration: primary -> fallback, never load-balanced
# These use LiteLLM's mock hooks, so they exercise the real Router without
# network calls.
# ---------------------------------------------------------------------------

_MESSAGES = [{"role": "user", "content": "hi"}]


def _make_wrapper(primary: str, fallback: str, **keys) -> LLMWrapper:
    return LLMWrapper(
        openai_api_key=keys.get("openai", "fake-openai"),
        anthropic_api_key=keys.get("anthropic", "fake-anthropic"),
        primary_model=primary,
        fallback_model=fallback,
        timeout=30,
        num_retries=0,
        cache=EstimationCache(fakeredis.FakeRedis(decode_responses=True), ttl=60),
    )


def test_router_sends_all_healthy_traffic_to_primary(wrapper: LLMWrapper) -> None:
    """Regression: with both models in one group LiteLLM shuffled ~50/50."""
    models = {
        wrapper.router.completion(model=PRIMARY_GROUP, messages=_MESSAGES, mock_response="ok").model
        for _ in range(20)
    }
    assert models == {"gpt-4o-mini"}


def test_router_uses_fallback_when_primary_fails(wrapper: LLMWrapper) -> None:
    response = wrapper.router.completion(
        model=PRIMARY_GROUP,
        messages=_MESSAGES,
        mock_response="ok",
        mock_testing_fallbacks=True,  # LiteLLM hook: force the primary to fail
    )
    assert response.model == "claude-haiku-4-5-20251001"


def test_router_has_separate_groups_with_explicit_fallback(wrapper: LLMWrapper) -> None:
    groups = {d["model_name"]: d["litellm_params"]["model"] for d in wrapper.router.model_list}
    assert groups == {PRIMARY_GROUP: "gpt-4o-mini", FALLBACK_GROUP: "claude-haiku-4-5-20251001"}
    assert wrapper.router.fallbacks == [{PRIMARY_GROUP: [FALLBACK_GROUP]}]


def test_router_assigns_api_keys_by_provider_not_position() -> None:
    """Anthropic as primary must get the Anthropic key (it used to get OpenAI's)."""
    w = _make_wrapper(
        "claude-haiku-4-5-20251001", "gpt-4o-mini", openai="key-openai", anthropic="key-anthropic"
    )
    keys = {d["model_name"]: d["litellm_params"]["api_key"] for d in w.router.model_list}
    assert keys == {PRIMARY_GROUP: "key-anthropic", FALLBACK_GROUP: "key-openai"}


def test_complete_dispatches_to_primary_group(wrapper: LLMWrapper) -> None:
    fake = _fake_completion(model="gpt-4o-mini")
    with patch.object(wrapper.router, "completion", return_value=fake) as mocked:
        wrapper.complete(system_prompt="sys", user_message="route-me", max_tokens=4000)
    assert mocked.call_args.kwargs["model"] == PRIMARY_GROUP


# ---------------------------------------------------------------------------
# Cache quality: only complete answers are cached
# ---------------------------------------------------------------------------


def _cached_keys(w: LLMWrapper) -> list[str]:
    return list(w.cache.redis.scan_iter("estimation:*"))


def _complete(w: LLMWrapper) -> dict:
    return w.complete(system_prompt="sys", user_message="usr", max_tokens=4000)


@pytest.mark.parametrize(
    ("finish_reason", "content"),
    [
        ("length", "a truncated estimation that stops mid-"),  # hit max_tokens
        ("content_filter", "partial"),
        ("stop", ""),
        ("stop", "   \n "),
    ],
)
def test_complete_does_not_cache_incomplete_or_empty_answers(
    wrapper: LLMWrapper, finish_reason: str, content: str
) -> None:
    fake = _fake_completion(model="gpt-4o-mini", content=content)
    fake.choices[0].finish_reason = finish_reason
    with patch.object(wrapper.router, "completion", return_value=fake) as mocked:
        first = _complete(wrapper)
        second = _complete(wrapper)
    # The caller still gets the answer (and its finish_reason), it just isn't cached.
    assert first["estimation"] == content
    assert first["finish_reason"] == finish_reason
    assert second["cache_hit"] is False
    assert mocked.call_count == 2
    assert _cached_keys(wrapper) == []


def test_complete_caches_complete_answers(wrapper: LLMWrapper) -> None:
    fake = _fake_completion(model="gpt-4o-mini", content="a full estimation")
    with patch.object(wrapper.router, "completion", return_value=fake) as mocked:
        _complete(wrapper)
        second = _complete(wrapper)
    assert mocked.call_count == 1
    assert second["cache_hit"] is True
    assert len(_cached_keys(wrapper)) == 1


def _stream_chunks(finish_reason: str | None, text: str = "Hello world") -> list:
    """Shaped like LiteLLM's stream: text deltas, then a finish_reason chunk."""
    return [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))]),
        SimpleNamespace(
            choices=[
                SimpleNamespace(delta=SimpleNamespace(content=None), finish_reason=finish_reason)
            ]
        ),
    ]


def _stream(w: LLMWrapper):
    return _drain(w.complete_stream(system_prompt="sys", user_message="usr", max_tokens=4000))


def test_complete_stream_does_not_cache_truncated_answer(wrapper: LLMWrapper) -> None:
    with patch.object(wrapper.router, "completion", return_value=iter(_stream_chunks("length"))):
        emitted, metrics = _stream(wrapper)
    assert "".join(emitted) == "Hello world"
    assert metrics["finish_reason"] == "length"
    assert _cached_keys(wrapper) == []

    # The next identical request goes to the LLM again instead of replaying it.
    with patch.object(
        wrapper.router, "completion", return_value=iter(_stream_chunks("stop"))
    ) as mocked:
        _, metrics = _stream(wrapper)
    assert mocked.call_count == 1
    assert metrics["cache_hit"] is False


def test_complete_stream_does_not_cache_empty_answer(wrapper: LLMWrapper) -> None:
    with patch.object(wrapper.router, "completion", return_value=iter(_stream_chunks("stop", ""))):
        emitted, _ = _stream(wrapper)
    assert emitted == []
    assert _cached_keys(wrapper) == []


def test_complete_stream_caches_complete_answer_with_real_finish_reason(
    wrapper: LLMWrapper,
) -> None:
    with patch.object(wrapper.router, "completion", return_value=iter(_stream_chunks("stop"))):
        _, metrics = _stream(wrapper)
    assert metrics["finish_reason"] == "stop"
    assert len(_cached_keys(wrapper)) == 1

    with patch.object(wrapper.router, "completion") as router_call:
        replayed, cached_metrics = _stream(wrapper)
    assert router_call.call_count == 0
    assert "".join(replayed) == "Hello world"
    assert cached_metrics["cache_hit"] is True
    assert cached_metrics["finish_reason"] == "stop"
