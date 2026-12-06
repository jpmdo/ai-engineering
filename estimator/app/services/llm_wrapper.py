"""LiteLLM-backed wrapper that adds provider fallback, exact-match cache, cost tracking,
and structured logging to every LLM call in the estimator.

Design notes
------------
- The wrapper exposes two primitives: ``complete()`` (blocking, full response) and
  ``complete_stream()`` (yields chunks). Higher-level orchestration (preprocessing,
  validation, prompt building) stays in ``llm_service.py``.
- The Router registers each model in its *own* group ("primary", "fallback")
  and declares ``fallbacks=[{"primary": ["fallback"]}]``. Requests always go to
  the primary; the fallback only answers when the primary fails after retries.
  (Putting both models in one group would make LiteLLM load-balance between
  them at random, which is not what we want.) Each deployment gets the API key
  of its provider, so either provider can be configured as primary.
  When the caller overrides the model per-request (Session 2 live demos), we
  bypass the Router and call ``litellm.completion`` directly with explicit
  credentials — that path has no fallback by design.
- The cache key includes the full system prompt and the generation knobs, so any
  Session 2 toggle (preprocessing, num_examples, ACTIVE_OUTPUT_PROMPT) implicitly
  invalidates the cache without manual flushing.
"""

from __future__ import annotations

import time
from typing import Any, Generator

import litellm
import structlog
from litellm import Router

from app.services.cache import EstimationCache

log = structlog.get_logger()

# LiteLLM Router model groups. Separate groups + an explicit fallback rule give
# primary -> fallback semantics (one shared group would load-balance instead).
PRIMARY_GROUP = "primary"
FALLBACK_GROUP = "fallback"


# Cost per 1M tokens (USD). Update as pricing changes.
MODEL_COSTS: dict[str, dict[str, float]] = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "claude-haiku-4-5": {"input": 1.00, "output": 5.00},
    "claude-haiku-4-5-20251001": {"input": 1.00, "output": 5.00},
    "claude-sonnet-4-5": {"input": 3.00, "output": 15.00},
}


def _estimate_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    base = _normalise_model_name(model)
    costs = MODEL_COSTS.get(base) or MODEL_COSTS.get(model) or {"input": 0.0, "output": 0.0}
    return round((tokens_in * costs["input"] + tokens_out * costs["output"]) / 1_000_000, 6)


def _normalise_model_name(model: str) -> str:
    """Strip provider prefixes like ``anthropic/`` that LiteLLM may emit."""
    return model.split("/", 1)[1] if "/" in model else model


def _provider_from_model(model: str) -> str:
    name = _normalise_model_name(model).lower()
    if name.startswith("claude"):
        return "anthropic"
    if name.startswith("gpt") or name.startswith("o1") or name.startswith("o3"):
        return "openai"
    return "unknown"


class LLMWrapper:
    """Unified LLM client with cache, fallback, and cost tracking."""

    def __init__(
        self,
        *,
        openai_api_key: str | None,
        anthropic_api_key: str | None,
        primary_model: str,
        fallback_model: str,
        timeout: int,
        num_retries: int,
        cache: EstimationCache,
    ):
        self.openai_api_key = openai_api_key
        self.anthropic_api_key = anthropic_api_key
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.timeout = timeout
        self.num_retries = num_retries
        self.cache = cache

        self.router = Router(
            model_list=[
                {
                    "model_name": PRIMARY_GROUP,
                    "litellm_params": self._deployment_params(PRIMARY_GROUP, primary_model),
                },
                {
                    "model_name": FALLBACK_GROUP,
                    "litellm_params": self._deployment_params(FALLBACK_GROUP, fallback_model),
                },
            ],
            fallbacks=[{PRIMARY_GROUP: [FALLBACK_GROUP]}],
            num_retries=num_retries,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def complete(
        self,
        *,
        system_prompt: str,
        user_message: str,
        model_override: str | None = None,
        max_tokens: int = 4000,
        thinking_budget: int | None = None,
    ) -> dict[str, Any]:
        """Single LLM call with cache + (optional) fallback. Returns the legacy dict shape
        plus ``cache_hit`` and ``cost_usd`` fields.
        """
        cache_key_model = model_override or self.primary_model
        cache_key = EstimationCache.make_key(
            system_prompt=system_prompt,
            user_message=user_message,
            model=cache_key_model,
            max_tokens=max_tokens,
            thinking_budget=thinking_budget,
        )
        cached = self.cache.get(cache_key)
        if cached:
            return {**cached, "cache_hit": True}

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]
        kwargs = self._build_call_kwargs(
            messages=messages,
            max_tokens=max_tokens,
            thinking_budget=thinking_budget,
            model_override=model_override,
        )

        log.info(
            "llm_call_started",
            mode="blocking",
            model=model_override or self.primary_model,
            has_thinking=thinking_budget is not None,
        )
        t0 = time.perf_counter()
        try:
            response = self._dispatch(model_override=model_override, **kwargs)
        except Exception as exc:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            log.error(
                "llm_call_failed",
                error_type=type(exc).__name__,
                error=str(exc),
                latency_ms=latency_ms,
            )
            raise

        latency_ms = int((time.perf_counter() - t0) * 1000)
        result = self._normalise_response(response, latency_ms=latency_ms)
        log.info(
            "llm_call_completed",
            model=result["model"],
            provider=result["provider"],
            input_tokens=result["usage"]["input_tokens"],
            output_tokens=result["usage"]["output_tokens"],
            cost_usd=result["cost_usd"],
            latency_ms=latency_ms,
            finish_reason=result["finish_reason"],
        )
        self._cache_if_complete(cache_key, result)
        return {**result, "cache_hit": False}

    def complete_stream(
        self,
        *,
        system_prompt: str,
        user_message: str,
        model_override: str | None = None,
        max_tokens: int = 4000,
    ) -> Generator[str, None, dict[str, Any]]:
        """Yield text chunks as they arrive from the model.

        Cache hits replay the cached estimation as a single chunk so the client UX
        stays consistent. Cache misses stream live and the full text is cached
        once the stream finishes, unless it is truncated or empty (see
        ``_cache_if_complete``).

        When the stream is exhausted the generator *returns* a metrics dict
        (``model``, ``provider``, ``input_tokens``, ``output_tokens``,
        ``latency_ms``, ``finish_reason``, ``cache_hit``), available to callers as
        ``StopIteration.value``. Token counts are ``None`` when the provider did
        not report usage for the stream.
        """
        t0 = time.perf_counter()
        cache_key_model = model_override or self.primary_model
        cache_key = EstimationCache.make_key(
            system_prompt=system_prompt,
            user_message=user_message,
            model=cache_key_model,
            max_tokens=max_tokens,
            thinking_budget=None,
        )
        cached = self.cache.get(cache_key)
        if cached:
            log.info("stream_cache_hit", chars=len(cached.get("estimation", "")))
            yield cached.get("estimation", "")
            # Report the tokens of the original call so the UI can show what the
            # cache saved. Entries written before usage tracking existed hold 0.
            cached_usage = cached.get("usage") or {}
            cached_model = cached.get("model") or cache_key_model
            return {
                "model": cached_model,
                "provider": cached.get("provider") or _provider_from_model(cached_model),
                "input_tokens": cached_usage.get("input_tokens"),
                "output_tokens": cached_usage.get("output_tokens"),
                "latency_ms": int((time.perf_counter() - t0) * 1000),
                "finish_reason": cached.get("finish_reason", "stop"),
                "cache_hit": True,
            }

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]
        kwargs = self._build_call_kwargs(
            messages=messages,
            max_tokens=max_tokens,
            thinking_budget=None,
            model_override=model_override,
            stream=True,
        )

        log.info(
            "llm_stream_started",
            model=model_override or self.primary_model,
        )
        t0 = time.perf_counter()
        full_text: list[str] = []
        # The Router may fall back to another deployment, so the model that
        # actually answered is read from the chunks, not assumed.
        model_used = model_override or self.primary_model
        input_tokens: int | None = None
        output_tokens: int | None = None
        # LiteLLM reports finish_reason on its own chunk near the end (before the
        # usage chunk), so keep the last non-empty value seen.
        finish_reason: str | None = None
        try:
            response = self._dispatch(model_override=model_override, **kwargs)
            for chunk in response:
                chunk_model = getattr(chunk, "model", None)
                if isinstance(chunk_model, str) and chunk_model:
                    model_used = chunk_model
                chunk_finish = _extract_finish_reason(chunk)
                if chunk_finish:
                    finish_reason = chunk_finish
                usage = getattr(chunk, "usage", None)
                if usage is not None:
                    input_tokens = getattr(usage, "prompt_tokens", None)
                    output_tokens = getattr(usage, "completion_tokens", None)
                delta = _extract_delta(chunk)
                if delta:
                    full_text.append(delta)
                    yield delta
        except Exception as exc:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            log.error(
                "llm_stream_failed",
                error_type=type(exc).__name__,
                error=str(exc),
                latency_ms=latency_ms,
            )
            raise

        latency_ms = int((time.perf_counter() - t0) * 1000)
        rendered = "".join(full_text)
        model_used = _normalise_model_name(model_used)
        provider = _provider_from_model(model_used)
        # Same default as _normalise_response() for providers that don't report it.
        finish_reason = finish_reason or "stop"
        log.info(
            "llm_stream_completed",
            model=model_used,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            finish_reason=finish_reason,
            chars=len(rendered),
        )

        tokens_in = input_tokens or 0
        tokens_out = output_tokens or 0
        self._cache_if_complete(
            cache_key,
            {
                "estimation": rendered,
                "model": model_used,
                "provider": provider,
                "finish_reason": finish_reason,
                "usage": {
                    "input_tokens": tokens_in,
                    "output_tokens": tokens_out,
                    "total_tokens": tokens_in + tokens_out,
                },
                "latency_ms": latency_ms,
                "cost_usd": _estimate_cost(model_used, tokens_in, tokens_out),
            },
        )
        return {
            "model": model_used,
            "provider": provider,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_ms": latency_ms,
            "finish_reason": finish_reason,
            "cache_hit": False,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _cache_if_complete(self, cache_key: str, result: dict[str, Any]) -> None:
        """Cache only complete answers.

        A truncated (``finish_reason != "stop"``, e.g. ``"length"`` when
        ``max_tokens`` is hit) or empty answer would otherwise be replayed as
        if it were valid for the whole TTL. LiteLLM maps provider-specific
        reasons to OpenAI names (Anthropic ``end_turn`` -> ``stop``,
        ``max_tokens`` -> ``length``), so one check covers every provider.
        """
        reason = _cache_skip_reason(result)
        if reason:
            log.warning(
                "cache_skipped",
                reason=reason,
                finish_reason=result.get("finish_reason"),
                model=result.get("model"),
                key_prefix=cache_key[:24],
            )
            return
        self.cache.set(cache_key, result)

    def _build_call_kwargs(
        self,
        *,
        messages: list[dict],
        max_tokens: int,
        thinking_budget: int | None,
        model_override: str | None,
        stream: bool = False,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
        }
        if stream:
            kwargs["stream"] = True
            # Ask for token usage on the final chunk. LiteLLM handles this in its
            # provider-agnostic stream wrapper, so it also works for the Anthropic
            # fallback (it is not forwarded to providers that don't accept it).
            kwargs["stream_options"] = {"include_usage": True}

        if thinking_budget is not None:
            target_model = model_override or self.primary_model
            if _provider_from_model(target_model) == "anthropic":
                kwargs["thinking"] = {"type": "enabled", "budget_tokens": thinking_budget}
                kwargs["max_tokens"] = max(max_tokens, thinking_budget + 1024)
            else:
                log.warning(
                    "thinking_budget_ignored_for_provider",
                    provider=_provider_from_model(target_model),
                    model=target_model,
                )
        return kwargs

    def _api_key_for(self, model: str) -> str | None:
        """Return the API key of the provider that serves ``model``."""
        if _provider_from_model(model) == "anthropic":
            return self.anthropic_api_key
        return self.openai_api_key

    def _deployment_params(self, group: str, model: str) -> dict[str, Any]:
        api_key = self._api_key_for(model)
        if not api_key:
            # Settings only require one key, so the other deployment may have none.
            # Calls to it will fail; make that visible at startup, not mid-request.
            log.warning(
                "llm_deployment_missing_api_key",
                group=group,
                model=model,
                provider=_provider_from_model(model),
            )
        return {"model": model, "api_key": api_key, "timeout": self.timeout}

    def _dispatch(self, *, model_override: str | None, **kwargs: Any) -> Any:
        """Call the Router (with fallback) or LiteLLM directly when the caller
        wants a specific model."""
        if model_override:
            return litellm.completion(
                model=model_override,
                api_key=self._api_key_for(model_override),
                timeout=self.timeout,
                num_retries=self.num_retries,
                **kwargs,
            )
        return self.router.completion(model=PRIMARY_GROUP, **kwargs)

    @staticmethod
    def _normalise_response(response: Any, *, latency_ms: int) -> dict[str, Any]:
        choice = response.choices[0]
        finish_reason = (choice.finish_reason or "stop").lower()
        usage = response.usage
        input_tokens = getattr(usage, "prompt_tokens", 0) or 0
        output_tokens = getattr(usage, "completion_tokens", 0) or 0
        total_tokens = getattr(usage, "total_tokens", input_tokens + output_tokens) or (
            input_tokens + output_tokens
        )

        model = _normalise_model_name(response.model)
        return {
            "estimation": choice.message.content or "",
            "model": model,
            "provider": _provider_from_model(model),
            "finish_reason": finish_reason,
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
            },
            "latency_ms": latency_ms,
            "cost_usd": _estimate_cost(model, input_tokens, output_tokens),
        }


def _cache_skip_reason(result: dict[str, Any]) -> str | None:
    """Return why ``result`` must not be cached, or ``None`` if it is cacheable."""
    if result.get("finish_reason") != "stop":
        return "incomplete_output"
    if not (result.get("estimation") or "").strip():
        return "empty_output"
    return None


def _extract_finish_reason(chunk: Any) -> str | None:
    """Pull the finish_reason out of a LiteLLM streaming chunk, if present."""
    try:
        reason = chunk.choices[0].finish_reason
    except (AttributeError, IndexError):
        return None
    return reason.lower() if isinstance(reason, str) and reason else None


def _extract_delta(chunk: Any) -> str:
    """Pull the text delta out of a LiteLLM streaming chunk."""
    try:
        delta = chunk.choices[0].delta
    except (AttributeError, IndexError):
        return ""
    content = getattr(delta, "content", None)
    return content or ""
