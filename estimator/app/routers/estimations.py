import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException
from sse_starlette.sse import EventSourceResponse

from app.context.examples import select_examples
from app.dependencies import get_llm_wrapper
from app.schemas.estimation import (
    CAGContextResponse,
    CAGExample,
    EstimationRequest,
    EstimationResponse,
    StreamEstimationRequest,
)
from app.services.evaluation import evaluate_estimation_structure
from app.services.llm_service import (
    GenerationOptions,
    LLMServiceError,
    build_system_prompt,
    generate_estimation,
)
from app.services.llm_wrapper import LLMWrapper

log = structlog.get_logger()

router = APIRouter(prefix="/api/v1", tags=["estimations"])

# Prompt knobs for the streaming path. The stream endpoint does not expose them,
# so it always uses the defaults; GET /context reads the same options so the UI
# shows exactly the prompt the LLM receives.
STREAM_PROMPT_OPTIONS = GenerationOptions()


def _stream_system_prompt() -> str:
    opts = STREAM_PROMPT_OPTIONS
    return build_system_prompt(
        example_format=opts.example_format,
        num_examples=opts.num_examples,
        use_examples=opts.use_examples,
    )


@router.post("/estimate", response_model=EstimationResponse)
async def create_estimation(request: EstimationRequest) -> EstimationResponse:
    """Receive a meeting transcription and return a software project estimation."""
    opts = GenerationOptions(
        preprocessing=request.preprocessing,
        example_format=request.example_format,
        num_examples=request.num_examples,
        use_examples=request.use_examples,
        model=request.model,
        max_tokens=request.max_tokens,
        thinking_budget=request.thinking_budget,
    )

    try:
        # generate_estimation makes blocking LLM calls (two with two_phase). Running
        # it on the event loop would freeze every other request, /health included.
        # to_thread keeps the loop free and copies contextvars (request_id).
        result = await asyncio.to_thread(generate_estimation, request.transcription, opts)
    except LLMServiceError as exc:
        log.error("estimation_endpoint_error", error=str(exc))
        raise HTTPException(status_code=500, detail=str(exc))

    validation = (
        evaluate_estimation_structure(result["estimation"], result["finish_reason"])
        if request.evaluate
        else None
    )

    return EstimationResponse(**result, validation=validation)


@router.post("/estimate/stream")
async def create_estimation_stream(
    request: StreamEstimationRequest,
    wrapper: LLMWrapper = Depends(get_llm_wrapper),
) -> EventSourceResponse:
    """Stream a software estimation token by token via Server-Sent Events.

    The streaming path is intentionally simpler than POST /estimate: it skips
    two-phase preprocessing and structural validation, since both fight the UX
    benefit of streaming (intermediate phase 1 tokens would leak; validation
    only makes sense over the complete text).

    Events: ``token`` (text chunk), then ``metrics`` (JSON with model, tokens,
    latency and cache_hit for the call), then ``done``. ``error`` replaces the
    rest if the call fails.
    """
    system_prompt = _stream_system_prompt()

    async def event_generator() -> AsyncIterator[dict]:
        chunks = wrapper.complete_stream(
            system_prompt=system_prompt,
            user_message=request.transcription,
            model_override=request.model,
            max_tokens=request.max_tokens,
        )
        # complete_stream() returns its metrics dict when exhausted (StopIteration.value).
        result: dict[str, Any] = {}

        def _next_chunk() -> str | None:
            try:
                return next(chunks)
            except StopIteration as stop:
                result["metrics"] = stop.value
                return None
            except Exception as exc:  # noqa: BLE001 — surface as SSE error event
                log.error("estimate_stream_failed", error=str(exc), error_type=type(exc).__name__)
                raise

        try:
            while True:
                # to_thread (unlike loop.run_in_executor) copies contextvars into the
                # worker thread, so wrapper/cache logs keep the request_id.
                chunk = await asyncio.to_thread(_next_chunk)
                if chunk is None:
                    break
                if chunk:
                    yield {"event": "token", "data": chunk}
            if result.get("metrics"):
                yield {"event": "metrics", "data": json.dumps(result["metrics"])}
            yield {"event": "done", "data": "[DONE]"}
        except Exception as exc:  # noqa: BLE001
            yield {"event": "error", "data": str(exc)}

    return EventSourceResponse(event_generator())


@router.get("/context", response_model=CAGContextResponse)
async def get_cag_context() -> CAGContextResponse:
    """Return the system prompt and CAG examples used by POST /estimate/stream."""
    opts = STREAM_PROMPT_OPTIONS
    examples = select_examples(opts.num_examples) if opts.use_examples else []
    return CAGContextResponse(
        system_prompt=_stream_system_prompt(),
        example_format=opts.example_format,
        examples=[
            CAGExample(
                title=ex.title,
                meeting_summary=ex.meeting_summary,
                total_hours=ex.total_hours,
                total_cost=ex.total_cost,
                duration_weeks=ex.duration_weeks,
                estimation_markdown=ex.estimation_markdown,
            )
            for ex in examples
        ],
    )
