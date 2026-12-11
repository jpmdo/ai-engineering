"""Endpoints for the estimation API.

POST /api/v1/estimate          — blocking, returns the full estimation in one shot.
POST /api/v1/estimate/stream   — Server-Sent Events stream (used by the Rails UI).

Both render the versioned Jinja2 prompt pair and hand ``system`` and ``user`` to
the Session 3 ``LLMWrapper`` as two separate messages.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

import structlog
from fastapi import APIRouter, Depends, HTTPException
from sse_starlette.sse import EventSourceResponse

from app.dependencies import get_llm_wrapper
from app.prompts import render_estimation_prompt
from app.schemas.estimation import EstimationRequest, EstimationResponse
from app.services.llm_wrapper import LLMWrapper

log = structlog.get_logger()

router = APIRouter(prefix="/api/v1", tags=["estimations"])

PROMPT_VERSION = "v1"


def _log_request(event: str, request: EstimationRequest) -> None:
    """Log the request knobs, never the description itself (it carries client data)."""
    log.info(
        event,
        prompt_version=PROMPT_VERSION,
        project_type=request.project_type.value,
        detail_level=request.detail_level.value,
        output_format=request.output_format.value,
        description_chars=len(request.description),
    )


@router.post("/estimate", response_model=EstimationResponse)
def create_estimation(
    request: EstimationRequest,
    wrapper: LLMWrapper = Depends(get_llm_wrapper),
) -> EstimationResponse:
    """Render the versioned prompt pair and ask the LLM for an estimation.

    A plain ``def`` (not ``async``) on purpose: the wrapper call is blocking, so
    FastAPI runs it in its threadpool instead of stalling the event loop.
    """
    system_prompt, user_message = render_estimation_prompt(request, version=PROMPT_VERSION)
    _log_request("estimation_request_received", request)

    try:
        result = wrapper.complete(system_prompt=system_prompt, user_message=user_message)
    except Exception as exc:  # noqa: BLE001 — any provider failure maps to 502
        log.error("estimation_endpoint_error", error=str(exc), error_type=type(exc).__name__)
        raise HTTPException(status_code=502, detail="Upstream LLM call failed") from exc

    return EstimationResponse(text=result["estimation"], prompt_version=PROMPT_VERSION)


def _event(name: str, payload: dict) -> dict:
    """One SSE frame. JSON-encoding the data keeps newlines escaped, so every frame
    is a single ``data:`` line — what the Rails client parses."""
    return {"event": name, "data": json.dumps(payload, ensure_ascii=False)}


@router.post("/estimate/stream")
async def create_estimation_stream(
    request: EstimationRequest,
    wrapper: LLMWrapper = Depends(get_llm_wrapper),
) -> EventSourceResponse:
    """Stream the estimation as Server-Sent Events.

    Events, in order (each ``data`` is a JSON object):
        - ``status``   ``{"phase": "preparing", "prompt_version": ...}``, then
                       ``{"phase": "calling_llm"}``
        - ``token``    ``{"chunk": ...}``, one per text chunk from the LLM
        - ``complete`` ``{"prompt_version": ...}``
        - ``error``    ``{"message": ...}``, instead of ``complete`` if the LLM fails
    """
    system_prompt, user_message = render_estimation_prompt(request, version=PROMPT_VERSION)
    _log_request("estimation_stream_request_received", request)

    async def event_generator() -> AsyncIterator[dict]:
        yield _event("status", {"phase": "preparing", "prompt_version": PROMPT_VERSION})
        chunks = wrapper.complete_stream(system_prompt=system_prompt, user_message=user_message)
        yield _event("status", {"phase": "calling_llm"})

        def _next_chunk() -> str | None:
            try:
                return next(chunks)
            except StopIteration:
                return None

        try:
            # The wrapper's generator is blocking; pull each chunk in a worker thread.
            while (chunk := await asyncio.to_thread(_next_chunk)) is not None:
                if chunk:
                    yield _event("token", {"chunk": chunk})
        except Exception as exc:  # noqa: BLE001 — surfaced to the client as an SSE event
            log.error("estimate_stream_failed", error=str(exc), error_type=type(exc).__name__)
            yield _event("error", {"message": "Upstream LLM call failed"})
            return

        yield _event("complete", {"prompt_version": PROMPT_VERSION})

    # sep="\n": sse-starlette defaults to "\r\n", but the Rails client splits frames
    # on "\n\n" and would never see a complete frame.
    return EventSourceResponse(event_generator(), sep="\n")
