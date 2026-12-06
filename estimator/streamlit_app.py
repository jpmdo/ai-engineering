"""Streamlit chat UI for the estimator.

Streamlit acts as an HTTP client of the FastAPI service: it POSTs to
``/api/v1/estimate/stream`` and renders the SSE chunks live using the
placeholder + delta pattern (``st.empty()`` re-rendered with the accumulated
text on every chunk). The endpoint URL is read from ``ESTIMATOR_API_BASE_URL``
(loaded from the same ``.env`` as the API), so the same UI works against a
local uvicorn or against docker-compose.

The sidebar shows the CAG context the model is using (``GET /api/v1/context``)
and the metrics of the last call (the ``metrics`` SSE event). Each call sends an
``X-Request-ID`` header; the API tags all its logs for that call with it, so the
ID shown in the sidebar finds them with a single grep.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator
from typing import Any

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("ESTIMATOR_API_BASE_URL", "http://localhost:8000").rstrip("/")
STREAM_ENDPOINT = f"{API_BASE_URL}/api/v1/estimate/stream"
CONTEXT_ENDPOINT = f"{API_BASE_URL}/api/v1/context"

st.set_page_config(page_title="Software Estimator", page_icon="📊")
st.title("Software Estimator")
st.caption(
    "Paste a meeting transcription. The answer streams token by token from the "
    "FastAPI service over Server-Sent Events."
)


def stream_estimation(
    transcription: str, metrics: dict[str, Any], request_id: str
) -> Iterator[str]:
    """POST to the SSE endpoint and yield text chunks as they arrive.

    Per the SSE spec, a single message with internal newlines is serialised as
    multiple ``data:`` lines, and the client must join them with ``\\n`` to
    reconstruct the original payload. A blank line terminates the message.

    The ``metrics`` event (sent once, before ``done``) is written into the
    ``metrics`` dict passed by the caller.
    """
    payload = {"transcription": transcription}
    with httpx.stream(
        "POST",
        STREAM_ENDPOINT,
        json=payload,
        timeout=httpx.Timeout(120.0, connect=10.0),
        headers={"Accept": "text/event-stream", "X-Request-ID": request_id},
    ) as response:
        if response.is_error:
            # Streaming responses are not read automatically; read the body so
            # the error handler can inspect the validation details.
            response.read()
        response.raise_for_status()
        current_event = "token"
        data_lines: list[str] = []
        for raw_line in response.iter_lines():
            if raw_line == "":
                if data_lines:
                    payload_text = "\n".join(data_lines)
                    data_lines = []
                    if current_event == "token":
                        yield payload_text
                    elif current_event == "metrics":
                        metrics.update(json.loads(payload_text))
                    elif current_event == "error":
                        yield f"\n\n[error] {payload_text}"
                    elif current_event == "done":
                        return
                current_event = "token"
                continue
            if raw_line.startswith("event:"):
                current_event = raw_line[6:].strip()
            elif raw_line.startswith("data:"):
                # The SSE spec defines exactly one space after `data:` as
                # framing, not payload — preserve any further whitespace.
                data_lines.append(
                    raw_line[6:] if raw_line.startswith("data: ") else raw_line[5:]
                )


def describe_http_error(response: httpx.Response, sent_chars: int) -> str:
    """Turn an HTTP error from the API into a message the user can act on."""
    if response.status_code == 422:
        try:
            errors = response.json().get("detail", [])
        except ValueError:
            errors = []
        for err in errors if isinstance(errors, list) else []:
            if err.get("type") == "string_too_short" and "transcription" in err.get("loc", []):
                min_length = err.get("ctx", {}).get("min_length", 50)
                return (
                    f"The transcription is too short: it needs at least {min_length} "
                    f"characters and yours has {sent_chars}. Each message is estimated "
                    "on its own, so paste the full meeting transcription."
                )
        return f"The estimator rejected the request (HTTP 422): {errors}"
    return f"The estimator returned HTTP {response.status_code}: {response.text[:300]}"


@st.cache_data(ttl=60, show_spinner=False)
def fetch_cag_context() -> dict[str, Any]:
    """Fetch the active system prompt and CAG examples. Raises if the API is down
    (exceptions are not cached, so the next rerun retries)."""
    response = httpx.get(CONTEXT_ENDPOINT, timeout=10.0)
    response.raise_for_status()
    return response.json()


def format_tokens(value: int | None) -> str:
    return f"{value:,}" if value else "n/a"


def format_latency(ms: int | None) -> str:
    if ms is None:
        return "n/a"
    return f"{ms / 1000:.1f} s" if ms >= 1000 else f"{ms} ms"


if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_metrics" not in st.session_state:
    st.session_state.last_metrics = None
if "last_request_id" not in st.session_state:
    st.session_state.last_request_id = None

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Paste your meeting transcription here..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    st.session_state.last_metrics = None
    request_id = uuid.uuid4().hex
    st.session_state.last_request_id = request_id
    call_metrics: dict[str, Any] = {}
    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_response = ""
        try:
            for chunk in stream_estimation(prompt, call_metrics, request_id):
                full_response += chunk
                placeholder.markdown(full_response + "▍")
            placeholder.markdown(full_response)
            st.session_state.last_metrics = call_metrics or None
        except httpx.HTTPStatusError as exc:
            full_response = describe_http_error(exc.response, sent_chars=len(prompt))
            full_response += f" (request ID: `{request_id}`)"
            placeholder.error(full_response)
        except httpx.HTTPError as exc:
            full_response = f"Could not reach the estimator at `{STREAM_ENDPOINT}`: {exc}"
            placeholder.error(full_response)
        response = full_response

    st.session_state.messages.append({"role": "assistant", "content": response})


with st.sidebar:
    st.header("Last call")
    metrics = st.session_state.last_metrics
    if metrics:
        st.markdown(f"**Model:** `{metrics.get('model', 'n/a')}`")
        col_in, col_out = st.columns(2)
        col_in.metric("Input tokens", format_tokens(metrics.get("input_tokens")))
        col_out.metric("Output tokens", format_tokens(metrics.get("output_tokens")))
        st.metric("Response time", format_latency(metrics.get("latency_ms")))
        if metrics.get("cache_hit"):
            st.caption(
                "Served from the Redis cache: no tokens were spent on this call. "
                "Token counts are from the original call."
            )
    else:
        st.caption("Send a transcription to see the model, tokens and response time.")
    if st.session_state.last_request_id:
        st.caption("Request ID (all API logs for this call carry it):")
        st.code(st.session_state.last_request_id, language="text")

    st.header("CAG context")
    try:
        context = fetch_cag_context()
    except httpx.HTTPError as exc:
        st.warning(f"Could not load the context from `{CONTEXT_ENDPOINT}`: {exc}")
    else:
        with st.expander("Active system prompt"):
            st.code(context["system_prompt"], language="markdown", wrap_lines=True, height=400)
        examples = context["examples"]
        st.caption(
            f"{len(examples)} reference estimations injected into the prompt "
            f"({context['example_format']} format):"
        )
        for example in examples:
            with st.expander(example["title"]):
                st.caption(example["meeting_summary"])
                st.markdown(
                    f"**{example['total_hours']} h · {example['total_cost']:,} EUR · "
                    f"{example['duration_weeks']} weeks**"
                )
                st.markdown(example["estimation_markdown"])

    st.header("Service")
    st.code(STREAM_ENDPOINT, language="text")
    primary = os.getenv("PRIMARY_MODEL", "gpt-4o-mini")
    fallback = os.getenv("FALLBACK_MODEL", "claude-haiku-4-5-20251001")
    st.markdown(f"**Primary model:** `{primary}`")
    st.markdown(f"**Fallback model:** `{fallback}`")
    st.markdown(f"**Cache TTL:** `{os.getenv('CACHE_TTL', '86400')}s`")
    if st.button("Clear chat history"):
        st.session_state.messages = []
        st.session_state.last_metrics = None
        st.session_state.last_request_id = None
        st.rerun()
