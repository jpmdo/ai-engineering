import json
from collections.abc import Generator

from fastapi.testclient import TestClient

from app.context.examples import CANONICAL_EXAMPLES
from app.dependencies import get_llm_wrapper
from app.main import app


class _StubWrapper:
    """Minimal stand-in for LLMWrapper that yields canned chunks and returns
    ``metrics`` when exhausted, like the real ``complete_stream``."""

    def __init__(self, chunks: list[str], metrics: dict | None = None) -> None:
        self._chunks = chunks
        self._metrics = metrics
        self.calls: list[dict] = []

    def complete_stream(
        self,
        *,
        system_prompt: str,
        user_message: str,
        model_override: str | None,
        max_tokens: int,
    ) -> Generator[str, None, dict | None]:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_message": user_message,
                "model_override": model_override,
                "max_tokens": max_tokens,
            }
        )
        for chunk in self._chunks:
            yield chunk
        return self._metrics


def _parse_sse(body: str) -> list[tuple[str, str]]:
    """Split an SSE body into (event, data) pairs, joining multi-line data."""
    events: list[tuple[str, str]] = []
    for block in body.replace("\r\n", "\n").split("\n\n"):
        event, data = "message", []
        for line in block.split("\n"):
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data.append(line[6:] if line.startswith("data: ") else line[5:])
        if data:
            events.append((event, "\n".join(data)))
    return events


def test_stream_endpoint_emits_token_and_done_events() -> None:
    stub = _StubWrapper(chunks=["Hello ", "from ", "the ", "estimator."])
    app.dependency_overrides[get_llm_wrapper] = lambda: stub
    try:
        with TestClient(app) as client:
            with client.stream(
                "POST",
                "/api/v1/estimate/stream",
                json={"transcription": "x" * 60},
            ) as response:
                assert response.status_code == 200
                body = b"".join(response.iter_bytes()).decode()
        # The response is one or more SSE messages separated by blank lines.
        assert "event: token" in body
        assert "data: Hello" in body
        assert "data: estimator." in body
        assert "event: done" in body
        assert len(stub.calls) == 1
        assert stub.calls[0]["user_message"] == "x" * 60
    finally:
        app.dependency_overrides.pop(get_llm_wrapper, None)


def test_stream_endpoint_serialises_multiline_chunk_as_multiple_data_lines() -> None:
    """A chunk with internal newlines must be split into one ``data:`` line per
    physical line, with the message terminated by a blank line. Clients must
    join those data lines with ``\\n`` to recover the original payload — that
    is the contract this test pins down on the server side.
    """
    multiline_chunk = "## Project summary\n\nThis is the body."
    stub = _StubWrapper(chunks=[multiline_chunk])
    app.dependency_overrides[get_llm_wrapper] = lambda: stub
    try:
        with TestClient(app) as client:
            with client.stream(
                "POST",
                "/api/v1/estimate/stream",
                json={"transcription": "x" * 60},
            ) as response:
                assert response.status_code == 200
                body = b"".join(response.iter_bytes()).decode()
        assert "data: ## Project summary" in body
        assert "data: This is the body." in body
        assert "event: token" in body
        assert "event: done" in body
    finally:
        app.dependency_overrides.pop(get_llm_wrapper, None)


def test_stream_endpoint_rejects_short_transcription() -> None:
    stub = _StubWrapper(chunks=["irrelevant"])
    app.dependency_overrides[get_llm_wrapper] = lambda: stub
    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/estimate/stream",
                json={"transcription": "too short"},
            )
        assert response.status_code == 422
    finally:
        app.dependency_overrides.pop(get_llm_wrapper, None)


def test_stream_endpoint_emits_metrics_event_before_done() -> None:
    metrics = {
        "model": "gpt-4o-mini",
        "provider": "openai",
        "input_tokens": 1200,
        "output_tokens": 300,
        "latency_ms": 2500,
        "cache_hit": False,
    }
    stub = _StubWrapper(chunks=["Hello"], metrics=metrics)
    app.dependency_overrides[get_llm_wrapper] = lambda: stub
    try:
        with TestClient(app) as client:
            with client.stream(
                "POST",
                "/api/v1/estimate/stream",
                json={"transcription": "x" * 60},
            ) as response:
                body = b"".join(response.iter_bytes()).decode()
        events = _parse_sse(body)
        names = [name for name, _ in events]
        assert names == ["token", "metrics", "done"]
        assert json.loads(events[1][1]) == metrics
    finally:
        app.dependency_overrides.pop(get_llm_wrapper, None)


def test_stream_endpoint_omits_metrics_event_when_wrapper_returns_none() -> None:
    stub = _StubWrapper(chunks=["Hello"], metrics=None)
    app.dependency_overrides[get_llm_wrapper] = lambda: stub
    try:
        with TestClient(app) as client:
            with client.stream(
                "POST",
                "/api/v1/estimate/stream",
                json={"transcription": "x" * 60},
            ) as response:
                body = b"".join(response.iter_bytes()).decode()
        assert [name for name, _ in _parse_sse(body)] == ["token", "done"]
    finally:
        app.dependency_overrides.pop(get_llm_wrapper, None)


def test_context_endpoint_matches_prompt_sent_by_stream_endpoint() -> None:
    """The sidebar must show exactly the prompt the LLM receives."""
    stub = _StubWrapper(chunks=["ok"])
    app.dependency_overrides[get_llm_wrapper] = lambda: stub
    try:
        with TestClient(app) as client:
            context = client.get("/api/v1/context")
            with client.stream(
                "POST",
                "/api/v1/estimate/stream",
                json={"transcription": "x" * 60},
            ) as response:
                b"".join(response.iter_bytes())
        assert context.status_code == 200
        data = context.json()
        assert data["system_prompt"] == stub.calls[0]["system_prompt"]
        assert data["example_format"] == "markdown"
        titles = [ex["title"] for ex in data["examples"]]
        assert titles == [ex.title for ex in CANONICAL_EXAMPLES[: len(titles)]]
        assert len(titles) == 3
        for ex in data["examples"]:
            assert ex["estimation_markdown"] in data["system_prompt"]
    finally:
        app.dependency_overrides.pop(get_llm_wrapper, None)
