"""Request-ID traceability and LOG_LEVEL filtering."""

import re
from collections.abc import Generator

import pytest
import structlog
from fastapi.testclient import TestClient

from app.config import get_settings
from app.dependencies import get_llm_wrapper
from app.main import app, configure_logging
from app.middleware import REQUEST_ID_HEADER


def test_request_id_is_generated_when_missing(client: TestClient) -> None:
    response = client.get("/health")
    assert re.fullmatch(r"[0-9a-f]{32}", response.headers[REQUEST_ID_HEADER])


def test_request_id_is_echoed_when_safe(client: TestClient) -> None:
    response = client.get("/health", headers={REQUEST_ID_HEADER: "streamlit-abc.123_X"})
    assert response.headers[REQUEST_ID_HEADER] == "streamlit-abc.123_X"


@pytest.mark.parametrize("unsafe", ["has spaces", "semi;colon", "x" * 65, "{json}"])
def test_unsafe_request_id_is_replaced(client: TestClient, unsafe: str) -> None:
    response = client.get("/health", headers={REQUEST_ID_HEADER: unsafe})
    assert response.headers[REQUEST_ID_HEADER] != unsafe
    assert re.fullmatch(r"[0-9a-f]{32}", response.headers[REQUEST_ID_HEADER])


class _ContextRecordingWrapper:
    """Records the structlog context visible where the real wrapper would log.

    The generator body runs in a worker thread (the router drives it with
    asyncio.to_thread), so this proves the request_id reaches the wrapper's
    and cache's log events, not just the endpoint's.
    """

    def __init__(self) -> None:
        self.seen: list[dict] = []

    def complete_stream(self, **_: object) -> Generator[str, None, None]:
        self.seen.append(structlog.contextvars.get_contextvars())
        yield "ok"


def test_stream_wrapper_logs_carry_the_request_id() -> None:
    stub = _ContextRecordingWrapper()
    app.dependency_overrides[get_llm_wrapper] = lambda: stub
    try:
        with TestClient(app) as client:
            with client.stream(
                "POST",
                "/api/v1/estimate/stream",
                json={"transcription": "x" * 60},
                headers={REQUEST_ID_HEADER: "trace-me-123"},
            ) as response:
                b"".join(response.iter_bytes())
                assert response.headers[REQUEST_ID_HEADER] == "trace-me-123"
    finally:
        app.dependency_overrides.pop(get_llm_wrapper, None)

    assert stub.seen == [
        {"request_id": "trace-me-123", "method": "POST", "path": "/api/v1/estimate/stream"}
    ]


def test_log_level_drops_events_below_threshold(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LOG_LEVEL", "WARNING")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    get_settings.cache_clear()
    try:
        configure_logging()
        log = structlog.get_logger()
        log.info("info_event_should_be_dropped")
        log.warning("warning_event_should_appear")
        out = capsys.readouterr().out
    finally:
        get_settings.cache_clear()
        structlog.reset_defaults()

    assert "warning_event_should_appear" in out
    assert "info_event_should_be_dropped" not in out
