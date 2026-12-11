"""Tests for the request-ID middleware.

They check the header contract (generate / reuse / reject) and, more importantly,
that the id actually reaches log events emitted deep in the request: the prompt
loader runs in FastAPI's threadpool, and the stream endpoint pulls LLM chunks in
a worker thread — both places where contextvars are easy to lose.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

import pytest
import structlog
from fastapi.testclient import TestClient
from structlog.testing import capture_logs

from app.dependencies import get_llm_wrapper
from app.main import app

PAYLOAD = {
    "description": "A small B2B SaaS to manage employee equipment loans across teams.",
    "project_type": "web_saas",
    "detail_level": "medium",
    "output_format": "phases_table",
}
UUID_HEX = re.compile(r"[0-9a-f]{32}")


class FakeWrapper:
    def complete(self, **kwargs: Any) -> dict[str, Any]:
        structlog.get_logger().info("fake_llm_call")
        return {"estimation": "fake estimation"}

    def complete_stream(self, **kwargs: Any) -> Iterator[str]:
        structlog.get_logger().info("fake_stream_chunk")  # runs in a worker thread
        yield "chunk"


@pytest.fixture
def fake_wrapper() -> FakeWrapper:
    wrapper = FakeWrapper()
    app.dependency_overrides[get_llm_wrapper] = lambda: wrapper
    yield wrapper
    app.dependency_overrides.pop(get_llm_wrapper, None)


def _merge_contextvars(logger: Any, method_name: str, event_dict: dict) -> dict:
    """capture_logs replaces the processor chain; re-add contextvars merging."""
    return structlog.contextvars.merge_contextvars(logger, method_name, event_dict)


def test_generates_request_id_when_absent(client: TestClient) -> None:
    assert UUID_HEX.fullmatch(client.get("/health").headers["x-request-id"])


def test_each_request_gets_a_different_id(client: TestClient) -> None:
    assert (
        client.get("/health").headers["x-request-id"]
        != client.get("/health").headers["x-request-id"]
    )


def test_reuses_well_formed_incoming_request_id(client: TestClient) -> None:
    response = client.get("/health", headers={"X-Request-ID": "rails-abc_123.4"})
    assert response.headers["x-request-id"] == "rails-abc_123.4"


@pytest.mark.parametrize("bad", ["has space", "a" * 129, 'quote"inject', "semi;colon"])
def test_replaces_malformed_incoming_request_id(client: TestClient, bad: str) -> None:
    response = client.get("/health", headers={"X-Request-ID": bad})
    assert UUID_HEX.fullmatch(response.headers["x-request-id"])


def test_request_id_header_present_on_validation_errors(
    client: TestClient, fake_wrapper: FakeWrapper
) -> None:
    response = client.post("/api/v1/estimate", json={"description": "short"})
    assert response.status_code == 422
    assert "x-request-id" in response.headers


def test_request_id_reaches_logs_of_blocking_endpoint(
    client: TestClient, fake_wrapper: FakeWrapper
) -> None:
    with capture_logs(processors=[_merge_contextvars]) as logs:
        response = client.post(
            "/api/v1/estimate", json=PAYLOAD, headers={"X-Request-ID": "trace-blocking-1"}
        )
    assert response.status_code == 200
    events = {e["event"]: e for e in logs}
    for name in ("prompt_rendered", "estimation_request_received", "fake_llm_call"):
        assert events[name]["request_id"] == "trace-blocking-1", name


def test_request_id_reaches_logs_inside_streaming_body(fake_wrapper: FakeWrapper) -> None:
    with capture_logs(processors=[_merge_contextvars]) as logs:
        with TestClient(app) as client:
            with client.stream(
                "POST",
                "/api/v1/estimate/stream",
                json=PAYLOAD,
                headers={"X-Request-ID": "trace-stream-1"},
            ) as response:
                b"".join(response.iter_bytes())
                header = response.headers["x-request-id"]
    assert header == "trace-stream-1"
    events = {e["event"]: e for e in logs}
    assert events["prompt_rendered"]["request_id"] == "trace-stream-1"
    assert events["fake_stream_chunk"]["request_id"] == "trace-stream-1"


def test_request_id_does_not_leak_between_requests(
    client: TestClient, fake_wrapper: FakeWrapper
) -> None:
    client.post("/api/v1/estimate", json=PAYLOAD, headers={"X-Request-ID": "first-request"})
    with capture_logs(processors=[_merge_contextvars]) as logs:
        client.post("/api/v1/estimate", json=PAYLOAD)
    ids = {e.get("request_id") for e in logs}
    assert "first-request" not in ids
    assert len(ids) == 1 and None not in ids
