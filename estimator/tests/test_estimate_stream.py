"""Tests for POST /api/v1/estimate/stream (Server-Sent Events).

The response is parsed exactly like the Rails client does
(``estimator-web/app/javascript/controllers/form_loading_controller.js``): split
frames on a blank line ("\\n\\n"), read ``event:`` / ``data:`` lines and JSON-parse
the data. If these tests pass, the Rails UI can render the stream.
"""

from __future__ import annotations

import json
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.dependencies import get_llm_wrapper
from app.main import app

VALID_PAYLOAD = {
    "description": "A small B2B SaaS to manage employee equipment loans across teams.",
    "project_type": "web_saas",
    "detail_level": "medium",
    "output_format": "phases_table",
}


class StubWrapper:
    """Stand-in for LLMWrapper whose ``complete_stream`` yields canned chunks."""

    def __init__(self, chunks: list[str], fail_after: int | None = None) -> None:
        self.chunks = chunks
        self.fail_after = fail_after
        self.calls: list[dict] = []

    def complete_stream(self, **kwargs) -> Iterator[str]:
        self.calls.append(kwargs)
        for i, chunk in enumerate(self.chunks):
            if self.fail_after is not None and i == self.fail_after:
                raise RuntimeError("provider dropped the connection")
            yield chunk


@pytest.fixture
def stub() -> StubWrapper:
    wrapper = StubWrapper(chunks=["Hello ", "from\nthe ", "estimator."])
    app.dependency_overrides[get_llm_wrapper] = lambda: wrapper
    yield wrapper
    app.dependency_overrides.pop(get_llm_wrapper, None)


def _post_stream(payload: dict) -> tuple[int, str]:
    with TestClient(app) as client:
        with client.stream("POST", "/api/v1/estimate/stream", json=payload) as response:
            return response.status_code, b"".join(response.iter_bytes()).decode()


def _parse_like_rails(body: str) -> list[tuple[str, dict]]:
    """Mirror of form_loading_controller.js#handleFrame."""
    events = []
    for frame in body.split("\n\n"):
        if not frame.strip():
            continue
        event_type, data_raw = "message", ""
        for line in frame.split("\n"):
            if line.startswith("event: "):
                event_type = line[7:].strip()
            elif line.startswith("data: "):
                data_raw += line[6:]
        if event_type == "message":  # keep-alive pings / comments
            continue
        events.append((event_type, json.loads(data_raw or "{}")))
    return events


def test_stream_emits_rails_event_sequence(stub: StubWrapper) -> None:
    status, body = _post_stream(VALID_PAYLOAD)
    assert status == 200
    assert "\r" not in body, "frames must be separated by \\n\\n for the Rails client"
    assert _parse_like_rails(body) == [
        ("status", {"phase": "preparing", "prompt_version": "v1"}),
        ("status", {"phase": "calling_llm"}),
        ("token", {"chunk": "Hello "}),
        ("token", {"chunk": "from\nthe "}),  # newlines inside a chunk survive
        ("token", {"chunk": "estimator."}),
        ("complete", {"prompt_version": "v1"}),
    ]


def test_stream_passes_separate_system_and_user_messages(stub: StubWrapper) -> None:
    _post_stream(VALID_PAYLOAD)
    assert len(stub.calls) == 1
    call = stub.calls[0]
    assert VALID_PAYLOAD["description"] in call["user_message"]
    assert VALID_PAYLOAD["description"] not in call["system_prompt"]
    assert "senior project estimator" in call["system_prompt"].lower()


def test_stream_failure_emits_error_event_instead_of_complete(stub: StubWrapper) -> None:
    stub.fail_after = 1
    status, body = _post_stream(VALID_PAYLOAD)
    assert status == 200  # headers were already sent when the LLM failed
    events = _parse_like_rails(body)
    assert events[-1] == ("error", {"message": "Upstream LLM call failed"})
    assert ("token", {"chunk": "Hello "}) in events
    assert all(name != "complete" for name, _ in events)


@pytest.mark.parametrize(
    "payload",
    [
        {**VALID_PAYLOAD, "description": "too short"},
        {"transcription": "We need a small CRM with auth, contacts and roles."},
    ],
)
def test_stream_rejects_invalid_payload_with_422(stub: StubWrapper, payload: dict) -> None:
    status, _body = _post_stream(payload)
    assert status == 422
    assert stub.calls == []


def test_stream_prompt_version_v2_is_used_and_reported(stub: StubWrapper) -> None:
    with TestClient(app) as client:
        with client.stream(
            "POST", "/api/v1/estimate/stream?prompt_version=v2", json=VALID_PAYLOAD
        ) as response:
            status, body = response.status_code, b"".join(response.iter_bytes()).decode()
    assert status == 200
    events = _parse_like_rails(body)
    assert events[0] == ("status", {"phase": "preparing", "prompt_version": "v2"})
    assert events[-1] == ("complete", {"prompt_version": "v2"})
    assert "<tone>" in stub.calls[0]["system_prompt"]


def test_stream_unknown_prompt_version_returns_422(stub: StubWrapper) -> None:
    with TestClient(app) as client:
        response = client.post("/api/v1/estimate/stream?prompt_version=v999", json=VALID_PAYLOAD)
    assert response.status_code == 422
    assert stub.calls == []
