"""End-to-end tests for POST /api/v1/estimate.

The LLM is mocked via FastAPI's ``dependency_overrides``: a fake wrapper records
the arguments of every ``complete`` call and returns a canned dict. This isolates
the endpoint from the network while still exercising request validation, prompt
rendering and response shaping.
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.dependencies import get_llm_wrapper
from app.main import app


class FakeWrapper:
    """Records the kwargs of every ``complete`` call and returns a canned dict."""

    def __init__(self, response_text: str = "fake estimation", fail: bool = False) -> None:
        self.response_text = response_text
        self.fail = fail
        self.calls: list[dict[str, Any]] = []

    def complete(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        if self.fail:
            raise RuntimeError("provider exploded: secret-ish details")
        return {
            "estimation": self.response_text,
            "model": "gpt-4o-mini",
            "provider": "openai",
            "finish_reason": "stop",
            "usage": {"input_tokens": 10, "output_tokens": 20, "total_tokens": 30},
            "latency_ms": 1,
            "cost_usd": 0.0,
            "cache_hit": False,
        }


@pytest.fixture
def fake_wrapper() -> FakeWrapper:
    wrapper = FakeWrapper()
    app.dependency_overrides[get_llm_wrapper] = lambda: wrapper
    yield wrapper
    app.dependency_overrides.pop(get_llm_wrapper, None)


VALID_PAYLOAD = {
    "description": "A small B2B SaaS to manage employee equipment loans across teams.",
    "project_type": "web_saas",
    "detail_level": "medium",
    "output_format": "phases_table",
}


def test_valid_payload_returns_text_and_prompt_version(
    client: TestClient, fake_wrapper: FakeWrapper
) -> None:
    response = client.post("/api/v1/estimate", json=VALID_PAYLOAD)
    assert response.status_code == 200
    assert response.json() == {"text": "fake estimation", "prompt_version": "v1"}


def test_endpoint_passes_separate_system_and_user_messages(
    client: TestClient, fake_wrapper: FakeWrapper
) -> None:
    client.post("/api/v1/estimate", json=VALID_PAYLOAD)
    assert len(fake_wrapper.calls) == 1
    call = fake_wrapper.calls[0]
    assert set(call) >= {"system_prompt", "user_message"}
    # The description lands in the user message only, never concatenated into system.
    assert VALID_PAYLOAD["description"] in call["user_message"]
    assert VALID_PAYLOAD["description"] not in call["system_prompt"]
    # The system prompt carries the role and the rules; the user prompt is short.
    assert "senior project estimator" in call["system_prompt"].lower()
    assert len(call["user_message"]) < len(call["system_prompt"])


def test_request_knobs_reach_the_rendered_system_prompt(
    client: TestClient, fake_wrapper: FakeWrapper
) -> None:
    payload = {**VALID_PAYLOAD, "output_format": "narrative", "detail_level": "detailed"}
    client.post("/api/v1/estimate", json=payload)
    system = fake_wrapper.calls[0]["system_prompt"]
    assert "flowing prose" in system
    assert "list assumptions per phase" in system
    assert "phases_table" not in system


@pytest.mark.parametrize(
    ("payload", "field"),
    [
        ({k: v for k, v in VALID_PAYLOAD.items() if k != "project_type"}, "project_type"),
        ({**VALID_PAYLOAD, "project_type": "not_a_real_enum"}, "project_type"),
        ({**VALID_PAYLOAD, "description": "too short"}, "description"),
        # The Session 3 contract is gone.
        ({"transcription": "We need a small CRM with auth, contacts and roles."}, "description"),
    ],
)
def test_invalid_payload_returns_422_without_calling_the_llm(
    client: TestClient, fake_wrapper: FakeWrapper, payload: dict, field: str
) -> None:
    response = client.post("/api/v1/estimate", json=payload)
    assert response.status_code == 422
    assert any(err["loc"][-1] == field for err in response.json()["detail"])
    assert fake_wrapper.calls == []


def test_llm_failure_returns_502_without_leaking_the_error(
    client: TestClient, fake_wrapper: FakeWrapper
) -> None:
    fake_wrapper.fail = True
    response = client.post("/api/v1/estimate", json=VALID_PAYLOAD)
    assert response.status_code == 502
    assert response.json() == {"detail": "Upstream LLM call failed"}


def test_prompt_version_defaults_to_v1(client: TestClient, fake_wrapper: FakeWrapper) -> None:
    response = client.post("/api/v1/estimate", json=VALID_PAYLOAD)
    assert response.json()["prompt_version"] == "v1"
    assert "<tone>" not in fake_wrapper.calls[0]["system_prompt"]


def test_prompt_version_v2_query_param_selects_v2_template(
    client: TestClient, fake_wrapper: FakeWrapper
) -> None:
    response = client.post("/api/v1/estimate?prompt_version=v2", json=VALID_PAYLOAD)
    assert response.status_code == 200
    assert response.json()["prompt_version"] == "v2"
    assert "<tone>" in fake_wrapper.calls[0]["system_prompt"]


def test_unknown_prompt_version_returns_422_listing_available_versions(
    client: TestClient, fake_wrapper: FakeWrapper
) -> None:
    response = client.post("/api/v1/estimate?prompt_version=v999", json=VALID_PAYLOAD)
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "v999" in detail and "v1" in detail and "v2" in detail
    assert fake_wrapper.calls == []


@pytest.mark.parametrize("bad", ["../v1", "latest", "V1", "v1/../v2", ""])
def test_malformed_prompt_version_returns_422(
    client: TestClient, fake_wrapper: FakeWrapper, bad: str
) -> None:
    response = client.post("/api/v1/estimate", params={"prompt_version": bad}, json=VALID_PAYLOAD)
    assert response.status_code == 422
    assert fake_wrapper.calls == []


def test_reference_projects_reach_the_user_message(
    client: TestClient, fake_wrapper: FakeWrapper
) -> None:
    payload = {
        **VALID_PAYLOAD,
        "reference_projects": [
            {"name": "REF-GAMMA asset tool", "description": "Asset library with approvals."}
        ],
    }
    response = client.post("/api/v1/estimate", json=payload)
    assert response.status_code == 200
    assert "REF-GAMMA asset tool" in fake_wrapper.calls[0]["user_message"]
    assert "REF-GAMMA" not in fake_wrapper.calls[0]["system_prompt"]


def test_too_many_reference_projects_returns_422(
    client: TestClient, fake_wrapper: FakeWrapper
) -> None:
    ref = {"name": "Past project", "description": "Something similar we built."}
    response = client.post(
        "/api/v1/estimate", json={**VALID_PAYLOAD, "reference_projects": [ref] * 6}
    )
    assert response.status_code == 422
    assert fake_wrapper.calls == []
