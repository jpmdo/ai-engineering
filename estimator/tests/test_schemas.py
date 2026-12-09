"""Validation tests for the Session 4 EstimationRequest contract."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.schemas.estimation import (
    DetailLevel,
    EstimationRequest,
    EstimationResponse,
    OutputFormat,
    ProjectType,
)

VALID_PAYLOAD = {
    "description": "A small B2B SaaS to manage employee equipment loans across teams.",
    "project_type": "web_saas",
    "detail_level": "medium",
    "output_format": "phases_table",
}


def test_valid_request_constructs_with_typed_enums() -> None:
    request = EstimationRequest(**VALID_PAYLOAD)
    assert request.description == VALID_PAYLOAD["description"]
    assert request.project_type is ProjectType.WEB_SAAS
    assert request.detail_level is DetailLevel.MEDIUM
    assert request.output_format is OutputFormat.PHASES_TABLE


def test_request_serialises_enums_as_plain_strings() -> None:
    """What the Streamlit client sends over the wire: JSON with enum values."""
    dumped = EstimationRequest(**VALID_PAYLOAD).model_dump(mode="json")
    assert dumped == VALID_PAYLOAD


@pytest.mark.parametrize("length", [19, 80001])
def test_description_outside_length_bounds_fails(length: int) -> None:
    payload = {**VALID_PAYLOAD, "description": "x" * length}
    with pytest.raises(ValidationError) as exc_info:
        EstimationRequest(**payload)
    assert any(err["loc"] == ("description",) for err in exc_info.value.errors())


@pytest.mark.parametrize("length", [20, 80000])
def test_description_at_length_bounds_passes(length: int) -> None:
    EstimationRequest(**{**VALID_PAYLOAD, "description": "x" * length})


@pytest.mark.parametrize("field", ["project_type", "detail_level", "output_format"])
def test_each_enum_rejects_unknown_values(field: str) -> None:
    payload = {**VALID_PAYLOAD, field: "definitely_not_a_real_value"}
    with pytest.raises(ValidationError) as exc_info:
        EstimationRequest(**payload)
    assert any(err["loc"] == (field,) for err in exc_info.value.errors())


@pytest.mark.parametrize("field", ["description", "project_type", "detail_level", "output_format"])
def test_missing_required_field_fails(field: str) -> None:
    payload = {k: v for k, v in VALID_PAYLOAD.items() if k != field}
    with pytest.raises(ValidationError) as exc_info:
        EstimationRequest(**payload)
    assert any(err["loc"] == (field,) for err in exc_info.value.errors())


def test_response_parses_service_json() -> None:
    response = EstimationResponse.model_validate({"text": "estimation", "prompt_version": "v1"})
    assert response.text == "estimation"
    assert response.prompt_version == "v1"
