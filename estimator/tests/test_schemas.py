"""Validation tests for the Session 4 EstimationRequest contract."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.schemas.estimation import (
    MAX_REFERENCE_PROJECTS,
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
    """What the Streamlit client sends over the wire: JSON with enum values (and
    ``reference_projects: null`` when none are given — the service accepts it)."""
    dumped = EstimationRequest(**VALID_PAYLOAD).model_dump(mode="json")
    assert dumped == {**VALID_PAYLOAD, "reference_projects": None}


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


def test_reference_projects_default_to_none() -> None:
    assert EstimationRequest(**VALID_PAYLOAD).reference_projects is None


def test_reference_projects_accept_partial_actuals() -> None:
    payload = {
        **VALID_PAYLOAD,
        "reference_projects": [
            {"name": "Lettings portal", "description": "Tenant applications with uploads."},
            {
                "name": "Agency CRM",
                "description": "Contacts and deals pipeline.",
                "project_type": "web_saas",
                "total_hours": 420,
                "total_cost_eur": 26250,
                "duration_weeks": 10,
            },
        ],
    }
    request = EstimationRequest(**payload)
    assert len(request.reference_projects) == 2
    assert request.reference_projects[0].total_hours is None
    assert request.reference_projects[1].project_type is ProjectType.WEB_SAAS


def test_too_many_reference_projects_fails() -> None:
    ref = {"name": "Past project", "description": "Something similar we built."}
    payload = {**VALID_PAYLOAD, "reference_projects": [ref] * (MAX_REFERENCE_PROJECTS + 1)}
    with pytest.raises(ValidationError) as exc_info:
        EstimationRequest(**payload)
    assert any(err["loc"] == ("reference_projects",) for err in exc_info.value.errors())


@pytest.mark.parametrize(
    "bad_ref",
    [
        {"description": "Missing the name field entirely."},
        {"name": "Short", "description": "too short"},
        {"name": "Negative", "description": "Hours must be positive.", "total_hours": -5},
        {"name": "Bad type", "description": "Unknown project type.", "project_type": "x"},
    ],
)
def test_invalid_reference_project_fails(bad_ref: dict) -> None:
    payload = {**VALID_PAYLOAD, "reference_projects": [bad_ref]}
    with pytest.raises(ValidationError) as exc_info:
        EstimationRequest(**payload)
    assert any(err["loc"][0] == "reference_projects" for err in exc_info.value.errors())
