"""Streamlit form for the estimator.

Streamlit acts as an HTTP client of the FastAPI service: the form produces a
typed ``EstimationRequest`` (the same Pydantic model the service uses), POSTs it
to ``/api/v1/estimate`` and renders the free-text answer. The endpoint URL is
read from ``ESTIMATOR_API_BASE_URL`` (loaded from the same ``.env`` as the API),
so the same UI works against a local uvicorn or against docker-compose.
"""

from __future__ import annotations

import os

import httpx
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from pydantic import ValidationError

from app.prompts import DEFAULT_PROMPT_VERSION, available_versions
from app.schemas.estimation import (
    MAX_REFERENCE_PROJECTS,
    DetailLevel,
    EstimationRequest,
    EstimationResponse,
    OutputFormat,
    ProjectType,
)

load_dotenv()

API_BASE_URL = os.getenv("ESTIMATOR_API_BASE_URL", "http://localhost:8000")
ESTIMATE_ENDPOINT = f"{API_BASE_URL.rstrip('/')}/api/v1/estimate"

REFERENCE_COLUMNS = [
    "name",
    "description",
    "project_type",
    "total_hours",
    "total_cost_eur",
    "duration_weeks",
]

st.set_page_config(page_title="Software Estimator", page_icon="📊")
st.title("Software Estimator")
st.caption(
    "Fill in the form below to estimate a software project. "
    "The service produces a free-text estimation following the chosen format."
)


with st.form("estimation_form", clear_on_submit=False):
    description = st.text_area(
        "Project description",
        height=200,
        placeholder="Describe the project: goals, key features, constraints…",
        help="Between 20 and 80000 characters.",
    )
    project_type: ProjectType = st.selectbox(
        "Project type",
        options=list(ProjectType),
        index=1,
        format_func=lambda e: e.value,
    )
    detail_level: DetailLevel = st.radio(
        "Detail level",
        options=list(DetailLevel),
        index=1,
        horizontal=True,
        format_func=lambda e: e.value,
    )
    output_format: OutputFormat = st.selectbox(
        "Output format",
        options=list(OutputFormat),
        index=0,
        format_func=lambda e: e.value,
    )
    versions = available_versions()
    prompt_version: str = st.selectbox(
        "Prompt version",
        options=versions,
        index=versions.index(DEFAULT_PROMPT_VERSION),
        help="Template folder under app/prompts/estimation/. "
        "v1: senior estimator tone · v2: plain-language tone for non-technical founders.",
    )
    with st.expander("Reference projects (optional)"):
        st.caption(
            f"Up to {MAX_REFERENCE_PROJECTS} similar past projects to calibrate the "
            "estimation. Name and description are required; actuals are optional. "
            "Empty rows are ignored."
        )
        reference_table: pd.DataFrame = st.data_editor(
            pd.DataFrame(columns=REFERENCE_COLUMNS).astype(
                {
                    "name": "string",
                    "description": "string",
                    "project_type": "string",
                    "total_hours": "Int64",
                    "total_cost_eur": "Float64",
                    "duration_weeks": "Int64",
                }
            ),
            num_rows="dynamic",
            width="stretch",
            hide_index=True,
            column_config={
                "name": st.column_config.TextColumn("Name", max_chars=120),
                "description": st.column_config.TextColumn(
                    "Description", max_chars=2000, width="large"
                ),
                "project_type": st.column_config.SelectboxColumn(
                    "Type", options=[t.value for t in ProjectType]
                ),
                "total_hours": st.column_config.NumberColumn("Hours", min_value=1, step=1),
                "total_cost_eur": st.column_config.NumberColumn(
                    "Cost (EUR)", min_value=1, format="%.0f"
                ),
                "duration_weeks": st.column_config.NumberColumn("Weeks", min_value=1, step=1),
            },
            key="reference_projects",
        )
    submitted = st.form_submit_button("Generate estimation", type="primary")


def _reference_rows(table: pd.DataFrame) -> list[dict] | None:
    """Turn the editor table into plain dicts: blanks become None, empty rows are dropped."""
    rows = []
    for record in table.to_dict("records"):
        row = {
            key: (
                None if pd.isna(value) or (isinstance(value, str) and not value.strip()) else value
            )
            for key, value in record.items()
        }
        if any(value is not None for value in row.values()):
            rows.append(row)
    return rows or None


def _field_label(loc: tuple) -> str:
    """Readable field path: ('reference_projects', 1, 'name') -> 'Reference project 2 → name'."""
    if loc and loc[0] == "reference_projects":
        if len(loc) >= 2 and isinstance(loc[1], int):
            rest = " → ".join(str(part) for part in loc[2:])
            return f"Reference project {loc[1] + 1}" + (f" → {rest}" if rest else "")
        return "Reference projects"
    return ".".join(str(part) for part in loc)


def _build_request() -> EstimationRequest | None:
    """Validate the form with the same Pydantic model the service uses."""
    try:
        return EstimationRequest(
            description=description.strip(),
            project_type=project_type,
            detail_level=detail_level,
            output_format=output_format,
            reference_projects=_reference_rows(reference_table),
        )
    except ValidationError as exc:
        for err in exc.errors():
            st.error(f"**{_field_label(err['loc'])}**: {err['msg']}")
        return None


def _call_service(request: EstimationRequest, version: str) -> EstimationResponse | None:
    """POST the typed request and parse the reply into ``EstimationResponse``."""
    try:
        response = httpx.post(
            ESTIMATE_ENDPOINT,
            json=request.model_dump(mode="json"),
            params={"prompt_version": version},
            timeout=httpx.Timeout(120.0, connect=10.0),
        )
        response.raise_for_status()
        return EstimationResponse.model_validate(response.json())
    except httpx.HTTPStatusError as exc:
        st.error(f"Service returned {exc.response.status_code}: {exc.response.text}")
    except httpx.HTTPError as exc:
        st.error(f"Could not reach the estimator at `{ESTIMATE_ENDPOINT}`: {exc}")
    except ValidationError as exc:
        st.error(f"Service response does not match `EstimationResponse`: {exc}")
    return None


if submitted and (estimation_request := _build_request()) is not None:
    with st.spinner("Calling the estimator service…"):
        result = _call_service(estimation_request, prompt_version)
    if result is not None:
        st.markdown(f"**Prompt version:** `{result.prompt_version}`")
        st.markdown(result.text)


with st.sidebar:
    st.header("Service")
    st.code(ESTIMATE_ENDPOINT, language="text")
    primary = os.getenv("PRIMARY_MODEL", "gpt-4o-mini")
    fallback = os.getenv("FALLBACK_MODEL", "claude-haiku-4-5-20251001")
    st.markdown(f"**Primary model:** `{primary}`")
    st.markdown(f"**Fallback model:** `{fallback}`")
    st.markdown(f"**Cache TTL:** `{os.getenv('CACHE_TTL', '86400')}s`")
