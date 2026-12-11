"""Request and response models for the estimation API.

Session 4 contract: a typed, form-style request (a description plus three
categorical knobs) mapped to a free-text response. The output stays opaque on
purpose; structured output and validation come in later sessions.
"""

from enum import Enum

from pydantic import BaseModel, Field


class ProjectType(str, Enum):
    MOBILE_APP = "mobile_app"
    WEB_SAAS = "web_saas"
    INTERNAL_TOOL = "internal_tool"
    DATA_PIPELINE = "data_pipeline"


class DetailLevel(str, Enum):
    SUMMARY = "summary"
    MEDIUM = "medium"
    DETAILED = "detailed"


class OutputFormat(str, Enum):
    PHASES_TABLE = "phases_table"
    LINE_ITEMS = "line_items"
    NARRATIVE = "narrative"


MAX_REFERENCE_PROJECTS = 5


class ReferenceProject(BaseModel):
    """A similar past project, used as calibration context for the estimation.

    Only ``name`` and ``description`` are required; the actuals are optional so a
    project can be referenced even when its final numbers are not known.
    """

    name: str = Field(min_length=1, max_length=120, description="Short project name.")
    description: str = Field(
        min_length=10,
        max_length=2000,
        description="What was built: scope, key features, constraints.",
    )
    project_type: ProjectType | None = Field(
        default=None, description="Category of the past project, if known."
    )
    total_hours: int | None = Field(default=None, gt=0, description="Actual hours spent.")
    total_cost_eur: float | None = Field(default=None, gt=0, description="Actual cost in EUR.")
    duration_weeks: int | None = Field(default=None, gt=0, description="Actual duration.")


class EstimationRequest(BaseModel):
    """Typed payload sent by the Streamlit form or the Rails backend."""

    description: str = Field(
        min_length=20,
        # 80000 (not 2000) so long meeting transcriptions uploaded from Rails fit;
        # estimator-web validates the same 20..80000 range.
        max_length=80000,
        description="Free-text description or transcription of the project to estimate.",
    )
    project_type: ProjectType = Field(description="Coarse-grained project category.")
    detail_level: DetailLevel = Field(description="How deep the estimation should go.")
    output_format: OutputFormat = Field(description="Shape of the rendered estimation.")
    reference_projects: list[ReferenceProject] | None = Field(
        default=None,
        max_length=MAX_REFERENCE_PROJECTS,
        description="Optional similar past projects to calibrate the estimation against.",
    )


class EstimationResponse(BaseModel):
    """Estimation rendered as free text, plus the prompt version that produced it."""

    text: str = Field(description="Estimation rendered by the LLM as free text.")
    prompt_version: str = Field(description="Identifier of the prompt template used.")
