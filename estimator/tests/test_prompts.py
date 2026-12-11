"""Tests for the estimation prompt templates (not for the model).

They render the Jinja2 templates through the real loader and check the contract
of the output: user data lands in the right block, and the conditional sections
only appear for the enum value that requests them. No LLM, no network.
"""

from __future__ import annotations

import pytest
from jinja2 import StrictUndefined, TemplateNotFound, UndefinedError

from app.prompts.loader import _env, render_estimation_prompt
from app.schemas.estimation import (
    DetailLevel,
    EstimationRequest,
    OutputFormat,
    ProjectType,
)


def _make_request(**overrides) -> EstimationRequest:
    base = {
        "description": "A small CRM for a real estate agency: contacts, deals, role-based access.",
        "project_type": ProjectType.WEB_SAAS,
        "detail_level": DetailLevel.MEDIUM,
        "output_format": OutputFormat.PHASES_TABLE,
    }
    base.update(overrides)
    return EstimationRequest(**base)


def test_description_is_rendered_literally_inside_project_description_block() -> None:
    # Braces and tags in user input must come out verbatim, never evaluated by Jinja2
    # (pasted transcriptions or code snippets can contain them).
    description = "UNIQUE-MARKER-12345 scheduling app; keep {{ not_a_var }} and {% if x %} as text."
    _system, user = render_estimation_prompt(_make_request(description=description))

    start = user.index("<project_description>") + len("<project_description>")
    end = user.index("</project_description>")
    assert user[start:end].strip() == description


def test_phases_table_keyword_appears_only_when_that_format_is_requested() -> None:
    # Note: "confidence_pct" would be a bad marker here — the table example in
    # examples.j2 contains it, so it appears in every system prompt.
    table_system, _ = render_estimation_prompt(
        _make_request(output_format=OutputFormat.PHASES_TABLE)
    )
    narrative_system, _ = render_estimation_prompt(
        _make_request(output_format=OutputFormat.NARRATIVE)
    )

    assert "phases_table" in table_system
    assert "phases_table" not in narrative_system


def test_detailed_asks_for_assumptions_per_phase_and_summary_does_not() -> None:
    detailed_system, _ = render_estimation_prompt(_make_request(detail_level=DetailLevel.DETAILED))
    summary_system, _ = render_estimation_prompt(_make_request(detail_level=DetailLevel.SUMMARY))

    assert "list assumptions per phase" in detailed_system.lower()
    assert "list assumptions per phase" not in summary_system.lower()


def test_examples_block_is_included_in_system_prompt() -> None:
    system, user = render_estimation_prompt(_make_request())
    assert "<examples>" in system and "</examples>" in system
    assert "<examples>" not in user


def test_loader_environment_is_strict_and_trims_blocks() -> None:
    """Checks the loader's own Environment, not a copy: a typo in a template
    variable must fail at render time instead of rendering an empty string."""
    assert _env.undefined is StrictUndefined
    assert _env.trim_blocks and _env.lstrip_blocks
    with pytest.raises(UndefinedError):
        _env.from_string("Hello {{ unknown_variable }}").render()


def test_unknown_version_raises_template_not_found() -> None:
    with pytest.raises(TemplateNotFound):
        render_estimation_prompt(_make_request(), version="v999")
