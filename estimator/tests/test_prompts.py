"""Tests for the estimation prompt templates (not for the model).

They render the Jinja2 templates through the real loader and check the contract
of the output: user data lands in the right block, and the conditional sections
only appear for the enum value that requests them. No LLM, no network.
"""

from __future__ import annotations

import pytest
from jinja2 import StrictUndefined, TemplateNotFound, UndefinedError
from structlog.testing import capture_logs

from app.prompts.loader import (
    _env,
    available_versions,
    prompt_hash,
    render_estimation_prompt,
)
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


# Every version on disk must honour the same template contract.
versions = pytest.mark.parametrize("version", available_versions())


@versions
def test_description_is_rendered_literally_inside_project_description_block(version: str) -> None:
    # Braces and tags in user input must come out verbatim, never evaluated by Jinja2
    # (pasted transcriptions or code snippets can contain them).
    description = "UNIQUE-MARKER-12345 scheduling app; keep {{ not_a_var }} and {% if x %} as text."
    _system, user = render_estimation_prompt(_make_request(description=description), version)

    start = user.index("<project_description>") + len("<project_description>")
    end = user.index("</project_description>")
    assert user[start:end].strip() == description


@versions
def test_phases_table_keyword_appears_only_when_that_format_is_requested(version: str) -> None:
    # Note: "confidence_pct" would be a bad marker here — the table example in
    # examples.j2 contains it, so it appears in every system prompt.
    table_system, _ = render_estimation_prompt(
        _make_request(output_format=OutputFormat.PHASES_TABLE), version
    )
    narrative_system, _ = render_estimation_prompt(
        _make_request(output_format=OutputFormat.NARRATIVE), version
    )

    assert "phases_table" in table_system
    assert "phases_table" not in narrative_system


@versions
def test_detailed_asks_for_assumptions_per_phase_and_summary_does_not(version: str) -> None:
    detailed_system, _ = render_estimation_prompt(
        _make_request(detail_level=DetailLevel.DETAILED), version
    )
    summary_system, _ = render_estimation_prompt(
        _make_request(detail_level=DetailLevel.SUMMARY), version
    )

    assert "list assumptions per phase" in detailed_system.lower()
    assert "list assumptions per phase" not in summary_system.lower()


@versions
def test_examples_block_is_included_in_system_prompt(version: str) -> None:
    system, user = render_estimation_prompt(_make_request(), version)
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


def test_v1_and_v2_are_available() -> None:
    assert {"v1", "v2"} <= set(available_versions())


def _without_intro(system: str) -> str:
    """Drop the first paragraph (the role) and the optional <tone> block."""
    body = system.split("\n\n", 1)[1]
    if body.startswith("<tone>"):
        body = body.split("</tone>\n\n", 1)[1]
    return body


def test_v2_changes_only_the_tone() -> None:
    """The deliberate variation is the persona + <tone> block; everything else
    (rates, format/detail rules, examples, user prompt) is identical, so output
    differences can be attributed to the tone alone."""
    request = _make_request()
    v1_system, v1_user = render_estimation_prompt(request, version="v1")
    v2_system, v2_user = render_estimation_prompt(request, version="v2")

    assert "<tone>" in v2_system and "<tone>" not in v1_system
    assert "non-technical founder" in v2_system
    assert v1_user == v2_user
    assert _without_intro(v1_system) == _without_intro(v2_system)


REFERENCES = [
    {
        "name": "REF-ALPHA agency CRM",
        "description": "Contacts and deals pipeline for a 10-person agency.",
        "project_type": "web_saas",
        "total_hours": 420,
        "total_cost_eur": 26250,
        "duration_weeks": 10,
    },
    {"name": "REF-BETA lettings portal", "description": "Tenant applications with uploads."},
]


@versions
def test_reference_projects_are_looped_inside_their_block(version: str) -> None:
    system, user = render_estimation_prompt(_make_request(reference_projects=REFERENCES), version)

    start = user.index("<reference_projects>")
    end = user.index("</reference_projects>")
    block = user[start:end]
    assert '<reference_project index="1">' in block
    assert '<reference_project index="2">' in block
    assert "REF-ALPHA agency CRM" in block and "REF-BETA lettings portal" in block
    assert "Actual hours: 420" in block and "26,250 EUR" in block
    # Optional actuals only render when provided.
    beta = block[block.index('index="2"') :]
    assert "Actual hours" not in beta and "Type:" not in beta
    # Per-request context goes in the user prompt, never in the system prompt.
    assert "REF-ALPHA" not in system


@versions
@pytest.mark.parametrize("refs", [None, []])
def test_no_reference_block_when_absent_or_empty(version: str, refs: list | None) -> None:
    _system, user = render_estimation_prompt(_make_request(reference_projects=refs), version)
    assert "<reference_projects>" not in user


def _render_and_capture(request: EstimationRequest, version: str = "v1") -> tuple[dict, str, str]:
    with capture_logs() as logs:
        system, user = render_estimation_prompt(request, version)
    events = [e for e in logs if e["event"] == "prompt_rendered"]
    assert len(events) == 1, "exactly one prompt_rendered event per render"
    return events[0], system, user


@versions
def test_render_emits_prompt_rendered_event_with_version_and_hashes(version: str) -> None:
    event, system, user = _render_and_capture(_make_request(), version)
    assert event["log_level"] == "info"
    assert event["prompt_version"] == version
    assert event["system_sha256"] == prompt_hash(system)
    assert event["user_sha256"] == prompt_hash(user)
    assert len(event["system_sha256"]) == 16
    assert event["reference_projects"] == 0


def test_rendered_event_never_contains_prompt_content() -> None:
    request = _make_request(
        description="SECRET-CLIENT-DETAIL build a payroll tool for a bank.",
        reference_projects=[
            {"name": "SECRET-REF-NAME", "description": "SECRET-REF-SCOPE internal ledger."}
        ],
    )
    event, _system, _user = _render_and_capture(request)
    assert event["reference_projects"] == 1
    assert "SECRET" not in repr(event)


def test_system_hash_tracks_template_variant_and_user_hash_tracks_input() -> None:
    a, _, _ = _render_and_capture(_make_request(description="First project to estimate here."))
    b, _, _ = _render_and_capture(_make_request(description="Second project to estimate here."))
    c, _, _ = _render_and_capture(_make_request(output_format=OutputFormat.NARRATIVE))
    d, _, _ = _render_and_capture(_make_request(), version="v2")
    # Same template variant, different input: system hash stable, user hash differs.
    assert a["system_sha256"] == b["system_sha256"]
    assert a["user_sha256"] != b["user_sha256"]
    # A different format or version is a different system prompt.
    assert len({a["system_sha256"], c["system_sha256"], d["system_sha256"]}) == 3
    # Deterministic across renders.
    again, _, _ = _render_and_capture(_make_request(description="First project to estimate here."))
    assert (again["system_sha256"], again["user_sha256"]) == (a["system_sha256"], a["user_sha256"])
