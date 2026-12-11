"""Jinja2 loader for versioned prompt templates.

The on-disk layout is ``app/prompts/<use_case>/<version>/<role>.j2``. Versioning
is built in from day one: switching prompts is a string change at the call site
(``version="v2"``), not a code refactor.
"""

from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from app.schemas.estimation import EstimationRequest

_BASE_DIR = Path(__file__).resolve().parent

DEFAULT_PROMPT_VERSION = "v1"

_env = Environment(
    loader=FileSystemLoader(_BASE_DIR),
    # A typo in a template variable raises at render time instead of silently
    # rendering an empty string.
    undefined=StrictUndefined,
    # Block tags ({% if %}, {% for %}) don't leave blank lines or indentation behind.
    trim_blocks=True,
    lstrip_blocks=True,
    # Prompts are plain text, not HTML: never escape user content.
    autoescape=False,
    keep_trailing_newline=True,
)


def available_versions(use_case: str = "estimation") -> list[str]:
    """List the prompt versions on disk for a use case, e.g. ``["v1", "v2"]``.

    Read from the filesystem on every call, so dropping a new ``vN/`` folder
    (with its ``system.j2``) makes it selectable without touching code.
    """
    use_case_dir = _BASE_DIR / use_case
    return sorted(
        p.name for p in use_case_dir.iterdir() if p.is_dir() and (p / "system.j2").is_file()
    )


def render_estimation_prompt(
    request: EstimationRequest,
    version: str = DEFAULT_PROMPT_VERSION,
) -> tuple[str, str]:
    """Render the system and user prompts for the estimation use case.

    Returns:
        A tuple ``(system_prompt, user_prompt)`` ready to be sent to the LLM as
        separate ``role: "system"`` and ``role: "user"`` messages.

    Raises:
        jinja2.TemplateNotFound: if ``version`` has no templates on disk.
    """
    context = {
        "description": request.description,
        "project_type": request.project_type.value,
        "detail_level": request.detail_level.value,
        "output_format": request.output_format.value,
        # Always present (None when absent) so StrictUndefined never trips on it.
        "reference_projects": request.reference_projects,
        # Lets templates include siblings of the same version (e.g. examples.j2)
        # without hardcoding "v1" in the path.
        "prompt_version": version,
    }
    system = _env.get_template(f"estimation/{version}/system.j2").render(**context)
    user = _env.get_template(f"estimation/{version}/user.j2").render(**context)
    return system, user
