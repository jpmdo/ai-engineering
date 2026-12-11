"""Jinja2 loader for versioned prompt templates.

The on-disk layout is ``app/prompts/<use_case>/<version>/<role>.j2``. Versioning
is built in from day one: switching prompts is a string change at the call site
(``version="v2"``), not a code refactor.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import structlog
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from app.schemas.estimation import EstimationRequest

_BASE_DIR = Path(__file__).resolve().parent

DEFAULT_PROMPT_VERSION = "v1"

# Hex digest prefix logged per prompt: 16 hex chars = 64 bits, short enough to
# read in logs and collision-free in practice.
_HASH_PREFIX_LEN = 16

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


def prompt_hash(text: str) -> str:
    """Short, stable SHA-256 fingerprint of a rendered prompt."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:_HASH_PREFIX_LEN]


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

    # Hashes only, never the content: the user prompt carries client data.
    # - system_sha256 identifies the template variant (version + format + detail),
    #   so logs can be grouped by the exact prompt that produced an answer.
    # - user_sha256 identifies the exact input, so a log line can be matched to a
    #   prompt re-rendered locally from the same request.
    structlog.get_logger().info(
        "prompt_rendered",
        use_case="estimation",
        prompt_version=version,
        output_format=context["output_format"],
        detail_level=context["detail_level"],
        reference_projects=len(request.reference_projects or []),
        system_sha256=prompt_hash(system),
        user_sha256=prompt_hash(user),
        system_chars=len(system),
        user_chars=len(user),
    )
    return system, user
