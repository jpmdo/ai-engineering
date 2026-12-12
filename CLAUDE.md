# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository layout

The monorepo currently contains two projects:

- `estimator/` — FastAPI service that estimates software projects with an LLM: typed request, versioned Jinja2 prompts (few-shot examples inlined, i.e. CAG), LiteLLM wrapper with provider fallback and a Redis exact-match cache. Most of the document below refers to it; commands assume `cd estimator` unless stated otherwise.
- `estimator-web/` — Rails 8 frontend + business backend (Postgres + Tailwind + Hotwire). Development-only docker setup; production is out of scope. See `estimator-web/README.md` for its own commands.

A root-level `docker-compose.yml` orchestrates both via the `include:` directive (Compose v2.20+). Running `docker compose up` from the repo root brings up all 4 services (`estimator`, `redis`, `estimator-web`, `postgres`) on a shared network so Rails can call the FastAPI estimator at `http://estimator:8000`.

**Trap to be aware of**: launching from the root vs from a subdirectory creates *different* Compose projects, which means the named volumes (`postgres_data`, `bundle_cache`, `redis_data`) are not shared between the two modes — a database populated in one mode is invisible from the other. Pick a mode per workflow and stay with it.

The repo is part of a Master en AI Engineering and is intended to evolve module-by-module (CAG → RAG with vector DB in later modules).

## Common commands

Dependency / runtime management uses **uv** (Astral) and Python 3.11.

```bash
# Install deps (creates .venv)
uv sync

# Run the API locally with hot reload
uv run uvicorn app.main:app --reload

# Run the full test suite
uv run pytest

# Run a single test file or test
uv run pytest tests/test_health.py
uv run pytest tests/test_health.py::test_name -v

# Lint
uv run ruff check .
uv run ruff format .

# Docker (recommended dev path — bind-mounts app/ for live reload)
docker compose up --build
```

Service listens on `http://localhost:8000`; `/docs` (Swagger) and `/redoc` are enabled. Health probe at `GET /health`. Endpoints: `POST /api/v1/estimate` (blocking) and `POST /api/v1/estimate/stream` (SSE). `estimator/README.md` documents the full API contract.

## Architecture

Request flow (both endpoints):

1. `app/routers/estimations.py` receives an `EstimationRequest` (`app/schemas/estimation.py`): `description` (20–80000 chars), `project_type`, `detail_level` and `output_format` enums, optional `reference_projects` (max 5). Optional query param `?prompt_version=vN` (default `v1`), validated by the `get_prompt_version` dependency: it must match `^v\d+$` and exist on disk, otherwise 422.
2. `app/prompts/loader.py::render_estimation_prompt(request, version)` renders `app/prompts/estimation/<version>/{system,user}.j2` and returns `(system, user)`. It also logs a `prompt_rendered` event.
3. `app/services/llm_wrapper.py::LLMWrapper` (`complete` / `complete_stream`) sends them as separate `system` and `user` messages via LiteLLM: `PRIMARY_MODEL` with fallback to `FALLBACK_MODEL`, exact-match Redis cache in front.
4. `/estimate` returns `EstimationResponse(text, prompt_version)`; `/estimate/stream` emits SSE events.

Key design points future changes should respect:

- **Prompts are versioned folders.** `system.j2` holds the role, rates, `{% if %}` blocks per `output_format` and `detail_level`, and includes `examples.j2` via a path built from `prompt_version` (never hardcode `v1`). `user.j2` wraps the description in `<project_description>` and loops over `reference_projects` (per-request data goes in the user prompt, never the system prompt). v2 differs from v1 only in the role paragraph and a `<tone>` block. A new `vN/` folder is picked up automatically by `available_versions()`.
- **Jinja2 environment**: `StrictUndefined`, `trim_blocks`, `lstrip_blocks`, `autoescape=False`. User text is interpolated verbatim, never evaluated. With references absent the rendered prompts must stay byte-identical (keeps the cache stable).
- **Pricing assumptions** (62.50 EUR/h dev, 50 EUR/h designer) live in `system.j2`. The few-shot examples in `examples.j2` (one per output format) must add up at those rates. Don't use `phases_table` in the examples: the template tests assert it only appears when that format is requested.
- **SSE contract is fixed by the Rails client** (`estimator-web/app/javascript/controllers/form_loading_controller.js`): events `status` `{phase, prompt_version}`, `token` `{chunk}`, `complete` `{prompt_version}`, `error` `{message}`, each with JSON data, frames separated by `\n\n`. That is why `EventSourceResponse` is created with `sep="\n"` (sse-starlette defaults to `\r\n`). `tests/test_estimate_stream.py` parses the stream exactly like that JS.
- **Errors**: LLM failures return 502 `"Upstream LLM call failed"` (the Rails `client.rb` maps 502) and never leak the provider error. `/estimate` is a plain `def` because the wrapper is blocking (FastAPI runs it in the threadpool); the stream pulls chunks with `asyncio.to_thread`.
- **Settings are a cached singleton** via `app/config.py::get_settings` (`@lru_cache`). The validator requires at least one of `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`. Because of the cache, **any change to `.env` requires restarting uvicorn**.
- **Logging** is `structlog`, configured in `lifespan` (`main.py`): JSON in `production`, console in dev. Use `structlog.get_logger()`. `prompt_rendered` logs version, knobs, lengths and 16-hex SHA-256 hashes of system and user — never prompt content (it carries client data). `app/middleware.py::RequestIDMiddleware` (pure ASGI, outermost) binds a `request_id` into `structlog.contextvars` and echoes it in `X-Request-ID`.
- **Tests** mock the LLM with `app.dependency_overrides[get_llm_wrapper]`. `tests/conftest.py` no-ops `configure_logging` during tests: the lifespan's `cache_logger_on_first_use=True` would otherwise make `structlog.testing.capture_logs` assertions depend on test order.

## How to compare in live demos

The query param and the request fields allow side-by-side comparisons without code changes:

```bash
DESC=$(jq -Rs . < estimator/app/fixtures/long_transcription.txt)

# Same request, prompt v1 vs v2 (tone)
for V in v1 v2; do
  curl -s "localhost:8000/api/v1/estimate?prompt_version=$V" -H 'Content-Type: application/json' \
    -d "{\"description\": $DESC, \"project_type\": \"web_saas\", \"detail_level\": \"summary\", \"output_format\": \"narrative\"}" \
    | jq -r '"--- \(.prompt_version)\n\(.text)"'
done

# Same request, three output formats
for F in phases_table line_items narrative; do
  curl -s localhost:8000/api/v1/estimate -H 'Content-Type: application/json' \
    -d "{\"description\": $DESC, \"project_type\": \"web_saas\", \"detail_level\": \"medium\", \"output_format\": \"$F\"}" \
    | jq -r '.text' | head -20
done
```

Each render's `prompt_rendered` log line shows which template variant ran (`system_sha256`).

## Configuration

`.env` (copied from `.env.example`) drives everything via `pydantic-settings`. Notable vars:

- `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` — at least one is required; the fallback model may need the other provider's key.
- `PRIMARY_MODEL` (default `gpt-4o-mini`) / `FALLBACK_MODEL` (default `claude-haiku-4-5-20251001`), `LLM_TIMEOUT`, `LLM_RETRIES`.
- `REDIS_URL` (compose overrides it to `redis://redis:6379`), `CACHE_TTL`. If Redis is down the cache is skipped (`cache_get_failed` / `cache_set_failed`) and requests still succeed.
- `ESTIMATOR_API_BASE_URL` — where `streamlit_app.py` sends requests.
- `APP_ENV` — `development` | `staging` | `production` (controls log renderer).
- `LLM_PROVIDER`, `LLM_MODEL`, `LOG_LEVEL` are Session 2 leftovers: still parsed by `config.py` but read by nothing.

## Docker

Multi-stage Dockerfile: `builder` installs prod-only deps with `uv sync --no-install-project --no-dev`, `runtime` is a clean `python:3.11-slim` that only carries `/app/.venv` and `app/`, runs as non-root `appuser`. There is a Docker-native HEALTHCHECK against `/health`. `docker-compose.yml` bind-mounts `./app` and adds `--reload` for dev — strip both for any production deployment.

## estimator-web (Rails)

Full guide in `estimator-web/README.md`. Quick reference for working from this repo:

```bash
# Standalone (only Rails + Postgres)
cd estimator-web
cp .env.example .env
docker compose up --build           # http://localhost:3000, healthcheck /up

# Together with the FastAPI estimator (shared network)
cd ..                               # repo root
docker compose up --build           # 4 services on one network
```

Common operations always go through the running container:

```bash
docker compose exec estimator-web bin/rails console
docker compose exec estimator-web bin/rails db:migrate
docker compose exec estimator-web bin/rails test
docker compose exec postgres psql -U postgres estimator_web_development
```

Design points to respect when editing:

- **`config/database.yml` reads `DATABASE_HOST` / `DATABASE_PORT` / `DATABASE_USER` / `DATABASE_PASSWORD` from ENV** with `nil` fallbacks. The fallbacks let Rails connect via the local Unix socket when no docker is involved — preserve this dual-mode behavior.
- **The `Dockerfile` is development-only** (single-stage `ruby:3.4.4-slim`, runs as root for bind-mount permission sanity, no precompile, CMD `bin/dev`). The image carries gems + foreman + toolchain only; the source code enters via bind mount from compose, mirroring the `estimator/` pattern that ships only `.venv`.
- **`bin/dev` runs inside the container**, foreman launches Puma + `tailwindcss:watch`. The `command:` in `docker-compose.yml` prepends `rm -f tmp/pids/server.pid && bin/rails db:prepare` to handle stale PID and first-run DB setup.
- **Solid Cache / Queue / Cable use in-process / in-memory adapters in development** — no extra services needed. If this changes (closer to prod), they will need Postgres tables and possibly multi-DB config.
- **Kamal and Thruster** (`.kamal/`, `config/deploy.yml`, `bin/kamal`, `bin/thrust`, gems with `require: false`) are leftovers from `rails new` and are not used. Production is intentionally out of scope.

The master compose at the repo root uses Compose's `include:` directive (requires Compose ≥ v2.20). Volumes are NOT shared between root-launched and subdir-launched projects — they are different Compose projects, so `postgres_data` populated from one mode is invisible from the other.
