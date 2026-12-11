import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(autouse=True)
def _keep_structlog_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip the app's logging setup during tests.

    The lifespan's ``configure_logging()`` turns on ``cache_logger_on_first_use``;
    once a module-level logger caches its config, ``structlog.testing.capture_logs``
    can no longer see its events, so log assertions would depend on test order.
    structlog's defaults (no caching, contextvars merged) keep every test isolated.
    """
    monkeypatch.setattr("app.main.configure_logging", lambda: None)


@pytest.fixture
def client() -> TestClient:
    """Provide a FastAPI test client configured with the application."""
    return TestClient(app)
