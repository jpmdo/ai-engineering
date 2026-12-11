"""Request-ID middleware: one correlation id per HTTP request, on every log line.

The id is bound into ``structlog.contextvars`` (merged into every event by the
``merge_contextvars`` processor configured in ``main.py``), so ``prompt_rendered``,
cache hits/misses and LLM call logs of the same request share a ``request_id``.

If the caller sends ``X-Request-ID`` (e.g. the Rails backend or a proxy) and it
looks sane, it is reused so logs can be followed across services; otherwise a
fresh UUID is generated. The id is echoed back in the response header.

Implemented as a pure ASGI middleware rather than ``BaseHTTPMiddleware`` so the
whole request — including a streaming response body — runs inside the same
context and keeps the bound id.
"""

from __future__ import annotations

import re
import uuid

import structlog
from starlette.types import ASGIApp, Message, Receive, Scope, Send

REQUEST_ID_HEADER = "x-request-id"

# Reject anything that could pollute logs (spaces, quotes, newlines, huge values).
_VALID_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


def resolve_request_id(incoming: str | None) -> str:
    """Reuse a well-formed incoming id, otherwise generate a new one."""
    if incoming and _VALID_REQUEST_ID.fullmatch(incoming):
        return incoming
    return uuid.uuid4().hex


class RequestIDMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers") or [])
        raw = headers.get(REQUEST_ID_HEADER.encode("latin-1"))
        request_id = resolve_request_id(raw.decode("latin-1") if raw else None)

        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)

        async def send_with_request_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                message.setdefault("headers", [])
                message["headers"].append(
                    (REQUEST_ID_HEADER.encode("latin-1"), request_id.encode("latin-1"))
                )
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            structlog.contextvars.clear_contextvars()
