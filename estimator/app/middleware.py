"""Request-scoped logging context.

Every HTTP request gets a request ID: the caller's ``X-Request-ID`` header when
it is a safe token, otherwise a new UUID. The ID (plus method and path) is bound
to structlog's contextvars for the duration of the request, so every log event
emitted while handling it carries ``request_id``, and it is echoed back in the
``X-Request-ID`` response header so clients can quote it.

This is a plain ASGI middleware rather than Starlette's ``BaseHTTPMiddleware``:
it runs in the same task as the request, so the context stays bound while a
streamed (SSE) response is being sent and is cleared reliably at the end.

Note: code that hands work to a thread must propagate the context —
``asyncio.to_thread`` does, ``loop.run_in_executor`` does not.
"""

from __future__ import annotations

import re
import uuid

import structlog
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

REQUEST_ID_HEADER = "X-Request-ID"

# Accept only short, log-safe IDs from callers; anything else is replaced, so a
# client cannot inject arbitrary text into the logs.
_SAFE_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _incoming_request_id(scope: Scope) -> str | None:
    header = REQUEST_ID_HEADER.lower().encode("latin-1")
    for name, value in scope.get("headers", []):
        if name == header:
            candidate = value.decode("latin-1").strip()
            return candidate if _SAFE_REQUEST_ID.match(candidate) else None
    return None


class RequestContextMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = _incoming_request_id(scope) or uuid.uuid4().hex

        async def send_with_request_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = request_id
            await send(message)

        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(
            request_id=request_id,
            method=scope["method"],
            path=scope["path"],
        )
        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            structlog.contextvars.clear_contextvars()
