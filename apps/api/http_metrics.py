"""Per-route HTTP request metrics as a pure ASGI middleware.

``metrics.py`` defined the request counter and latency histogram, but nothing
recorded them, so ``/metrics`` exposed no request latency at all. This
middleware records every HTTP request.

Requests are labelled by route template (``/api/prices/{symbol}``), never by
raw path, so a client cannot create unbounded label values. Requests that
match no route are labelled ``unmatched``.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from metrics import record_request

Recorder = Callable[[str, str, int, float], None]
ASGIApp = Callable[..., Any]

UNMATCHED = "unmatched"


def route_template(scope: dict[str, Any]) -> str:
    """The matched route's template, set on the scope by the router."""
    route = scope.get("route")
    template = getattr(route, "path_format", None) or getattr(route, "path", None)
    return template if isinstance(template, str) and template else UNMATCHED


class RequestMetricsMiddleware:
    def __init__(self, app: ASGIApp, recorder: Recorder = record_request) -> None:
        self.app = app
        self.recorder = recorder

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        status = 500  # what the client gets if the app raises before responding
        start = time.perf_counter()

        async def send_with_status(message: dict[str, Any]) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = int(message["status"])
            await send(message)

        try:
            await self.app(scope, receive, send_with_status)
        finally:
            self.recorder(
                scope["method"],
                route_template(scope),
                status,
                time.perf_counter() - start,
            )
