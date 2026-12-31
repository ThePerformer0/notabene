"""ASGI middlewares protecting a local API from browsers and oversized requests.

CORS alone does not protect a server listening on localhost:

- a form POST from any website is a "simple" cross-origin request: the
  browser sends it without asking first and only hides the response, so the
  request still runs (an upload, a paid LLM call);
- DNS rebinding makes a hostile page same-origin with the API, bypassing CORS
  entirely, but its requests then carry the hostile domain in ``Host``.

Hence :class:`TrustedHostMiddleware` refuses unknown ``Host`` values, and
:class:`OriginCheckMiddleware` refuses state-changing requests sent by a page
of another origin. Requests without ``Origin`` (curl, scripts) are not from a
browser page and pass.

:class:`BodySizeLimitMiddleware` refuses a body beyond the limit as it
arrives: the multipart parser would otherwise write a whole huge upload to
disk before the route could look at its size.
"""

from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

import logging

from notabene.api.errors import BodyTooLargeError, error_response

logger = logging.getLogger("notabene.api")

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

UNSAFE_METHODS: frozenset[str] = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def _header(scope: Scope, name: bytes) -> str | None:
    for key, value in scope.get("headers", []):
        if key.lower() == name:
            return value.decode("latin-1")
    return None


def host_without_port(host: str) -> str:
    """Return the host name of a ``Host`` header value, lowercased, without its port."""
    host = host.strip().lower()
    if host.startswith("["):  # IPv6 literal: [::1]:8000
        end = host.find("]")
        return host[: end + 1] if end != -1 else host
    return host.rsplit(":", 1)[0]


class TrustedHostMiddleware:
    """Answer 400 to requests whose ``Host`` is not an allowed name ('*' allows any)."""

    def __init__(self, app: ASGIApp, allowed_hosts: tuple[str, ...]) -> None:
        self.app = app
        self.allow_any = "*" in allowed_hosts
        self.allowed_hosts = frozenset(h.lower() for h in allowed_hosts)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and not self.allow_any:
            host = _header(scope, b"host")
            if host is None or host_without_port(host) not in self.allowed_hosts:
                response = error_response(400, "untrusted_host", "This host name is not served.")
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


class OriginCheckMiddleware:
    """Answer 403 to state-changing requests sent by a web page of a non-allowed origin."""

    def __init__(self, app: ASGIApp, allowed_origins: tuple[str, ...]) -> None:
        self.app = app
        self.allowed_origins = frozenset(allowed_origins)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["method"] in UNSAFE_METHODS:
            origin = _header(scope, b"origin")
            if origin is not None and origin not in self.allowed_origins:
                response = error_response(403, "forbidden_origin", "Requests from this web origin are not allowed.")
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


class BodySizeLimitMiddleware:
    """Refuse request bodies larger than ``max_body_bytes``, without reading past the limit.

    A declared ``Content-Length`` over the limit is answered at once. Otherwise
    (chunked bodies, lying lengths) bytes are counted as they arrive, and
    :class:`BodyTooLargeError` is raised from ``receive`` to the code reading
    the body, which FastAPI turns into a 413 response.
    """

    def __init__(self, app: ASGIApp, max_body_bytes: int) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        declared = _header(scope, b"content-length")
        if declared is not None and declared.strip().isdigit() and int(declared) > self.max_body_bytes:
            error = BodyTooLargeError(self.max_body_bytes)
            await error_response(413, "upload_too_large", error.detail)(scope, receive, send)
            return

        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_body_bytes:
                    raise BodyTooLargeError(self.max_body_bytes)
            return message

        await self.app(scope, limited_receive, send)


class UnexpectedErrorMiddleware:
    """Answer an unexpected exception (a bug) with a 500 in the API's error shape.

    Placed inside the CORS middleware, unlike Starlette's own last-resort
    handler, so a browser front end can still read the error. The exception
    is logged with its traceback; the client only gets a generic message.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        response_started = False

        async def tracking_send(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, receive, tracking_send)
        except Exception:  # the HTTP boundary: any bug becomes a 500 instead of a dropped connection
            logger.exception("Unexpected error on %s %s", scope["method"], scope["path"])
            if response_started:  # too late to answer: let the server close the connection
                raise
            await error_response(500, "internal_error", "An unexpected error occurred.")(scope, receive, send)
