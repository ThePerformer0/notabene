"""Construction of the FastAPI application.

Run it with ``notab serve``, or ``uvicorn notabene.api.app:create_app --factory``.
The interactive documentation is served at ``/docs``.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from notabene.api.errors import install_error_handlers
from notabene.api.guards import (
    BodySizeLimitMiddleware,
    OriginCheckMiddleware,
    TrustedHostMiddleware,
    UnexpectedErrorMiddleware,
)
from notabene.api.resources import Resources
from notabene.api.routes import ask, documents, health
from notabene.api.settings import Settings

MULTIPART_OVERHEAD_BYTES: int = 64 * 1024
"""Room left above the file size limit for the multipart envelope of an upload."""


def create_app(settings: Settings | None = None, resources: Resources | None = None) -> FastAPI:
    """Build the API application.

    Args:
        settings: Server configuration; read from the environment when omitted.
        resources: Shared resources; built from ``settings`` when omitted
            (tests pass resources holding fakes).

    Returns:
        The configured FastAPI application.
    """
    if resources is None:
        resources = Resources(settings if settings is not None else Settings.from_env())

    app = FastAPI(
        title="NotaBene API",
        summary="Research assistant: index papers, ask grounded questions, check every quote.",
        version="0.1.0",
    )
    app.state.resources = resources

    # Each middleware added wraps the ones added before it. From the outside in:
    # CORS (so every response, guard errors included, is readable by the front
    # end), last-resort error handler, Host check, body size limit, Origin check.
    settings = resources.settings
    app.add_middleware(OriginCheckMiddleware, allowed_origins=settings.cors_origins)
    app.add_middleware(BodySizeLimitMiddleware, max_body_bytes=settings.max_upload_bytes + MULTIPART_OVERHEAD_BYTES)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.allowed_hosts)
    app.add_middleware(UnexpectedErrorMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
    )
    install_error_handlers(app)

    app.include_router(health.router)
    app.include_router(documents.router)
    app.include_router(ask.router)
    return app
