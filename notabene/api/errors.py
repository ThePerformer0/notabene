"""Translation of errors into HTTP responses that always share one JSON shape.

Every error body is ``{"error": {"code": ..., "message": ...}}``, plus
``details`` for invalid requests, so a client handles them all in one place.

Domain exceptions get a fixed, generic message rather than their own text:
that text can name server paths (the temporary file of an upload) or
provider details. The full exception is logged on the server.
"""

import logging

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from notabene.generation import (
    APIAuthenticationError,
    APIRateLimitError,
    GenerationError,
    ModelNotFoundError,
    OllamaUnavailableError,
    StructuredOutputError,
)
from notabene.ingestion import PDFEmptyContentError, PDFEncryptedError, PDFIngestionError
from notabene.library import LibraryError
from notabene.processing import ChunkingError, EmbeddingError
from notabene.storage import StorageError

logger = logging.getLogger("notabene.api")


class ApiError(Exception):
    """An error raised by a route, answered with ``status`` and the given code and message."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


class BodyTooLargeError(StarletteHTTPException):
    """The request body exceeds the size limit (raised while it is being received).

    An HTTPException, so FastAPI lets it through when it interrupts the
    parsing of a body instead of turning it into a 400.
    """

    def __init__(self, max_bytes: int) -> None:
        super().__init__(413, f"The request exceeds the {max_bytes // (1024 * 1024)} MiB upload limit.")


DOMAIN_ERRORS: tuple[tuple[type[Exception], int, str, str], ...] = (
    # Most specific first: the first matching class wins.
    (PDFEncryptedError, 422, "pdf_encrypted", "The PDF is password-protected."),
    (PDFEmptyContentError, 422, "pdf_empty", "The PDF has no extractable text (scanned pages?)."),
    (PDFIngestionError, 422, "pdf_unreadable", "The file is not a readable PDF."),
    (ChunkingError, 422, "text_not_chunkable", "The document text could not be split into chunks."),
    (EmbeddingError, 503, "embedding_unavailable", "The embedding model failed."),
    (StorageError, 503, "index_unavailable", "The vector index cannot be read or written."),
    (LibraryError, 503, "library_unavailable", "The document library cannot be read or written."),
    (OllamaUnavailableError, 503, "llm_unavailable", "The language model server is not reachable."),
    (ModelNotFoundError, 503, "llm_model_not_found", "The configured language model is not installed."),
    (APIAuthenticationError, 503, "llm_misconfigured", "The language model provider rejected the server credentials."),
    (APIRateLimitError, 503, "llm_rate_limited", "The language model provider is rate limiting requests."),
    (StructuredOutputError, 502, "llm_invalid_reply", "The language model did not return a usable reply."),
    (GenerationError, 502, "llm_failed", "The language model request failed."),
)


def error_response(status: int, code: str, message: str, details: object = None) -> JSONResponse:
    """Build an error response in the API's single error shape."""
    error: dict[str, object] = {"code": code, "message": message}
    if details is not None:
        error["details"] = details
    return JSONResponse(status_code=status, content={"error": error})


def _domain_error_spec(exc: Exception) -> tuple[int, str, str]:
    for error_type, status, code, message in DOMAIN_ERRORS:
        if isinstance(exc, error_type):
            return status, code, message
    raise TypeError(f"No HTTP mapping for {type(exc).__name__}")  # only registered types reach here


async def _handle_domain_error(request: Request, exc: Exception) -> JSONResponse:
    status, code, message = _domain_error_spec(exc)
    logger.warning("%s %s failed with %s: %s", request.method, request.url.path, type(exc).__name__, exc)
    return error_response(status, code, message)


async def _handle_api_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, ApiError)
    return error_response(exc.status, exc.code, exc.message)


async def _handle_body_too_large(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, BodyTooLargeError)
    return error_response(413, "upload_too_large", str(exc.detail))


async def _handle_validation_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    details = jsonable_encoder(exc.errors(), exclude={"input", "ctx", "url"})
    return error_response(422, "invalid_request", "The request is invalid.", details)


async def _handle_http_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, StarletteHTTPException)
    response = error_response(exc.status_code, f"http_{exc.status_code}", str(exc.detail))
    if exc.headers:
        response.headers.update(exc.headers)
    return response


def install_error_handlers(app: FastAPI) -> None:
    """Register the handlers giving every error response the same shape."""
    for error_type, *_ in DOMAIN_ERRORS:
        app.add_exception_handler(error_type, _handle_domain_error)
    app.add_exception_handler(ApiError, _handle_api_error)
    app.add_exception_handler(RequestValidationError, _handle_validation_error)
    app.add_exception_handler(StarletteHTTPException, _handle_http_error)
    app.add_exception_handler(BodyTooLargeError, _handle_body_too_large)
