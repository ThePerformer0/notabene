"""Tests of the error responses: one shape, a status and code per domain error, no leak."""

from fastapi.testclient import TestClient
import pytest

from notabene.generation import (
    APIAuthenticationError,
    APIRateLimitError,
    APIRequestError,
    ModelNotFoundError,
    OllamaUnavailableError,
    StructuredOutputError,
)
from notabene.ingestion import PDFCorruptedError, PDFEmptyContentError, PDFEncryptedError
from notabene.library import LibraryAccessError
from notabene.processing import EmptyTextError, ModelLoadError
from notabene.storage import CollectionAccessError
from tests.api.conftest import FakeResources, assert_error, record

SECRET_PATH = "/srv/secret/upload-1234.pdf"


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (PDFEncryptedError(SECRET_PATH), 422, "pdf_encrypted"),
        (PDFEmptyContentError(SECRET_PATH), 422, "pdf_empty"),
        (PDFCorruptedError(SECRET_PATH), 422, "pdf_unreadable"),
        (EmptyTextError(), 422, "text_not_chunkable"),
        (ModelLoadError("e5", SECRET_PATH), 503, "embedding_unavailable"),
        (CollectionAccessError("docs", SECRET_PATH), 503, "index_unavailable"),
        (LibraryAccessError(SECRET_PATH, "locked"), 503, "library_unavailable"),
        (OllamaUnavailableError(SECRET_PATH), 503, "llm_unavailable"),
        (ModelNotFoundError("llama", SECRET_PATH), 503, "llm_model_not_found"),
        (APIAuthenticationError(SECRET_PATH), 503, "llm_misconfigured"),
        (APIRateLimitError(SECRET_PATH), 503, "llm_rate_limited"),
        (StructuredOutputError("json", SECRET_PATH, "bad"), 502, "llm_invalid_reply"),
        (APIRequestError(SECRET_PATH), 502, "llm_failed"),
    ],
)
def test_domain_errors(client: TestClient, resources: FakeResources, error: Exception, status: int, code: str) -> None:
    resources.search_results = []
    resources.failures["retrieve"] = error

    found = assert_error(client.post("/ask", json={"question": "q"}), status, code)

    assert SECRET_PATH not in found["message"]


def test_backend_creation_failure(client: TestClient, resources: FakeResources) -> None:
    resources.failures["backend"] = APIAuthenticationError("no key")
    assert_error(client.post("/ask", json={"question": "q"}), 503, "llm_misconfigured")


def test_library_failure_on_listing(client: TestClient, resources: FakeResources) -> None:
    resources.failures["library"] = LibraryAccessError(SECRET_PATH, "locked")
    error = assert_error(client.get("/documents"), 503, "library_unavailable")
    assert SECRET_PATH not in error["message"]


def test_unknown_route(client: TestClient) -> None:
    assert_error(client.get("/nowhere"), 404, "http_404")


def test_wrong_method(client: TestClient) -> None:
    response = client.put("/documents")
    assert_error(response, 405, "http_405")
    assert "GET" in response.headers["allow"]


def test_errors_are_documented_in_openapi(client: TestClient, resources: FakeResources) -> None:
    schema = client.get("/openapi.json").json()
    assert "404" in schema["paths"]["/documents/{document_id}"]["get"]["responses"]
    assert "ErrorOut" in schema["components"]["schemas"]
    assert client.get("/docs").status_code == 200


def test_unexpected_errors_get_the_error_shape_and_are_logged(
    resources: FakeResources, library, caplog: pytest.LogCaptureFixture
) -> None:
    from notabene.api import create_app

    record(library)
    resources.failures["retrieve"] = RuntimeError("secret internal detail")
    with TestClient(create_app(resources=resources), raise_server_exceptions=False) as client:
        response = client.post("/ask", json={"question": "q"}, headers={"Origin": "http://localhost:5173"})

    assert_error(response, 500, "internal_error")
    assert "secret internal detail" not in response.text
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"  # readable by the front end
    assert "secret internal detail" in caplog.text  # the traceback stays on the server
