"""Tests of /health: it reports each resource and never fails itself."""

import chromadb.errors
from fastapi.testclient import TestClient
import pytest

from notabene.generation import APIAuthenticationError
from notabene.library import Library, LibraryAccessError
from notabene.storage import CollectionAccessError
from tests.api.conftest import FakeResources, record


def test_everything_available(client: TestClient, resources: FakeResources, library: Library) -> None:
    record(library)
    resources.collection().add(ids=["x_0"], embeddings=[[1.0, 0, 0, 0]], documents=["t"], metadatas=[{"document_id": "x"}])

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "library": {"ok": True, "detail": None},
        "index": {"ok": True, "detail": None},
        "llm": {"ok": True, "detail": None, "backend": "ollama", "model": "fake-model"},
        "document_count": 1,
        "chunk_count": 1,
    }


def test_library_unavailable(client: TestClient, resources: FakeResources) -> None:
    resources.failures["library"] = LibraryAccessError("/secret/library.db", "locked")

    body = client.get("/health").json()

    assert body["status"] == "degraded"
    assert body["library"]["ok"] is False
    assert "/secret" not in body["library"]["detail"]
    assert body["document_count"] is None
    assert body["index"]["ok"] is True
    assert body["chunk_count"] == 0
    assert body["llm"]["ok"] is True


@pytest.mark.parametrize("error", [CollectionAccessError("docs", "corrupt"), chromadb.errors.InternalError("hnsw")])
def test_index_unavailable(client: TestClient, resources: FakeResources, error: Exception) -> None:
    resources.failures["collection"] = error

    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "degraded"
    assert body["index"]["ok"] is False
    assert body["index"]["detail"]
    assert body["chunk_count"] is None
    assert body["library"]["ok"] is True
    assert body["document_count"] == 0


def test_model_unreachable(client: TestClient, resources: FakeResources) -> None:
    resources.backend_double.available = False

    body = client.get("/health").json()

    assert body["status"] == "degraded"
    assert body["llm"]["ok"] is False
    assert body["llm"]["model"] == "fake-model"
    assert body["llm"]["detail"]


def test_backend_misconfigured(client: TestClient, resources: FakeResources) -> None:
    resources.failures["backend"] = APIAuthenticationError("no key")

    body = client.get("/health").json()

    assert body["status"] == "degraded"
    assert body["llm"] == {
        "ok": False,
        "detail": "The language model backend is misconfigured.",
        "backend": "ollama",
        "model": None,
    }
