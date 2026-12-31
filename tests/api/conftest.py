"""Fixtures of the API tests: a real library and index, fake model and retrieval.

The SQLite library and the ChromaDB collection are real (in a temporary
directory and in memory), so uploads and deletions go through the actual
services. Only the embedding model, the retrieval of passages and the LLM are
replaced: no model is downloaded or run.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any
import uuid

import chromadb
from fastapi.testclient import TestClient
import pymupdf
import pytest

from notabene.api import Settings, create_app
from notabene.api.resources import Resources
from notabene.library import Library
from notabene.processing.chunking import TextChunk
from notabene.processing.embeddings import EmbeddedChunk
from notabene.storage import SearchResult, get_or_create_collection

PAGE_TEXTS = [
    "Sparse attention reduces the memory cost of transformers on long documents.",
    "On the benchmark, the sparse model matches the dense baseline within one point.",
]


@dataclass
class FakeBackend:
    """LLM double: returns the queued replies in order, then the last one again."""

    replies: list[str] = field(default_factory=list)
    available: bool = True
    model_name: str = "fake-model"
    calls: int = 0

    def is_available(self) -> bool:
        return self.available

    def chat(self, system_prompt: str, user_prompt: str, temperature: float = 0.1, json_schema: Any = None) -> str:
        self.calls += 1
        if len(self.replies) > 1:
            return self.replies.pop(0)
        return self.replies[0]


class FakeResources(Resources):
    """Resources with a real library and in-memory index, and fake retrieval and LLM."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.backend_double = FakeBackend()
        self.search_results: list[SearchResult] = []
        self.retrieve_calls: list[tuple[str, int, str | None]] = []
        self.failures: dict[str, Exception] = {}
        self._fake_collection = get_or_create_collection(chromadb.EphemeralClient(), f"test-{uuid.uuid4().hex}")

    def _maybe_fail(self, name: str) -> None:
        if name in self.failures:
            raise self.failures[name]

    def library(self) -> Library:
        self._maybe_fail("library")
        return super().library()

    def collection(self) -> Any:
        self._maybe_fail("collection")
        return self._fake_collection

    def backend(self) -> Any:
        self._maybe_fail("backend")
        return self.backend_double

    def retrieve(self, query: str, top_k: int, source_type: str | None) -> list[SearchResult]:
        self.retrieve_calls.append((query, top_k, source_type))
        self._maybe_fail("retrieve")
        return self.search_results


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        library_path=str(tmp_path / "library.db"),
        chroma_dir=str(tmp_path / "chroma"),
        allowed_hosts=("testserver", "localhost"),  # TestClient sends Host: testserver
    )


@pytest.fixture
def resources(settings: Settings) -> FakeResources:
    return FakeResources(settings)


@pytest.fixture
def client(resources: FakeResources) -> Iterator[TestClient]:
    with TestClient(create_app(resources=resources)) as test_client:
        yield test_client


@pytest.fixture
def library(resources: FakeResources) -> Library:
    return Library(resources.settings.library_path)


@pytest.fixture(autouse=True)
def fake_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the embedding model of the ingestion pipeline by fixed 4-dimension vectors."""

    def embed(chunks: list[TextChunk], *args: object, **kwargs: object) -> list[EmbeddedChunk]:
        return [
            EmbeddedChunk(chunk=c, embedding=[1.0, 0.0, 0.0, float(c.index)], model_name="fake", embedding_dim=4)
            for c in chunks
        ]

    monkeypatch.setattr("notabene.services.ingestion.embed_chunks", embed)


def make_pdf(pages: list[str] = PAGE_TEXTS, title: str | None = None) -> bytes:
    """Build a real PDF whose pages hold the given texts."""
    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=11)
    if title is not None:
        document.set_metadata({"title": title})
    data = document.tobytes()
    document.close()
    return data


def record(library: Library, document_id: str = "a" * 64, texts: list[str] = PAGE_TEXTS, title: str | None = "Sparse Attention") -> None:
    library.save_document(
        document_id=document_id,
        source_type="pdf",
        source="sparse.pdf",
        title=title,
        author="Doe",
        texts=texts,
        paginated=True,
        chunk_count=1,
    )


def rag_reply(answer: str, citations: list[tuple[int, str]]) -> str:
    return json.dumps({"answer": answer, "citations": [{"source": n, "quote": q} for n, q in citations]})


ErrorCheck = Callable[[Any, int, str], None]


def assert_error(response: Any, status: int, code: str) -> dict[str, Any]:
    """Check an error response has the API's error shape, status and code; return its error object."""
    assert response.status_code == status, response.text
    body = response.json()
    assert set(body) == {"error"}
    assert body["error"]["code"] == code
    assert isinstance(body["error"]["message"], str) and body["error"]["message"]
    return body["error"]
