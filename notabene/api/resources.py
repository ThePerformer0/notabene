"""Shared, lazily opened resources of the API: library, vector index, LLM backend.

Nothing is opened when the application starts: a missing index or an
unreachable model only fails the requests that need it, and ``/health`` can
still report what is wrong. Each resource is created once, under a lock,
because FastAPI runs the (blocking) route functions in a thread pool.

The routes reach the resources through the dependencies of
``notabene.api.dependencies``; tests give ``create_app`` a subclass of
:class:`Resources` with fakes instead.
"""

from collections.abc import Iterator
from contextlib import contextmanager
import threading

from chromadb.api.models.Collection import Collection

from notabene.api.settings import Settings
from notabene.generation import GenerationBackend, create_backend
from notabene.library import Library
from notabene.processing import embed_query
from notabene.storage import SearchResult, get_chroma_client, get_or_create_collection, search


class Resources:
    """Lazily created resources shared by every request of one application."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._library: Library | None = None
        self._collection: Collection | None = None
        self._backend: GenerationBackend | None = None
        self._document_locks: dict[str, threading.Lock] = {}

    def library(self) -> Library:
        """Return the SQLite library, opening it on first use.

        Raises:
            LibraryError: If the library cannot be opened.
        """
        with self._lock:
            if self._library is None:
                self._library = Library(self.settings.library_path)
            return self._library

    def collection(self) -> Collection:
        """Return the ChromaDB collection, opening it on first use.

        Raises:
            StorageError: If the index cannot be opened.
        """
        with self._lock:
            if self._collection is None:
                self._collection = get_or_create_collection(get_chroma_client(self.settings.chroma_dir))
            return self._collection

    def backend(self) -> GenerationBackend:
        """Return the configured LLM backend, creating it on first use.

        Raises:
            APIAuthenticationError: If the 'api' backend has no key.
        """
        with self._lock:
            if self._backend is None:
                s = self.settings
                self._backend = create_backend(
                    s.llm_backend,  # type: ignore[arg-type]  # validated by Settings
                    model=s.llm_model,
                    host=s.ollama_host,
                    base_url=s.api_base_url,
                    api_key=s.api_key,
                )
            return self._backend

    @contextmanager
    def document_lock(self, document_id: str) -> Iterator[None]:
        """Hold the lock of one document while it is written (indexed or removed).

        Two requests on the same document then run one after the other: an
        upload sees the copy indexed by a concurrent upload as already there,
        and a removal cannot slip between the indexing of a document and the
        reading of its record. Different documents are written in parallel.
        """
        with self._lock:
            lock = self._document_locks.setdefault(document_id, threading.Lock())
        with lock:
            yield

    def retrieve(self, query: str, top_k: int, source_type: str | None) -> list[SearchResult]:
        """Return the chunks most similar to ``query``, best first.

        Raises:
            EmbeddingError: If the embedding model fails.
            StorageError: If the index cannot be read.
        """
        return search(embed_query(query), collection=self.collection(), top_k=top_k, source_type=source_type)
