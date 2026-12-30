"""Tests for document removal and index rebuild, on a real SQLite library and a real ChromaDB.

Only the embedding model is replaced, by a deterministic bag-of-words embedder,
so that search results are meaningful without downloading the real model.
"""

import hashlib
import math
from pathlib import Path
import re

from chromadb.api.models.Collection import Collection
import pytest

from notabene.library import Library
from notabene.processing.chunking import TextChunk, chunk_text
from notabene.processing.embeddings import EmbeddedChunk
from notabene.processing.page_mapping import PAGE_SEPARATOR
from notabene.services import ReindexProgress, ingest_web, reindex_library, remove_document
from notabene.storage import (
    DocumentMetadata,
    get_chroma_client,
    get_or_create_collection,
    search,
    store_embedded_chunks,
)

_DIM = 64


def _embed_text(text: str) -> list[float]:
    vector = [0.0] * _DIM
    for word in re.findall(r"[a-z]+", text.lower()):
        vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % _DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


def _fake_embed_chunks(chunks: list[TextChunk]) -> list[EmbeddedChunk]:
    return [EmbeddedChunk(chunk=c, embedding=_embed_text(c.text), model_name="fake", embedding_dim=_DIM) for c in chunks]


@pytest.fixture(autouse=True)
def fake_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("notabene.services.ingestion.embed_chunks", _fake_embed_chunks)


@pytest.fixture
def library(tmp_path: Path) -> Library:
    return Library(tmp_path / "library.db")


@pytest.fixture
def collection(tmp_path: Path) -> Collection:
    return get_or_create_collection(get_chroma_client(tmp_path / "chroma"), "test_collection")


_VOLCANO_PAGES = [
    "Volcanoes erupt when magma rises through the crust. " * 12,
    "Lava flows cool into basalt rock over many years. " * 12,
    "Ash clouds from eruptions can disrupt air travel. " * 12,
]
_CHESS_TEXT = "Chess openings such as the Sicilian defence are studied by grandmasters. " * 10


def _record_pdf(library: Library, document_id: str, pages: list[str], title: str) -> None:
    library.save_document(
        document_id=document_id,
        source_type="pdf",
        source=f"{document_id}.pdf",
        title=title,
        author=None,
        texts=pages,
        paginated=True,
        chunk_count=0,
    )


def _record_web(library: Library, document_id: str, text: str, title: str) -> None:
    library.save_document(
        document_id=document_id,
        source_type="web",
        source="https://example.com/chess",
        title=title,
        author=None,
        texts=[text],
        paginated=False,
        chunk_count=0,
    )


def _top(collection: Collection, query: str) -> object:
    return search(_embed_text(query), collection, top_k=1)[0]


# ---------------------------------------------------------------------------
# reindex_library
# ---------------------------------------------------------------------------


def test_reindex_rebuilds_a_searchable_index_from_the_library_alone(library: Library, collection: Collection) -> None:
    _record_pdf(library, "volcano-doc", _VOLCANO_PAGES, "Volcanology")
    _record_web(library, "chess-doc", _CHESS_TEXT, "Chess Notes")

    result = reindex_library(library, collection)

    assert result.document_count == 2
    assert result.removed_chunk_count == 0
    assert result.chunk_count == collection.count() > 2

    lava = _top(collection, "lava basalt rock")
    assert (lava.document_id, lava.title) == ("volcano-doc", "Volcanology")
    assert lava.page_start is not None and lava.page_start <= 2 <= lava.page_end

    chess = _top(collection, "sicilian defence grandmasters")
    assert chess.document_id == "chess-doc"
    assert (chess.page_start, chess.page_end) == (None, None)  # web pages have no page numbers


def test_reindex_records_new_chunk_counts_in_the_library(library: Library, collection: Collection) -> None:
    _record_pdf(library, "volcano-doc", _VOLCANO_PAGES, "Volcanology")
    _record_web(library, "chess-doc", _CHESS_TEXT, "Chess Notes")

    reindex_library(library, collection)

    for document in library.list_documents():
        indexed = collection.get(where={"document_id": document.document_id}, include=[])["ids"]
        assert document.chunk_count == len(indexed) > 0


def test_reindex_never_touches_documents_the_library_does_not_know(library: Library, collection: Collection) -> None:
    """Chunks indexed before the library existed are the only copy of their text: keep them."""
    _record_pdf(library, "volcano-doc", _VOLCANO_PAGES, "Volcanology")
    legacy = chunk_text(_CHESS_TEXT)
    store_embedded_chunks(
        _fake_embed_chunks(legacy),
        DocumentMetadata(document_id="legacy-doc", source_type="web", source="https://old.example"),
        collection,
    )

    result = reindex_library(library, collection)

    assert len(collection.get(where={"document_id": "legacy-doc"}, include=[])["ids"]) == len(legacy)
    assert collection.count() == result.chunk_count + len(legacy)
    assert _top(collection, "sicilian defence grandmasters").document_id == "legacy-doc"


def test_reindex_applies_new_chunking_settings_and_removes_leftovers(
    library: Library, collection: Collection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The point of a rebuild: change a setting and re-index without re-importing."""
    _record_pdf(library, "volcano-doc", _VOLCANO_PAGES, "Volcanology")
    small = lambda text: chunk_text(text, chunk_size=300, chunk_overlap=50)  # noqa: E731
    monkeypatch.setattr("notabene.services.ingestion.chunk_text", small)
    many = reindex_library(library, collection).chunk_count

    monkeypatch.setattr("notabene.services.ingestion.chunk_text", chunk_text)
    fewer = reindex_library(library, collection)

    assert fewer.chunk_count < many
    assert fewer.removed_chunk_count == many - fewer.chunk_count
    assert collection.count() == fewer.chunk_count
    stored = collection.get(include=["documents"])
    assert sorted(stored["documents"]) == sorted(c.text for c in chunk_text(PAGE_SEPARATOR.join(_VOLCANO_PAGES)))
    assert library.get_document("volcano-doc").chunk_count == fewer.chunk_count  # type: ignore[union-attr]


def test_reindex_failure_midway_leaves_every_document_searchable(
    library: Library, collection: Collection, monkeypatch: pytest.MonkeyPatch
) -> None:
    from notabene.processing.exceptions import EmbeddingError

    _record_pdf(library, "volcano-doc", _VOLCANO_PAGES, "Volcanology")
    _record_web(library, "chess-doc", _CHESS_TEXT, "Chess Notes")
    reindex_library(library, collection)
    before = sorted(collection.get(include=[])["ids"])

    calls = {"n": 0}

    def embed_then_fail(chunks: list[TextChunk]) -> list[EmbeddedChunk]:
        calls["n"] += 1
        if calls["n"] == 2:
            raise EmbeddingError("out of memory")
        return _fake_embed_chunks(chunks)

    monkeypatch.setattr("notabene.services.ingestion.embed_chunks", embed_then_fail)
    with pytest.raises(EmbeddingError):
        reindex_library(library, collection)

    assert sorted(collection.get(include=[])["ids"]) == before
    assert _top(collection, "lava basalt rock").document_id == "volcano-doc"
    assert _top(collection, "sicilian defence grandmasters").document_id == "chess-doc"


def test_reindex_reports_progress_for_each_document(library: Library, collection: Collection) -> None:
    _record_pdf(library, "volcano-doc", _VOLCANO_PAGES, "Volcanology")
    _record_web(library, "chess-doc", _CHESS_TEXT, "Chess Notes")
    events: list[ReindexProgress] = []

    reindex_library(library, collection, on_progress=events.append)

    assert [(e.position, e.total) for e in events] == [(1, 2), (2, 2)]
    assert {e.document.document_id for e in events} == {"volcano-doc", "chess-doc"}


def test_reindex_of_empty_library_changes_nothing(library: Library, collection: Collection) -> None:
    store_embedded_chunks(
        _fake_embed_chunks(chunk_text(_CHESS_TEXT)),
        DocumentMetadata(document_id="legacy-doc", source_type="web", source="https://old.example"),
        collection,
    )
    count = collection.count()

    result = reindex_library(library, collection)

    assert (result.document_count, result.chunk_count, result.removed_chunk_count) == (0, 0, 0)
    assert collection.count() == count


# ---------------------------------------------------------------------------
# remove_document
# ---------------------------------------------------------------------------


def test_remove_document_deletes_it_from_both_stores(library: Library, collection: Collection) -> None:
    _record_pdf(library, "volcano-doc", _VOLCANO_PAGES, "Volcanology")
    _record_web(library, "chess-doc", _CHESS_TEXT, "Chess Notes")
    reindex_library(library, collection)
    volcano_chunks = library.get_document("volcano-doc").chunk_count  # type: ignore[union-attr]

    removal = remove_document("volcano-doc", collection, library)

    assert removal.found and removal.was_recorded
    assert removal.chunk_count == volcano_chunks
    assert not library.has_document("volcano-doc")
    assert collection.get(where={"document_id": "volcano-doc"}, include=[])["ids"] == []
    assert library.has_document("chess-doc")
    assert _top(collection, "lava basalt").document_id == "chess-doc"


def test_remove_document_known_only_to_the_index(library: Library, collection: Collection) -> None:
    store_embedded_chunks(
        _fake_embed_chunks(chunk_text(_CHESS_TEXT)),
        DocumentMetadata(document_id="legacy-doc", source_type="web", source="https://old.example"),
        collection,
    )

    removal = remove_document("legacy-doc", collection, library)

    assert removal.found and not removal.was_recorded and removal.chunk_count > 0
    assert collection.count() == 0


def test_remove_unknown_document_finds_nothing(library: Library, collection: Collection) -> None:
    removal = remove_document("missing", collection, library)

    assert not removal.found
    assert (removal.was_recorded, removal.chunk_count) == (False, 0)


# ---------------------------------------------------------------------------
# End to end: ingest, wipe the index, rebuild
# ---------------------------------------------------------------------------


def test_index_is_rebuilt_identically_after_being_wiped(
    library: Library, collection: Collection, monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import datetime, timezone

    from notabene.ingestion.web import ExtractedWebPage

    page = ExtractedWebPage(
        url="https://example.com/chess",
        title="Chess Notes",
        author=None,
        site_name=None,
        publish_date=None,
        text=_CHESS_TEXT,
        content_hash="chess-hash",
        extracted_at=datetime.now(timezone.utc),
    )
    monkeypatch.setattr("notabene.services.ingestion.extract_web_page", lambda url: page)
    ingest_web(page.url, collection, library)
    before = collection.get(include=["documents", "metadatas"])

    collection.delete(ids=before["ids"])
    assert collection.count() == 0
    reindex_library(library, collection)

    after = collection.get(include=["documents", "metadatas"])
    assert sorted(zip(after["ids"], after["documents"])) == sorted(zip(before["ids"], before["documents"]))
