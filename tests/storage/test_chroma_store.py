"""Unit tests for notabene.storage.chroma_store module using real isolated ChromaDB instances."""

from pathlib import Path

import chromadb
from chromadb.api.models.Collection import Collection
import pytest

from notabene.processing.chunking import TextChunk
from notabene.processing.embeddings import EmbeddedChunk
from notabene.storage.chroma_store import (
    DocumentMetadata,
    SearchResult,
    delete_chunks_from,
    has_chunks,
    delete_document,
    get_chroma_client,
    get_or_create_collection,
    search,
    store_embedded_chunks,
)
from notabene.storage.exceptions import (
    CollectionAccessError,
    EmptyBatchError,
)


@pytest.fixture
def chroma_collection(tmp_path: Path) -> Collection:
    """Fixture providing a fresh, isolated persistent ChromaDB collection for each test."""
    client = get_chroma_client(persist_directory=tmp_path / "chroma_test_db")
    collection = get_or_create_collection(client, collection_name="test_collection")
    return collection


def _create_sample_embedded_chunks(
    document_id: str,
    count: int = 3,
    base_vector: list[float] | None = None,
) -> list[EmbeddedChunk]:
    """Helper to generate dummy EmbeddedChunk instances with deterministic vectors."""
    chunks: list[EmbeddedChunk] = []
    for i in range(count):
        text = f"Sample text content for chunk number {i} in document {document_id}."
        text_chunk = TextChunk(
            index=i,
            text=text,
            start_offset=i * 50,
            end_offset=(i + 1) * 50,
            char_count=len(text),
        )
        if base_vector is not None:
            vec = list(base_vector)
        else:
            # Generate deterministic unit-normalized 4D vector
            vec = [0.0] * 4
            vec[i % 4] = 1.0

        chunks.append(
            EmbeddedChunk(
                chunk=text_chunk,
                embedding=vec,
                model_name="test-model",
                embedding_dim=len(vec),
            )
        )
    return chunks


def _chunk_ids(document_id: str, collection: Collection) -> list[str]:
    return collection.get(where={"document_id": document_id}, include=[])["ids"]


def test_store_embedded_chunks_returns_count(chroma_collection: Collection) -> None:
    """Verify that store_embedded_chunks returns the stored chunk count and updates the collection."""
    meta = DocumentMetadata(
        document_id="doc-001",
        source_type="pdf",
        source="/path/to/paper.pdf",
        title="Introduction to Information Retrieval",
        author="Manning et al.",
    )
    chunks = _create_sample_embedded_chunks("doc-001", count=3)

    stored_count = store_embedded_chunks(chunks, meta, chroma_collection)

    assert stored_count == 3
    assert chroma_collection.count() == 3


def test_store_is_upsert_not_duplicate(chroma_collection: Collection) -> None:
    """Verify that re-ingesting the same document with identical chunk indices performs an upsert."""
    meta = DocumentMetadata(
        document_id="doc-upsert",
        source_type="pdf",
        source="doc.pdf",
        title="Upsert Title",
    )
    chunks = _create_sample_embedded_chunks("doc-upsert", count=3)

    # First ingestion
    store_embedded_chunks(chunks, meta, chroma_collection)
    assert chroma_collection.count() == 3

    # Second ingestion of the same document chunks
    store_embedded_chunks(chunks, meta, chroma_collection)
    assert chroma_collection.count() == 3


def test_search_returns_most_similar_first(chroma_collection: Collection) -> None:
    """Verify that search returns the most semantically close chunk first with score near 1.0."""
    meta = DocumentMetadata(document_id="doc-sim", source_type="pdf", source="sim.pdf")

    # Chunk 0 has vector [1.0, 0.0, 0.0, 0.0]
    chunk_exact = EmbeddedChunk(
        chunk=TextChunk(index=0, text="Exact match text", start_offset=0, end_offset=16, char_count=16),
        embedding=[1.0, 0.0, 0.0, 0.0],
        model_name="test-model",
        embedding_dim=4,
    )
    # Chunk 1 has orthogonal vector [0.0, 1.0, 0.0, 0.0]
    chunk_orthogonal = EmbeddedChunk(
        chunk=TextChunk(index=1, text="Orthogonal text", start_offset=16, end_offset=31, char_count=15),
        embedding=[0.0, 1.0, 0.0, 0.0],
        model_name="test-model",
        embedding_dim=4,
    )

    store_embedded_chunks([chunk_exact, chunk_orthogonal], meta, chroma_collection)

    # Search with query vector [1.0, 0.0, 0.0, 0.0]
    results = search(query_embedding=[1.0, 0.0, 0.0, 0.0], collection=chroma_collection, top_k=2)

    assert len(results) == 2
    assert isinstance(results[0], SearchResult)
    assert results[0].text == "Exact match text"
    assert results[0].chunk_index == 0
    assert abs(results[0].score - 1.0) < 1e-4  # Cosine distance ~ 0.0 -> score ~ 1.0

    assert results[1].text == "Orthogonal text"
    assert abs(results[1].score - 0.0) < 1e-4  # Cosine distance ~ 1.0 -> score ~ 0.0


def test_search_top_k_limits_results(chroma_collection: Collection) -> None:
    """Verify that search top_k limits the maximum number of results returned."""
    meta = DocumentMetadata(document_id="doc-topk", source_type="web", source="https://test.org")
    chunks = _create_sample_embedded_chunks("doc-topk", count=5)
    store_embedded_chunks(chunks, meta, chroma_collection)

    results = search(query_embedding=[1.0, 0.0, 0.0, 0.0], collection=chroma_collection, top_k=2)
    assert len(results) == 2


def test_search_filter_by_source_type(chroma_collection: Collection) -> None:
    """Verify that searching with source_type filters out chunks from other source types."""
    meta_pdf = DocumentMetadata(document_id="doc-pdf", source_type="pdf", source="/data/book.pdf")
    meta_web = DocumentMetadata(document_id="doc-web", source_type="web", source="https://blog.com/post")

    chunk_pdf = EmbeddedChunk(
        chunk=TextChunk(index=0, text="PDF content", start_offset=0, end_offset=11, char_count=11),
        embedding=[1.0, 0.0, 0.0, 0.0],
        model_name="test-model",
        embedding_dim=4,
    )
    chunk_web = EmbeddedChunk(
        chunk=TextChunk(index=0, text="Web content", start_offset=0, end_offset=11, char_count=11),
        embedding=[1.0, 0.0, 0.0, 0.0],
        model_name="test-model",
        embedding_dim=4,
    )

    store_embedded_chunks([chunk_pdf], meta_pdf, chroma_collection)
    store_embedded_chunks([chunk_web], meta_web, chroma_collection)

    results = search(
        query_embedding=[1.0, 0.0, 0.0, 0.0],
        collection=chroma_collection,
        top_k=5,
        source_type="pdf",
    )

    assert len(results) == 1
    assert results[0].source_type == "pdf"
    assert results[0].document_id == "doc-pdf"
    assert results[0].text == "PDF content"


def test_none_metadata_roundtrip(chroma_collection: Collection) -> None:
    """Verify that title=None and author=None are converted to '' for storage and returned as None."""
    meta = DocumentMetadata(
        document_id="doc-none-meta",
        source_type="web",
        source="https://example.com/anon",
        title=None,
        author=None,
    )
    chunk = EmbeddedChunk(
        chunk=TextChunk(index=0, text="Anonymous post text", start_offset=0, end_offset=19, char_count=19),
        embedding=[0.5, 0.5, 0.5, 0.5],
        model_name="test-model",
        embedding_dim=4,
    )

    store_embedded_chunks([chunk], meta, chroma_collection)

    results = search(query_embedding=[0.5, 0.5, 0.5, 0.5], collection=chroma_collection, top_k=1)

    assert len(results) == 1
    assert results[0].title is None
    assert results[0].author is None


def test_delete_document_removes_only_its_chunks(chroma_collection: Collection) -> None:
    """Verify that delete_document removes only the chunks of the specified document_id."""
    meta1 = DocumentMetadata(document_id="doc-to-delete", source_type="pdf", source="doc1.pdf")
    meta2 = DocumentMetadata(document_id="doc-to-keep", source_type="pdf", source="doc2.pdf")

    chunks1 = _create_sample_embedded_chunks("doc-to-delete", count=3)
    chunks2 = _create_sample_embedded_chunks("doc-to-keep", count=2)

    store_embedded_chunks(chunks1, meta1, chroma_collection)
    store_embedded_chunks(chunks2, meta2, chroma_collection)
    assert chroma_collection.count() == 5

    deleted_count = delete_document("doc-to-delete", chroma_collection)

    assert deleted_count == 3
    assert chroma_collection.count() == 2
    assert _chunk_ids("doc-to-delete", chroma_collection) == []
    assert len(_chunk_ids("doc-to-keep", chroma_collection)) == 2


def test_store_embedded_chunks_empty_list_raises(chroma_collection: Collection) -> None:
    """Verify that calling store_embedded_chunks with an empty chunk list raises EmptyBatchError."""
    meta = DocumentMetadata(document_id="doc-empty", source_type="pdf", source="doc.pdf")
    with pytest.raises(EmptyBatchError):
        store_embedded_chunks([], meta, chroma_collection)


def test_get_or_create_collection_uses_cosine_space(chroma_collection: Collection) -> None:
    """Verify that collection metadata explicitly contains hnsw:space == cosine."""
    assert chroma_collection.metadata is not None
    assert chroma_collection.metadata.get("hnsw:space") == "cosine"


def test_store_embedded_chunks_wraps_upsert_failure(
    chroma_collection: Collection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that a failure during collection.upsert is wrapped in CollectionAccessError."""

    def failing_upsert(*args: object, **kwargs: object) -> None:
        raise ValueError("Simulated ChromaDB upsert failure")

    monkeypatch.setattr(chroma_collection, "upsert", failing_upsert)

    meta = DocumentMetadata(document_id="doc-fail", source_type="pdf", source="fail.pdf")
    chunks = _create_sample_embedded_chunks("doc-fail", count=1)

    with pytest.raises(CollectionAccessError) as exc_info:
        store_embedded_chunks(chunks, meta, chroma_collection)

    assert exc_info.value.collection_name == chroma_collection.name
    assert isinstance(exc_info.value.cause, ValueError)


def test_search_wraps_query_failure(
    chroma_collection: Collection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that a failure during collection.query is wrapped in CollectionAccessError."""
    meta = DocumentMetadata(document_id="doc-search-fail", source_type="pdf", source="f.pdf")
    chunks = _create_sample_embedded_chunks("doc-search-fail", count=1)
    store_embedded_chunks(chunks, meta, chroma_collection)

    def failing_query(*args: object, **kwargs: object) -> None:
        raise ValueError("Simulated ChromaDB query failure")

    monkeypatch.setattr(chroma_collection, "query", failing_query)

    with pytest.raises(CollectionAccessError):
        search(query_embedding=[1.0, 0.0, 0.0, 0.0], collection=chroma_collection, top_k=1)


def test_delete_document_wraps_failure(
    chroma_collection: Collection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that a failure during collection.get (within delete_document) is wrapped in CollectionAccessError."""
    meta = DocumentMetadata(document_id="doc-del-fail", source_type="pdf", source="f.pdf")
    chunks = _create_sample_embedded_chunks("doc-del-fail", count=1)
    store_embedded_chunks(chunks, meta, chroma_collection)

    def failing_get(*args: object, **kwargs: object) -> None:
        raise ValueError("Simulated ChromaDB get failure")

    monkeypatch.setattr(chroma_collection, "get", failing_get)

    with pytest.raises(CollectionAccessError):
        delete_document("doc-del-fail", chroma_collection)


def test_get_chroma_client_wraps_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that a PersistentClient initialization failure is wrapped in CollectionAccessError."""
    import chromadb

    def failing_persistent_client(*args: object, **kwargs: object) -> None:
        raise ValueError("Simulated ChromaDB client initialization failure")

    monkeypatch.setattr(chromadb, "PersistentClient", failing_persistent_client)

    with pytest.raises(CollectionAccessError):
        get_chroma_client(persist_directory=tmp_path / "unreachable_db")


def _single_chunk(index: int, page_start: int | None, page_end: int | None, vector: list[float]) -> EmbeddedChunk:
    text = f"Chunk {index} text."
    return EmbeddedChunk(
        chunk=TextChunk(
            index=index,
            text=text,
            start_offset=0,
            end_offset=len(text),
            char_count=len(text),
            page_start=page_start,
            page_end=page_end,
        ),
        embedding=vector,
        model_name="test",
        embedding_dim=4,
    )


def test_page_range_round_trips_through_the_store(chroma_collection: Collection) -> None:
    """Verify that page_start/page_end stored with a chunk come back on its search result."""
    meta = DocumentMetadata(document_id="paged-doc", source_type="pdf", source="paged.pdf")
    store_embedded_chunks(
        [_single_chunk(0, 3, 4, [1.0, 0.0, 0.0, 0.0]), _single_chunk(1, 7, 7, [0.0, 1.0, 0.0, 0.0])],
        meta,
        chroma_collection,
    )

    results = search([1.0, 0.0, 0.0, 0.0], chroma_collection, top_k=2)

    pages = {r.chunk_index: (r.page_start, r.page_end) for r in results}
    assert pages == {0: (3, 4), 1: (7, 7)}


def test_chunks_without_pages_are_stored_and_read_back_as_none(chroma_collection: Collection) -> None:
    """Web chunks (and chunks indexed before pages existed) have no page metadata keys."""
    meta = DocumentMetadata(document_id="web-doc", source_type="web", source="https://example.com")
    store_embedded_chunks([_single_chunk(0, None, None, [1.0, 0.0, 0.0, 0.0])], meta, chroma_collection)

    stored = chroma_collection.get(ids=["web-doc:0"], include=["metadatas"])["metadatas"][0]
    assert "page_start" not in stored and "page_end" not in stored

    [result] = search([1.0, 0.0, 0.0, 0.0], chroma_collection, top_k=1)
    assert (result.page_start, result.page_end) == (None, None)


def test_delete_chunks_from_removes_only_the_tail_of_one_document(chroma_collection: Collection) -> None:
    for doc_id in ("doc-a", "doc-b"):
        meta = DocumentMetadata(document_id=doc_id, source_type="pdf", source=f"{doc_id}.pdf")
        store_embedded_chunks(_create_sample_embedded_chunks(doc_id, count=5), meta, chroma_collection)

    assert delete_chunks_from("doc-a", 3, chroma_collection) == 2

    assert sorted(_chunk_ids("doc-a", chroma_collection)) == ["doc-a:0", "doc-a:1", "doc-a:2"]
    assert len(_chunk_ids("doc-b", chroma_collection)) == 5


def test_delete_chunks_from_beyond_the_last_chunk_deletes_nothing(chroma_collection: Collection) -> None:
    meta = DocumentMetadata(document_id="doc-a", source_type="pdf", source="a.pdf")
    store_embedded_chunks(_create_sample_embedded_chunks("doc-a", count=3), meta, chroma_collection)

    assert delete_chunks_from("doc-a", 3, chroma_collection) == 0
    assert chroma_collection.count() == 3


def test_delete_chunks_from_wraps_failure(chroma_collection: Collection, monkeypatch: pytest.MonkeyPatch) -> None:
    def failing_get(*args: object, **kwargs: object) -> None:
        raise ValueError("Simulated ChromaDB get failure")

    monkeypatch.setattr(chroma_collection, "get", failing_get)

    with pytest.raises(CollectionAccessError):
        delete_chunks_from("doc-a", 0, chroma_collection)


def test_has_chunks(chroma_collection: Collection) -> None:
    meta = DocumentMetadata(document_id="doc-a", source_type="pdf", source="a.pdf")
    store_embedded_chunks(_create_sample_embedded_chunks("doc-a", count=2), meta, chroma_collection)

    assert has_chunks("doc-a", chroma_collection) is True
    assert has_chunks("doc-b", chroma_collection) is False


def test_has_chunks_wraps_failure(chroma_collection: Collection, monkeypatch: pytest.MonkeyPatch) -> None:
    def failing_get(*args: object, **kwargs: object) -> None:
        raise ValueError("Simulated ChromaDB get failure")

    monkeypatch.setattr(chroma_collection, "get", failing_get)

    with pytest.raises(CollectionAccessError):
        has_chunks("doc-a", chroma_collection)
