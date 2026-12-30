"""Unit tests for notabene.storage.chroma_store module using real isolated ChromaDB instances."""

from pathlib import Path

import chromadb
from chromadb.api.models.Collection import Collection
import pytest

from notabene.processing.chunking import TextChunk
from notabene.processing.embeddings import EmbeddedChunk
from notabene.storage.chroma_store import (
    DocumentMetadata,
    IndexedDocumentSummary,
    SearchResult,
    delete_document,
    document_exists,
    get_chroma_client,
    get_document_full_text,
    get_or_create_collection,
    list_documents,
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


def test_document_exists_true_after_store_false_before(chroma_collection: Collection) -> None:
    """Verify document_exists returns False before ingestion and True after ingestion."""
    doc_id = "doc-existence-test"
    assert document_exists(doc_id, chroma_collection) is False

    meta = DocumentMetadata(document_id=doc_id, source_type="web", source="https://example.com/post")
    chunks = _create_sample_embedded_chunks(doc_id, count=2)
    store_embedded_chunks(chunks, meta, chroma_collection)

    assert document_exists(doc_id, chroma_collection) is True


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
    assert document_exists("doc-to-delete", chroma_collection) is False
    assert document_exists("doc-to-keep", chroma_collection) is True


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


def test_document_exists_wraps_failure_instead_of_swallowing(
    chroma_collection: Collection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that document_exists raises CollectionAccessError instead of silently returning False."""

    def failing_get(*args: object, **kwargs: object) -> None:
        raise ValueError("Simulated ChromaDB get failure")

    monkeypatch.setattr(chroma_collection, "get", failing_get)

    with pytest.raises(CollectionAccessError):
        document_exists("any-doc-id", chroma_collection)


def test_get_chroma_client_wraps_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that a PersistentClient initialization failure is wrapped in CollectionAccessError."""
    import chromadb

    def failing_persistent_client(*args: object, **kwargs: object) -> None:
        raise ValueError("Simulated ChromaDB client initialization failure")

    monkeypatch.setattr(chromadb, "PersistentClient", failing_persistent_client)

    with pytest.raises(CollectionAccessError):
        get_chroma_client(persist_directory=tmp_path / "unreachable_db")


def test_list_documents_groups_by_document_id_with_correct_chunk_count(
    chroma_collection: Collection,
) -> None:
    """Verify that list_documents groups records by document_id and accurately counts chunks."""
    meta1 = DocumentMetadata(
        document_id="doc-group-1",
        source_type="pdf",
        source="paper1.pdf",
        title="First Paper",
        author="Alice",
    )
    meta2 = DocumentMetadata(
        document_id="doc-group-2",
        source_type="web",
        source="https://blog.com/post2",
        title="Second Article",
        author="Bob",
    )

    chunks1 = _create_sample_embedded_chunks("doc-group-1", count=4)
    chunks2 = _create_sample_embedded_chunks("doc-group-2", count=2)

    store_embedded_chunks(chunks1, meta1, chroma_collection)
    store_embedded_chunks(chunks2, meta2, chroma_collection)

    summaries = list_documents(chroma_collection)

    assert len(summaries) == 2
    by_id = {s.document_id: s for s in summaries}

    assert "doc-group-1" in by_id
    assert by_id["doc-group-1"].chunk_count == 4
    assert by_id["doc-group-1"].source_type == "pdf"
    assert by_id["doc-group-1"].title == "First Paper"
    assert by_id["doc-group-1"].author == "Alice"

    assert "doc-group-2" in by_id
    assert by_id["doc-group-2"].chunk_count == 2
    assert by_id["doc-group-2"].source_type == "web"
    assert by_id["doc-group-2"].title == "Second Article"
    assert by_id["doc-group-2"].author == "Bob"


def test_list_documents_empty_collection_returns_empty_list(
    chroma_collection: Collection,
) -> None:
    """Verify that list_documents on an empty collection returns an empty list."""
    assert list_documents(chroma_collection) == []


def test_get_document_full_text_concatenates_in_chunk_index_order(
    chroma_collection: Collection,
) -> None:
    """Verify that get_document_full_text reconstructs text in ascending chunk_index order even if inserted out of order."""
    meta = DocumentMetadata(
        document_id="doc-ordered",
        source_type="pdf",
        source="ordered.pdf",
        title="Ordered Document",
    )

    chunk0 = EmbeddedChunk(
        chunk=TextChunk(index=0, text="First paragraph.", start_offset=0, end_offset=16, char_count=16),
        embedding=[0.1] * 4,
        model_name="test",
        embedding_dim=4,
    )
    chunk1 = EmbeddedChunk(
        chunk=TextChunk(index=1, text="Second paragraph.", start_offset=16, end_offset=33, char_count=17),
        embedding=[0.2] * 4,
        model_name="test",
        embedding_dim=4,
    )
    chunk2 = EmbeddedChunk(
        chunk=TextChunk(index=2, text="Third paragraph.", start_offset=33, end_offset=49, char_count=16),
        embedding=[0.3] * 4,
        model_name="test",
        embedding_dim=4,
    )

    # Insert in deliberately scrambled order: 2, 0, 1
    store_embedded_chunks([chunk2], meta, chroma_collection)
    store_embedded_chunks([chunk0], meta, chroma_collection)
    store_embedded_chunks([chunk1], meta, chroma_collection)

    full_text = get_document_full_text("doc-ordered", chroma_collection)

    expected = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
    assert full_text == expected


def test_get_document_full_text_unknown_id_returns_empty_string(
    chroma_collection: Collection,
) -> None:
    """Verify that get_document_full_text returns an empty string when document_id is not indexed."""
    assert get_document_full_text("nonexistent-doc-id", chroma_collection) == ""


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
