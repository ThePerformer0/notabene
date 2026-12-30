"""Local persistent ChromaDB storage and similarity search module for NotaBene."""

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
import chromadb.errors

from notabene.processing.embeddings import EmbeddedChunk
from notabene.storage.exceptions import (
    CollectionAccessError,
    EmptyBatchError,
)

logger = logging.getLogger("notabene.storage.chroma_store")

DEFAULT_PERSIST_DIR: str = "data/chroma_db"
DEFAULT_COLLECTION_NAME: str = "notabene_documents"


@dataclass(frozen=True)
class DocumentMetadata:
    """Provenance metadata attached to each chunk of an ingested document.

    Attributes:
        document_id: Unique, stable document hash identifier (e.g. SHA-256).
        source_type: Document origin type ('pdf' or 'web').
        source: File path or web URL of the origin document.
        title: Document title or None if unavailable.
        author: Author/creator name or None if unavailable.
    """

    document_id: str
    source_type: str
    source: str
    title: str | None = None
    author: str | None = None


@dataclass(frozen=True)
class SearchResult:
    """Structured search result retrieved via vector similarity search.

    Attributes:
        document_id: Unique identifier of the source document.
        source: File path or web URL of origin.
        source_type: Origin type ('pdf' or 'web').
        title: Document title or None.
        author: Document author or None.
        chunk_index: 0-indexed position of the chunk in the source document.
        text: Text content of the chunk.
        score: Cosine similarity score (1.0 = identical, 0.0 = orthogonal).
        distance: Raw cosine distance returned by ChromaDB.
        page_start: 1-indexed first page of the chunk, or None when unknown
            (web pages, or documents indexed before pages were recorded).
        page_end: 1-indexed last page of the chunk, or None when unknown.
    """

    document_id: str
    source: str
    source_type: str
    title: str | None
    author: str | None
    chunk_index: int
    text: str
    score: float
    distance: float
    page_start: int | None = None
    page_end: int | None = None


@dataclass(frozen=True)
class IndexedDocumentSummary:
    """Summary of an indexed document in the vector store.

    Attributes:
        document_id: Unique document identifier hash.
        source_type: Document origin type ('pdf' or 'web').
        source: File path or URL of the origin document.
        title: Document title or None.
        author: Document author or None.
        chunk_count: Total number of indexed chunks belonging to this document.
    """

    document_id: str
    source_type: str
    source: str
    title: str | None
    author: str | None
    chunk_count: int


def _optional_int(value: Any) -> int | None:
    """Convert an optional metadata value to int, keeping None for missing keys."""
    return None if value is None else int(value)


def get_chroma_client(persist_directory: str | Path = DEFAULT_PERSIST_DIR) -> ClientAPI:
    """Create or retrieve a persistent local ChromaDB client.

    Ensures the target persistence directory exists on disk before initializing.

    Args:
        persist_directory: Filesystem path to the local persistence directory.

    Returns:
        Persistent ChromaDB ClientAPI instance.

    Raises:
        CollectionAccessError: If directory creation or client initialization fails.
    """
    path_obj = Path(persist_directory)
    try:
        path_obj.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(path_obj))
    except (OSError, ValueError, chromadb.errors.ChromaError) as err:
        logger.warning("Failed to initialize ChromaDB PersistentClient at '%s': %s", persist_directory, err)
        raise CollectionAccessError(str(persist_directory), f"Failed to initialize ChromaDB client: {err}", cause=err) from err

    logger.debug("Initialized ChromaDB client at '%s'", path_obj.resolve())
    return client


def get_or_create_collection(
    client: ClientAPI,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> Collection:
    """Retrieve or create a ChromaDB collection configured explicitly in cosine space.

    Args:
        client: Active ChromaDB ClientAPI instance.
        collection_name: Name of the collection (default: 'notabene_documents').

    Returns:
        ChromaDB Collection instance configured with hnsw:space=cosine.

    Raises:
        CollectionAccessError: If accessing or creating the collection fails.
    """
    try:
        collection = client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
    except (OSError, ValueError, chromadb.errors.ChromaError) as err:
        logger.warning("Failed to get or create ChromaDB collection '%s': %s", collection_name, err)
        raise CollectionAccessError(collection_name, f"Failed to get or create collection: {err}", cause=err) from err

    logger.debug("Obtained collection '%s' with cosine distance space", collection_name)
    return collection


def document_exists(document_id: str, collection: Collection) -> bool:
    """Check if any chunks belonging to document_id are already indexed in the collection.

    Args:
        document_id: Unique document identifier hash to query.
        collection: Target ChromaDB collection.

    Returns:
        True if at least one chunk for document_id exists in storage, False otherwise.

    Raises:
        CollectionAccessError: If the existence check query fails.
    """
    try:
        results = collection.get(where={"document_id": document_id}, limit=1)
    except (OSError, ValueError, chromadb.errors.ChromaError) as err:
        logger.warning("Failed to check document existence for '%s': %s", document_id, err)
        raise CollectionAccessError(
            collection.name, f"Failed to check document existence: {err}", cause=err
        ) from err

    found = len(results.get("ids", [])) > 0
    logger.debug("Document existence check for '%s': %s", document_id, found)
    return found


def store_embedded_chunks(
    embedded_chunks: list[EmbeddedChunk],
    metadata: DocumentMetadata,
    collection: Collection,
) -> int:
    """Store a list of EmbeddedChunk objects with their document provenance metadata.

    Uses deterministic ID generation (`{document_id}:{chunk_index}`) and batched
    upsert to ensure idempotence and prevent duplicates.

    Args:
        embedded_chunks: List of EmbeddedChunk instances to store.
        metadata: DocumentMetadata provenance details.
        collection: Target ChromaDB collection.

    Returns:
        Number of chunks stored.

    Raises:
        EmptyBatchError: If embedded_chunks list is empty.
        CollectionAccessError: If storage operation fails.
    """
    if not embedded_chunks:
        logger.warning("store_embedded_chunks called with empty chunk list")
        raise EmptyBatchError()

    ids: list[str] = []
    embeddings: list[list[float]] = []
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []

    for ec in embedded_chunks:
        chunk_id = f"{metadata.document_id}:{ec.chunk.index}"
        ids.append(chunk_id)
        embeddings.append(ec.embedding)
        documents.append(ec.chunk.text)
        chunk_metadata: dict[str, Any] = {
            "document_id": metadata.document_id,
            "source_type": metadata.source_type,
            "source": metadata.source,
            "title": metadata.title if metadata.title is not None else "",
            "author": metadata.author if metadata.author is not None else "",
            "chunk_index": ec.chunk.index,
        }
        # Page keys are omitted when unknown: ChromaDB 0.5 rejects None values
        # (recent versions drop them), so omission works across supported versions.
        if ec.chunk.page_start is not None:
            chunk_metadata["page_start"] = ec.chunk.page_start
        if ec.chunk.page_end is not None:
            chunk_metadata["page_end"] = ec.chunk.page_end
        metadatas.append(chunk_metadata)

    logger.debug(
        "Upserting batch of %d chunks for document '%s' into collection '%s'",
        len(ids),
        metadata.document_id,
        collection.name,
    )

    try:
        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
    except (OSError, ValueError, chromadb.errors.ChromaError) as err:
        logger.warning("Failed to upsert chunks into ChromaDB: %s", err)
        raise CollectionAccessError(collection.name, f"Failed to upsert chunks: {err}", cause=err) from err

    logger.debug("Successfully stored %d chunks for document '%s'", len(ids), metadata.document_id)
    return len(ids)


def search(
    query_embedding: list[float],
    collection: Collection,
    top_k: int = 5,
    source_type: str | None = None,
) -> list[SearchResult]:
    """Search for the most semantically similar chunks against a query embedding vector.

    Args:
        query_embedding: Normalized query vector.
        collection: Target ChromaDB collection.
        top_k: Maximum number of search results to return (default: 5).
        source_type: Optional source filter ('pdf' or 'web').

    Returns:
        List of SearchResult objects ordered by descending similarity score.
    """
    total_docs = collection.count()
    if total_docs == 0:
        logger.debug("Search called on empty collection '%s'", collection.name)
        return []

    n_results = max(1, min(top_k, total_docs))
    where_clause = {"source_type": source_type} if source_type is not None else None

    logger.debug(
        "Executing similarity query on collection '%s' (top_k=%d, where=%s)",
        collection.name,
        n_results,
        where_clause,
    )

    try:
        query_output = collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_clause,
            include=["documents", "metadatas", "distances"],
        )
    except (OSError, ValueError, chromadb.errors.ChromaError) as err:
        logger.warning("ChromaDB query execution failed: %s", err)
        raise CollectionAccessError(collection.name, f"Failed to execute search query: {err}", cause=err) from err

    results: list[SearchResult] = []
    raw_ids = query_output.get("ids", [[]])[0]
    raw_docs = query_output.get("documents", [[]])[0]
    raw_metas = query_output.get("metadatas", [[]])[0]
    raw_distances = query_output.get("distances", [[]])[0]

    for doc_text, meta, dist in zip(raw_docs, raw_metas, raw_distances):
        raw_title = meta.get("title")
        raw_author = meta.get("author")
        title = raw_title if raw_title and str(raw_title).strip() else None
        author = raw_author if raw_author and str(raw_author).strip() else None
        score = 1.0 - float(dist)

        results.append(
            SearchResult(
                document_id=str(meta.get("document_id", "")),
                source=str(meta.get("source", "")),
                source_type=str(meta.get("source_type", "")),
                title=title,
                author=author,
                chunk_index=int(meta.get("chunk_index", 0)),
                text=str(doc_text),
                score=score,
                distance=float(dist),
                page_start=_optional_int(meta.get("page_start")),
                page_end=_optional_int(meta.get("page_end")),
            )
        )

    logger.debug("Search returned %d results", len(results))
    return results


def delete_document(document_id: str, collection: Collection) -> int:
    """Delete all chunks belonging to a document from the collection.

    Args:
        document_id: Unique document identifier hash to delete.
        collection: Target ChromaDB collection.

    Returns:
        Number of chunk records deleted.
    """
    try:
        existing = collection.get(where={"document_id": document_id})
        ids_to_delete = existing.get("ids", [])
        if not ids_to_delete:
            logger.debug("No chunks found to delete for document_id '%s'", document_id)
            return 0

        collection.delete(ids=ids_to_delete)
        logger.debug("Deleted %d chunks for document_id '%s'", len(ids_to_delete), document_id)
        return len(ids_to_delete)
    except (OSError, ValueError, chromadb.errors.ChromaError) as err:
        logger.warning("Failed to delete document '%s': %s", document_id, err)
        raise CollectionAccessError(collection.name, f"Failed to delete document: {err}", cause=err) from err


def list_documents(collection: Collection) -> list[IndexedDocumentSummary]:
    """List all distinct indexed documents with their chunk count and metadata.

    Fetches all metadata entries in a single request and aggregates them by document_id in Python.

    Args:
        collection: Target ChromaDB collection.

    Returns:
        List of IndexedDocumentSummary instances.

    Raises:
        CollectionAccessError: If accessing the collection fails.
    """
    total_chunks = collection.count()
    if total_chunks == 0:
        logger.debug("list_documents called on empty collection '%s'", collection.name)
        return []

    try:
        data = collection.get(include=["metadatas"])
    except (OSError, ValueError, chromadb.errors.ChromaError) as err:
        logger.warning("Failed to retrieve document metadata from collection '%s': %s", collection.name, err)
        raise CollectionAccessError(
            collection.name, f"Failed to list documents: {err}", cause=err
        ) from err

    metadatas = data.get("metadatas", []) or []
    grouped: dict[str, dict[str, Any]] = {}

    for meta in metadatas:
        if not meta:
            continue
        doc_id = str(meta.get("document_id", ""))
        if not doc_id:
            continue

        if doc_id not in grouped:
            raw_title = meta.get("title")
            raw_author = meta.get("author")
            title = str(raw_title).strip() if raw_title and str(raw_title).strip() else None
            author = str(raw_author).strip() if raw_author and str(raw_author).strip() else None

            grouped[doc_id] = {
                "document_id": doc_id,
                "source_type": str(meta.get("source_type", "")),
                "source": str(meta.get("source", "")),
                "title": title,
                "author": author,
                "chunk_count": 0,
            }
        grouped[doc_id]["chunk_count"] += 1

    summaries = [
        IndexedDocumentSummary(
            document_id=info["document_id"],
            source_type=info["source_type"],
            source=info["source"],
            title=info["title"],
            author=info["author"],
            chunk_count=info["chunk_count"],
        )
        for info in grouped.values()
    ]

    logger.debug("list_documents found %d distinct documents in collection '%s'", len(summaries), collection.name)
    return summaries


def get_document_full_text(document_id: str, collection: Collection) -> str:
    """Retrieve and reconstruct the full text of an indexed document by concatenating its chunks in order.

    Args:
        document_id: Unique document identifier hash to fetch.
        collection: Target ChromaDB collection.

    Returns:
        Reconstructed document text or empty string if document_id is not found.

    Raises:
        CollectionAccessError: If querying the collection fails.
    """
    try:
        results = collection.get(
            where={"document_id": document_id},
            include=["documents", "metadatas"],
        )
    except (OSError, ValueError, chromadb.errors.ChromaError) as err:
        logger.warning("Failed to fetch full text for document '%s': %s", document_id, err)
        raise CollectionAccessError(
            collection.name, f"Failed to retrieve document full text: {err}", cause=err
        ) from err

    docs = results.get("documents", []) or []
    metas = results.get("metadatas", []) or []

    if not docs:
        logger.debug("No chunks found for document_id '%s'", document_id)
        return ""

    indexed_chunks: list[tuple[int, str]] = []
    for doc, meta in zip(docs, metas):
        chunk_idx = int(meta.get("chunk_index", 0)) if meta else 0
        indexed_chunks.append((chunk_idx, str(doc)))

    # Sort strictly by chunk_index to ensure deterministic ordering
    indexed_chunks.sort(key=lambda item: item[0])
    full_text = "\n\n".join(chunk_text for _, chunk_text in indexed_chunks)

    logger.debug(
        "Reconstructed %d chunks for document_id '%s' (%d characters)",
        len(indexed_chunks),
        document_id,
        len(full_text),
    )
    return full_text
