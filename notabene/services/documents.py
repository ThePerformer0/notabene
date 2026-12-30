"""Operations on documents already in the library: removal and index rebuild.

The SQLite library is the source of truth and the ChromaDB collection a
derived index, so the index of every library document can be rebuilt from the
library, for instance after changing the chunk size.
"""

from collections.abc import Callable
from dataclasses import dataclass
import logging

from chromadb.api.models.Collection import Collection

from notabene.library import Library, LibraryDocument
from notabene.processing.page_mapping import PAGE_SEPARATOR
from notabene.services.ingestion import _index_text
from notabene.storage import DocumentMetadata, delete_chunks_from, delete_document

logger = logging.getLogger("notabene.services.documents")


@dataclass(frozen=True)
class RemovalResult:
    """Outcome of a document removal.

    Attributes:
        document_id: Identifier of the document that was asked to be removed.
        was_recorded: True if the document was in the library.
        chunk_count: Number of chunks deleted from the vector index.
    """

    document_id: str
    was_recorded: bool
    chunk_count: int

    @property
    def found(self) -> bool:
        """True if anything was deleted from either store."""
        return self.was_recorded or self.chunk_count > 0


def remove_document(document_id: str, collection: Collection, library: Library) -> RemovalResult:
    """Remove a document from the vector index and from the library.

    The index is cleaned first: if the library deletion then fails, the
    document stays listed but unsearchable, which a reindex repairs. The
    reverse order could leave chunks that no listed document owns.

    Args:
        document_id: Full identifier of the document.
        collection: ChromaDB collection.
        library: Document library.

    Returns:
        RemovalResult telling what was deleted.

    Raises:
        StorageError: If the vector index cannot be written.
        LibraryError: If the library cannot be written.
    """
    chunk_count = delete_document(document_id, collection)
    was_recorded = library.delete_document(document_id)
    logger.info("Removed document %s (%d chunks, recorded=%s)", document_id[:12], chunk_count, was_recorded)
    return RemovalResult(document_id=document_id, was_recorded=was_recorded, chunk_count=chunk_count)


@dataclass(frozen=True)
class ReindexProgress:
    """Notification sent before each document is re-indexed.

    Attributes:
        position: 1-indexed position of the document in the rebuild.
        total: Number of documents to re-index.
        document: The document about to be re-indexed.
    """

    position: int
    total: int
    document: LibraryDocument


@dataclass(frozen=True)
class ReindexResult:
    """Outcome of an index rebuild.

    Attributes:
        document_count: Number of documents re-indexed.
        chunk_count: Number of chunks written for those documents.
        removed_chunk_count: Leftover chunks of the previous indexing removed
            (when a document now yields fewer chunks than before).
    """

    document_count: int
    chunk_count: int
    removed_chunk_count: int


def reindex_library(
    library: Library,
    collection: Collection,
    *,
    on_progress: Callable[[ReindexProgress], None] | None = None,
) -> ReindexResult:
    """Rebuild the vector index of every library document from its stored text.

    Chunks are written into the existing collection, so an embedding model
    with a different vector size needs a new collection.

    No document is downloaded or extracted again. Documents are processed one
    at a time: new chunks are written over the old ones (same ids), then the
    old chunks left over beyond the new count are deleted. Hence:

    - chunks of documents the library does not hold (indexed before the
      library existed) are never touched, so nothing unrecoverable is lost;
    - if the rebuild fails midway, every document keeps a complete set of
      chunks, old or new, and stays searchable.

    Args:
        library: Document library (source of truth).
        collection: ChromaDB collection to rebuild.
        on_progress: Optional callback notified before each document.

    Returns:
        ReindexResult with the document and chunk counts.

    Raises:
        StorageError: If the vector index cannot be written.
        EmbeddingError: If the embedding model fails.
        LibraryError: If the library cannot be read or written.
    """
    documents = library.list_documents()

    total_chunks = 0
    removed = 0
    for position, document in enumerate(documents, start=1):
        if on_progress is not None:
            on_progress(ReindexProgress(position=position, total=len(documents), document=document))

        texts = library.get_texts(document.document_id)
        metadata = DocumentMetadata(
            document_id=document.document_id,
            source_type=document.source_type,
            source=document.source,
            title=document.title,
            author=document.author,
        )
        chunk_count = _index_text(
            PAGE_SEPARATOR.join(texts),
            metadata,
            collection,
            None,
            page_texts=texts if document.is_paginated else None,
        )
        removed += delete_chunks_from(document.document_id, chunk_count, collection)
        library.set_chunk_count(document.document_id, chunk_count)
        total_chunks += chunk_count

    logger.info("Rebuilt index: %d documents, %d chunks (%d removed)", len(documents), total_chunks, removed)
    return ReindexResult(document_count=len(documents), chunk_count=total_chunks, removed_chunk_count=removed)
