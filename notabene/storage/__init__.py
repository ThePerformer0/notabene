"""Storage package for NotaBene: persistent ChromaDB vector store and metadata management."""

from notabene.storage.chroma_store import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_PERSIST_DIR,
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
    StorageError,
)

__all__ = [
    "DEFAULT_PERSIST_DIR",
    "DEFAULT_COLLECTION_NAME",
    "DocumentMetadata",
    "IndexedDocumentSummary",
    "SearchResult",
    "get_chroma_client",
    "get_or_create_collection",
    "document_exists",
    "store_embedded_chunks",
    "search",
    "delete_document",
    "list_documents",
    "get_document_full_text",
    "StorageError",
    "EmptyBatchError",
    "CollectionAccessError",
]
