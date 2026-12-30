"""Storage package for NotaBene: persistent ChromaDB vector store and metadata management."""

from notabene.storage.chroma_store import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_PERSIST_DIR,
    DocumentMetadata,
    delete_chunks_from,
    has_chunks,
    SearchResult,
    delete_document,
    get_chroma_client,
    get_or_create_collection,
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
    "SearchResult",
    "get_chroma_client",
    "get_or_create_collection",
    "store_embedded_chunks",
    "search",
    "delete_document",
    "delete_chunks_from",
    "has_chunks",
    "StorageError",
    "EmptyBatchError",
    "CollectionAccessError",
]
