"""Processing package for NotaBene: text segmentation, chunking, and embeddings."""

from notabene.processing.chunking import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    TextChunk,
    chunk_text,
)
from notabene.processing.embeddings import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_MODEL_NAME,
    EmbeddedChunk,
    embed_chunks,
    embed_query,
)
from notabene.processing.page_mapping import (
    assign_pages,
    format_chunk_location,
    format_page_range,
)
from notabene.processing.exceptions import (
    ChunkingError,
    EmbeddingDimensionMismatchError,
    EmbeddingError,
    EmptyInputError,
    EmptyTextError,
    InvalidChunkConfigError,
    ModelLoadError,
)

__all__ = [
    # Chunking
    "DEFAULT_CHUNK_OVERLAP",
    "DEFAULT_CHUNK_SIZE",
    "TextChunk",
    "chunk_text",
    "ChunkingError",
    "EmptyTextError",
    "InvalidChunkConfigError",
    # Page attribution
    "assign_pages",
    "format_chunk_location",
    "format_page_range",
    # Embeddings
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_MODEL_NAME",
    "EmbeddedChunk",
    "embed_chunks",
    "embed_query",
    "EmbeddingError",
    "ModelLoadError",
    "EmptyInputError",
    "EmbeddingDimensionMismatchError",
]
