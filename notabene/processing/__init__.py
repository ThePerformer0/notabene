"""Processing package for NotaBene: text segmentation, chunking, and transformations."""

from notabene.processing.chunking import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    TextChunk,
    chunk_text,
)
from notabene.processing.exceptions import (
    ChunkingError,
    EmptyTextError,
    InvalidChunkConfigError,
)

__all__ = [
    "DEFAULT_CHUNK_OVERLAP",
    "DEFAULT_CHUNK_SIZE",
    "TextChunk",
    "chunk_text",
    "ChunkingError",
    "EmptyTextError",
    "InvalidChunkConfigError",
]
