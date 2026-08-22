"""Embedding generation module for NotaBene using sentence-transformers.

This module converts TextChunk objects and user search queries into dense,
normalized numerical embedding vectors using SentenceTransformer models (with
first-class support for the multilingual-e5 family and its required prefixes).
"""

from dataclasses import dataclass
from functools import lru_cache
import logging
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer
import torch

from notabene.processing.chunking import TextChunk
from notabene.processing.exceptions import (
    EmbeddingDimensionMismatchError,
    EmptyInputError,
    ModelLoadError,
)

logger = logging.getLogger("notabene.processing.embeddings")

DEFAULT_MODEL_NAME: str = "intfloat/multilingual-e5-base"
DEFAULT_BATCH_SIZE: int = 32
_E5_QUERY_PREFIX: str = "query: "
_E5_PASSAGE_PREFIX: str = "passage: "
_MODEL_CACHE_MAX_SIZE: int = 4


@dataclass(frozen=True)
class EmbeddedChunk:
    """Represents a text chunk paired with its dense vector embedding.

    Attributes:
        chunk: Source TextChunk instance.
        embedding: Normalized dense embedding vector as list of floats.
        model_name: Name of the SentenceTransformer model used.
        embedding_dim: Dimension (length) of the embedding vector.
    """

    chunk: TextChunk
    embedding: list[float]
    model_name: str
    embedding_dim: int


def _resolve_device(device: str | None) -> str:
    """Determine the hardware execution device (CUDA GPU or CPU).

    If an explicit device string is provided by the caller, it is returned
    directly without recalculation.

    Args:
        device: Optional explicit device string (e.g. 'cuda', 'cpu', 'cuda:0').

    Returns:
        Selected hardware device string.
    """
    if device is not None:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=_MODEL_CACHE_MAX_SIZE)
def _load_model(model_name: str, device: str) -> SentenceTransformer:
    """Load and cache a SentenceTransformer model instance on the specified device.

    Loads the model once per (model_name, device) combination and caches it in memory
    using an LRU cache to prevent expensive redundant reloads.

    Args:
        model_name: HuggingFace model identifier or local weights directory.
        device: Hardware device to load model onto ('cpu' or 'cuda').

    Returns:
        Cached SentenceTransformer model instance.

    Raises:
        ModelLoadError: If loading fails due to network, OS, or model value errors.
    """
    logger.info(
        "Loading embedding model '%s' on device '%s' (this may take a few seconds on initial run)...",
        model_name,
        device,
    )
    try:
        model = SentenceTransformer(model_name, device=device)
    except (OSError, ValueError) as err:
        logger.warning("Failed to initialize SentenceTransformer '%s': %s", model_name, err)
        raise ModelLoadError(model_name, cause=err) from err

    dim = model.get_sentence_embedding_dimension() or 0
    logger.info("Successfully loaded embedding model '%s' (embedding_dim=%d)", model_name, dim)
    return model


def embed_chunks(
    chunks: list[TextChunk],
    model_name: str = DEFAULT_MODEL_NAME,
    batch_size: int = DEFAULT_BATCH_SIZE,
    device: str | None = None,
    use_e5_prefixes: bool = True,
) -> list[EmbeddedChunk]:
    """Encode a list of TextChunk objects into dense normalized embedding vectors.

    Performs batched encoding across all chunks in a single pass to maximize
    throughput on CPU/GPU hardware.

    Args:
        chunks: List of TextChunk objects to embed.
        model_name: SentenceTransformer model name or path (default: multilingual-e5-base).
        batch_size: Batch size for parallel vector encoding (default: 32).
        device: Optional explicit hardware device ('cpu', 'cuda').
        use_e5_prefixes: Whether to prepend 'passage: ' prefix to each chunk text.

    Returns:
        List of EmbeddedChunk dataclass instances in matching order.

    Raises:
        EmptyInputError: If chunks list is empty.
        ModelLoadError: If the model cannot be loaded.
        EmbeddingDimensionMismatchError: If generated vector dimension does not match model dimension.
    """
    if not chunks:
        logger.warning("embed_chunks called with empty chunks list")
        raise EmptyInputError("Cannot embed an empty list of TextChunk objects.")

    resolved_device = _resolve_device(device)
    model = _load_model(model_name, resolved_device)
    expected_dim = model.get_sentence_embedding_dimension()

    texts_to_encode = [
        f"{_E5_PASSAGE_PREFIX}{chunk.text}" if use_e5_prefixes else chunk.text
        for chunk in chunks
    ]

    logger.debug(
        "Encoding %d chunks with model '%s' (batch_size=%d, use_e5_prefixes=%s)",
        len(chunks),
        model_name,
        batch_size,
        use_e5_prefixes,
    )

    raw_embeddings: Any = model.encode(
        texts_to_encode,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    if isinstance(raw_embeddings, np.ndarray):
        embeddings_list: list[list[float]] = raw_embeddings.tolist()
    else:
        embeddings_list = [list(map(float, vec)) for vec in raw_embeddings]

    embedded_chunks: list[EmbeddedChunk] = []
    for chunk, vec in zip(chunks, embeddings_list):
        actual_dim = len(vec)
        if expected_dim is not None and expected_dim > 0 and actual_dim != expected_dim:
            logger.warning(
                "Embedding dimension mismatch: model reports %d, vector has %d",
                expected_dim,
                actual_dim,
            )
            raise EmbeddingDimensionMismatchError(expected_dim, actual_dim, model_name)

        embedded_chunks.append(
            EmbeddedChunk(
                chunk=chunk,
                embedding=vec,
                model_name=model_name,
                embedding_dim=actual_dim,
            )
        )

    logger.debug(
        "Successfully embedded %d chunks (dim=%d)",
        len(embedded_chunks),
        embedded_chunks[0].embedding_dim if embedded_chunks else 0,
    )
    return embedded_chunks


def embed_query(
    query: str,
    model_name: str = DEFAULT_MODEL_NAME,
    device: str | None = None,
    use_e5_prefixes: bool = True,
) -> list[float]:
    """Encode a single search query string into a dense normalized embedding vector.

    Args:
        query: User search query or question text.
        model_name: SentenceTransformer model name or path (default: multilingual-e5-base).
        device: Optional explicit hardware device ('cpu', 'cuda').
        use_e5_prefixes: Whether to prepend 'query: ' prefix to the query text.

    Returns:
        Normalized embedding vector as list of floats.

    Raises:
        EmptyInputError: If query is empty or only whitespace.
        ModelLoadError: If the model cannot be loaded.
        EmbeddingDimensionMismatchError: If generated vector dimension does not match model dimension.
    """
    if not isinstance(query, str) or not query.strip():
        logger.warning("embed_query called with empty or blank query string")
        raise EmptyInputError("Search query string cannot be empty or only whitespace.")

    resolved_device = _resolve_device(device)
    model = _load_model(model_name, resolved_device)
    expected_dim = model.get_sentence_embedding_dimension()

    text_to_encode = f"{_E5_QUERY_PREFIX}{query.strip()}" if use_e5_prefixes else query.strip()
    logger.debug("Encoding query with model '%s' (use_e5_prefixes=%s)", model_name, use_e5_prefixes)

    raw_embedding: Any = model.encode(
        [text_to_encode],
        batch_size=1,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    if isinstance(raw_embedding, np.ndarray):
        vec: list[float] = raw_embedding[0].tolist()
    else:
        vec = list(map(float, raw_embedding[0]))

    actual_dim = len(vec)
    if expected_dim is not None and expected_dim > 0 and actual_dim != expected_dim:
        logger.warning(
            "Embedding dimension mismatch on query: model reports %d, vector has %d",
            expected_dim,
            actual_dim,
        )
        raise EmbeddingDimensionMismatchError(expected_dim, actual_dim, model_name)

    return vec
