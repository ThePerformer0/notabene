"""Integration tests for the text chunking and embedding pipeline in NotaBene."""

import os

import numpy as np
import pytest

from notabene.processing.chunking import chunk_text
from notabene.processing.embeddings import (
    DEFAULT_MODEL_NAME,
    EmbeddedChunk,
    _load_model,
    embed_chunks,
    embed_query,
)


@pytest.fixture(autouse=True)
def clear_model_cache() -> None:
    """Fixture ensuring the LRU model cache is clean for each pipeline integration test."""
    _load_model.cache_clear()


def test_chunking_then_embedding_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that chunk_text followed by embed_chunks preserves ordering and metadata coherence."""
    document = (
        "Dense passage retrieval enables fast semantic lookup over massive corpora.\n\n"
        "Vector embeddings represent high-dimensional semantic spaces where geometric closeness "
        "corresponds to topical similarity.\n\n"
        "Hierarchical boundary chunking prevents sentence fragmentation and preserves full contextual cues."
    )

    # Fast mock for the embedding model in CI/offline pipeline tests
    class PipelineMockModel:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self.dim = 32

        def get_sentence_embedding_dimension(self) -> int:
            return self.dim

        def encode(self, sentences: list[str], **kwargs: object) -> np.ndarray:
            vecs = np.ones((len(sentences), self.dim), dtype=np.float32)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            return vecs / norms

    monkeypatch.setattr(
        "notabene.processing.embeddings.SentenceTransformer",
        PipelineMockModel,
    )

    chunks = chunk_text(document, chunk_size=120, chunk_overlap=20)
    assert len(chunks) >= 3

    embedded_chunks = embed_chunks(chunks, batch_size=4)

    assert len(embedded_chunks) == len(chunks)
    for i, (orig_chunk, emb_chunk) in enumerate(zip(chunks, embedded_chunks)):
        assert emb_chunk.chunk == orig_chunk
        assert emb_chunk.chunk.index == i
        assert len(emb_chunk.embedding) == 32
        assert emb_chunk.embedding_dim == 32


@pytest.mark.skipif(
    not os.environ.get("NOTABENE_RUN_MODEL_TESTS"),
    reason="Real model download and inference disabled by default. Set NOTABENE_RUN_MODEL_TESTS=1 to run.",
)
def test_real_model_embedding_smoke() -> None:
    """Smoke test running the actual multilingual-e5-base model when explicitly enabled."""
    sample_text = (
        "NotaBene is a local academic research assistant.\n\n"
        "It indexes PDF documents and web articles with dense vector embeddings."
    )

    chunks = chunk_text(sample_text, chunk_size=200, chunk_overlap=30)
    embedded = embed_chunks(chunks, model_name=DEFAULT_MODEL_NAME, use_e5_prefixes=True)

    assert len(embedded) == len(chunks)
    for emb in embedded:
        assert isinstance(emb, EmbeddedChunk)
        assert emb.embedding_dim == 768
        assert len(emb.embedding) == 768

        # Verify unit norm of the normalized vector
        vec_norm = float(np.linalg.norm(np.array(emb.embedding)))
        assert abs(vec_norm - 1.0) < 1e-3

    # Smoke test for embed_query
    query_vec = embed_query("What is NotaBene?", model_name=DEFAULT_MODEL_NAME, use_e5_prefixes=True)
    assert len(query_vec) == 768
    query_norm = float(np.linalg.norm(np.array(query_vec)))
    assert abs(query_norm - 1.0) < 1e-3
