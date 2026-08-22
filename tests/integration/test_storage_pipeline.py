"""Integration tests for the complete chunking -> embedding -> storage -> search pipeline."""

from pathlib import Path

import numpy as np
import pytest

from notabene.processing.chunking import chunk_text
from notabene.processing.embeddings import _load_model, embed_chunks
from notabene.storage.chroma_store import (
    DocumentMetadata,
    get_chroma_client,
    get_or_create_collection,
    search,
    store_embedded_chunks,
)


@pytest.fixture(autouse=True)
def clear_model_cache() -> None:
    """Ensure the model cache is wiped before integration tests."""
    _load_model.cache_clear()


def test_full_pipeline_chunk_embed_store_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that chunking, embedding, persistent storage, and vector retrieval execute seamlessly."""
    raw_document = (
        "Artificial Intelligence in Academic Research\n\n"
        "Modern academic tools leverage dense retrieval and semantic search over research papers.\n\n"
        "Local RAG pipelines guarantee privacy and eliminate reliance on third-party cloud APIs.\n\n"
        "Vector databases index passages efficiently with approximate nearest neighbor graphs."
    )

    # 1. Fast Mock Model generating deterministic distinct vectors per text
    class DeterministicMockModel:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self.dim = 8

        def get_sentence_embedding_dimension(self) -> int:
            return self.dim

        def encode(self, sentences: list[str], **kwargs: object) -> np.ndarray:
            vecs = []
            for s in sentences:
                # Create distinctive vector based on content presence
                vec = np.zeros(self.dim, dtype=np.float32)
                if "privacy" in s.lower() or "local rag" in s.lower():
                    vec[0] = 1.0  # Unique peak for privacy passage
                elif "dense retrieval" in s.lower():
                    vec[1] = 1.0
                elif "graphs" in s.lower() or "databases" in s.lower():
                    vec[2] = 1.0
                else:
                    vec[3] = 1.0
                norms = np.linalg.norm(vec)
                vecs.append(vec / (norms if norms > 0 else 1.0))
            return np.array(vecs, dtype=np.float32)

    monkeypatch.setattr(
        "notabene.processing.embeddings.SentenceTransformer",
        DeterministicMockModel,
    )

    # 2. Chunk text
    chunks = chunk_text(raw_document, chunk_size=100, chunk_overlap=15)
    assert len(chunks) >= 3

    # 3. Embed chunks
    embedded_chunks = embed_chunks(chunks)
    assert len(embedded_chunks) == len(chunks)

    # 4. Store in ChromaDB
    meta = DocumentMetadata(
        document_id="paper-ai-2026",
        source_type="pdf",
        source="/docs/ai_academic_2026.pdf",
        title="Artificial Intelligence in Academic Research",
        author="NotaBene Research Group",
    )
    client = get_chroma_client(persist_directory=tmp_path / "integration_chroma_db")
    collection = get_or_create_collection(client, collection_name="academic_papers")

    stored_count = store_embedded_chunks(embedded_chunks, meta, collection)
    assert stored_count == len(embedded_chunks)
    assert collection.count() == len(embedded_chunks)

    # 5. Search with target query vector targeting the privacy passage (peak at index 0)
    query_vector = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    results = search(query_vector, collection=collection, top_k=2)

    assert len(results) >= 1
    top_result = results[0]

    assert top_result.document_id == "paper-ai-2026"
    assert top_result.title == "Artificial Intelligence in Academic Research"
    assert top_result.author == "NotaBene Research Group"
    assert top_result.source_type == "pdf"
    assert top_result.source == "/docs/ai_academic_2026.pdf"
    assert "privacy" in top_result.text.lower()
    assert abs(top_result.score - 1.0) < 1e-4
