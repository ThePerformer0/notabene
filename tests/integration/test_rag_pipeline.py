"""Integration tests for the RAG and summarization generation pipeline."""

import json
import os
from unittest.mock import MagicMock

import pytest

from notabene.processing.quote_matching import QuoteStatus
from notabene.generation import (
    CheckedQuote,
    Citation,
    OllamaBackend,
    RAGAnswer,
    StructuredSummary,
    answer_with_rag,
    summarize_document,
)
from notabene.storage.chroma_store import SearchResult


def test_search_then_rag_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify the end-to-end pipeline from search results through RAG generation and citation mapping."""
    search_results = [
        SearchResult(
            document_id="doc-attn-2017",
            source="/data/papers/attention.pdf",
            source_type="pdf",
            title="Attention Is All You Need",
            author="Vaswani et al.",
            chunk_index=3,
            text="The Transformer is the first transduction model relying entirely on self-attention.",
            score=0.94,
            distance=0.06,
        ),
        SearchResult(
            document_id="doc-bert-2018",
            source="/data/papers/bert.pdf",
            source_type="pdf",
            title="BERT: Pre-training of Deep Bidirectional Transformers",
            author="Devlin et al.",
            chunk_index=1,
            text="BERT is designed to pre-train deep bidirectional representations from unlabeled text.",
            score=0.88,
            distance=0.12,
        ),
    ]

    mock_llm_output = json.dumps(
        {
            "answer": "Selon [Source 1], le Transformer repose uniquement sur l'auto-attention. "
            "En complément, [Source 2] introduit BERT pour le pré-entraînement bidirectionnel.",
            "citations": [
                {"source": 1, "quote": "relying entirely on self-attention"},
                {"source": 2, "quote": "pre-train deep bidirectional representations"},
            ],
        }
    )

    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.message.content = mock_llm_output
    mock_client.chat.return_value = mock_response
    monkeypatch.setattr("ollama.Client", lambda **kwargs: mock_client)

    backend = OllamaBackend(model_name="llama3.1:8b")
    rag_answer: RAGAnswer = answer_with_rag(
        question="Quelle est la contribution principale du Transformer et de BERT ?",
        search_results=search_results,
        backend=backend,
    )

    assert isinstance(rag_answer, RAGAnswer)
    assert rag_answer.context_chunks_used == 2
    assert len(rag_answer.citations) == 2

    # Check that Citation 1 matches SearchResult 1
    assert rag_answer.citations[0] == Citation(
        document_id="doc-attn-2017",
        title="Attention Is All You Need",
        source="/data/papers/attention.pdf",
        chunk_index=3,
        source_number=1,
        quotes=(CheckedQuote("relying entirely on self-attention", QuoteStatus.VERIFIED, 1.0),),
        chunk_text=search_results[0].text,
    )

    # Check that Citation 2 matches SearchResult 2
    assert rag_answer.citations[1] == Citation(
        document_id="doc-bert-2018",
        title="BERT: Pre-training of Deep Bidirectional Transformers",
        source="/data/papers/bert.pdf",
        chunk_index=1,
        source_number=2,
        quotes=(CheckedQuote("pre-train deep bidirectional representations", QuoteStatus.VERIFIED, 1.0),),
        chunk_text=search_results[1].text,
    )
    # The JSON schema reached the Ollama client as its `format` constraint.
    assert set(mock_client.chat.call_args.kwargs["format"]["properties"]) == {"answer", "citations"}


@pytest.mark.skipif(
    not os.environ.get("NOTABENE_RUN_OLLAMA_TESTS"),
    reason="Requires local Ollama server running with a model pulled (set NOTABENE_RUN_OLLAMA_TESTS=1)",
)
def test_real_ollama_smoke() -> None:
    """Smoke test running against a live local Ollama server."""
    backend = OllamaBackend()
    assert backend.is_available() is True, "Local Ollama server is not running on localhost:11434"

    sample_text = (
        "Transformers have revolutionized natural language processing by replacing recurrent layers "
        "with multi-head self-attention mechanisms. However, the quadratic complexity in sequence length "
        "remains a primary bottleneck for processing long contexts."
    )

    summary: StructuredSummary = summarize_document(sample_text, backend=backend)

    assert isinstance(summary, StructuredSummary)
    assert summary.problem != ""
    assert summary.method != ""
    assert summary.key_result != ""
    assert summary.limitations != ""
