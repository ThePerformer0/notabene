"""Unit tests for notabene.generation.rag_service module using backend-agnostic test doubles."""

from dataclasses import dataclass, field
from typing import Any

import pytest

from notabene.generation.rag_service import (
    MAX_CONTEXT_CHUNKS,
    Citation,
    RAGAnswer,
    StructuredSummary,
    answer_with_rag,
    summarize_document,
)
from notabene.storage.chroma_store import SearchResult


@dataclass
class FakeBackend:
    """Simple test double implementing GenerationBackend protocol."""

    response_text: str = ""
    _model_name: str = "test-model-42"
    chat_calls: list[dict[str, Any]] = field(default_factory=list)
    available: bool = True

    @property
    def model_name(self) -> str:
        return self._model_name

    def is_available(self) -> bool:
        return self.available

    def chat(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        self.chat_calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "temperature": temperature,
            }
        )
        return self.response_text


def _create_mock_search_results(count: int) -> list[SearchResult]:
    """Helper to generate dummy SearchResult instances."""
    results: list[SearchResult] = []
    for i in range(count):
        results.append(
            SearchResult(
                document_id=f"doc-{i:03d}",
                source=f"/path/to/paper_{i}.pdf",
                source_type="pdf",
                title=f"Paper Title {i}",
                author=f"Author {i}",
                chunk_index=i,
                text=f"Textual content of chunk {i} describing experimental methods and findings.",
                score=0.95 - (i * 0.05),
                distance=0.05 + (i * 0.05),
            )
        )
    return results


def test_summarize_document_parses_well_formatted_response() -> None:
    """Verify exact parsing of a structured response containing all 4 required sections."""
    raw_response = (
        "PROBLEME: Le problème de la surcharge d'information dans la recherche scientifique.\n"
        "METHODE: Utilisation d'un pipeline RAG local avec embeddings multilingues et ChromaDB.\n"
        "RESULTAT: Réduction de 80% du temps de revue de littérature et zéro hallucination.\n"
        "LIMITES: Dépendance aux ressources matérielles locales (RAM et GPU)."
    )
    backend = FakeBackend(response_text=raw_response, _model_name="mock-llm")
    summary: StructuredSummary = summarize_document("Long scientific paper text content...", backend=backend)

    assert summary.problem == "Le problème de la surcharge d'information dans la recherche scientifique."
    assert summary.method == "Utilisation d'un pipeline RAG local avec embeddings multilingues et ChromaDB."
    assert summary.key_result == "Réduction de 80% du temps de revue de littérature et zéro hallucination."
    assert summary.limitations == "Dépendance aux ressources matérielles locales (RAM et GPU)."
    assert summary.raw_response == raw_response
    assert len(backend.chat_calls) == 1


def test_summarize_document_handles_missing_field_gracefully() -> None:
    """Verify that a response missing one section uses the default fallback string without raising."""
    raw_response = (
        "PROBLEME: Optimisation des requêtes vectorielles.\n"
        "METHODE: Indexation HNSW en espace cosinus.\n"
        "RESULTAT: Latence de recherche inférieure à 5 millisecondes."
        # No LIMITES field provided
    )
    backend = FakeBackend(response_text=raw_response)
    summary: StructuredSummary = summarize_document("Some document text...", backend=backend)

    assert summary.problem == "Optimisation des requêtes vectorielles."
    assert summary.method == "Indexation HNSW en espace cosinus."
    assert summary.key_result == "Latence de recherche inférieure à 5 millisecondes."
    assert summary.limitations == "Non déterminé par le modèle"


def test_answer_with_rag_empty_results_returns_no_llm_call() -> None:
    """Verify that empty search_results returns immediate notice without invoking the backend."""
    backend = FakeBackend(response_text="Ignored", _model_name="custom-model")
    rag_answer: RAGAnswer = answer_with_rag("What are the conclusions?", search_results=[], backend=backend)

    assert "Aucune information trouvée" in rag_answer.answer
    assert rag_answer.citations == []
    assert rag_answer.context_chunks_used == 0
    assert rag_answer.model_name == "custom-model"
    assert len(backend.chat_calls) == 0


def test_answer_with_rag_limits_context_to_max_chunks() -> None:
    """Verify that only at most MAX_CONTEXT_CHUNKS are supplied in the prompt."""
    results = _create_mock_search_results(count=15)  # More than MAX_CONTEXT_CHUNKS (8)
    backend = FakeBackend(response_text="D'après [Source 1], le résultat est valide.")

    rag_answer: RAGAnswer = answer_with_rag("Explain the methodology", search_results=results, backend=backend)

    assert rag_answer.context_chunks_used == MAX_CONTEXT_CHUNKS
    assert len(backend.chat_calls) == 1
    prompt_text = backend.chat_calls[0]["user_prompt"]

    # Source 8 should be present, but Source 9 should not
    assert f"[Source {MAX_CONTEXT_CHUNKS}]" in prompt_text
    assert f"[Source {MAX_CONTEXT_CHUNKS + 1}]" not in prompt_text


def test_answer_with_rag_extracts_citations_from_response() -> None:
    """Verify that only the sources cited via [Source N] in the response are included in citations."""
    results = _create_mock_search_results(count=4)
    raw_response = (
        "La méthodologie s'appuie sur le partitionnement dense [Source 1], "
        "et les résultats confirment l'efficacité [Source 3]."
        # Source 2 and Source 4 are not cited
    )
    backend = FakeBackend(response_text=raw_response, _model_name="rag-model")
    rag_answer: RAGAnswer = answer_with_rag("What are the results?", search_results=results, backend=backend)

    assert len(rag_answer.citations) == 2
    assert rag_answer.model_name == "rag-model"
    assert rag_answer.citations[0] == Citation(
        document_id="doc-000",
        title="Paper Title 0",
        source="/path/to/paper_0.pdf",
        chunk_index=0,
    )
    assert rag_answer.citations[1] == Citation(
        document_id="doc-002",
        title="Paper Title 2",
        source="/path/to/paper_2.pdf",
        chunk_index=2,
    )


def test_answer_with_rag_no_citations_in_response_returns_empty_citations() -> None:
    """Verify that an answer omitting [Source N] tags yields an empty citation list."""
    results = _create_mock_search_results(count=2)
    backend = FakeBackend(response_text="Je ne dispose pas de cette information dans les documents indexés.")

    rag_answer: RAGAnswer = answer_with_rag("Unknown topic?", search_results=results, backend=backend)

    assert rag_answer.citations == []
    assert "Je ne dispose pas de cette information" in rag_answer.answer


def test_summarize_document_propagates_backend_exceptions() -> None:
    """Verify that exceptions raised by backend.chat propagate directly."""
    backend = FakeBackend()

    def _failing_chat(*args: Any, **kwargs: Any) -> str:
        raise ValueError("Backend error")

    backend.chat = _failing_chat  # type: ignore[method-assign]

    with pytest.raises(ValueError, match="Backend error"):
        summarize_document("Text", backend=backend)
