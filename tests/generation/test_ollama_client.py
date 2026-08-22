"""Unit tests for notabene.generation.ollama_client module."""

from unittest.mock import MagicMock

import httpx
import ollama
import pytest

from notabene.generation.exceptions import (
    ModelNotFoundError,
    OllamaUnavailableError,
)
from notabene.generation.ollama_client import (
    MAX_CONTEXT_CHUNKS,
    answer_with_rag,
    check_ollama_available,
    summarize_document,
)
from notabene.storage.chroma_store import SearchResult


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


def test_check_ollama_available_true_when_server_responds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify check_ollama_available returns True when client.list() succeeds."""
    mock_client = MagicMock()
    mock_client.list.return_value = {"models": []}
    monkeypatch.setattr("ollama.Client", lambda **kwargs: mock_client)

    assert check_ollama_available() is True
    mock_client.list.assert_called_once()


def test_check_ollama_available_false_on_connection_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify check_ollama_available returns False without raising when connection fails."""
    mock_client = MagicMock()
    mock_client.list.side_effect = httpx.ConnectError("Connection refused")
    monkeypatch.setattr("ollama.Client", lambda **kwargs: mock_client)

    assert check_ollama_available() is False


def test_summarize_document_parses_well_formatted_response(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify exact parsing of a structured response containing all 4 required sections."""
    raw_llm_response = (
        "PROBLEME: Le problème de la surcharge d'information dans la recherche scientifique.\n"
        "METHODE: Utilisation d'un pipeline RAG local avec embeddings multilingues et ChromaDB.\n"
        "RESULTAT: Réduction de 80% du temps de revue de littérature et zéro hallucination.\n"
        "LIMITES: Dépendance aux ressources matérielles locales (RAM et GPU)."
    )
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.message.content = raw_llm_response
    mock_client.chat.return_value = mock_response
    monkeypatch.setattr("ollama.Client", lambda **kwargs: mock_client)

    summary = summarize_document("Long scientific paper text content...")

    assert summary.problem == "Le problème de la surcharge d'information dans la recherche scientifique."
    assert summary.method == "Utilisation d'un pipeline RAG local avec embeddings multilingues et ChromaDB."
    assert summary.key_result == "Réduction de 80% du temps de revue de littérature et zéro hallucination."
    assert summary.limitations == "Dépendance aux ressources matérielles locales (RAM et GPU)."
    assert summary.raw_response == raw_llm_response


def test_summarize_document_handles_missing_field_gracefully(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that a response missing one section uses the default fallback string without raising."""
    raw_llm_response = (
        "PROBLEME: Optimisation des requêtes vectorielles.\n"
        "METHODE: Indexation HNSW en espace cosinus.\n"
        "RESULTAT: Latence de recherche inférieure à 5 millisecondes."
        # No LIMITES field provided
    )
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.message.content = raw_llm_response
    mock_client.chat.return_value = mock_response
    monkeypatch.setattr("ollama.Client", lambda **kwargs: mock_client)

    summary = summarize_document("Some document text...")

    assert summary.problem == "Optimisation des requêtes vectorielles."
    assert summary.method == "Indexation HNSW en espace cosinus."
    assert summary.key_result == "Latence de recherche inférieure à 5 millisecondes."
    assert summary.limitations == "Non déterminé par le modèle"


def test_summarize_document_model_not_found_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that a 404 / missing model response raises ModelNotFoundError with actionable suggestion."""
    mock_client = MagicMock()
    error_404 = ollama.ResponseError("model 'nonexistent:latest' not found", status_code=404)
    mock_client.chat.side_effect = error_404
    monkeypatch.setattr("ollama.Client", lambda **kwargs: mock_client)

    with pytest.raises(ModelNotFoundError) as exc_info:
        summarize_document("Document text", model_name="nonexistent:latest")

    assert exc_info.value.model_name == "nonexistent:latest"
    assert "ollama pull nonexistent:latest" in str(exc_info.value)
    assert exc_info.value.cause == error_404


def test_summarize_document_connection_error_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that a network failure raises OllamaUnavailableError."""
    mock_client = MagicMock()
    conn_error = httpx.ConnectError("Failed to establish connection")
    mock_client.chat.side_effect = conn_error
    monkeypatch.setattr("ollama.Client", lambda **kwargs: mock_client)

    with pytest.raises(OllamaUnavailableError) as exc_info:
        summarize_document("Document text", host="http://localhost:11434")

    assert exc_info.value.host == "http://localhost:11434"
    assert exc_info.value.cause == conn_error


def test_answer_with_rag_empty_results_returns_no_llm_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that empty search_results returns immediate notice without invoking Ollama."""
    mock_client = MagicMock()
    monkeypatch.setattr("ollama.Client", lambda **kwargs: mock_client)

    rag_answer = answer_with_rag("What are the conclusions?", search_results=[])

    assert "Aucune information trouvée" in rag_answer.answer
    assert rag_answer.citations == []
    assert rag_answer.context_chunks_used == 0
    mock_client.chat.assert_not_called()


def test_answer_with_rag_limits_context_to_max_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that only at most MAX_CONTEXT_CHUNKS are supplied in the LLM prompt."""
    results = _create_mock_search_results(count=15)  # More than MAX_CONTEXT_CHUNKS (8)

    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.message.content = "D'après [Source 1], le résultat est valide."
    mock_client.chat.return_value = mock_response
    monkeypatch.setattr("ollama.Client", lambda **kwargs: mock_client)

    rag_answer = answer_with_rag("Explain the methodology", search_results=results)

    assert rag_answer.context_chunks_used == MAX_CONTEXT_CHUNKS
    call_args = mock_client.chat.call_args[1]
    prompt_text = call_args["messages"][1]["content"]

    # Source 8 should be present, but Source 9 should not
    assert f"[Source {MAX_CONTEXT_CHUNKS}]" in prompt_text
    assert f"[Source {MAX_CONTEXT_CHUNKS + 1}]" not in prompt_text


def test_answer_with_rag_extracts_citations_from_response(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that only the sources cited via [Source N] in the response are included in citations."""
    results = _create_mock_search_results(count=4)

    raw_llm_response = (
        "La méthodologie s'appuie sur le partitionnement dense [Source 1], "
        "et les résultats confirment l'efficacité [Source 3]."
        # Source 2 and Source 4 are not cited
    )
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.message.content = raw_llm_response
    mock_client.chat.return_value = mock_response
    monkeypatch.setattr("ollama.Client", lambda **kwargs: mock_client)

    rag_answer = answer_with_rag("What are the results?", search_results=results)

    assert len(rag_answer.citations) == 2
    assert rag_answer.citations[0].document_id == "doc-000"  # Source 1 -> index 0
    assert rag_answer.citations[0].title == "Paper Title 0"
    assert rag_answer.citations[1].document_id == "doc-002"  # Source 3 -> index 2
    assert rag_answer.citations[1].title == "Paper Title 2"


def test_answer_with_rag_no_citations_in_response_returns_empty_citations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify that an answer omitting [Source N] tags yields an empty citation list."""
    results = _create_mock_search_results(count=2)

    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.message.content = "Je ne dispose pas de cette information dans les documents indexés."
    mock_client.chat.return_value = mock_response
    monkeypatch.setattr("ollama.Client", lambda **kwargs: mock_client)

    rag_answer = answer_with_rag("Unknown topic?", search_results=results)

    assert rag_answer.citations == []
    assert "Je ne dispose pas de cette information" in rag_answer.answer


def test_summarize_document_unexpected_exception_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that unexpected exceptions propagate unwrapped without generic catching."""
    mock_client = MagicMock()
    mock_client.chat.side_effect = RuntimeError("Fatal hardware interrupt")
    monkeypatch.setattr("ollama.Client", lambda **kwargs: mock_client)

    with pytest.raises(RuntimeError) as exc_info:
        summarize_document("Text content")

    assert "Fatal hardware interrupt" in str(exc_info.value)
