"""Unit tests for notabene.generation.rag_service module using backend-agnostic test doubles."""

from dataclasses import dataclass, field
import json
from typing import Any

import pytest

from notabene.processing.quote_matching import QuoteStatus
from notabene.generation.exceptions import StructuredOutputError
from notabene.generation.rag_service import (
    MAX_CONTEXT_CHUNKS,
    CheckedQuote,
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
    responses: list[str] = field(default_factory=list)  # successive replies; falls back to response_text
    _model_name: str = "test-model-42"
    chat_calls: list[dict[str, Any]] = field(default_factory=list)
    available: bool = True

    @property
    def model_name(self) -> str:
        return self._model_name

    def is_available(self) -> bool:
        return self.available

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        json_schema: dict[str, Any] | None = None,
    ) -> str:
        self.chat_calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "temperature": temperature,
                "json_schema": json_schema,
            }
        )
        if self.responses:
            return self.responses.pop(0)
        return self.response_text


def _texts(citation: Citation) -> tuple[str, ...]:
    return tuple(q.text for q in citation.quotes)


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


def _summary_json(**overrides: str) -> str:
    fields = {
        "problem": "La surcharge d'information dans la recherche scientifique.",
        "method": "Un pipeline RAG local avec embeddings multilingues et ChromaDB.",
        "key_result": "Une revue de littérature 80 % plus rapide.",
        "limitations": "Dépendance aux ressources matérielles locales.",
    }
    fields.update(overrides)
    return json.dumps(fields, ensure_ascii=False)


def _rag_json(answer: str, citations: list[tuple[int, str]]) -> str:
    return json.dumps(
        {"answer": answer, "citations": [{"source": n, "quote": q} for n, q in citations]}, ensure_ascii=False
    )


# ---------------------------------------------------------------------------
# summarize_document
# ---------------------------------------------------------------------------


def test_summarize_document_returns_the_validated_fields() -> None:
    raw = _summary_json()
    backend = FakeBackend(response_text=raw, _model_name="mock-llm")

    summary: StructuredSummary = summarize_document("Long scientific paper text content...", backend=backend)

    assert summary.problem == "La surcharge d'information dans la recherche scientifique."
    assert summary.method == "Un pipeline RAG local avec embeddings multilingues et ChromaDB."
    assert summary.key_result == "Une revue de littérature 80 % plus rapide."
    assert summary.limitations == "Dépendance aux ressources matérielles locales."
    assert summary.raw_response == raw
    assert len(backend.chat_calls) == 1
    assert backend.chat_calls[0]["user_prompt"] == "Long scientific paper text content..."


def test_summarize_document_sends_the_json_schema_to_the_backend() -> None:
    backend = FakeBackend(response_text=_summary_json())

    summarize_document("Text", backend=backend)

    schema = backend.chat_calls[0]["json_schema"]
    assert schema is not None
    assert set(schema["required"]) == {"problem", "method", "key_result", "limitations"}


def test_summarize_document_retries_once_when_a_field_is_missing() -> None:
    incomplete = json.dumps({"problem": "P", "method": "M", "key_result": "R"})
    backend = FakeBackend(responses=[incomplete, _summary_json(limitations="Petit corpus.")])

    summary = summarize_document("Text", backend=backend)

    assert summary.limitations == "Petit corpus."
    assert len(backend.chat_calls) == 2
    retry_prompt = backend.chat_calls[1]["user_prompt"]
    assert retry_prompt.startswith("Text")
    assert "limitations" in retry_prompt  # the validation error is shown to the model


def test_summarize_document_keeps_the_summary_when_a_field_is_empty() -> None:
    """A paper may state no limitations: three good fields beat no summary at all."""
    backend = FakeBackend(response_text=_summary_json(limitations="   "))

    summary = summarize_document("Text", backend=backend)

    assert summary.limitations == "—"
    assert summary.problem == "La surcharge d'information dans la recherche scientifique."
    assert len(backend.chat_calls) == 1


def test_summarize_document_accepts_json_wrapped_in_a_markdown_fence() -> None:
    backend = FakeBackend(response_text=f"Voici le résumé :\n```json\n{_summary_json()}\n```")

    summary = summarize_document("Text", backend=backend)

    assert summary.key_result == "Une revue de littérature 80 % plus rapide."
    assert len(backend.chat_calls) == 1


def test_summarize_document_gives_up_after_two_invalid_replies() -> None:
    backend = FakeBackend(response_text="PROBLEME: texte libre à l'ancienne")

    with pytest.raises(StructuredOutputError) as err:
        summarize_document("Text", backend=backend)

    assert len(backend.chat_calls) == 2
    assert err.value.raw_response == "PROBLEME: texte libre à l'ancienne"


def test_summarize_document_propagates_backend_exceptions() -> None:
    """Verify that exceptions raised by backend.chat propagate directly."""
    backend = FakeBackend()

    def _failing_chat(*args: Any, **kwargs: Any) -> str:
        raise ValueError("Backend error")

    backend.chat = _failing_chat  # type: ignore[method-assign]

    with pytest.raises(ValueError, match="Backend error"):
        summarize_document("Text", backend=backend)


# ---------------------------------------------------------------------------
# answer_with_rag
# ---------------------------------------------------------------------------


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
    backend = FakeBackend(response_text=_rag_json("D'après [Source 1], c'est valide.", [(1, "Textual content")]))

    rag_answer: RAGAnswer = answer_with_rag("Explain the methodology", search_results=results, backend=backend)

    assert rag_answer.context_chunks_used == MAX_CONTEXT_CHUNKS
    assert len(backend.chat_calls) == 1
    prompt_text = backend.chat_calls[0]["user_prompt"]
    assert f"[Source {MAX_CONTEXT_CHUNKS}]" in prompt_text
    assert f"[Source {MAX_CONTEXT_CHUNKS + 1}]" not in prompt_text


def test_answer_with_rag_returns_quoted_citations_in_the_model_order() -> None:
    results = _create_mock_search_results(count=4)
    answer = "Le partitionnement est dense [Source 3], et la méthode est validée [Source 1]."
    backend = FakeBackend(
        response_text=_rag_json(answer, [(3, "content of chunk 2"), (1, "content of chunk 0")]),
        _model_name="rag-model",
    )

    rag_answer = answer_with_rag("What are the results?", search_results=results, backend=backend)

    assert rag_answer.answer == answer
    assert rag_answer.model_name == "rag-model"
    assert rag_answer.citations == [
        Citation(
            document_id="doc-002",
            title="Paper Title 2",
            source="/path/to/paper_2.pdf",
            chunk_index=2,
            source_number=3,
            quotes=(CheckedQuote("content of chunk 2", QuoteStatus.VERIFIED, 1.0),),
            chunk_text=results[2].text,
        ),
        Citation(
            document_id="doc-000",
            title="Paper Title 0",
            source="/path/to/paper_0.pdf",
            chunk_index=0,
            source_number=1,
            quotes=(CheckedQuote("content of chunk 0", QuoteStatus.VERIFIED, 1.0),),
            chunk_text=results[0].text,
        ),
    ]
    schema = backend.chat_calls[0]["json_schema"]
    assert schema["required"] == ["answer"]  # citations may be omitted (no answer found)
    assert "citations" in schema["properties"]


def test_answer_with_rag_keeps_sources_cited_in_the_text_without_a_quote() -> None:
    results = _create_mock_search_results(count=3)
    backend = FakeBackend(response_text=_rag_json("Voir [Source 2] et [Source 1].", [(1, "chunk 0")]))

    rag_answer = answer_with_rag("Question ?", search_results=results, backend=backend)

    assert [(c.source_number, _texts(c)) for c in rag_answer.citations] == [(1, ("chunk 0",)), (2, ())]


def test_answer_with_rag_ignores_unknown_sources_and_duplicate_quotes() -> None:
    results = _create_mock_search_results(count=2)
    backend = FakeBackend(
        response_text=_rag_json(
            "Affirmation [Source 1] [Source 7].",
            [(1, "Same  quote"), (1, "same quote"), (7, "invented"), (2, "other quote")],
        )
    )

    rag_answer = answer_with_rag("Question ?", search_results=results, backend=backend)

    assert [(c.source_number, _texts(c)) for c in rag_answer.citations] == [(1, ("Same  quote",)), (2, ("other quote",))]


def test_answer_with_rag_groups_several_quotes_of_one_source() -> None:
    """One entry per source, numbered like the [Source N] markers of the answer."""
    results = _create_mock_search_results(count=3)
    backend = FakeBackend(
        response_text=_rag_json("A [Source 3], B [Source 3], C [Source 1].", [(3, "first"), (1, "third"), (3, "second")])
    )

    rag_answer = answer_with_rag("Question ?", search_results=results, backend=backend)

    assert [(c.source_number, c.chunk_index, _texts(c)) for c in rag_answer.citations] == [
        (3, 2, ("first", "second")),
        (1, 0, ("third",)),
    ]


def test_answer_with_rag_accepts_a_reply_without_citations_key() -> None:
    results = _create_mock_search_results(count=2)
    backend = FakeBackend(response_text='{"answer": "Je ne dispose pas de cette information."}')

    rag_answer = answer_with_rag("Question ?", search_results=results, backend=backend)

    assert rag_answer.citations == []
    assert len(backend.chat_calls) == 1


def test_prompts_do_not_force_a_language() -> None:
    """The web app is in English: answers follow the question's (or document's) language."""
    backend = FakeBackend(responses=[_rag_json("Answer [Source 1].", [(1, "chunk 0")]), _summary_json()])

    answer_with_rag("What dataset was used?", _create_mock_search_results(count=1), backend)
    summarize_document("An English paper.", backend)

    for call in backend.chat_calls:
        assert "en français" not in call["system_prompt"]
    assert "langue de la question" in backend.chat_calls[0]["system_prompt"]
    assert "langue du document" in backend.chat_calls[1]["system_prompt"]


def test_answer_with_rag_without_citations() -> None:
    results = _create_mock_search_results(count=2)
    backend = FakeBackend(
        response_text=_rag_json("Je ne dispose pas de cette information dans les documents indexés.", [])
    )

    rag_answer = answer_with_rag("Unknown topic?", search_results=results, backend=backend)

    assert rag_answer.citations == []
    assert "Je ne dispose pas de cette information" in rag_answer.answer


def test_answer_with_rag_keeps_the_answer_despite_bad_citation_entries() -> None:
    """A zero-based source number or an empty quote drops that entry, not the answer."""
    results = _create_mock_search_results(count=2)
    backend = FakeBackend(
        response_text=_rag_json("Réponse [Source 1].", [(0, "counted from zero"), (1, "  "), (2, "good quote")])
    )

    rag_answer = answer_with_rag("Question ?", search_results=results, backend=backend)

    assert rag_answer.answer == "Réponse [Source 1]."
    assert [(c.source_number, _texts(c)) for c in rag_answer.citations] == [(1, ()), (2, ("good quote",))]
    assert len(backend.chat_calls) == 1


def test_answer_with_rag_retries_with_the_question_and_sources_kept() -> None:
    results = _create_mock_search_results(count=2)
    backend = FakeBackend(responses=["not json at all", _rag_json("Réponse [Source 1].", [(1, "chunk 0")])])

    rag_answer = answer_with_rag("Ma question ?", search_results=results, backend=backend)

    assert rag_answer.answer == "Réponse [Source 1]."
    retry_prompt = backend.chat_calls[1]["user_prompt"]
    assert "Ma question ?" in retry_prompt and "[Source 2]" in retry_prompt


def _paged_result(chunk_index: int, page_start: int | None, page_end: int | None) -> SearchResult:
    return SearchResult(
        document_id="doc-paged",
        source="/papers/rag.pdf",
        source_type="pdf",
        title="RAG Paper",
        author=None,
        chunk_index=chunk_index,
        text=f"content {chunk_index}",
        score=0.9,
        distance=0.1,
        page_start=page_start,
        page_end=page_end,
    )


def test_answer_with_rag_gives_the_model_page_numbers_when_known() -> None:
    backend = FakeBackend(response_text=_rag_json("Réponse [Source 1].", [(1, "content 4")]))
    results = [_paged_result(4, 3, 4), _paged_result(9, None, None)]

    answer_with_rag("question ?", results, backend)

    prompt = backend.chat_calls[0]["user_prompt"]
    assert '[Source 1] (document: "RAG Paper", pp. 3–4):' in prompt
    assert '[Source 2] (document: "RAG Paper", chunk #9):' in prompt


def test_answer_with_rag_citations_carry_the_page_range() -> None:
    backend = FakeBackend(response_text=_rag_json("Voir [Source 2] et [Source 1].", [(2, "content 5"), (1, "content 0")]))
    results = [_paged_result(0, 1, 1), _paged_result(5, 6, 7)]

    rag = answer_with_rag("question ?", results, backend)

    assert [(c.chunk_index, c.page_start, c.page_end) for c in rag.citations] == [(5, 6, 7), (0, 1, 1)]


def test_answer_with_rag_checks_each_quote_against_its_chunk() -> None:
    """Chunk i reads: "Textual content of chunk i describing experimental methods and findings."."""
    results = _create_mock_search_results(count=2)
    results[0] = SearchResult(**{**results[0].__dict__, "page_start": 3, "page_end": 4})
    backend = FakeBackend(
        response_text=_rag_json(
            "A [Source 1], B [Source 2].",
            [
                (1, "content of chunk 0 describing"),  # verbatim
                (1, "content of chunk 0 describing theoretical methods and findings"),  # one word changed
                (2, "content of chunk 0 describing"),  # verbatim, but from the other chunk
                (1, "an invented sentence"),  # not in the chunk: no page, even though the chunk has pages
            ],
        )
    )

    rag_answer = answer_with_rag("Question ?", search_results=results, backend=backend)

    first, second = rag_answer.citations
    assert [(q.status, q.page_start, q.page_end) for q in first.quotes] == [
        (QuoteStatus.VERIFIED, 3, 4),  # pages of the chunk, until narrowed by the library
        (QuoteStatus.APPROXIMATE, 3, 4),
        (QuoteStatus.NOT_FOUND, None, None),
    ]
    assert first.quotes[1].score == pytest.approx(8 / 9)  # 8 of its 9 words, in order
    assert [(q.status, q.page_start) for q in second.quotes] == [(QuoteStatus.NOT_FOUND, None)]
    assert rag_answer.verified_quote_rate == pytest.approx(1 / 4)
    assert [q.text for q in rag_answer.quotes] == [
        "content of chunk 0 describing",
        "content of chunk 0 describing theoretical methods and findings",
        "an invented sentence",
        "content of chunk 0 describing",
    ]


def test_verified_quote_rate_is_none_without_quotes() -> None:
    results = _create_mock_search_results(count=1)
    backend = FakeBackend(response_text=_rag_json("A [Source 1].", []))

    rag_answer = answer_with_rag("Question ?", search_results=results, backend=backend)

    assert rag_answer.quotes == []
    assert rag_answer.verified_quote_rate is None


def test_a_real_quote_filed_under_the_wrong_source_is_flagged_as_misattributed() -> None:
    """Small models often get the number wrong: the text is real, only its source is not."""
    results = _create_mock_search_results(count=3)
    backend = FakeBackend(
        response_text=_rag_json(
            "A [Source 1].",
            [
                (1, "Textual content of chunk 2 describing"),  # verbatim from source 3
                (1, "an invented sentence"),  # nowhere
                # Approximate in source 2 ("theoretical" for "experimental"): not enough to say it comes from there.
                (1, "content of chunk 1 describing theoretical methods and findings"),
            ],
        )
    )

    rag_answer = answer_with_rag("Question ?", search_results=results, backend=backend)

    misattributed, invented, close_elsewhere = rag_answer.citations[0].quotes
    assert (misattributed.status, misattributed.found_in_source, misattributed.page_start) == (QuoteStatus.NOT_FOUND, 3, None)
    assert (invented.status, invented.found_in_source) == (QuoteStatus.NOT_FOUND, None)
    assert (close_elsewhere.status, close_elsewhere.found_in_source) == (QuoteStatus.NOT_FOUND, None)
    assert rag_answer.verified_quote_rate == 0.0  # a wrong attribution is not a verified citation
