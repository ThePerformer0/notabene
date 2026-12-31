"""Backend-agnostic service for structured document summarization and RAG Q&A.

Both tasks ask the model for JSON validated against a Pydantic model (see
``generation.structured``), instead of parsing free text with regular
expressions.
"""

from dataclasses import dataclass
import logging
import re
from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints

from notabene.generation.base import GenerationBackend
from notabene.generation.structured import generate_structured
from notabene.processing.page_mapping import format_chunk_location
from notabene.processing.quote_matching import QuoteStatus, match_quote
from notabene.storage.chroma_store import SearchResult

logger = logging.getLogger("notabene.generation.rag_service")

MAX_CONTEXT_CHUNKS: int = 8

NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Text = Annotated[str, StringConstraints(strip_whitespace=True)]

MISSING_SUMMARY_FIELD: str = "—"
"""Shown for a summary field the model left empty (e.g. no limitations stated)."""


class SummaryPayload(BaseModel):
    """JSON reply expected from the model for a structured summary.

    Every key is required, but a field may be empty: a paper may state no
    limitations, and three good fields are better than no summary at all.
    """

    problem: Text = Field(description="Problème ou question de recherche traité")
    method: Text = Field(description="Méthode, approche ou données utilisées")
    key_result: Text = Field(description="Résultat clé, découverte ou contribution principale")
    limitations: Text = Field(description="Limites reconnues, hypothèses restrictives ou perspectives")


class QuotedCitation(BaseModel):
    """One source used in a RAG answer, with a passage copied from it.

    Kept lenient: a wrong source number or an empty quote only invalidates
    this entry (ignored when citations are built), not the whole answer.
    """

    source: int = Field(description="Numéro N de la source citée, comme dans [Source N]")
    quote: Text = Field(
        default="", description="Courte phrase de la source, recopiée mot pour mot, qui justifie l'affirmation"
    )


class RAGPayload(BaseModel):
    """JSON reply expected from the model for a grounded answer."""

    answer: NonEmptyText = Field(description="Réponse rédigée, avec les marqueurs [Source N]")
    citations: list[QuotedCitation] = Field(
        default_factory=list,
        description="Une entrée par passage utilisé ; liste vide si les sources ne permettent pas de répondre",
    )


@dataclass(frozen=True)
class StructuredSummary:
    """Structured research-oriented summary of a document.

    Attributes:
        problem: Research question or problem addressed by the document.
        method: Methodological approach, algorithms, or datasets used.
        key_result: Primary result, key findings, or core contributions.
        limitations: Explicit limitations, restrictive assumptions, or open issues.
        raw_response: Raw reply of the LLM (the JSON object it returned).
    """

    problem: str
    method: str
    key_result: str
    limitations: str
    raw_response: str


@dataclass(frozen=True)
class CheckedQuote:
    """A passage the model claims to have copied, and what checking it found.

    Attributes:
        text: The passage as the model wrote it.
        status: Verified, approximate, or not found in the cited chunk.
        score: Share of the passage's words found in order in the chunk.
        page_start: 1-indexed first page of the passage, or None when unknown
            (not found, web page, or not located yet: the citation's pages apply).
        page_end: 1-indexed last page of the passage, or None when unknown.
        found_in_source: For a quote not found in its chunk, the number N of
            another source of the answer that contains it word for word: the
            text is real, but the model attributed it to the wrong source.
    """

    text: str
    status: QuoteStatus
    score: float
    page_start: int | None = None
    page_end: int | None = None
    found_in_source: int | None = None


@dataclass(frozen=True)
class Citation:
    """A referenced source chunk supporting a generated RAG answer.

    Attributes:
        document_id: Unique document identifier hash.
        title: Document title or None.
        source: File path or URL of the document origin.
        chunk_index: Index of the cited chunk within the document.
        source_number: N of the [Source N] markers referring to this chunk in the answer.
        page_start: 1-indexed first page of the cited chunk, or None when unknown.
        page_end: 1-indexed last page of the cited chunk, or None when unknown.
        quotes: Passages the model says it copied from the chunk, each checked
            against the chunk text; empty when the answer cites the source
            without quoting it.
        chunk_text: Text of the cited chunk, as given to the model.
    """

    document_id: str
    title: str | None
    source: str
    chunk_index: int
    source_number: int
    page_start: int | None = None
    page_end: int | None = None
    quotes: tuple[CheckedQuote, ...] = ()
    chunk_text: str = ""


@dataclass(frozen=True)
class RAGAnswer:
    """Grounded question-answering result generated via RAG with source provenance.

    Attributes:
        answer: Generated textual answer from the LLM.
        citations: List of source chunks explicitly cited in the answer.
        context_chunks_used: Number of retrieved chunks supplied in the context window.
        model_name: Name of the model used for generation.
    """

    answer: str
    citations: list[Citation]
    context_chunks_used: int
    model_name: str

    @property
    def quotes(self) -> list[CheckedQuote]:
        """Every checked quote of the answer, in citation order."""
        return [quote for citation in self.citations for quote in citation.quotes]

    @property
    def verified_quote_rate(self) -> float | None:
        """Share of the answer's quotes found word for word in their source, or None without quotes."""
        quotes = self.quotes
        if not quotes:
            return None
        return sum(q.status is QuoteStatus.VERIFIED for q in quotes) / len(quotes)


def summarize_document(text: str, backend: GenerationBackend) -> StructuredSummary:
    """Generate a structured, research-oriented summary of a document using a generation backend.

    Args:
        text: Document text content to summarize.
        backend: Generation backend instance (Ollama, API, etc.).

    Returns:
        StructuredSummary containing problem, method, key result, limitations, and raw response.

    Raises:
        StructuredOutputError: If the model does not return the expected JSON, even after a retry.
        GenerationError: If the backend fails.
    """
    system_prompt = (
        "Tu es un assistant de recherche académique rigoureux. "
        "Résume le document fourni et réponds UNIQUEMENT avec un objet JSON contenant ces quatre champs, "
        "chacun rédigé dans la langue du document, en une à trois phrases :\n"
        '- "problem" : le problème ou la question de recherche traité ;\n'
        '- "method" : la méthode, l\'approche ou les données utilisées ;\n'
        '- "key_result" : le résultat clé, la découverte ou la contribution principale ;\n'
        '- "limitations" : les limites reconnues, hypothèses restrictives ou perspectives.'
    )

    logger.debug(
        "Requesting structured summary with backend '%s' (model: '%s')",
        backend.__class__.__name__,
        backend.model_name,
    )

    payload, raw = generate_structured(backend, system_prompt, text, SummaryPayload)
    return StructuredSummary(
        problem=payload.problem or MISSING_SUMMARY_FIELD,
        method=payload.method or MISSING_SUMMARY_FIELD,
        key_result=payload.key_result or MISSING_SUMMARY_FIELD,
        limitations=payload.limitations or MISSING_SUMMARY_FIELD,
        raw_response=raw,
    )


def answer_with_rag(
    question: str,
    search_results: list[SearchResult],
    backend: GenerationBackend,
) -> RAGAnswer:
    """Generate a factual, grounded answer to a question based strictly on retrieved search chunks.

    Args:
        question: User's query or research question.
        search_results: List of SearchResult chunks retrieved from semantic search.
        backend: Generation backend instance.

    Returns:
        RAGAnswer containing the generated text, cited sources, and metadata.
    """
    if not search_results:
        logger.debug("answer_with_rag called with empty search_results; returning immediate notice")
        return RAGAnswer(
            answer="Aucune information trouvée dans les documents indexés pour répondre à cette question.",
            citations=[],
            context_chunks_used=0,
            model_name=backend.model_name,
        )

    # Take top K chunks without re-sorting
    context_chunks = search_results[:MAX_CONTEXT_CHUNKS]

    # Format context passages with unambiguous indexed source identifiers
    context_parts: list[str] = []
    for i, res in enumerate(context_chunks, start=1):
        doc_display = res.title if res.title else res.source
        location = format_chunk_location(res.page_start, res.page_end, res.chunk_index)
        context_parts.append(f"[Source {i}] (document: \"{doc_display}\", {location}):\n{res.text}")
    context_text = "\n\n".join(context_parts)

    system_prompt = (
        "Tu es un assistant de recherche académique rigoureux et factuel. "
        "Réponds à la question de l'utilisateur UNIQUEMENT à partir des sources fournies.\n\n"
        "Règles strictes :\n"
        "1. Base ta réponse EXCLUSIVEMENT sur les informations présentes dans les sources.\n"
        "2. Si l'information ne figure pas dans les sources, dis clairement que tu ne disposes pas "
        "de cette information dans les documents indexés. Ne fabrique JAMAIS de réponse.\n"
        "3. Chaque affirmation cite la ou les sources utilisées sous la forme exacte [Source N].\n"
        "4. Pour chaque source utilisée, recopie MOT POUR MOT une courte phrase de cette source "
        "qui justifie ton affirmation, sans la reformuler ni la traduire.\n\n"
        "Réponds UNIQUEMENT avec un objet JSON contenant :\n"
        '- "answer" : ta réponse, rédigée dans la langue de la question, avec les marqueurs [Source N] ;\n'
        '- "citations" : une liste d\'objets {"source": N, "quote": "phrase recopiée"}, '
        "vide si les sources ne permettent pas de répondre."
    )

    user_content = (
        f"Sources disponibles :\n"
        f"{context_text}\n\n"
        f"Question : {question}"
    )

    logger.debug(
        "Requesting RAG answer from backend '%s' with %d context chunks",
        backend.__class__.__name__,
        len(context_chunks),
    )

    payload, _raw = generate_structured(backend, system_prompt, user_content, RAGPayload)
    citations = _build_citations(payload, context_chunks)

    logger.debug("RAG generation complete: %d citations", len(citations))

    return RAGAnswer(
        answer=payload.answer,
        citations=citations,
        context_chunks_used=len(context_chunks),
        model_name=backend.model_name,
    )


def _check_quote(quote: str, number: int, context_chunks: list[SearchResult]) -> CheckedQuote:
    """Check one quote against the text of the chunk it is attributed to (source ``number``).

    A found quote inherits the chunk's pages; :func:`notabene.services.citations.locate_quote_pages`
    can narrow them down with the document's page texts. A quote not found
    there is looked up word for word in the other sources, so that a real
    passage filed under the wrong source number is not mistaken for an invented one.
    """
    chunk = context_chunks[number - 1]
    match = match_quote(quote, chunk.text)
    if match.status is not QuoteStatus.NOT_FOUND:
        return CheckedQuote(quote, match.status, match.score, chunk.page_start, chunk.page_end)
    for other_number, other in enumerate(context_chunks, start=1):  # the cited chunk itself cannot match
        if match_quote(quote, other.text).status is QuoteStatus.VERIFIED:
            logger.info("Quote attributed to source %d found in source %d: %r", number, other_number, quote)
            return CheckedQuote(quote, match.status, match.score, found_in_source=other_number)
    logger.info("Quote not found in source chunk %s#%d: %r", chunk.document_id, chunk.chunk_index, quote)
    return CheckedQuote(quote, match.status, match.score)


def _build_citations(payload: RAGPayload, context_chunks: list[SearchResult]) -> list[Citation]:
    """Turn the model's citations into one Citation per cited source.

    Each Citation keeps the source number N used in the answer's [Source N]
    markers and gathers the quotes given for it (duplicates removed), each
    checked against the chunk's text. Sources
    with quotes come first, in the model's order; sources only marked in the
    answer text follow, without quotes, so that no cited source is lost.
    Source numbers outside the context are ignored.
    """
    quotes_by_source: dict[int, list[str]] = {}
    for item in payload.citations:
        if not 1 <= item.source <= len(context_chunks):
            logger.warning("Model cited unknown source %d (context has %d)", item.source, len(context_chunks))
            continue
        quotes = quotes_by_source.setdefault(item.source, [])
        normalized = {" ".join(q.split()).lower() for q in quotes}
        if item.quote and " ".join(item.quote.split()).lower() not in normalized:
            quotes.append(item.quote)

    for match in re.finditer(r"\[Source\s+(\d+)\]", payload.answer, re.IGNORECASE):
        number = int(match.group(1))
        if 1 <= number <= len(context_chunks):
            quotes_by_source.setdefault(number, [])

    citations: list[Citation] = []
    for number, quotes in quotes_by_source.items():
        chunk = context_chunks[number - 1]
        checked = tuple(_check_quote(quote, number, context_chunks) for quote in quotes)
        citations.append(
            Citation(
                document_id=chunk.document_id,
                title=chunk.title,
                source=chunk.source,
                chunk_index=chunk.chunk_index,
                source_number=number,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                quotes=checked,
                chunk_text=chunk.text,
            )
        )
    return citations
