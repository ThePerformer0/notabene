"""Backend-agnostic service for structured document summarization and RAG Q&A."""

from dataclasses import dataclass
import logging
import re

from notabene.generation.base import GenerationBackend
from notabene.processing.page_mapping import format_chunk_location
from notabene.storage.chroma_store import SearchResult

logger = logging.getLogger("notabene.generation.rag_service")

MAX_CONTEXT_CHUNKS: int = 8
DEFAULT_FALLBACK_FIELD_VALUE: str = "Non déterminé par le modèle"


@dataclass(frozen=True)
class StructuredSummary:
    """Structured research-oriented summary of a document.

    Attributes:
        problem: Research question or problem addressed by the document.
        method: Methodological approach, algorithms, or datasets used.
        key_result: Primary result, key findings, or core contributions.
        limitations: Explicit limitations, restrictive assumptions, or open issues.
        raw_response: Complete raw textual response from the LLM.
    """

    problem: str
    method: str
    key_result: str
    limitations: str
    raw_response: str


@dataclass(frozen=True)
class Citation:
    """A referenced source chunk supporting a generated RAG answer.

    Attributes:
        document_id: Unique document identifier hash.
        title: Document title or None.
        source: File path or URL of the document origin.
        chunk_index: Index of the cited chunk within the document.
        page_start: 1-indexed first page of the cited chunk, or None when unknown.
        page_end: 1-indexed last page of the cited chunk, or None when unknown.
    """

    document_id: str
    title: str | None
    source: str
    chunk_index: int
    page_start: int | None = None
    page_end: int | None = None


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


def _parse_summary_response(raw: str) -> StructuredSummary:
    """Parse structured summary fields from the raw LLM response using regex patterns.

    Tolerant to minor formatting anomalies; substitutes missing fields with a default fallback string.

    Args:
        raw: Raw textual output from the LLM.

    Returns:
        StructuredSummary instance populated with extracted or fallback fields.
    """

    def extract_section(name: str) -> str:
        pattern = rf"(?i)(?:^|\n)\s*{name}\s*:\s*(.*?)(?=(?:\n\s*(?:PROBLEME|METHODE|RESULTAT|LIMITES)\s*:)|$)"
        match = re.search(pattern, raw, re.DOTALL)
        if match:
            extracted = match.group(1).strip()
            if extracted:
                return extracted
        return DEFAULT_FALLBACK_FIELD_VALUE

    problem = extract_section("PROBLEME")
    method = extract_section("METHODE")
    key_result = extract_section("RESULTAT")
    limitations = extract_section("LIMITES")

    return StructuredSummary(
        problem=problem,
        method=method,
        key_result=key_result,
        limitations=limitations,
        raw_response=raw,
    )


def summarize_document(text: str, backend: GenerationBackend) -> StructuredSummary:
    """Generate a structured, research-oriented summary of a document using a generation backend.

    Args:
        text: Document text content to summarize.
        backend: Generation backend instance (Ollama, API, etc.).

    Returns:
        StructuredSummary containing problem, method, key result, limitations, and raw response.
    """
    system_prompt = (
        "Tu es un assistant de recherche académique rigoureux. "
        "Résume le document fourni en respectant STRICTEMENT le format structuré ci-dessous. "
        "Ne rajoute aucun commentaire introductif ou conclusif.\n\n"
        "Format obligatoire :\n"
        "PROBLEME: [Problème ou question de recherche traité]\n"
        "METHODE: [Méthode, approche ou données utilisées]\n"
        "RESULTAT: [Résultat clé, découverte ou contribution principale]\n"
        "LIMITES: [Limites reconnues, hypothèses restrictives ou perspectives]"
    )

    logger.debug(
        "Requesting structured summary with backend '%s' (model: '%s')",
        backend.__class__.__name__,
        backend.model_name,
    )

    raw_content = backend.chat(system_prompt=system_prompt, user_prompt=text, temperature=0.1)
    return _parse_summary_response(raw_content)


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
        "Réponds à la question de l'utilisateur UNIQUEMENT à partir des sources fournies ci-dessous.\n\n"
        "Règles strictes :\n"
        "1. Base ta réponse EXCLUSIVEMENT sur les informations présentes dans les sources ci-dessous.\n"
        "2. Si l'information ne figure pas dans les sources, dis clairement que tu ne disposes pas "
        "de cette information dans les documents indexés. Ne fabrique JAMAIS de réponse.\n"
        "3. Chaque affirmation doit citer explicitement la ou les sources utilisées sous la forme "
        "exacte [Source N] (par exemple : [Source 1], [Source 2])."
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

    raw_answer = backend.chat(
        system_prompt=system_prompt,
        user_prompt=user_content,
        temperature=0.1,
    )

    # Extract [Source N] citations present in the generated answer
    cited_indices = [int(m) for m in re.findall(r"\[Source\s+(\d+)\]", raw_answer, re.IGNORECASE)]
    seen_indices: set[int] = set()
    citations: list[Citation] = []

    for idx in cited_indices:
        if idx not in seen_indices and 1 <= idx <= len(context_chunks):
            seen_indices.add(idx)
            matched_res = context_chunks[idx - 1]
            citations.append(
                Citation(
                    document_id=matched_res.document_id,
                    title=matched_res.title,
                    source=matched_res.source,
                    chunk_index=matched_res.chunk_index,
                    page_start=matched_res.page_start,
                    page_end=matched_res.page_end,
                )
            )

    logger.debug("RAG generation complete: %d citations extracted from answer", len(citations))

    return RAGAnswer(
        answer=raw_answer,
        citations=citations,
        context_chunks_used=len(context_chunks),
        model_name=backend.model_name,
    )
