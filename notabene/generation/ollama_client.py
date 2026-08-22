"""Local LLM interaction module using Ollama for document summarization and RAG Q&A."""

from dataclasses import dataclass
import logging
import re
from typing import Any

import httpx
import ollama

from notabene.generation.exceptions import (
    ModelNotFoundError,
    OllamaUnavailableError,
)
from notabene.storage.chroma_store import SearchResult

logger = logging.getLogger("notabene.generation.ollama_client")

DEFAULT_OLLAMA_HOST: str = "http://localhost:11434"
DEFAULT_MODEL_NAME: str = "llama3.1:8b"
DEFAULT_REQUEST_TIMEOUT: float = 120.0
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
    """

    document_id: str
    title: str | None
    source: str
    chunk_index: int


@dataclass(frozen=True)
class RAGAnswer:
    """Grounded question-answering result generated via RAG with source provenance.

    Attributes:
        answer: Generated textual answer from the LLM.
        citations: List of source chunks explicitly cited in the answer.
        context_chunks_used: Number of retrieved chunks supplied in the context window.
        model_name: Name of the LLM model used for generation.
    """

    answer: str
    citations: list[Citation]
    context_chunks_used: int
    model_name: str


def check_ollama_available(host: str = DEFAULT_OLLAMA_HOST, timeout: float = 5.0) -> bool:
    """Quickly check if the local Ollama server is responsive without generating text.

    Args:
        host: HTTP URL of the Ollama server (default: http://localhost:11434).
        timeout: Network timeout in seconds for the ping (default: 5.0).

    Returns:
        True if the Ollama server is reachable and responds, False otherwise.
    """
    try:
        client = ollama.Client(host=host, timeout=timeout)
        client.list()
        logger.debug("Ollama server at '%s' is reachable and active", host)
        return True
    except (ollama.RequestError, ollama.ResponseError, httpx.HTTPError, OSError, ConnectionError) as err:
        logger.debug("Ollama server at '%s' is unreachable: %s", host, err)
        return False


def _parse_summary_response(raw: str) -> StructuredSummary:
    """Parse structured summary fields from the raw LLM response using regex patterns.

    Tolerant to minor formatting anomalies; substitutes missing fields with a default string.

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


def summarize_document(
    text: str,
    model_name: str = DEFAULT_MODEL_NAME,
    host: str = DEFAULT_OLLAMA_HOST,
    timeout: float = DEFAULT_REQUEST_TIMEOUT,
) -> StructuredSummary:
    """Generate a structured, research-oriented summary of a document via local LLM.

    Args:
        text: Document text content to summarize.
        model_name: Ollama model identifier (default: 'llama3.1:8b').
        host: Ollama server endpoint.
        timeout: Request timeout in seconds.

    Returns:
        StructuredSummary containing problem, method, key result, limitations, and raw response.

    Raises:
        ModelNotFoundError: If the requested model is not installed locally.
        OllamaUnavailableError: If the Ollama server cannot be reached.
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

    logger.debug("Sending summarization request to model '%s' at '%s'", model_name, host)

    try:
        client = ollama.Client(host=host, timeout=timeout)
        response = client.chat(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text},
            ],
            options={"temperature": 0.1},
        )
    except ollama.ResponseError as err:
        if getattr(err, "status_code", None) == 404 or "not found" in str(err).lower():
            logger.warning("Model '%s' not found in Ollama: %s", model_name, err)
            raise ModelNotFoundError(model_name, cause=err) from err
        logger.warning("Ollama response error for model '%s': %s", model_name, err)
        raise OllamaUnavailableError(host, f"Erreur de réponse Ollama : {err}", cause=err) from err
    except (ollama.RequestError, httpx.HTTPError, OSError, ConnectionError) as err:
        logger.warning("Failed to connect to Ollama server at '%s': %s", host, err)
        raise OllamaUnavailableError(
            host, f"Impossible de contacter le serveur Ollama à {host} : {err}", cause=err
        ) from err

    raw_content = ""
    if hasattr(response, "message") and hasattr(response.message, "content"):
        raw_content = str(response.message.content)
    elif isinstance(response, dict) and "message" in response and "content" in response["message"]:
        raw_content = str(response["message"]["content"])
    else:
        raw_content = str(response)

    return _parse_summary_response(raw_content)


def answer_with_rag(
    question: str,
    search_results: list[SearchResult],
    model_name: str = DEFAULT_MODEL_NAME,
    host: str = DEFAULT_OLLAMA_HOST,
    timeout: float = DEFAULT_REQUEST_TIMEOUT,
) -> RAGAnswer:
    """Generate a factual, grounded answer to a question based strictly on retrieved search chunks.

    Args:
        question: User's query or research question.
        search_results: List of SearchResult chunks retrieved from semantic search.
        model_name: Ollama model identifier.
        host: Ollama server endpoint.
        timeout: Request timeout in seconds.

    Returns:
        RAGAnswer containing the generated text, cited sources, and metadata.

    Raises:
        ModelNotFoundError: If the requested model is not installed.
        OllamaUnavailableError: If Ollama is unreachable.
    """
    if not search_results:
        logger.debug("answer_with_rag called with empty search_results; returning immediate notice")
        return RAGAnswer(
            answer="Aucune information trouvée dans les documents indexés pour répondre à cette question.",
            citations=[],
            context_chunks_used=0,
            model_name=model_name,
        )

    # Take top K chunks without re-sorting
    context_chunks = search_results[:MAX_CONTEXT_CHUNKS]

    # Format context passages with unambiguous indexed source identifiers
    context_parts: list[str] = []
    for i, res in enumerate(context_chunks, start=1):
        doc_display = res.title if res.title else res.source
        context_parts.append(
            f"[Source {i}] (document: \"{doc_display}\", chunk {res.chunk_index}):\n{res.text}"
        )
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
        "Sending RAG query to model '%s' with %d context chunks",
        model_name,
        len(context_chunks),
    )

    try:
        client = ollama.Client(host=host, timeout=timeout)
        response = client.chat(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            options={"temperature": 0.1},
        )
    except ollama.ResponseError as err:
        if getattr(err, "status_code", None) == 404 or "not found" in str(err).lower():
            logger.warning("Model '%s' not found in Ollama: %s", model_name, err)
            raise ModelNotFoundError(model_name, cause=err) from err
        logger.warning("Ollama response error for model '%s': %s", model_name, err)
        raise OllamaUnavailableError(host, f"Erreur de réponse Ollama : {err}", cause=err) from err
    except (ollama.RequestError, httpx.HTTPError, OSError, ConnectionError) as err:
        logger.warning("Failed to connect to Ollama server at '%s': %s", host, err)
        raise OllamaUnavailableError(
            host, f"Impossible de contacter le serveur Ollama à {host} : {err}", cause=err
        ) from err

    raw_answer = ""
    if hasattr(response, "message") and hasattr(response.message, "content"):
        raw_answer = str(response.message.content)
    elif isinstance(response, dict) and "message" in response and "content" in response["message"]:
        raw_answer = str(response["message"]["content"])
    else:
        raw_answer = str(response)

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
                )
            )

    logger.debug("RAG generation complete: %d citations extracted from answer", len(citations))

    return RAGAnswer(
        answer=raw_answer,
        citations=citations,
        context_chunks_used=len(context_chunks),
        model_name=model_name,
    )
