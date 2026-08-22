"""Generation package for NotaBene: Ollama LLM integration, structured summarization, and RAG."""

from notabene.generation.exceptions import (
    GenerationError,
    ModelNotFoundError,
    OllamaUnavailableError,
)
from notabene.generation.ollama_client import (
    DEFAULT_MODEL_NAME,
    DEFAULT_OLLAMA_HOST,
    DEFAULT_REQUEST_TIMEOUT,
    MAX_CONTEXT_CHUNKS,
    Citation,
    RAGAnswer,
    StructuredSummary,
    answer_with_rag,
    check_ollama_available,
    summarize_document,
)

__all__ = [
    "StructuredSummary",
    "Citation",
    "RAGAnswer",
    "check_ollama_available",
    "summarize_document",
    "answer_with_rag",
    "DEFAULT_OLLAMA_HOST",
    "DEFAULT_MODEL_NAME",
    "DEFAULT_REQUEST_TIMEOUT",
    "MAX_CONTEXT_CHUNKS",
    "GenerationError",
    "OllamaUnavailableError",
    "ModelNotFoundError",
]
