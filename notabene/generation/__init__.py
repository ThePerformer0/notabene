"""Generation package for NotaBene: modular LLM backends (Ollama, API), summarization, and RAG."""

import os
from typing import Any, Literal

from notabene.generation.api_backend import (
    DEFAULT_API_BASE_URL,
    DEFAULT_API_MODEL_NAME,
    DEFAULT_API_TIMEOUT,
    APIBackend,
)
from notabene.generation.base import GenerationBackend
from notabene.generation.exceptions import (
    APIAuthenticationError,
    APIRateLimitError,
    APIRequestError,
    GenerationError,
    ModelNotFoundError,
    OllamaUnavailableError,
    StructuredOutputError,
)
from notabene.generation.ollama_backend import (
    DEFAULT_MODEL_NAME,
    DEFAULT_OLLAMA_HOST,
    DEFAULT_REQUEST_TIMEOUT,
    OllamaBackend,
)
from notabene.generation.rag_service import (
    MAX_CONTEXT_CHUNKS,
    CheckedQuote,
    Citation,
    RAGAnswer,
    StructuredSummary,
    answer_with_rag,
    summarize_document,
)

DEFAULT_OLLAMA_MODEL_NAME: str = DEFAULT_MODEL_NAME


def create_backend(
    kind: Literal["ollama", "api"] = "ollama",
    **kwargs: Any,
) -> GenerationBackend:
    """Instantiate the requested text generation backend.

    For kind='api', reads the key from kwargs['api_key'] if provided,
    otherwise from the NOTABENE_API_KEY environment variable.
    Raises APIAuthenticationError immediately if no valid key is found.

    Args:
        kind: Type of backend ('ollama' or 'api').
        **kwargs: Backend-specific arguments (model, model_name, host, api_key, base_url, timeout).

    Returns:
        Configured GenerationBackend instance.

    Raises:
        APIAuthenticationError: If kind='api' and no API key is provided.
        ValueError: If kind is unknown.
    """
    normalized_kind = str(kind).strip().lower()

    if normalized_kind == "ollama":
        model_name = kwargs.get("model_name") or kwargs.get("model") or DEFAULT_OLLAMA_MODEL_NAME
        host = kwargs.get("host") or DEFAULT_OLLAMA_HOST
        timeout = kwargs.get("timeout", DEFAULT_REQUEST_TIMEOUT)
        return OllamaBackend(
            model_name=str(model_name),
            host=str(host),
            timeout=float(timeout),
        )

    if normalized_kind == "api":
        api_key = kwargs.get("api_key") or os.environ.get("NOTABENE_API_KEY") or ""
        if not api_key or not str(api_key).strip():
            raise APIAuthenticationError(
                "Aucune clé API fournie. Spécifiez l'option --api-key ou définissez la variable d'environnement NOTABENE_API_KEY."
            )
        model_name = kwargs.get("model_name") or kwargs.get("model") or DEFAULT_API_MODEL_NAME
        base_url = kwargs.get("base_url") or DEFAULT_API_BASE_URL
        timeout = kwargs.get("timeout", DEFAULT_API_TIMEOUT)
        return APIBackend(
            api_key=str(api_key).strip(),
            model_name=str(model_name),
            base_url=str(base_url),
            timeout=float(timeout),
        )

    raise ValueError(f"Type de backend non supporté : '{kind}'. Choisissez 'ollama' ou 'api'.")


__all__ = [
    # Protocols & Backends
    "GenerationBackend",
    "OllamaBackend",
    "APIBackend",
    "create_backend",
    # Service Dataclasses & Functions
    "StructuredSummary",
    "CheckedQuote",
    "Citation",
    "RAGAnswer",
    "summarize_document",
    "answer_with_rag",
    # Constants
    "DEFAULT_MODEL_NAME",
    "DEFAULT_OLLAMA_MODEL_NAME",
    "DEFAULT_OLLAMA_HOST",
    "DEFAULT_REQUEST_TIMEOUT",
    "DEFAULT_API_MODEL_NAME",
    "DEFAULT_API_BASE_URL",
    "DEFAULT_API_TIMEOUT",
    "MAX_CONTEXT_CHUNKS",
    # Exceptions
    "GenerationError",
    "OllamaUnavailableError",
    "StructuredOutputError",
    "ModelNotFoundError",
    "APIAuthenticationError",
    "APIRequestError",
    "APIRateLimitError",
]
