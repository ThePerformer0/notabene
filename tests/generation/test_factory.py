"""Unit tests for notabene.generation.create_backend factory function."""

import pytest

from notabene.generation import (
    APIBackend,
    OllamaBackend,
    create_backend,
)
from notabene.generation.exceptions import APIAuthenticationError


def test_create_backend_ollama_default() -> None:
    """Verify create_backend returns an OllamaBackend with default parameters."""
    backend = create_backend("ollama")

    assert isinstance(backend, OllamaBackend)
    assert backend.model_name == "llama3.1:8b"
    assert backend.host == "http://localhost:11434"


def test_create_backend_ollama_custom_args() -> None:
    """Verify create_backend configures custom model and host for Ollama."""
    backend = create_backend("ollama", model="mistral:7b", host="http://192.168.1.50:11434")

    assert isinstance(backend, OllamaBackend)
    assert backend.model_name == "mistral:7b"
    assert backend.host == "http://192.168.1.50:11434"


def test_create_backend_api_reads_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify create_backend reads NOTABENE_API_KEY environment variable if api_key is omitted."""
    monkeypatch.setenv("NOTABENE_API_KEY", "sk-env-key-12345")

    backend = create_backend("api")

    assert isinstance(backend, APIBackend)
    assert backend.model_name == "gpt-4o-mini"
    assert backend.api_key == "sk-env-key-12345"


def test_create_backend_api_prefers_explicit_kwarg(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify explicit api_key in kwargs takes precedence over environment variable."""
    monkeypatch.setenv("NOTABENE_API_KEY", "sk-env-key-12345")

    backend = create_backend("api", api_key="sk-explicit-key-999", model="gpt-4o")

    assert isinstance(backend, APIBackend)
    assert backend.model_name == "gpt-4o"
    assert backend.api_key == "sk-explicit-key-999"


def test_create_backend_api_missing_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify create_backend raises APIAuthenticationError immediately when no API key is found."""
    monkeypatch.delenv("NOTABENE_API_KEY", raising=False)

    with pytest.raises(APIAuthenticationError) as exc_info:
        create_backend("api")

    assert "Aucune clé API fournie" in str(exc_info.value)


def test_create_backend_unknown_kind_raises() -> None:
    """Verify create_backend raises ValueError when an unknown backend kind is provided."""
    with pytest.raises(ValueError, match="Type de backend non supporté"):
        create_backend("unknown_kind")  # type: ignore[arg-type]
