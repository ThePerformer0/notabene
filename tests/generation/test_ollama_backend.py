"""Unit tests for notabene.generation.ollama_backend module."""

from unittest.mock import MagicMock

import httpx
import ollama
import pytest

from notabene.generation.exceptions import (
    ModelNotFoundError,
    OllamaUnavailableError,
)
from notabene.generation.ollama_backend import OllamaBackend


def test_ollama_backend_is_available_true_when_server_responds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify is_available returns True when client.list() succeeds."""
    mock_client = MagicMock()
    mock_client.list.return_value = {"models": []}
    monkeypatch.setattr("ollama.Client", lambda **kwargs: mock_client)

    backend = OllamaBackend()
    assert backend.is_available() is True
    mock_client.list.assert_called_once()


def test_ollama_backend_is_available_false_on_connection_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify is_available returns False without raising when connection fails."""
    mock_client = MagicMock()
    mock_client.list.side_effect = httpx.ConnectError("Connection refused")
    monkeypatch.setattr("ollama.Client", lambda **kwargs: mock_client)

    backend = OllamaBackend()
    assert backend.is_available() is False


def test_ollama_backend_chat_returns_text_content(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify chat sends prompts and returns extracted textual content."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.message.content = "Contenu généré par Ollama"
    mock_client.chat.return_value = mock_response
    monkeypatch.setattr("ollama.Client", lambda **kwargs: mock_client)

    backend = OllamaBackend(model_name="llama3.1:8b")
    result = backend.chat(system_prompt="Système", user_prompt="Question", temperature=0.1)

    assert result == "Contenu généré par Ollama"
    mock_client.chat.assert_called_once_with(
        model="llama3.1:8b",
        messages=[
            {"role": "system", "content": "Système"},
            {"role": "user", "content": "Question"},
        ],
        options={"temperature": 0.1},
    )


def test_ollama_backend_chat_model_not_found_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify chat raises ModelNotFoundError when model is missing (status 404)."""
    mock_client = MagicMock()
    error_404 = ollama.ResponseError("model 'nonexistent:latest' not found", status_code=404)
    mock_client.chat.side_effect = error_404
    monkeypatch.setattr("ollama.Client", lambda **kwargs: mock_client)

    backend = OllamaBackend(model_name="nonexistent:latest")
    with pytest.raises(ModelNotFoundError) as exc_info:
        backend.chat(system_prompt="Système", user_prompt="Texte")

    assert exc_info.value.model_name == "nonexistent:latest"
    assert "ollama pull nonexistent:latest" in str(exc_info.value)
    assert exc_info.value.cause == error_404


def test_ollama_backend_chat_connection_error_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify chat raises OllamaUnavailableError when connection to server fails."""
    mock_client = MagicMock()
    conn_error = httpx.ConnectError("Failed to establish connection")
    mock_client.chat.side_effect = conn_error
    monkeypatch.setattr("ollama.Client", lambda **kwargs: mock_client)

    backend = OllamaBackend(host="http://localhost:11434")
    with pytest.raises(OllamaUnavailableError) as exc_info:
        backend.chat(system_prompt="Système", user_prompt="Texte")

    assert exc_info.value.host == "http://localhost:11434"
    assert exc_info.value.cause == conn_error


def test_ollama_backend_unexpected_exception_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify unexpected exceptions propagate unwrapped."""
    mock_client = MagicMock()
    mock_client.chat.side_effect = RuntimeError("Fatal hardware interrupt")
    monkeypatch.setattr("ollama.Client", lambda **kwargs: mock_client)

    backend = OllamaBackend()
    with pytest.raises(RuntimeError) as exc_info:
        backend.chat(system_prompt="Système", user_prompt="Texte")

    assert "Fatal hardware interrupt" in str(exc_info.value)


def test_ollama_backend_handles_missing_ollama_package(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify is_available and chat handle missing ollama library gracefully."""
    import notabene.generation.ollama_backend as ob_mod

    monkeypatch.setattr(ob_mod, "_OLLAMA_AVAILABLE", False)
    monkeypatch.setattr(ob_mod, "ollama", None)

    backend = OllamaBackend()
    assert backend.is_available() is False

    with pytest.raises(OllamaUnavailableError) as exc_info:
        backend.chat(system_prompt="Système", user_prompt="Texte")

    assert "ollama" in str(exc_info.value).lower()

