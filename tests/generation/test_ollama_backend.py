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



def test_ollama_backend_passes_the_json_schema_as_format(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_client = MagicMock()
    mock_client.chat.return_value.message.content = '{"answer": "ok"}'
    monkeypatch.setattr("ollama.Client", lambda **kwargs: mock_client)
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}

    result = OllamaBackend(model_name="llama3.1:8b").chat("Système", "Question", json_schema=schema)

    assert result == '{"answer": "ok"}'
    assert mock_client.chat.call_args.kwargs["format"] == schema


def _response_error(status_code: int) -> Exception:
    return ollama.ResponseError("cannot unmarshal object into format", status_code)


def test_ollama_backend_retries_without_format_on_old_servers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ollama servers older than 0.5 answer 400 to a schema object in `format`."""
    mock_client = MagicMock()
    ok = MagicMock()
    ok.message.content = '{"answer": "ok"}'
    mock_client.chat.side_effect = [_response_error(400), ok]
    monkeypatch.setattr("ollama.Client", lambda **kwargs: mock_client)

    result = OllamaBackend().chat("Système", "Question", json_schema={"type": "object"})

    assert result == '{"answer": "ok"}'
    first, second = mock_client.chat.call_args_list
    assert "format" in first.kwargs and "format" not in second.kwargs
    assert second.kwargs["messages"] == first.kwargs["messages"]


@pytest.mark.parametrize(("schema", "status"), [(None, 400), ({"type": "object"}, 500)])
def test_ollama_backend_does_not_retry_other_errors(
    monkeypatch: pytest.MonkeyPatch, schema: dict | None, status: int
) -> None:
    mock_client = MagicMock()
    mock_client.chat.side_effect = _response_error(status)
    monkeypatch.setattr("ollama.Client", lambda **kwargs: mock_client)

    with pytest.raises(OllamaUnavailableError):
        OllamaBackend().chat("Système", "Question", json_schema=schema)

    assert mock_client.chat.call_count == 1


def test_ollama_backend_does_not_retry_a_400_unrelated_to_the_format(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_client = MagicMock()
    mock_client.chat.side_effect = ollama.ResponseError("prompt too long", 400)
    monkeypatch.setattr("ollama.Client", lambda **kwargs: mock_client)

    with pytest.raises(OllamaUnavailableError):
        OllamaBackend().chat("Système", "Question", json_schema={"type": "object"})

    assert mock_client.chat.call_count == 1
