"""Unit tests for notabene.generation.api_backend module."""

from unittest.mock import MagicMock

import httpx
import openai
import pytest

from notabene.generation.api_backend import APIBackend
from notabene.generation.exceptions import (
    APIAuthenticationError,
    APIRateLimitError,
    APIRequestError,
    ModelNotFoundError,
)


def _make_dummy_response(status_code: int) -> httpx.Response:
    """Helper to create dummy httpx response for OpenAI error instantiations."""
    req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    return httpx.Response(status_code=status_code, request=req)


def test_api_backend_missing_key_raises_immediately() -> None:
    """Verify that instantiating APIBackend with empty or blank key raises APIAuthenticationError immediately."""
    with pytest.raises(APIAuthenticationError) as exc_info:
        APIBackend(api_key="")

    assert "clé API non vide" in str(exc_info.value)

    with pytest.raises(APIAuthenticationError):
        APIBackend(api_key="   \t\n")


def test_api_backend_repr_masks_api_key() -> None:
    """Verify that str() and repr() of APIBackend never expose the secret API key."""
    secret = "sk-super-secret-key-12345"
    backend = APIBackend(api_key=secret)

    assert secret not in repr(backend)
    assert secret not in str(backend)


def test_api_backend_chat_returns_content(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify chat sends request and extracts choice content from response."""
    mock_client = MagicMock()
    mock_choice = MagicMock()
    mock_choice.message.content = "Réponse générée par API externe"
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    mock_client.chat.completions.create.return_value = mock_response

    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: mock_client)

    backend = APIBackend(api_key="sk-valid-key", model_name="gpt-4o-mini")
    result = backend.chat(system_prompt="Système", user_prompt="Question", temperature=0.1)

    assert result == "Réponse générée par API externe"
    mock_client.chat.completions.create.assert_called_once_with(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "Système"},
            {"role": "user", "content": "Question"},
        ],
        temperature=0.1,
    )


def test_api_backend_authentication_error_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify authentication error raises APIAuthenticationError without leaking the secret key."""
    secret = "sk-test-secret-401-leak-check"
    mock_client = MagicMock()
    auth_err = openai.AuthenticationError(
        "Incorrect API key provided",
        response=_make_dummy_response(401),
        body=None,
    )
    mock_client.chat.completions.create.side_effect = auth_err
    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: mock_client)

    backend = APIBackend(api_key=secret)
    with pytest.raises(APIAuthenticationError) as exc_info:
        backend.chat(system_prompt="Sys", user_prompt="User")

    assert secret not in str(exc_info.value)
    assert exc_info.value.cause == auth_err


def test_api_backend_rate_limit_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify HTTP 429 rate limit raises APIRateLimitError with clear message."""
    mock_client = MagicMock()
    rate_err = openai.RateLimitError(
        "Rate limit exceeded",
        response=_make_dummy_response(429),
        body=None,
    )
    mock_client.chat.completions.create.side_effect = rate_err
    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: mock_client)

    backend = APIBackend(api_key="sk-test-key")
    with pytest.raises(APIRateLimitError) as exc_info:
        backend.chat(system_prompt="Sys", user_prompt="User")

    assert "429" in str(exc_info.value)
    assert exc_info.value.cause == rate_err


def test_api_backend_connection_error_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify connection error raises APIRequestError."""
    mock_client = MagicMock()
    conn_err = openai.APIConnectionError(request=httpx.Request("POST", "https://api.openai.com/v1"))
    mock_client.chat.completions.create.side_effect = conn_err
    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: mock_client)

    backend = APIBackend(api_key="sk-test-key")
    with pytest.raises(APIRequestError) as exc_info:
        backend.chat(system_prompt="Sys", user_prompt="User")

    assert exc_info.value.cause == conn_err


def test_api_backend_model_not_found_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 404 model not found raises ModelNotFoundError."""
    mock_client = MagicMock()
    not_found_err = openai.NotFoundError(
        "Model not found",
        response=_make_dummy_response(404),
        body=None,
    )
    mock_client.chat.completions.create.side_effect = not_found_err
    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: mock_client)

    backend = APIBackend(api_key="sk-test-key", model_name="unknown-model")
    with pytest.raises(ModelNotFoundError) as exc_info:
        backend.chat(system_prompt="Sys", user_prompt="User")

    assert exc_info.value.model_name == "unknown-model"
    assert exc_info.value.cause == not_found_err


def test_api_backend_is_available_true_when_models_list_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify is_available returns True when models.list() succeeds."""
    mock_client = MagicMock()
    mock_client.models.list.return_value = []
    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: mock_client)

    backend = APIBackend(api_key="sk-valid-key")
    assert backend.is_available() is True
    mock_client.models.list.assert_called_once()


def test_api_backend_is_available_false_on_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify is_available returns False without raising when connection or auth fails."""
    mock_client = MagicMock()
    mock_client.models.list.side_effect = openai.AuthenticationError(
        "Invalid key", response=_make_dummy_response(401), body=None
    )
    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: mock_client)

    backend = APIBackend(api_key="sk-invalid-key")
    assert backend.is_available() is False


def test_api_backend_is_available_false_without_real_call_on_missing_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify is_available returns False without making any network or client call if key is empty."""
    mock_openai_cls = MagicMock()
    monkeypatch.setattr("openai.OpenAI", mock_openai_cls)

    backend = object.__new__(APIBackend)
    object.__setattr__(backend, "api_key", "")
    object.__setattr__(backend, "model_name", "gpt-4o-mini")
    object.__setattr__(backend, "base_url", "https://api.openai.com/v1")
    object.__setattr__(backend, "timeout", 60.0)

    assert backend.is_available() is False
    mock_openai_cls.assert_not_called()



_SCHEMA = {"title": "RAGPayload", "type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}


def _client_returning(content: str) -> MagicMock:
    mock_client = MagicMock()
    mock_choice = MagicMock()
    mock_choice.message.content = content
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    mock_client.chat.completions.create.return_value = mock_response
    return mock_client


def test_api_backend_sends_the_json_schema_as_response_format(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_client = _client_returning('{"answer": "ok"}')
    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: mock_client)

    result = APIBackend(api_key="sk-valid-key").chat("Système", "Question", json_schema=_SCHEMA)

    assert result == '{"answer": "ok"}'
    response_format = mock_client.chat.completions.create.call_args.kwargs["response_format"]
    schema_without_title = {k: v for k, v in _SCHEMA.items() if k != "title"}
    assert response_format == {
        "type": "json_schema",
        "json_schema": {"name": "RAGPayload", "schema": schema_without_title},
    }


def test_api_backend_retries_without_response_format_when_the_provider_rejects_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_client = _client_returning('{"answer": "ok"}')
    rejected = openai.BadRequestError(
        "Invalid parameter", response=_make_dummy_response(400), body={"param": "response_format"}
    )
    mock_client.chat.completions.create.side_effect = [rejected, mock_client.chat.completions.create.return_value]
    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: mock_client)

    result = APIBackend(api_key="sk-valid-key").chat("Système", "Question", json_schema=_SCHEMA)

    assert result == '{"answer": "ok"}'
    first, second = mock_client.chat.completions.create.call_args_list
    assert "response_format" in first.kwargs
    assert "response_format" not in second.kwargs
    assert second.kwargs["messages"] == first.kwargs["messages"]


def test_api_backend_bad_request_without_schema_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = openai.BadRequestError(
        "context too long", response=_make_dummy_response(400), body=None
    )
    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: mock_client)

    with pytest.raises(APIRequestError):
        APIBackend(api_key="sk-valid-key").chat("Système", "Question")

    assert mock_client.chat.completions.create.call_count == 1


def test_api_backend_schema_name_is_sanitized(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_client = _client_returning("{}")
    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: mock_client)

    APIBackend(api_key="sk-valid-key").chat("S", "Q", json_schema={"title": "My Schema (v2)", "type": "object"})

    assert mock_client.chat.completions.create.call_args.kwargs["response_format"]["json_schema"]["name"] == "My_Schema__v2_"


def test_api_backend_retries_without_response_format_on_422(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_client = _client_returning('{"answer": "ok"}')
    rejected = openai.UnprocessableEntityError("json_schema is not supported", response=_make_dummy_response(422), body=None)
    mock_client.chat.completions.create.side_effect = [rejected, mock_client.chat.completions.create.return_value]
    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: mock_client)

    assert APIBackend(api_key="sk-valid-key").chat("S", "Q", json_schema=_SCHEMA) == '{"answer": "ok"}'
    assert "response_format" not in mock_client.chat.completions.create.call_args_list[1].kwargs


def test_api_backend_does_not_retry_errors_unrelated_to_the_format(monkeypatch: pytest.MonkeyPatch) -> None:
    """A context-length error would only fail again: one call, not two."""
    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = openai.BadRequestError(
        "This model's maximum context length is 8192 tokens",
        response=_make_dummy_response(400),
        body={"code": "context_length_exceeded"},
    )
    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: mock_client)

    with pytest.raises(APIRequestError):
        APIBackend(api_key="sk-valid-key").chat("S", "Q", json_schema=_SCHEMA)

    assert mock_client.chat.completions.create.call_count == 1
