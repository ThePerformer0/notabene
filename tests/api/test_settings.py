"""Tests of the server settings read from the environment."""

import pytest

from notabene.api.settings import DEFAULT_ALLOWED_HOSTS, DEFAULT_CORS_ORIGINS, DEFAULT_MAX_UPLOAD_MB, Settings
from notabene.library import DEFAULT_LIBRARY_PATH
from notabene.storage.chroma_store import DEFAULT_PERSIST_DIR


def test_defaults_when_nothing_is_set() -> None:
    settings = Settings.from_env({})
    assert settings == Settings()
    assert settings.library_path == DEFAULT_LIBRARY_PATH
    assert settings.chroma_dir == DEFAULT_PERSIST_DIR
    assert settings.llm_backend == "ollama"
    assert settings.llm_model is None
    assert settings.api_key is None
    assert settings.cors_origins == DEFAULT_CORS_ORIGINS
    assert settings.allowed_hosts == DEFAULT_ALLOWED_HOSTS == ("localhost", "127.0.0.1", "[::1]")
    assert settings.max_upload_bytes == DEFAULT_MAX_UPLOAD_MB * 1024 * 1024


def test_every_variable_is_read() -> None:
    settings = Settings.from_env(
        {
            "NOTABENE_LIBRARY_PATH": "/data/lib.db",
            "NOTABENE_CHROMA_DIR": "/data/chroma",
            "NOTABENE_LLM_BACKEND": " API ",
            "NOTABENE_LLM_MODEL": "gemini-2.5-flash",
            "NOTABENE_OLLAMA_HOST": "http://ollama:11434",
            "NOTABENE_API_BASE_URL": "https://example.com/v1",
            "NOTABENE_API_KEY": " secret ",
            "NOTABENE_CORS_ORIGINS": "https://a.example, https://b.example ,",
            "NOTABENE_MAX_UPLOAD_MB": "5",
            "NOTABENE_ALLOWED_HOSTS": "notabene.example, ,localhost",
        }
    )
    assert settings == Settings(
        library_path="/data/lib.db",
        chroma_dir="/data/chroma",
        llm_backend="api",
        llm_model="gemini-2.5-flash",
        ollama_host="http://ollama:11434",
        api_base_url="https://example.com/v1",
        api_key="secret",
        cors_origins=("https://a.example", "https://b.example"),
        max_upload_bytes=5 * 1024 * 1024,
        allowed_hosts=("notabene.example", "localhost"),
    )


def test_blank_variables_keep_the_defaults() -> None:
    assert Settings.from_env({"NOTABENE_LLM_MODEL": "  ", "NOTABENE_LIBRARY_PATH": ""}) == Settings()


def test_reads_the_process_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NOTABENE_LLM_MODEL", "mistral")
    assert Settings.from_env().llm_model == "mistral"


def test_unknown_backend_is_refused() -> None:
    with pytest.raises(ValueError, match="openai"):
        Settings.from_env({"NOTABENE_LLM_BACKEND": "openai"})


@pytest.mark.parametrize("value", ["ten", "1.5"])
def test_invalid_upload_limit_is_refused(value: str) -> None:
    with pytest.raises(ValueError, match="NOTABENE_MAX_UPLOAD_MB"):
        Settings.from_env({"NOTABENE_MAX_UPLOAD_MB": value})


@pytest.mark.parametrize("value", ["0", "-1"])
def test_non_positive_upload_limit_is_refused(value: str) -> None:
    with pytest.raises(ValueError, match="positive"):
        Settings.from_env({"NOTABENE_MAX_UPLOAD_MB": value})


def test_the_api_key_never_appears_in_the_representation() -> None:
    settings = Settings(llm_backend="api", api_key="sk-very-secret")
    assert "sk-very-secret" not in repr(settings)
    assert "api_key=set" in repr(settings)
    assert "api_key=unset" in repr(Settings())
