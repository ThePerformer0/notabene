"""Tests of the application wiring: real resources, CORS, and the `notab serve` command."""

from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import pytest
from typer.testing import CliRunner

from notabene.api import Settings, create_app
from notabene.api.resources import Resources
from notabene.cli import app as cli_app
from tests.api.conftest import record


def test_settings_come_from_the_environment_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NOTABENE_LIBRARY_PATH", str(tmp_path / "env-library.db"))
    monkeypatch.setenv("NOTABENE_ALLOWED_HOSTS", "testserver")
    from notabene.library import Library

    record(Library(tmp_path / "env-library.db"))
    with TestClient(create_app()) as client:
        assert len(client.get("/documents").json()["documents"]) == 1


def test_real_resources_are_opened_once_and_lazily(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    created = MagicMock(return_value=MagicMock(model_name="m"))
    monkeypatch.setattr("notabene.api.resources.create_backend", created)
    settings = Settings(
        library_path=str(tmp_path / "lib" / "library.db"),
        chroma_dir=str(tmp_path / "chroma"),
        llm_backend="api",
        llm_model="gemini",
        api_base_url="https://example.com/v1",
        api_key="key",
        ollama_host="http://h:1",
    )
    resources = Resources(settings)
    assert not (tmp_path / "lib").exists()  # nothing opened before it is needed

    assert resources.library() is resources.library()
    assert resources.library().path == tmp_path / "lib" / "library.db"
    assert resources.collection() is resources.collection()
    assert (tmp_path / "chroma").is_dir()
    assert resources.backend() is resources.backend()
    created.assert_called_once_with(
        "api", model="gemini", host="http://h:1", base_url="https://example.com/v1", api_key="key"
    )


def test_retrieve_embeds_the_question_and_searches_the_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    embed = MagicMock(return_value=[0.1, 0.2])
    search = MagicMock(return_value=["result"])
    monkeypatch.setattr("notabene.api.resources.embed_query", embed)
    monkeypatch.setattr("notabene.api.resources.search", search)
    resources = Resources(Settings(library_path=str(tmp_path / "l.db"), chroma_dir=str(tmp_path / "c")))

    assert resources.retrieve("question", 3, "pdf") == ["result"]
    embed.assert_called_once_with("question")
    search.assert_called_once_with([0.1, 0.2], collection=resources.collection(), top_k=3, source_type="pdf")


def test_cors_allows_the_configured_origin_only(client: TestClient) -> None:
    allowed = client.options(
        "/ask", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"}
    )
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:5173"

    refused = client.options("/ask", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in refused.headers


def test_serve_starts_uvicorn_on_the_app_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    run = MagicMock()
    monkeypatch.setattr("uvicorn.run", run)

    result = CliRunner().invoke(cli_app, ["serve", "--host", "0.0.0.0", "--port", "9000"])

    assert result.exit_code == 0, result.output
    run.assert_called_once_with("notabene.api.app:create_app", factory=True, host="0.0.0.0", port=9000, reload=False)
    assert "/docs" in result.output


@pytest.mark.parametrize(
    ("args", "env_hosts", "url", "warned"),
    [
        ([], None, "http://127.0.0.1:8000", False),
        (["--host", "localhost"], None, "http://localhost:8000", False),
        (["--host", "0.0.0.0"], None, "http://127.0.0.1:8000", True),
        (["--host", "::"], None, "http://127.0.0.1:8000", True),
        (["--host", "192.168.1.10"], None, "http://192.168.1.10:8000", True),
        (["--host", "192.168.1.10"], "192.168.1.10", "http://192.168.1.10:8000", False),
        (["--host", "0.0.0.0"], "*", "http://127.0.0.1:8000", False),
    ],
)
def test_serve_prints_a_reachable_url_and_warns_about_hosts(
    monkeypatch: pytest.MonkeyPatch, args: list[str], env_hosts: str | None, url: str, warned: bool
) -> None:
    monkeypatch.setattr("uvicorn.run", MagicMock())
    if env_hosts is None:
        monkeypatch.delenv("NOTABENE_ALLOWED_HOSTS", raising=False)
    else:
        monkeypatch.setenv("NOTABENE_ALLOWED_HOSTS", env_hosts)

    result = CliRunner().invoke(cli_app, ["serve", *args])

    output = " ".join(result.output.split())
    assert result.exit_code == 0, result.output
    assert url in output
    assert ("NOTABENE_ALLOWED_HOSTS" in output) is warned
