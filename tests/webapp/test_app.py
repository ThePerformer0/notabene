"""Unit tests for the NotaBene Streamlit web application using AppTest."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import notabene.generation as gen_mod
import notabene.ingestion as ing_mod
import notabene.library as library_mod
import notabene.processing as proc_mod
import notabene.services as services_mod
import notabene.storage as storage_mod
from notabene.processing.quote_matching import QuoteStatus
from notabene.generation import (
    CheckedQuote,
    Citation,
    OllamaBackend,
    RAGAnswer,
    StructuredSummary,
)
from notabene.services import IngestionResult, RemovalResult
from notabene.storage.chroma_store import SearchResult
from notabene.library.store import Library
import notabene.webapp.app as app_mod

APP_PATH = str(Path(__file__).resolve().parent.parent.parent / "notabene" / "webapp" / "app.py")


@pytest.fixture(autouse=True)
def cleanup_streamlit_cache() -> None:
    """Clear Streamlit resource cache before and after every test."""
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


@pytest.fixture(autouse=True)
def bridge_app_namespace_to_imports(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bridge any monkeypatches targeting notabene.webapp.app to the packages imported by AppTest."""
    # Generation
    monkeypatch.setattr(gen_mod, "create_backend", lambda *a, **k: app_mod.create_backend(*a, **k))
    monkeypatch.setattr(gen_mod, "answer_with_rag", lambda *a, **k: app_mod.answer_with_rag(*a, **k))
    monkeypatch.setattr(gen_mod, "summarize_document", lambda *a, **k: app_mod.summarize_document(*a, **k))

    # Storage
    monkeypatch.setattr(storage_mod, "get_chroma_client", lambda *a, **k: MagicMock())
    monkeypatch.setattr(storage_mod, "search", lambda *a, **k: app_mod.chroma_search(*a, **k))
    monkeypatch.setattr(storage_mod, "get_or_create_collection", lambda client: app_mod.get_cached_collection())

    # Ingestion
    monkeypatch.setattr(ing_mod, "extract_pdf", lambda *a, **k: app_mod.extract_pdf(*a, **k))

    # Processing
    monkeypatch.setattr(proc_mod, "embed_query", lambda *a, **k: app_mod.embed_query(*a, **k))

    # Services
    monkeypatch.setattr(services_mod, "ingest_pdf", lambda *a, **k: app_mod.ingest_pdf(*a, **k))
    monkeypatch.setattr(services_mod, "ingest_web", lambda *a, **k: app_mod.ingest_web(*a, **k))
    monkeypatch.setattr(services_mod, "remove_document", lambda *a, **k: app_mod.remove_document(*a, **k))

    # Library: every Library(...) opened by the app resolves to the test's library
    monkeypatch.setattr(library_mod, "Library", lambda *a, **k: app_mod.get_cached_library())


@pytest.fixture(autouse=True)
def app_library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Library:
    """A real, empty SQLite library in a temporary directory, used by the app under test."""
    library = Library(tmp_path / "library.db")
    monkeypatch.setattr("notabene.webapp.app.get_cached_library", lambda: library)
    return library


def _add_document(
    library: Library,
    document_id: str,
    title: str,
    source: str,
    texts: list[str] | None = None,
    chunk_count: int = 3,
) -> None:
    """Record a PDF document in the test library."""
    library.save_document(
        document_id=document_id,
        source_type="pdf",
        source=source,
        title=title,
        author=None,
        texts=texts or ["page one text", "page two text"],
        paginated=True,
        chunk_count=chunk_count,
    )


@pytest.fixture
def mock_empty_storage(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Fixture mocking the cached ChromaDB collection with an empty in-memory mock."""
    mock_coll = MagicMock()
    monkeypatch.setattr("notabene.webapp.app.get_cached_collection", lambda: mock_coll)
    return mock_coll


def test_no_real_chromadb_directory_created_during_tests(
    mock_empty_storage: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify that running the app in tests never creates a real ChromaDB directory on disk."""
    # Isole le répertoire de travail courant sur un dossier temporaire vide,
    # pour détecter sans ambiguïté toute création de répertoire ChromaDB réel.
    monkeypatch.chdir(tmp_path)

    mock_backend = MagicMock()
    mock_backend.model_name = "llama3.1:8b"
    monkeypatch.setattr("notabene.webapp.app.create_backend", lambda *args, **kwargs: mock_backend)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()

    assert not at.exception

    # Vérification directe et sans ambiguïté : aucun répertoire de
    # persistance ChromaDB ne doit avoir été créé sur le disque.
    from notabene.storage.chroma_store import DEFAULT_PERSIST_DIR

    created_paths = list(tmp_path.rglob("*"))
    assert not (tmp_path / DEFAULT_PERSIST_DIR).exists(), (
        f"Un vrai répertoire ChromaDB a été créé pendant le test : "
        f"{tmp_path / DEFAULT_PERSIST_DIR}. Contenu du répertoire de travail : {created_paths}"
    )


def test_app_loads_without_error(
    mock_empty_storage: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that the Streamlit app loads all tabs and sidebar without unhandled exceptions."""
    mock_backend = MagicMock(spec=OllamaBackend)
    mock_backend.model_name = "llama3.1:8b"
    mock_backend.is_available.return_value = True
    monkeypatch.setattr("notabene.webapp.app.create_backend", lambda *args, **kwargs: mock_backend)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()

    assert not at.exception
    assert len(at.title) > 0
    assert "NotaBene" in at.title[0].value


def test_backend_status_not_checked_automatically_on_load(
    mock_empty_storage: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that is_available() is NOT called on load, and only called upon refresh click."""
    mock_backend = MagicMock(spec=OllamaBackend)
    mock_backend.model_name = "llama3.1:8b"
    mock_backend.is_available = MagicMock(return_value=True)
    monkeypatch.setattr("notabene.webapp.app.create_backend", lambda *args, **kwargs: mock_backend)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()

    assert not at.exception
    # Ensure no network check occurred automatically during page load
    mock_backend.is_available.assert_not_called()
    assert any("Status not checked" in inf.value for inf in at.sidebar.info)

    # Click the refresh button in the sidebar
    at.button(key="btn_refresh_backend_status").click().run()

    assert not at.exception
    mock_backend.is_available.assert_called_once()
    assert any("Available" in s.value for s in at.sidebar.success)


def test_sidebar_shows_ollama_status(
    mock_empty_storage: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that sidebar displays success or error status upon explicit refresh click."""
    # Test available Ollama
    mock_backend_ok = MagicMock(spec=OllamaBackend)
    mock_backend_ok.model_name = "llama3.1:8b"
    mock_backend_ok.is_available.return_value = True

    monkeypatch.setattr("notabene.webapp.app.create_backend", lambda *args, **kwargs: mock_backend_ok)
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.button(key="btn_refresh_backend_status").click().run()

    assert not at.exception
    assert len(at.sidebar.success) > 0
    assert "Available" in at.sidebar.success[0].value

    # Test unavailable Ollama
    mock_backend_down = MagicMock(spec=OllamaBackend)
    mock_backend_down.model_name = "llama3.1:8b"
    mock_backend_down.is_available.return_value = False

    monkeypatch.setattr("notabene.webapp.app.create_backend", lambda *args, **kwargs: mock_backend_down)
    at_down = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at_down.button(key="btn_refresh_backend_status").click().run()

    assert not at_down.exception
    assert len(at_down.sidebar.error) > 0
    assert "Unavailable" in at_down.sidebar.error[0].value


def test_backend_status_resets_on_config_change(
    mock_empty_storage: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that changing backend configuration resets the cached availability status to None."""
    mock_backend = MagicMock(spec=OllamaBackend)
    mock_backend.model_name = "llama3.1:8b"
    mock_backend.is_available.return_value = True
    monkeypatch.setattr("notabene.webapp.app.create_backend", lambda *args, **kwargs: mock_backend)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.button(key="btn_refresh_backend_status").click().run()

    assert at.session_state["backend_available"] is True
    assert any("Available" in s.value for s in at.sidebar.success)

    # Change the model name
    at.sidebar.text_input(key="sidebar_ollama_model").input("mistral:7b").run()

    assert not at.exception
    assert at.session_state["backend_available"] is None
    assert any("Status not checked" in inf.value for inf in at.sidebar.info)


def _ingestion_result(*, already_indexed: bool) -> IngestionResult:
    return IngestionResult(
        document_id="mocked_hash_123456",
        source_type="pdf",
        source="sample.pdf",
        title=None if already_indexed else "Attention Is All You Need",
        chunk_count=0 if already_indexed else 3,
        already_indexed=already_indexed,
    )


def test_add_pdf_tab_shows_warning_when_already_indexed(
    mock_empty_storage: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that an already indexed PDF shows a warning and no success message."""
    mock_ingest = MagicMock(return_value=_ingestion_result(already_indexed=True))
    monkeypatch.setattr("notabene.webapp.app.ingest_pdf", mock_ingest)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    pdf_bytes = b"%PDF-1.4 sample test pdf file"
    at.file_uploader(key="tab_add_pdf_uploader").upload("sample.pdf", pdf_bytes, "application/pdf").run()
    at.button(key="btn_index_pdf").click().run()

    assert not at.exception
    mock_ingest.assert_called_once()
    assert mock_ingest.call_args.kwargs["force"] is False
    assert mock_ingest.call_args.kwargs["source"] == "sample.pdf"
    assert any("already indexed" in w.value.lower() for w in at.warning)
    assert not at.success


def test_add_pdf_tab_shows_success_after_indexing(
    mock_empty_storage: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that a newly indexed PDF shows its title and chunk count."""
    mock_ingest = MagicMock(return_value=_ingestion_result(already_indexed=False))
    monkeypatch.setattr("notabene.webapp.app.ingest_pdf", mock_ingest)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    pdf_bytes = b"%PDF-1.4 sample test pdf file"
    at.file_uploader(key="tab_add_pdf_uploader").upload("sample.pdf", pdf_bytes, "application/pdf").run()
    at.button(key="btn_index_pdf").click().run()

    assert not at.exception
    assert any(
        "Attention Is All You Need" in s.value and "3 chunks" in s.value for s in at.success
    )
    assert not at.warning


def test_add_pdf_tab_force_checkbox_is_forwarded(
    mock_empty_storage: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that ticking 'Re-index anyway' forwards force=True to the ingestion service."""
    mock_ingest = MagicMock(return_value=_ingestion_result(already_indexed=False))
    monkeypatch.setattr("notabene.webapp.app.ingest_pdf", mock_ingest)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    pdf_bytes = b"%PDF-1.4 sample test pdf file"
    at.file_uploader(key="tab_add_pdf_uploader").upload("sample.pdf", pdf_bytes, "application/pdf").run()
    at.checkbox(key="tab_add_force_pdf").check().run()
    at.button(key="btn_index_pdf").click().run()

    assert not at.exception
    assert mock_ingest.call_args.kwargs["force"] is True


def _web_ingestion_result(*, already_indexed: bool) -> IngestionResult:
    return IngestionResult(
        document_id="webhash1234567890",
        source_type="web",
        source="https://example.com/article",
        title="A Web Article",
        chunk_count=0 if already_indexed else 5,
        already_indexed=already_indexed,
    )


def _submit_web_url(force: bool = False) -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.text_input(key="tab_add_web_url").input("  https://example.com/article  ").run()
    if force:
        at.checkbox(key="tab_add_force_web").check().run()
    at.button(key="btn_index_web").click().run()
    return at


def test_add_web_tab_indexes_page_and_shows_success(
    mock_empty_storage: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that the web tab sends the stripped URL to the service and shows the result."""
    mock_ingest = MagicMock(return_value=_web_ingestion_result(already_indexed=False))
    monkeypatch.setattr("notabene.webapp.app.ingest_web", mock_ingest)

    at = _submit_web_url()

    assert not at.exception
    mock_ingest.assert_called_once()
    assert mock_ingest.call_args.args[0] == "https://example.com/article"
    assert mock_ingest.call_args.kwargs["force"] is False
    assert any("A Web Article" in s.value and "5 chunks" in s.value for s in at.success)


def test_add_web_tab_shows_warning_when_already_indexed(
    mock_empty_storage: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify the already-indexed warning of the web tab."""
    monkeypatch.setattr(
        "notabene.webapp.app.ingest_web", MagicMock(return_value=_web_ingestion_result(already_indexed=True))
    )

    at = _submit_web_url()

    assert not at.exception
    assert any("already indexed" in w.value.lower() for w in at.warning)
    assert not at.success


def test_add_web_tab_force_checkbox_is_forwarded(
    mock_empty_storage: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that ticking 'Re-index anyway' on the web tab forwards force=True."""
    mock_ingest = MagicMock(return_value=_web_ingestion_result(already_indexed=False))
    monkeypatch.setattr("notabene.webapp.app.ingest_web", mock_ingest)

    at = _submit_web_url(force=True)

    assert not at.exception
    assert mock_ingest.call_args.kwargs["force"] is True


def test_search_tab_displays_results(
    mock_empty_storage: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that search query returns and displays formatted SearchResult expanders."""
    mock_backend = MagicMock(spec=OllamaBackend)
    mock_backend.model_name = "llama3.1:8b"
    mock_backend.is_available.return_value = True
    monkeypatch.setattr("notabene.webapp.app.create_backend", lambda *args, **kwargs: mock_backend)

    fake_results = [
        SearchResult(
            document_id="doc_alpha_123",
            source="deep_learning.pdf",
            source_type="pdf",
            title="Deep Learning Foundations",
            author="Ian Goodfellow",
            chunk_index=3,
            text="Optimization in deep neural networks relies on stochastic gradient descent.",
            score=0.92,
            distance=0.08,
            page_start=2,
            page_end=3,
        ),
        SearchResult(
            document_id="doc_web_456",
            source="https://example.com/post",
            source_type="web",
            title="A Blog Post",
            author=None,
            chunk_index=7,
            text="Momentum speeds up convergence.",
            score=0.81,
            distance=0.19,
        ),
    ]

    monkeypatch.setattr("notabene.webapp.app.embed_query", lambda q: [0.1, 0.2, 0.3])
    monkeypatch.setattr("notabene.webapp.app.chroma_search", lambda q, collection, top_k, source_type: fake_results)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.text_input(key="tab_search_query").input("gradient descent").run()
    at.button(key="btn_run_search").click().run()

    assert not at.exception
    all_markdown = " ".join(m.value for m in at.markdown)
    assert "relevant passage(s)" in all_markdown.lower()
    assert "Ian Goodfellow" in all_markdown or any("Deep Learning Foundations" in exp.label for exp in at.expander)
    labels = [exp.label for exp in at.expander]
    assert any("Deep Learning Foundations" in label and "(pp. 2–3)" in label for label in labels)
    assert any("A Blog Post" in label and "(chunk #7)" in label for label in labels)


def test_ask_tab_warns_when_backend_not_verified(
    mock_empty_storage: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that asking a question without verifying the backend warns the user to refresh first."""
    mock_backend = MagicMock(spec=OllamaBackend)
    mock_backend.model_name = "llama3.1:8b"
    monkeypatch.setattr("notabene.webapp.app.create_backend", lambda *args, **kwargs: mock_backend)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.text_area(key="tab_rag_question").input("Quelle est la question ?").run()
    at.button(key="btn_run_rag").click().run()

    assert not at.exception
    assert any("check" in w.value.lower() and "availability" in w.value.lower() for w in at.warning)


def test_ask_tab_shows_answer_and_citations(
    mock_empty_storage: MagicMock, monkeypatch: pytest.MonkeyPatch, app_library: Library
) -> None:
    """Verify that ask question generates RAG answer with citation details when backend is verified."""
    _add_document(
        app_library,
        "doc_rag_456",
        "Transformer Architecture",
        "attention.pdf",
        texts=["Introduction.", "Attention is all you need, as the title says."],
    )
    mock_backend = MagicMock(spec=OllamaBackend)
    mock_backend.model_name = "llama3.1:8b"
    mock_backend.is_available.return_value = True
    monkeypatch.setattr("notabene.webapp.app.create_backend", lambda *args, **kwargs: mock_backend)

    fake_citations = [
        Citation(
            document_id="doc_rag_456",
            title="Transformer Architecture",
            source="attention.pdf",
            chunk_index=1,
            page_start=1,
            page_end=2,
            source_number=2,
            quotes=(
                CheckedQuote("Attention is all you need", QuoteStatus.VERIFIED, 1.0, 1, 2),
                CheckedQuote("a *close* copy :red[of] a passage", QuoteStatus.APPROXIMATE, 0.85, 1, 2),
                CheckedQuote("an invented sentence", QuoteStatus.NOT_FOUND, 0.1),
                CheckedQuote("a sentence of another source", QuoteStatus.NOT_FOUND, 0.2, found_in_source=1),
            ),
            chunk_text="Introduction.\n\nAttention is all you need, as the title says.",
        )
    ]
    fake_answer = RAGAnswer(
        answer="Transformers use the self-attention mechanism [Source 1].",
        citations=fake_citations,
        context_chunks_used=1,
        model_name="llama3.1:8b",
    )

    monkeypatch.setattr("notabene.webapp.app.embed_query", lambda q: [0.1] * 4)
    monkeypatch.setattr("notabene.webapp.app.chroma_search", lambda q, collection, top_k, source_type: [])
    monkeypatch.setattr("notabene.webapp.app.answer_with_rag", lambda question, search_results, backend: fake_answer)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    # Verify backend availability first
    at.button(key="btn_refresh_backend_status").click().run()

    at.text_area(key="tab_rag_question").input("Comment fonctionne l'attention ?").run()
    at.button(key="btn_run_rag").click().run()

    assert not at.exception
    all_markdown = " ".join(m.value for m in at.markdown)
    assert "Transformers use the self-attention mechanism" in all_markdown
    assert "Transformer Architecture" in all_markdown
    assert "attention.pdf" in all_markdown
    assert "(pp. 1–2)" in all_markdown
    assert "[Source 2]" in all_markdown  # the answer's source number, not the display order
    captions = [c.value for c in at.caption]
    # The chunk spans pp. 1–2; the library's page texts narrow the verified quote to page 2.
    assert ":green[✓] “Attention is all you need” (p. 2)" in captions
    # Model text is escaped, so it is shown as written and not as Markdown.
    assert r":orange[≈] “a \*close\* copy \:red\[of\] a passage” (pp. 1–2) — :orange[close match]" in captions
    assert ":red[✗] “an invented sentence” — :red[not found in the source]" in captions
    assert ":orange[⚠] “a sentence of another source” — :orange[found word for word in Source 1, not in this one]" in captions
    assert "Quotes found word for word in the sources: 1/4" in captions


def test_library_tab_delete_requires_confirmation(
    mock_empty_storage: MagicMock, monkeypatch: pytest.MonkeyPatch, app_library: Library
) -> None:
    """Verify that deleting a document requires a 2-step confirmation before calling delete_document."""
    mock_backend = MagicMock(spec=OllamaBackend)
    mock_backend.model_name = "llama3.1:8b"
    mock_backend.is_available.return_value = True
    monkeypatch.setattr("notabene.webapp.app.create_backend", lambda *args, **kwargs: mock_backend)

    _add_document(app_library, "doc_to_delete_999", "Old Research Paper", "old_paper.pdf", chunk_count=5)

    mock_delete = MagicMock(return_value=RemovalResult("doc_to_delete_999", was_recorded=True, chunk_count=5))
    monkeypatch.setattr("notabene.webapp.app.remove_document", mock_delete)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()

    # Initial state: single delete trigger button exists
    assert at.button(key="btn_trigger_delete") is not None
    at.button(key="btn_trigger_delete").click().run()

    # First click sets pending confirmation state; delete_document must NOT be called yet
    assert not at.exception
    mock_delete.assert_not_called()
    assert at.session_state["pending_delete_id"] == "doc_to_delete_999"
    assert any("permanently delete" in w.value.lower() for w in at.warning)

    # Second click confirms deletion
    at.button(key="btn_confirm_delete").click().run()
    assert not at.exception
    mock_delete.assert_called_once_with("doc_to_delete_999", mock_empty_storage, app_library)
    assert "pending_delete_id" not in at.session_state


def test_summarize_tab_indexed_document(
    mock_empty_storage: MagicMock, monkeypatch: pytest.MonkeyPatch, app_library: Library
) -> None:
    """Verify that summarizing an indexed document retrieves full text and displays 4 structured sections."""
    mock_backend = MagicMock(spec=OllamaBackend)
    mock_backend.model_name = "llama3.1:8b"
    mock_backend.is_available.return_value = True
    monkeypatch.setattr("notabene.webapp.app.create_backend", lambda *args, **kwargs: mock_backend)

    _add_document(
        app_library,
        "doc_sum_111",
        "Quantum Machine Learning",
        "paper_summary.pdf",
        texts=["Full quantum", "text content"],
        chunk_count=4,
    )
    fake_summary = StructuredSummary(
        problem="Bruit sur les processeurs quantiques NISQ.",
        method="Circuits variationnels avec correction d'erreur.",
        key_result="Accélération quadratique démontrée sur benchmark.",
        limitations="Nombre limité de qubits physiques disponibles.",
        raw_response="Raw model response",
    )

    summarized_texts: list[str] = []

    def fake_summarize(text: str, backend: object) -> StructuredSummary:
        summarized_texts.append(text)
        return fake_summary

    monkeypatch.setattr("notabene.webapp.app.summarize_document", fake_summarize)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    # Verify backend availability first
    at.button(key="btn_refresh_backend_status").click().run()

    at.button(key="btn_sum_indexed").click().run()

    assert not at.exception
    assert any("Bruit sur les processeurs quantiques" in info.value for info in at.info)
    assert any("Circuits variationnels" in info.value for info in at.info)
    assert any("Accélération quadratique" in s.value for s in at.success)
    assert any("Nombre limité de qubits" in w.value for w in at.warning)
    # The full text comes from the library, pages joined exactly as they were chunked.
    assert summarized_texts == ["Full quantum\n\ntext content"]


def test_library_failure_is_shown_as_an_error_not_a_crash(
    mock_empty_storage: MagicMock, monkeypatch: pytest.MonkeyPatch, app_library: Library
) -> None:
    """A broken library database must produce a readable error in every tab that reads it."""
    from notabene.library import LibraryAccessError

    def broken_list() -> None:
        raise LibraryAccessError("data/notabene.db", "database disk image is malformed")

    monkeypatch.setattr(app_library, "list_documents", broken_list)
    mock_backend = MagicMock(spec=OllamaBackend)
    mock_backend.model_name = "llama3.1:8b"
    monkeypatch.setattr("notabene.webapp.app.create_backend", lambda *args, **kwargs: mock_backend)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()

    assert not at.exception
    assert any("malformed" in e.value for e in at.error)


def test_unopenable_library_shows_an_error_instead_of_crashing(
    mock_empty_storage: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    from notabene.library import LibraryAccessError

    def unopenable() -> None:
        raise LibraryAccessError("data/notabene.db", "schema version 2 is newer than supported version 1")

    monkeypatch.setattr("notabene.webapp.app.get_cached_library", unopenable)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()

    assert not at.exception
    assert any("newer than supported" in e.value for e in at.error)
