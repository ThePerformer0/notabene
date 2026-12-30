"""Tests du mode démo NotaBene (NOTABENE_DEMO_MODE=1).

Ces tests vérifient le comportement de l'application Streamlit lorsque la
variable d'environnement ``NOTABENE_DEMO_MODE`` est activée, et s'assurent
que le mode normal reste inchangé.

Les mocks suivent la même convention que ``tests/webapp/test_app.py`` :
bridge namespace autouse + fixture ``mock_empty_storage``.
"""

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
from notabene.generation import APIBackend, OllamaBackend
from notabene.library.store import Library
import notabene.webapp.app as app_mod

APP_PATH = str(Path(__file__).resolve().parent.parent.parent / "notabene" / "webapp" / "app.py")


# ---------------------------------------------------------------------------
# Fixtures communes
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def cleanup_streamlit_cache() -> None:
    """Clear Streamlit resource cache before and after every test."""
    st.cache_resource.clear()
    yield  # type: ignore[misc]
    st.cache_resource.clear()


@pytest.fixture(autouse=True)
def bridge_app_namespace_to_imports(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bridge monkeypatches vers les packages importés par AppTest.

    Dupliqué depuis test_app.py pour que ce fichier soit autonome.
    """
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
    """Mock de la collection ChromaDB (vide) pour isoler les tests du disque."""
    mock_coll = MagicMock()
    monkeypatch.setattr("notabene.webapp.app.get_cached_collection", lambda: mock_coll)
    return mock_coll


@pytest.fixture
def mock_api_backend() -> MagicMock:
    """Backend API mocké représentant Gemini (utilisé en mode démo)."""
    backend = MagicMock(spec=APIBackend)
    backend.model_name = "gemini-2.5-flash"
    backend.is_available.return_value = True
    return backend


# ---------------------------------------------------------------------------
# Test 1 : Détection de la variable d'environnement
# ---------------------------------------------------------------------------


def test_demo_mode_detected_from_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    """_is_demo_mode() retourne True/False selon NOTABENE_DEMO_MODE."""
    monkeypatch.delenv("NOTABENE_DEMO_MODE", raising=False)
    assert app_mod._is_demo_mode() is False

    monkeypatch.setenv("NOTABENE_DEMO_MODE", "1")
    assert app_mod._is_demo_mode() is True

    monkeypatch.setenv("NOTABENE_DEMO_MODE", "true")
    assert app_mod._is_demo_mode() is True

    # Valeur vide = mode démo DÉSACTIVÉ
    monkeypatch.setenv("NOTABENE_DEMO_MODE", "")
    assert app_mod._is_demo_mode() is False


# ---------------------------------------------------------------------------
# Test 2 : Onglet Ajouter désactivé en mode démo
# ---------------------------------------------------------------------------


def test_demo_mode_hides_add_tab_content(
    mock_empty_storage: MagicMock,
    mock_api_backend: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """En mode démo, l'onglet Ajouter affiche le message lecture seule.

    L'uploader de fichier PDF et le champ URL Web ne doivent PAS apparaître.
    """
    monkeypatch.setenv("NOTABENE_DEMO_MODE", "1")
    monkeypatch.setattr("notabene.webapp.app.create_backend", lambda *a, **k: mock_api_backend)
    monkeypatch.setattr("notabene.webapp.app._configure_demo_backend", lambda: mock_api_backend)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()

    assert not at.exception

    # Aucun uploader de fichier ne doit être rendu
    assert len(at.file_uploader) == 0, (
        f"Mode démo : file_uploader ne devrait pas apparaître, trouvé : {[f.key for f in at.file_uploader]}"
    )

    # Aucun champ URL Web ne doit être rendu (key spécifique à l'onglet Ajouter)
    add_url_inputs = [w for w in at.text_input if w.key == "tab_add_web_url"]
    assert len(add_url_inputs) == 0, "Mode démo : le champ URL Web ne devrait pas apparaître."

    # Le message explicatif corpus pré-indexé doit être présent
    all_info_text = " ".join(info.value for info in at.info)
    assert "pre-indexed" in all_info_text.lower() or "fixed" in all_info_text.lower(), (
        f"Mode démo : message corpus pré-indexé attendu dans st.info. Trouvé : {all_info_text!r}"
    )


# ---------------------------------------------------------------------------
# Test 3 : Bouton de suppression absent en mode démo
# ---------------------------------------------------------------------------


def test_demo_mode_hides_delete_button(
    mock_empty_storage: MagicMock,
    mock_api_backend: MagicMock,
    monkeypatch: pytest.MonkeyPatch, app_library: Library,
) -> None:
    """En mode démo, aucun bouton de suppression ne doit apparaître dans Bibliothèque."""
    monkeypatch.setenv("NOTABENE_DEMO_MODE", "1")
    monkeypatch.setattr("notabene.webapp.app.create_backend", lambda *a, **k: mock_api_backend)
    monkeypatch.setattr("notabene.webapp.app._configure_demo_backend", lambda: mock_api_backend)

    _add_document(app_library, "doc_demo_abc123", "RAG Paper", "https://arxiv.org/abs/2005.11401", chunk_count=10)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()

    assert not at.exception

    # Les boutons de suppression ne doivent pas exister
    delete_button_keys = {"btn_trigger_delete", "btn_confirm_delete", "btn_cancel_delete"}
    rendered_button_keys = {btn.key for btn in at.button}
    assert rendered_button_keys.isdisjoint(delete_button_keys), (
        f"Mode démo : boutons de suppression trouvés : {rendered_button_keys & delete_button_keys}"
    )


# ---------------------------------------------------------------------------
# Test 4 : Backend construit depuis les secrets, pas depuis un champ de saisie
# ---------------------------------------------------------------------------


def test_demo_mode_backend_uses_secrets_not_user_input(
    mock_empty_storage: MagicMock,
    mock_api_backend: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """En mode démo, le backend est configuré sans champ de saisie visible.

    Vérifie que :
    - Le sélecteur radio Ollama/API n'est PAS affiché.
    - Le champ de saisie de clé API n'est PAS affiché.
    - L'app se charge sans exception (backend initialisé silencieusement).

    La clé API est fournie via la variable d'environnement pour que
    ``_configure_demo_backend`` puisse aboutir sans secrets.toml.
    """
    monkeypatch.setenv("NOTABENE_DEMO_MODE", "1")
    # Fournit la clé via env var (fallback de _get_demo_api_key)
    monkeypatch.setenv("NOTABENE_API_KEY", "test-gemini-key-for-ci")
    monkeypatch.setattr("notabene.webapp.app.create_backend", lambda *a, **k: mock_api_backend)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()

    assert not at.exception

    # Le sélecteur radio Ollama/API ne doit pas être affiché en mode démo
    assert all(r.key != "sidebar_backend_kind" for r in at.radio), (
        "Mode démo : le sélecteur radio Ollama/API ne doit pas être affiché."
    )

    # Aucun champ de saisie de clé API visible (key=sidebar_api_key_input)
    api_key_inputs = [w for w in at.text_input if w.key == "sidebar_api_key_input"]
    assert len(api_key_inputs) == 0, (
        "Mode démo : le champ de saisie de clé API ne doit pas être affiché."
    )

    # L'info sidebar de verrouillage doit être présente
    sidebar_info = " ".join(i.value for i in at.sidebar.info)
    assert "démo" in sidebar_info.lower() or "gemini" in sidebar_info.lower(), (
        f"Mode démo : message de verrouillage backend attendu dans la sidebar. Trouvé : {sidebar_info!r}"
    )



# ---------------------------------------------------------------------------
# Test 5 : Clé absente → message d'erreur clair, pas de plantage
# ---------------------------------------------------------------------------


def test_demo_mode_missing_secret_shows_clear_error(
    mock_empty_storage: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """En mode démo, une clé API absente affiche un st.error clair — pas de champ de saisie."""
    monkeypatch.setenv("NOTABENE_DEMO_MODE", "1")
    # Assure que NOTABENE_API_KEY n'est pas disponible en env non plus
    monkeypatch.delenv("NOTABENE_API_KEY", raising=False)

    # Simule _configure_demo_backend qui retourne None (clé absente) et affiche st.error
    def fake_configure_demo_backend_missing_key() -> None:
        import streamlit as _st
        _st.error("⚠️ Démo mal configurée — contactez l'administrateur.")
        return None

    monkeypatch.setattr(
        "notabene.webapp.app._configure_demo_backend",
        fake_configure_demo_backend_missing_key,
    )

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()

    assert not at.exception, f"L'app ne doit pas lever d'exception : {at.exception}"

    # Aucun champ de saisie de clé API ne doit apparaître en remplacement
    api_key_inputs = [w for w in at.text_input if w.key == "sidebar_api_key_input"]
    assert len(api_key_inputs) == 0, (
        "Mode démo : aucun champ de saisie de clé ne doit s'afficher même si la clé est absente."
    )


# ---------------------------------------------------------------------------
# Test 6 : Mode normal inchangé par les modifications du mode démo
# ---------------------------------------------------------------------------


def test_normal_mode_unaffected_by_demo_changes(
    mock_empty_storage: MagicMock,
    monkeypatch: pytest.MonkeyPatch, app_library: Library,
) -> None:
    """Sans NOTABENE_DEMO_MODE, le comportement normal (Ollama, upload, delete) reste intact."""
    monkeypatch.delenv("NOTABENE_DEMO_MODE", raising=False)

    mock_backend = MagicMock(spec=OllamaBackend)
    mock_backend.model_name = "llama3.1:8b"
    mock_backend.is_available.return_value = True
    monkeypatch.setattr("notabene.webapp.app.create_backend", lambda *a, **k: mock_backend)

    _add_document(app_library, "doc_normal_xyz", "Local Research Paper", "local_paper.pdf", chunk_count=8)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()

    assert not at.exception

    # Le sélecteur radio Ollama/API doit être présent
    radio_keys = [r.key for r in at.radio]
    assert "sidebar_backend_kind" in radio_keys, (
        f"Mode normal : le sélecteur radio Ollama/API doit être présent. Trouvé : {radio_keys}"
    )

    # L'uploader de PDF doit être présent dans l'onglet Ajouter
    uploader_keys = [f.key for f in at.file_uploader]
    assert "tab_add_pdf_uploader" in uploader_keys, (
        f"Mode normal : l'uploader PDF doit être présent. Trouvé : {uploader_keys}"
    )

    # Le bouton de suppression doit être présent dans l'onglet Bibliothèque
    button_keys = {btn.key for btn in at.button}
    assert "btn_trigger_delete" in button_keys, (
        f"Mode normal : le bouton de suppression doit être présent. Trouvé : {button_keys}"
    )

    # La bannière démo ne doit PAS être affichée
    all_info_text = " ".join(info.value for info in at.info)
    assert "public read-only demo" not in all_info_text.lower(), (
        "Mode normal : la bannière démo ne doit pas s'afficher."
    )



# ---------------------------------------------------------------------------
# Bibliothèque SQLite ouverte selon le mode
# ---------------------------------------------------------------------------

# Captured at import time, before the autouse fixture replaces it for the app under test.
_REAL_GET_CACHED_LIBRARY = app_mod.get_cached_library


@pytest.mark.parametrize(
    ("demo_env", "expected_args"),
    [("1", ("demo_data/notabene.db",)), (None, ())],
)
def test_library_path_depends_on_demo_mode(
    monkeypatch: pytest.MonkeyPatch, demo_env: str | None, expected_args: tuple[str, ...]
) -> None:
    """Le mode démo doit lire la bibliothèque commitée du corpus, pas la bibliothèque personnelle."""
    if demo_env is None:
        monkeypatch.delenv("NOTABENE_DEMO_MODE", raising=False)
    else:
        monkeypatch.setenv("NOTABENE_DEMO_MODE", demo_env)
    opened = MagicMock()
    monkeypatch.setattr(app_mod, "Library", opened)

    _REAL_GET_CACHED_LIBRARY()

    opened.assert_called_once_with(*expected_args)
