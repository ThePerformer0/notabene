"""Streamlit web application for NotaBene: Academic research assistant."""

from contextlib import contextmanager
import logging
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Generator

# Assure que la racine du projet est présente dans sys.path, même lorsque l'app
# est exécutée directement via `streamlit run notabene/webapp/app.py`
# sur Streamlit Community Cloud sans installation en mode éditable.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st

from notabene.generation import (
    DEFAULT_API_BASE_URL,
    DEFAULT_API_MODEL_NAME,
    DEFAULT_MODEL_NAME,
    DEFAULT_OLLAMA_HOST,
    MAX_CONTEXT_CHUNKS,
    APIAuthenticationError,
    APIRateLimitError,
    APIRequestError,
    GenerationBackend,
    GenerationError,
    ModelNotFoundError,
    OllamaUnavailableError,
    StructuredSummary,
    answer_with_rag,
    create_backend,
    summarize_document,
)
from notabene.ingestion import (
    InvalidURLError,
    PDFCorruptedError,
    PDFEmptyContentError,
    PDFEncryptedError,
    PDFIngestionError,
    PDFNotFoundError,
    WebEmptyContentError,
    WebFetchError,
    WebIngestionError,
    compute_file_hash,
    extract_pdf,
    extract_web_page,
)
from notabene.processing import (
    ChunkingError,
    EmbeddingDimensionMismatchError,
    EmbeddingError,
    EmptyInputError,
    EmptyTextError,
    InvalidChunkConfigError,
    ModelLoadError,
    chunk_text,
    embed_chunks,
    embed_query,
)
from notabene.storage import (
    CollectionAccessError,
    DocumentMetadata,
    EmptyBatchError,
    StorageError,
    delete_document,
    document_exists,
    get_chroma_client,
    get_document_full_text,
    get_or_create_collection,
    list_documents,
    search as chroma_search,
    store_embedded_chunks,
)
from notabene.storage.chroma_store import DEFAULT_PERSIST_DIR

logger = logging.getLogger("notabene.webapp")

# ---------------------------------------------------------------------------
# Constantes du mode démo
# ---------------------------------------------------------------------------

DEMO_PERSIST_DIR: str = "demo_data/chroma_db"
DEMO_GEMINI_BASE_URL: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEMO_GEMINI_MODEL: str = "gemini-2.5-flash"
DEMO_REPO_URL: str = "https://github.com/ThePerformer0/notabene"

# Clés de secrets Streamlit attendues en mode démo
_SECRET_KEY_API_KEY: str = "NOTABENE_API_KEY"
_SECRET_KEY_BASE_URL: str = "NOTABENE_API_BASE_URL"
_SECRET_KEY_MODEL: str = "NOTABENE_API_MODEL"

DOMAIN_EXCEPTIONS = (
    PDFNotFoundError,
    PDFCorruptedError,
    PDFEncryptedError,
    PDFEmptyContentError,
    PDFIngestionError,
    InvalidURLError,
    WebFetchError,
    WebEmptyContentError,
    WebIngestionError,
    ChunkingError,
    EmptyTextError,
    InvalidChunkConfigError,
    EmbeddingError,
    ModelLoadError,
    EmptyInputError,
    EmbeddingDimensionMismatchError,
    StorageError,
    EmptyBatchError,
    CollectionAccessError,
    GenerationError,
    ModelNotFoundError,
    OllamaUnavailableError,
    APIAuthenticationError,
    APIRequestError,
    APIRateLimitError,
)


# ---------------------------------------------------------------------------
# Mode démo
# ---------------------------------------------------------------------------


def _is_demo_mode() -> bool:
    """Indique si l'application tourne en mode démo public.

    Activé par la variable d'environnement ``NOTABENE_DEMO_MODE`` dont la
    valeur est non vide (ex: ``"1"``).  Centralisé ici pour éviter toute
    vérification dispersée dans le reste du fichier.

    Returns:
        True si le mode démo est activé, False sinon.
    """
    return bool(os.environ.get("NOTABENE_DEMO_MODE", "").strip())


def _get_demo_api_key() -> str:
    """Récupère la clé API depuis st.secrets ou la variable d'environnement.

    Tente d'abord ``st.secrets`` via une importation défensive qui intercepte
    ``StreamlitSecretNotFoundError`` (levée quand aucun ``secrets.toml``
    n'existe, y compris en contexte de test).  Priorité : ``st.secrets`` >
    variable d'environnement ``NOTABENE_API_KEY``.  Ne lit jamais un champ
    de saisie utilisateur.

    Returns:
        Clé API non vide.

    Raises:
        KeyError: Si aucune clé n'est trouvée (ni secrets ni env).
    """
    # 1. Secrets Streamlit Cloud — StreamlitSecretNotFoundError n'hérite pas
    #    de KeyError ; on l'intercepte via son module pour ne pas masquer
    #    d'autres erreurs non liées aux secrets.
    try:
        from streamlit.runtime.secrets import StreamlitSecretNotFoundError  # noqa: PLC0415
        _secrets_error: type[Exception] = StreamlitSecretNotFoundError
    except ImportError:
        _secrets_error = KeyError  # fallback si l'API interne change

    try:
        key = st.secrets.get(_SECRET_KEY_API_KEY, "")
        if key and str(key).strip():
            return str(key).strip()
    except (AttributeError, _secrets_error):  # type: ignore[misc]
        pass

    # 2. Fallback variable d'environnement
    env_key = os.environ.get("NOTABENE_API_KEY", "").strip()
    if env_key:
        return env_key

    raise KeyError(
        f"Clé API introuvable : ni st.secrets['{_SECRET_KEY_API_KEY}'] "
        "ni la variable d'environnement NOTABENE_API_KEY ne sont définies."
    )


def _configure_demo_backend() -> GenerationBackend | None:
    """Configure silencieusement le backend API Gemini pour le mode démo.

    Lit la clé API, l'URL de base et le nom du modèle depuis ``st.secrets``
    avec des valeurs par défaut pointant vers l'endpoint Gemini officiel.
    Affiche un ``st.error`` et retourne ``None`` si la clé est absente —
    un visiteur ne peut jamais saisir sa propre clé en mode démo.

    Returns:
        Instance ``GenerationBackend`` configurée, ou ``None`` si la clé est
        manquante.
    """
    try:
        api_key = _get_demo_api_key()
    except KeyError:
        st.error(
            "⚠️ Démo mal configurée — contactez l'administrateur. "
            "(Clé API Gemini absente des secrets Streamlit.)",
            icon=":material/error:",
        )
        logger.error("Mode démo : clé API introuvable dans st.secrets ni dans l'environnement.")
        return None

    # Lecture des paramètres optionnels depuis st.secrets avec fallback
    # Utilise le même pattern défensif que _get_demo_api_key pour intercepter
    # StreamlitSecretNotFoundError si secrets.toml est absent.
    try:
        from streamlit.runtime.secrets import StreamlitSecretNotFoundError  # noqa: PLC0415
        _se: type[Exception] = StreamlitSecretNotFoundError
    except ImportError:
        _se = KeyError

    try:
        raw_base_url = st.secrets.get(_SECRET_KEY_BASE_URL, DEMO_GEMINI_BASE_URL)
        base_url = str(raw_base_url).strip() if raw_base_url else DEMO_GEMINI_BASE_URL
    except (AttributeError, _se):  # type: ignore[misc]
        base_url = DEMO_GEMINI_BASE_URL

    try:
        raw_model = st.secrets.get(_SECRET_KEY_MODEL, DEMO_GEMINI_MODEL)
        model_name = str(raw_model).strip() if raw_model else DEMO_GEMINI_MODEL
    except (AttributeError, _se):  # type: ignore[misc]
        model_name = DEMO_GEMINI_MODEL

    try:
        backend = create_backend(
            "api",
            api_key=api_key,
            model=model_name,
            base_url=base_url,
        )
    except APIAuthenticationError as err:
        st.error(
            f"⚠️ Démo mal configurée — contactez l'administrateur. ({err})",
            icon=":material/error:",
        )
        logger.error("Mode démo : échec d'initialisation du backend API : %s", err)
        return None

    return backend


# ---------------------------------------------------------------------------
# Cache ChromaDB et gestion d'erreurs
# ---------------------------------------------------------------------------


@st.cache_resource
def get_cached_collection() -> Any:
    """Lazily initialize and return the persistent ChromaDB collection.

    En mode démo, utilise ``DEMO_PERSIST_DIR`` (corpus pré-indexé commité).
    En mode normal, utilise ``DEFAULT_PERSIST_DIR`` via l'appel par défaut.
    """
    if _is_demo_mode():
        client = get_chroma_client(DEMO_PERSIST_DIR)
    else:
        client = get_chroma_client()
    return get_or_create_collection(client)


@contextmanager
def handle_app_errors(action_name: str) -> Generator[None, None, None]:
    """Context manager to safely catch typed domain exceptions and render st.error."""
    try:
        yield
    except DOMAIN_EXCEPTIONS as err:
        logger.error("Error during %s: %s", action_name, err)
        st.error(f"Erreur : {err}", icon=":material/error:")


# ---------------------------------------------------------------------------
# Rendu des résumés
# ---------------------------------------------------------------------------


def _render_structured_summary(summary: StructuredSummary) -> None:
    """Render the 4 structured summary sections in a clean dual-column layout."""
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### :material/help_outline: Problème")
        st.info(summary.problem)
        st.markdown("#### :material/emoji_events: Résultat clé")
        st.success(summary.key_result)
    with col2:
        st.markdown("#### :material/psychology: Méthode")
        st.info(summary.method)
        st.markdown("#### :material/warning: Limites")
        st.warning(summary.limitations)

    with st.expander("Voir la réponse brute du modèle", expanded=False):
        st.text_area("Réponse brute", value=summary.raw_response, height=150, disabled=True)


# ---------------------------------------------------------------------------
# Sidebar — configuration backend
# ---------------------------------------------------------------------------


def _backend_config_fingerprint(
    kind: str, model_name: str, host_or_base_url: str, api_key: str
) -> tuple[str, str, str, bool]:
    """Fingerprint léger de la configuration backend pour détecter un changement.

    N'inclut PAS la clé API en clair dans le fingerprint stocké — seulement
    un booléen indiquant sa présence — pour éviter de garder une seconde
    copie de la clé ailleurs que dans st.session_state['saved_api_key'].
    """
    return (kind, model_name, host_or_base_url, bool(api_key))


def configure_backend_sidebar() -> GenerationBackend | None:
    """Configure the LLM generation backend from the sidebar and return the instance.

    En mode démo, le backend est verrouillé sur l'API Gemini via les secrets
    Streamlit — aucun sélecteur radio ni champ de saisie de clé n'est affiché.
    En mode normal, le comportement est identique à avant.

    Returns:
        Instance ``GenerationBackend`` configurée, ou ``None`` si indisponible.
    """
    st.sidebar.header(":material/tune: Moteur de génération")

    # ------------------------------------------------------------------
    # MODE DÉMO : backend verrouillé sur Gemini via st.secrets
    # ------------------------------------------------------------------
    if _is_demo_mode():
        st.sidebar.info(
            ":material/lock: Mode démo — backend Gemini (lecture seule).",
            icon=None,
        )
        backend = _configure_demo_backend()

        # Statut de disponibilité (même logique qu'en mode normal)
        col_status, col_refresh = st.sidebar.columns([3, 1])
        with col_refresh:
            if st.button(
                "",
                icon=":material/refresh:",
                key="btn_refresh_backend_status",
                help="Vérifier la disponibilité",
            ):
                with st.spinner(""):
                    if backend is not None:
                        st.session_state["backend_available"] = backend.is_available()
                    else:
                        st.session_state["backend_available"] = False

        with col_status:
            availability = st.session_state.get("backend_available")
            if availability is None:
                st.info("Statut non vérifié — cliquez sur actualiser.", icon=":material/help:")
            elif availability:
                st.success("Disponible", icon=":material/check_circle:")
            else:
                st.error("Inaccessible", icon=":material/cancel:")

        st.session_state["backend"] = backend
        return backend

    # ------------------------------------------------------------------
    # MODE NORMAL : sélecteur libre Ollama / API externe
    # ------------------------------------------------------------------
    backend_kind_label = st.sidebar.radio(
        "Type de backend",
        options=["Ollama (local)", "API externe"],
        index=0,
        key="sidebar_backend_kind",
    )

    backend: GenerationBackend | None = None
    host_or_base_url = ""
    api_key_str = ""

    if backend_kind_label == "Ollama (local)":
        model_name = st.sidebar.text_input(
            "Nom du modèle Ollama",
            value=DEFAULT_MODEL_NAME,
            help="Identifiant du modèle Ollama (ex: llama3.1:8b, mistral:7b)",
            key="sidebar_ollama_model",
        )
        host_or_base_url = DEFAULT_OLLAMA_HOST
        backend = create_backend("ollama", model=model_name, host=host_or_base_url)
    else:
        default_key = os.environ.get("NOTABENE_API_KEY", "")
        api_key_str = st.sidebar.text_input(
            "Clé API",
            type="password",
            value=st.session_state.get("saved_api_key", default_key),
            help="Clé API gardée uniquement en mémoire pour la session.",
            key="sidebar_api_key_input",
        )
        if api_key_str:
            st.session_state["saved_api_key"] = api_key_str

        model_name = st.sidebar.text_input(
            "Nom du modèle API",
            value=DEFAULT_API_MODEL_NAME,
            help="Modèle compatible OpenAI (ex: gpt-4o-mini, anthropic/claude-3.5-sonnet)",
            key="sidebar_api_model",
        )
        host_or_base_url = st.sidebar.text_input(
            "URL de base (optionnel)",
            value=DEFAULT_API_BASE_URL,
            help=(
                "Endpoint compatible OpenAI (ex: Groq, Mistral, DeepSeek, Together AI, LM Studio, vLLM). "
                "Pour Claude ou Gemini, passez par OpenRouter (https://openrouter.ai/api/v1)."
            ),
            key="sidebar_api_base_url",
        )

        if api_key_str.strip():
            try:
                backend = create_backend(
                    "api",
                    api_key=api_key_str.strip(),
                    model=model_name.strip() or DEFAULT_API_MODEL_NAME,
                    base_url=host_or_base_url.strip() or DEFAULT_API_BASE_URL,
                )
            except APIAuthenticationError as err:
                st.sidebar.error(f"Erreur d'authentification : {err}", icon=":material/cancel:")
                backend = None
        else:
            st.sidebar.warning("Veuillez renseigner votre clé API.", icon=":material/key:")
            backend = None

    current_fingerprint = _backend_config_fingerprint(
        kind="ollama" if backend_kind_label == "Ollama (local)" else "api",
        model_name=model_name,
        host_or_base_url=host_or_base_url,
        api_key=api_key_str,
    )

    # Si la config a changé depuis le dernier check, invalide le statut en cache
    if st.session_state.get("backend_fingerprint") != current_fingerprint:
        st.session_state["backend_available"] = None
        st.session_state["backend_fingerprint"] = current_fingerprint

    col_status, col_refresh = st.sidebar.columns([3, 1])
    with col_refresh:
        if st.button(
            "",
            icon=":material/refresh:",
            key="btn_refresh_backend_status",
            help="Vérifier la disponibilité",
        ):
            with st.spinner(""):
                if backend is not None:
                    st.session_state["backend_available"] = backend.is_available()
                else:
                    st.session_state["backend_available"] = False

    with col_status:
        availability = st.session_state.get("backend_available")
        if availability is None:
            st.info("Statut non vérifié — cliquez sur actualiser.", icon=":material/help:")
        elif availability:
            st.success("Disponible", icon=":material/check_circle:")
        else:
            st.error("Inaccessible", icon=":material/cancel:")

    st.session_state["backend"] = backend
    return backend


# ---------------------------------------------------------------------------
# Point d'entrée principal
# ---------------------------------------------------------------------------


def main() -> None:
    """Main entry point for the NotaBene Streamlit web application."""
    st.set_page_config(
        page_title="NotaBene",
        page_icon=":material/menu_book:",
        layout="wide",
    )

    st.title(":material/menu_book: NotaBene")
    st.caption("Assistant intelligent de recherche académique — Ingestion, Recherche sémantique & RAG")

    # Bannière mode démo (affichée avant tout le reste)
    if _is_demo_mode():
        st.info(
            "🔒 **Démo publique en lecture seule** — corpus fixe, backend Gemini. "
            "Pour indexer vos propres documents, installez NotaBene en local "
            f"([voir README]({DEMO_REPO_URL})).",
            icon=":material/info:",
        )

    backend = configure_backend_sidebar()
    collection = get_cached_collection()

    tab_add, tab_search, tab_ask, tab_summarize, tab_library = st.tabs([
        ":material/upload_file: Ajouter",
        ":material/search: Rechercher",
        ":material/forum: Question (RAG)",
        ":material/summarize: Résumé",
        ":material/local_library: Bibliothèque",
    ])

    # ==========================================
    # ONGLET 1 : AJOUTER
    # ==========================================
    with tab_add:
        if _is_demo_mode():
            # Mode démo : onglet Ajouter désactivé (corpus pré-indexé fixe)
            st.info(
                "📦 Cette démo publique utilise un **corpus pré-indexé fixe**. "
                "Clonez le dépôt pour indexer vos propres documents en local :\n\n"
                f"```bash\ngit clone {DEMO_REPO_URL}.git\ncd notabene\npip install -e '.[dev]'\n"
                "notab add pdf votre_article.pdf\n```",
                icon=":material/info:",
            )
        else:
            st.subheader("Ajouter un document PDF")
            uploaded_pdf = st.file_uploader(
                "Sélectionner un fichier PDF",
                type=["pdf"],
                key="tab_add_pdf_uploader",
            )
            force_pdf = st.checkbox("Ré-indexer quand même (forcer)", key="tab_add_force_pdf")

            if st.button("Indexer le PDF", type="primary", disabled=uploaded_pdf is None, key="btn_index_pdf"):
                with handle_app_errors("indexation PDF"):
                    if uploaded_pdf is not None:
                        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp_file:
                            tmp_file.write(uploaded_pdf.getbuffer())
                            temp_path = Path(tmp_file.name)

                        try:
                            quick_hash = compute_file_hash(temp_path)
                            if not force_pdf and document_exists(quick_hash, collection):
                                st.warning(
                                    f"Document déjà indexé (hash : {quick_hash[:12]}...). "
                                    "Cochez 'Ré-indexer quand même' pour forcer.",
                                    icon=":material/info:",
                                )
                            else:
                                with st.status("Indexation du document PDF en cours...", expanded=True) as status:
                                    status.write("1/4 — Extraction du texte et des métadonnées du PDF...")
                                    extracted = extract_pdf(temp_path)

                                    status.write(f"2/4 — Découpage du texte en chunks ({len(extracted.full_text)} caractères)...")
                                    chunks = chunk_text(extracted.full_text)

                                    status.write(f"3/4 — Génération des embeddings pour {len(chunks)} chunks...")
                                    embedded_chunks = embed_chunks(chunks)

                                    status.write("4/4 — Stockage dans la base vectorielle ChromaDB...")
                                    metadata = DocumentMetadata(
                                        document_id=extracted.file_hash,
                                        source_type="pdf",
                                        source=uploaded_pdf.name,
                                        title=extracted.title,
                                        author=extracted.author,
                                    )
                                    stored_count = store_embedded_chunks(embedded_chunks, metadata, collection)
                                    status.update(
                                        label=f"Indexation réussie ({stored_count} chunks stockés)",
                                        state="complete",
                                        expanded=False,
                                    )

                                display_title = extracted.title or uploaded_pdf.name
                                st.success(
                                    f"Document PDF '{display_title}' indexé avec succès "
                                    f"({stored_count} chunks, ID: {extracted.file_hash[:12]}...).",
                                    icon=":material/check_circle:",
                                )
                        finally:
                            temp_path.unlink(missing_ok=True)

            st.divider()

            st.subheader("Ajouter une page Web")
            url_input = st.text_input(
                "URL de l'article ou page Web",
                placeholder="https://example.com/article",
                key="tab_add_web_url",
            )
            force_web = st.checkbox("Ré-indexer quand même (forcer)", key="tab_add_force_web")

            if st.button("Indexer la page Web", type="primary", disabled=not bool(url_input.strip()), key="btn_index_web"):
                with handle_app_errors("indexation Web"):
                    clean_url = url_input.strip()
                    with st.status("Indexation de la page Web en cours...", expanded=True) as status:
                        status.write("1/4 — Téléchargement et extraction du contenu...")
                        extracted_web = extract_web_page(clean_url)

                        if not force_web and document_exists(extracted_web.content_hash, collection):
                            status.update(label="Page Web déjà indexée", state="complete", expanded=False)
                            st.warning(
                                f"Page Web déjà indexée (hash : {extracted_web.content_hash[:12]}...). "
                                "Cochez 'Ré-indexer quand même' pour forcer.",
                                icon=":material/info:",
                            )
                        else:
                            status.write(f"2/4 — Découpage du texte en chunks ({len(extracted_web.text)} caractères)...")
                            chunks = chunk_text(extracted_web.text)

                            status.write(f"3/4 — Génération des embeddings pour {len(chunks)} chunks...")
                            embedded_chunks = embed_chunks(chunks)

                            status.write("4/4 — Stockage dans ChromaDB...")
                            metadata = DocumentMetadata(
                                document_id=extracted_web.content_hash,
                                source_type="web",
                                source=extracted_web.url,
                                title=extracted_web.title,
                                author=extracted_web.author,
                            )
                            stored_count = store_embedded_chunks(embedded_chunks, metadata, collection)
                            status.update(
                                label=f"Indexation réussie ({stored_count} chunks stockés)",
                                state="complete",
                                expanded=False,
                            )

                            display_title = extracted_web.title or extracted_web.url
                            st.success(
                                f"Page Web '{display_title}' indexée avec succès "
                                f"({stored_count} chunks, ID: {extracted_web.content_hash[:12]}...).",
                                icon=":material/check_circle:",
                            )

    # ==========================================
    # ONGLET 2 : RECHERCHER
    # ==========================================
    with tab_search:
        st.subheader("Recherche sémantique dans les documents")
        search_query = st.text_input(
            "Requête de recherche",
            placeholder="Ex: Architecture des Transformers et mécanismes d'attention...",
            key="tab_search_query",
        )
        col_k, col_src = st.columns([1, 1])
        with col_k:
            search_top_k = st.slider("Nombre maximal de résultats (top-k)", min_value=1, max_value=20, value=5, key="tab_search_k")
        with col_src:
            search_src = st.selectbox("Type de source", options=["Tous", "PDF", "Web"], key="tab_search_src")

        if st.button("Lancer la recherche", type="primary", disabled=not bool(search_query.strip()), key="btn_run_search"):
            with handle_app_errors("recherche sémantique"):
                src_filter = None if search_src == "Tous" else search_src.lower()
                with st.spinner("Recherche sémantique en cours..."):
                    query_vector = embed_query(search_query.strip())
                    results = chroma_search(
                        query_vector,
                        collection=collection,
                        top_k=search_top_k,
                        source_type=src_filter,
                    )

                if not results:
                    st.info("Aucun résultat trouvé pour cette requête.", icon=":material/info:")
                else:
                    st.markdown(f"**{len(results)} passage(s) pertinent(s) trouvé(s) :**")
                    for res in results:
                        doc_display = res.title if res.title else res.source
                        expander_title = f"[{res.source_type.upper()}] {doc_display} — Score : {res.score:.2f} (Chunk #{res.chunk_index})"
                        with st.expander(expander_title, expanded=False):
                            st.markdown(f"**Source :** `{res.source}`")
                            if res.author:
                                st.markdown(f"**Auteur :** {res.author}")
                            st.markdown(f"**Score de similarité :** `{res.score:.4f}` | **Distance :** `{res.distance:.4f}`")
                            st.text_area(
                                "Contenu du passage",
                                value=res.text,
                                height=150,
                                disabled=True,
                                key=f"search_chunk_{res.document_id}_{res.chunk_index}",
                            )

    # ==========================================
    # ONGLET 3 : QUESTION (RAG)
    # ==========================================
    with tab_ask:
        st.subheader("Poser une question avec RAG")
        st.caption("Génération d'une réponse sourcée strictement basée sur vos documents indexés.")

        rag_question = st.text_area(
            "Votre question de recherche",
            placeholder="Ex: Quels sont les résultats expérimentaux obtenus par les auteurs ?",
            key="tab_rag_question",
        )
        col_rk, col_rsrc = st.columns([1, 1])
        with col_rk:
            rag_top_k = st.slider("Chunks de contexte (top-k)", min_value=1, max_value=12, value=MAX_CONTEXT_CHUNKS, key="tab_rag_top_k")
        with col_rsrc:
            rag_src = st.selectbox("Filtrer par type", options=["Tous", "PDF", "Web"], key="tab_rag_src_filter")

        if st.button("Générer la réponse RAG", type="primary", disabled=not bool(rag_question.strip()), key="btn_run_rag"):
            availability = st.session_state.get("backend_available")
            if backend is None:
                st.error(
                    "Le moteur de génération n'est pas configuré. Vérifiez la barre latérale.",
                    icon=":material/cancel:",
                )
            elif availability is None:
                st.warning(
                    "Veuillez d'abord vérifier la disponibilité du moteur dans la barre latérale (icône actualiser).",
                    icon=":material/help:",
                )
            elif not availability:
                st.error(
                    "Le moteur de génération est inaccessible. Vérifiez sa configuration dans la barre latérale.",
                    icon=":material/cancel:",
                )
            else:
                with handle_app_errors("génération RAG"):
                    src_filter = None if rag_src == "Tous" else rag_src.lower()
                    with st.spinner(f"Recherche et génération avec {backend.model_name}..."):
                        query_vector = embed_query(rag_question.strip())
                        search_results = chroma_search(
                            query_vector,
                            collection=collection,
                            top_k=rag_top_k,
                            source_type=src_filter,
                        )
                        rag_answer = answer_with_rag(
                            question=rag_question.strip(),
                            search_results=search_results,
                            backend=backend,
                        )

                    st.markdown("### :material/chat: Réponse")
                    st.markdown(rag_answer.answer)

                    if rag_answer.citations:
                        st.markdown("### :material/format_quote: Sources citées")
                        for i, cit in enumerate(rag_answer.citations, start=1):
                            title = cit.title if cit.title else Path(cit.source).name if cit.source.endswith(".pdf") else cit.source
                            st.markdown(f"**[{i}]** `{title}` — *Source : {cit.source}* (chunk #{cit.chunk_index})")
                    elif "aucune information trouvée" not in rag_answer.answer.lower():
                        st.warning(
                            "Le modèle n'a cité aucune source spécifique pour cette réponse.",
                            icon=":material/warning:",
                        )

    # ==========================================
    # ONGLET 4 : RÉSUMÉ
    # ==========================================
    with tab_summarize:
        st.subheader("Résumé structuré de document")
        summary_mode = st.radio(
            "Origine du document",
            options=["Document déjà indexé", "Nouveau fichier PDF (sans indexer)"],
            horizontal=True,
            key="tab_sum_mode",
        )

        if summary_mode == "Document déjà indexé":
            with handle_app_errors("chargement des documents indexés"):
                docs = list_documents(collection)

            if not docs:
                st.info("Aucun document indexé pour le moment dans la base.", icon=":material/info:")
            else:
                doc_map = {
                    f"{d.title or '(Sans titre)'} [{d.source_type.upper()}] ({d.document_id[:10]}...)": d.document_id
                    for d in docs
                }
                selected_label = st.selectbox(
                    "Sélectionnez le document à résumer",
                    options=list(doc_map.keys()),
                    key="tab_sum_selected_doc",
                )
                selected_id = doc_map[selected_label]

                if st.button("Générer le résumé structuré", type="primary", key="btn_sum_indexed"):
                    availability = st.session_state.get("backend_available")
                    if backend is None:
                        st.error(
                            "Le moteur de génération n'est pas configuré. Vérifiez la barre latérale.",
                            icon=":material/cancel:",
                        )
                    elif availability is None:
                        st.warning(
                            "Veuillez d'abord vérifier la disponibilité du moteur dans la barre latérale (icône actualiser).",
                            icon=":material/help:",
                        )
                    elif not availability:
                        st.error(
                            "Le moteur de génération est inaccessible. Vérifiez sa configuration dans la barre latérale.",
                            icon=":material/cancel:",
                        )
                    else:
                        with handle_app_errors("génération du résumé"):
                            with st.spinner(f"Récupération du document et génération avec {backend.model_name}..."):
                                full_text = get_document_full_text(selected_id, collection)
                                if not full_text:
                                    st.error(f"Texte introuvable pour le document '{selected_id}'.")
                                else:
                                    summary = summarize_document(full_text, backend=backend)
                                    _render_structured_summary(summary)
        else:
            # Le mode "Nouveau fichier PDF" est désactivé en mode démo
            if _is_demo_mode():
                st.info(
                    "📦 Le résumé d'un nouveau PDF n'est pas disponible en mode démo. "
                    "Utilisez les documents déjà indexés ci-dessus, ou installez NotaBene en local.",
                    icon=":material/info:",
                )
            else:
                sum_pdf = st.file_uploader(
                    "Sélectionner un fichier PDF à résumer",
                    type=["pdf"],
                    key="tab_sum_pdf_uploader",
                )
                if st.button("Générer le résumé structuré", type="primary", disabled=sum_pdf is None, key="btn_sum_uploaded_pdf"):
                    availability = st.session_state.get("backend_available")
                    if backend is None:
                        st.error(
                            "Le moteur de génération n'est pas configuré. Vérifiez la barre latérale.",
                            icon=":material/cancel:",
                        )
                    elif availability is None:
                        st.warning(
                            "Veuillez d'abord vérifier la disponibilité du moteur dans la barre latérale (icône actualiser).",
                            icon=":material/help:",
                        )
                    elif not availability:
                        st.error(
                            "Le moteur de génération est inaccessible. Vérifiez sa configuration dans la barre latérale.",
                            icon=":material/cancel:",
                        )
                    else:
                        with handle_app_errors("résumé PDF"):
                            if sum_pdf is not None:
                                with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp_file:
                                    tmp_file.write(sum_pdf.getbuffer())
                                    temp_path = Path(tmp_file.name)
                                try:
                                    with st.spinner(f"Extraction et génération du résumé avec {backend.model_name}..."):
                                        extracted = extract_pdf(temp_path)
                                        summary = summarize_document(extracted.full_text, backend=backend)
                                        _render_structured_summary(summary)
                                finally:
                                    temp_path.unlink(missing_ok=True)

    # ==========================================
    # ONGLET 5 : BIBLIOTHÈQUE
    # ==========================================
    with tab_library:
        st.subheader("Documents indexés dans NotaBene")
        with handle_app_errors("liste des documents"):
            documents = list_documents(collection)

        if not documents:
            st.info("Aucun document indexé pour le moment. Utilisez l'onglet 'Ajouter' pour indexer vos premiers documents.", icon=":material/info:")
        else:
            st.markdown(f"Total : **{len(documents)}** document(s) indexé(s)")
            table_data = [
                {
                    "ID": d.document_id[:12] + "...",
                    "Titre": d.title or "(Sans titre)",
                    "Type": d.source_type.upper(),
                    "Source": d.source,
                    "Chunks": d.chunk_count,
                }
                for d in documents
            ]
            st.dataframe(table_data, use_container_width=True)

            # Section suppression : désactivée en mode démo
            if not _is_demo_mode():
                st.divider()
                st.subheader("Gestion et suppression de document")

                del_map = {
                    f"{d.title or '(Sans titre)'} [{d.source_type.upper()}] ({d.document_id[:10]}...)": d.document_id
                    for d in documents
                }
                selected_del_label = st.selectbox(
                    "Sélectionner un document à supprimer",
                    options=list(del_map.keys()),
                    key="tab_lib_del_select",
                )
                selected_del_id = del_map[selected_del_label]

                pending_id = st.session_state.get("pending_delete_id")
                if pending_id == selected_del_id:
                    st.warning(
                        f"Êtes-vous certain de vouloir supprimer définitivement le document `{selected_del_label}` ?",
                        icon=":material/warning:",
                    )
                    col_conf, col_canc = st.columns([1, 1])
                    with col_conf:
                        if st.button(
                            "Confirmer la suppression définitive",
                            type="primary",
                            icon=":material/delete_forever:",
                            key="btn_confirm_delete",
                        ):
                            with handle_app_errors("suppression de document"):
                                deleted_count = delete_document(selected_del_id, collection)
                                st.session_state.pop("pending_delete_id", None)
                                st.success(
                                    f"Document supprimé avec succès ({deleted_count} chunk(s) retiré(s)).",
                                    icon=":material/check_circle:",
                                )
                                st.rerun()
                    with col_canc:
                        if st.button("Annuler", icon=":material/close:", key="btn_cancel_delete"):
                            st.session_state.pop("pending_delete_id", None)
                            st.rerun()
                else:
                    if st.button("Supprimer ce document", icon=":material/delete:", key="btn_trigger_delete"):
                        st.session_state["pending_delete_id"] = selected_del_id
                        st.rerun()


if __name__ == "__main__":
    main()
