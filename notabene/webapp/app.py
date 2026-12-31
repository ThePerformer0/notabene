"""Streamlit web application for NotaBene: Academic research assistant."""

from contextlib import contextmanager
import re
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
    extract_pdf,
)
from notabene.processing import (
    ChunkingError,
    EmbeddingDimensionMismatchError,
    EmbeddingError,
    EmptyInputError,
    EmptyTextError,
    InvalidChunkConfigError,
    ModelLoadError,
    embed_query,
    format_chunk_location,
    format_page_range,
)
from notabene.processing.quote_matching import QuoteStatus
from notabene.storage import (
    CollectionAccessError,
    EmptyBatchError,
    StorageError,
    get_chroma_client,
    get_or_create_collection,
    search as chroma_search,
)
from notabene.library import Library, LibraryError
from notabene.services import (
    locate_quote_pages,
    IngestionProgress,
    IngestionResult,
    IngestionStep,
    ProgressCallback,
    ingest_pdf,
    ingest_web,
    remove_document,
)
from notabene.storage.chroma_store import DEFAULT_PERSIST_DIR

logger = logging.getLogger("notabene.webapp")

# ---------------------------------------------------------------------------
# Demo mode constants
# ---------------------------------------------------------------------------

DEMO_PERSIST_DIR: str = "demo_data/chroma_db"
DEMO_LIBRARY_PATH: str = "demo_data/notabene.db"
DEMO_GEMINI_BASE_URL: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEMO_GEMINI_MODEL: str = "gemini-2.5-flash"
DEMO_REPO_URL: str = "https://github.com/ThePerformer0/notabene"

# Streamlit secrets keys expected in demo mode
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
    LibraryError,
)


# ---------------------------------------------------------------------------
# Demo mode helpers
# ---------------------------------------------------------------------------


def _is_demo_mode() -> bool:
    """Check if the application is running in public demo mode.

    Activated by the ``NOTABENE_DEMO_MODE`` environment variable when non-empty
    (e.g., ``"1"``). Centralized here to avoid scattered checks.

    Returns:
        True if demo mode is enabled, False otherwise.
    """
    return bool(os.environ.get("NOTABENE_DEMO_MODE", "").strip())


def _get_demo_api_key() -> str:
    """Retrieve API key from st.secrets or environment variable.

    Attempts ``st.secrets`` with defensive handling for
    ``StreamlitSecretNotFoundError``. Priority: ``st.secrets`` >
    ``NOTABENE_API_KEY`` env var. Never reads user input.

    Returns:
        Non-empty API key string.

    Raises:
        KeyError: If no API key is found.
    """
    try:
        from streamlit.runtime.secrets import StreamlitSecretNotFoundError  # noqa: PLC0415
        _secrets_error: type[Exception] = StreamlitSecretNotFoundError
    except ImportError:
        _secrets_error = KeyError

    try:
        key = st.secrets.get(_SECRET_KEY_API_KEY, "")
        if key and str(key).strip():
            return str(key).strip()
    except (AttributeError, _secrets_error):  # type: ignore[misc]
        pass

    # Fallback to environment variable
    env_key = os.environ.get("NOTABENE_API_KEY", "").strip()
    if env_key:
        return env_key

    raise KeyError(
        f"API key not found: neither st.secrets['{_SECRET_KEY_API_KEY}'] "
        "nor NOTABENE_API_KEY environment variable are defined."
    )


def _configure_demo_backend() -> GenerationBackend | None:
    """Silently configure the Gemini API backend for demo mode.

    Reads the API key, base URL, and model name from ``st.secrets`` with
    defaults pointing to the official Google Gemini endpoint. Shows an error
    and returns ``None`` if the key is missing.

    Returns:
        Configured GenerationBackend instance, or None if key is missing.
    """
    try:
        api_key = _get_demo_api_key()
    except KeyError:
        st.error(
            "⚠️ Demo misconfigured — please contact administrator. "
            "(Gemini API key missing from Streamlit secrets.)",
            icon=":material/error:",
        )
        logger.error("Demo mode: API key not found in st.secrets or environment.")
        return None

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
            f"⚠️ Demo misconfigured — please contact administrator. ({err})",
            icon=":material/error:",
        )
        logger.error("Demo mode: API backend initialization failed: %s", err)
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


QUOTE_STATUS_DISPLAY: dict[QuoteStatus, tuple[str, str]] = {
    QuoteStatus.VERIFIED: (":green[✓]", ""),
    QuoteStatus.APPROXIMATE: (":orange[≈]", " — :orange[close match]"),
    QuoteStatus.NOT_FOUND: (":red[✗]", " — :red[not found in the source]"),
}
"""Mark and note shown for each checked quote under a cited source."""


def escape_markdown(text: str) -> str:
    """Escape Markdown and Streamlit markup characters so model text is shown as is."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|~$<>:])", r"\\\1", text)


@st.cache_resource
def get_cached_library() -> Library:
    """Open the SQLite document library (the demo corpus library in demo mode)."""
    if _is_demo_mode():
        return Library(DEMO_LIBRARY_PATH)
    return Library()


@contextmanager
def handle_app_errors(action_name: str) -> Generator[None, None, None]:
    """Context manager to safely catch typed domain exceptions and render st.error."""
    try:
        yield
    except DOMAIN_EXCEPTIONS as err:
        logger.error("Error during %s: %s", action_name, err)
        st.error(f"Error: {err}", icon=":material/error:")


# ---------------------------------------------------------------------------
# Summary Rendering
# ---------------------------------------------------------------------------


_INGESTION_STEP_MESSAGES: dict[IngestionStep, str] = {
    IngestionStep.CHECKING_INDEX: "Checking whether the document is already indexed...",
    IngestionStep.EXTRACTING: "Extracting text and metadata...",
    IngestionStep.CHUNKING: "Splitting text into chunks ({char_count} characters)...",
    IngestionStep.EMBEDDING: "Generating embeddings for {chunk_count} chunks...",
    IngestionStep.STORING: "Storing into ChromaDB vector store...",
}


def _ingestion_status_writer(status: Any) -> ProgressCallback:
    """Build a progress callback that writes each pipeline step into a ``st.status`` container."""

    def write(progress: IngestionProgress) -> None:
        status.write(
            _INGESTION_STEP_MESSAGES[progress.step].format(
                char_count=progress.char_count,
                chunk_count=progress.chunk_count,
            )
        )

    return write


def _finish_ingestion_status(status: Any, result: IngestionResult) -> None:
    """Collapse the ``st.status`` container with a label matching the ingestion outcome."""
    if result.already_indexed:
        status.update(label="Document already indexed", state="complete", expanded=False)
    else:
        status.update(
            label=f"Indexing successful ({result.chunk_count} chunks stored)",
            state="complete",
            expanded=False,
        )


def _show_ingestion_result(result: IngestionResult, kind_label: str, fallback_title: str) -> None:
    """Display the final success or already-indexed message of an ingestion request."""
    if result.already_indexed:
        st.warning(
            f"{kind_label} already indexed (hash: {result.document_id[:12]}...). "
            "Check 'Re-index anyway' to force.",
            icon=":material/info:",
        )
        return

    display_title = result.title or fallback_title
    st.success(
        f"{kind_label} '{display_title}' indexed successfully "
        f"({result.chunk_count} chunks, ID: {result.document_id[:12]}...).",
        icon=":material/check_circle:",
    )


def _render_structured_summary(summary: StructuredSummary) -> None:
    """Render the 4 structured summary sections in a clean dual-column layout."""
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### :material/help_outline: Problem")
        st.info(summary.problem)
        st.markdown("#### :material/emoji_events: Key Result")
        st.success(summary.key_result)
    with col2:
        st.markdown("#### :material/psychology: Method")
        st.info(summary.method)
        st.markdown("#### :material/warning: Limitations")
        st.warning(summary.limitations)

    with st.expander("View raw model response", expanded=False):
        st.text_area("Raw response", value=summary.raw_response, height=150, disabled=True)


# ---------------------------------------------------------------------------
# Sidebar — Backend Configuration
# ---------------------------------------------------------------------------


def _backend_config_fingerprint(
    kind: str, model_name: str, host_or_base_url: str, api_key: str
) -> tuple[str, str, str, bool]:
    """Lightweight backend configuration fingerprint for detecting changes.

    Does NOT include the raw API key in the stored fingerprint — only a boolean
    indicating presence — to prevent storing sensitive keys elsewhere.
    """
    return (kind, model_name, host_or_base_url, bool(api_key))


def configure_backend_sidebar() -> GenerationBackend | None:
    """Configure the LLM generation backend from the sidebar and return the instance.

    In demo mode, the backend is locked to the Gemini API via Streamlit secrets —
    no radio selector or key input is shown. In normal mode, full options are displayed.

    Returns:
        Configured GenerationBackend instance, or None if unavailable.
    """
    st.sidebar.header(":material/tune: Generation Engine")

    # ------------------------------------------------------------------
    # DEMO MODE: backend locked to Gemini via st.secrets
    # ------------------------------------------------------------------
    if _is_demo_mode():
        st.sidebar.info(
            ":material/lock: Demo mode — Gemini backend (read-only).",
            icon=None,
        )
        backend = _configure_demo_backend()

        col_status, col_refresh = st.sidebar.columns([3, 1])
        with col_refresh:
            if st.button(
                "",
                icon=":material/refresh:",
                key="btn_refresh_backend_status",
                help="Check availability",
            ):
                with st.spinner(""):
                    if backend is not None:
                        st.session_state["backend_available"] = backend.is_available()
                    else:
                        st.session_state["backend_available"] = False

        with col_status:
            availability = st.session_state.get("backend_available")
            if availability is None:
                st.info("Status not checked — click refresh.", icon=":material/help:")
            elif availability:
                st.success("Available", icon=":material/check_circle:")
            else:
                st.error("Unavailable", icon=":material/cancel:")

        st.session_state["backend"] = backend
        return backend

    # ------------------------------------------------------------------
    # NORMAL MODE: Ollama / External API selector
    # ------------------------------------------------------------------
    backend_kind_label = st.sidebar.radio(
        "Backend type",
        options=["Ollama (local)", "External API"],
        index=0,
        key="sidebar_backend_kind",
    )

    backend: GenerationBackend | None = None
    host_or_base_url = ""
    api_key_str = ""

    if backend_kind_label == "Ollama (local)":
        model_name = st.sidebar.text_input(
            "Ollama model name",
            value=DEFAULT_MODEL_NAME,
            help="Ollama model identifier (e.g. llama3.1:8b, mistral:7b)",
            key="sidebar_ollama_model",
        )
        host_or_base_url = DEFAULT_OLLAMA_HOST
        backend = create_backend("ollama", model=model_name, host=host_or_base_url)
    else:
        default_key = os.environ.get("NOTABENE_API_KEY", "")
        api_key_str = st.sidebar.text_input(
            "API key",
            type="password",
            value=st.session_state.get("saved_api_key", default_key),
            help="API key kept only in memory for this session.",
            key="sidebar_api_key_input",
        )
        if api_key_str:
            st.session_state["saved_api_key"] = api_key_str

        model_name = st.sidebar.text_input(
            "API model name",
            value=DEFAULT_API_MODEL_NAME,
            help="OpenAI-compatible model (e.g. gpt-4o-mini, anthropic/claude-3.5-sonnet)",
            key="sidebar_api_model",
        )
        host_or_base_url = st.sidebar.text_input(
            "Base URL (optional)",
            value=DEFAULT_API_BASE_URL,
            help=(
                "OpenAI-compatible endpoint (e.g. Groq, Mistral, DeepSeek, Together AI, LM Studio, vLLM). "
                "For Claude or Gemini, provide their respective OpenAI-compatible endpoint."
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
                st.sidebar.error(f"Authentication error: {err}", icon=":material/cancel:")
                backend = None
        else:
            st.sidebar.warning("Please provide your API key.", icon=":material/key:")
            backend = None

    current_fingerprint = _backend_config_fingerprint(
        kind="ollama" if backend_kind_label == "Ollama (local)" else "api",
        model_name=model_name,
        host_or_base_url=host_or_base_url,
        api_key=api_key_str,
    )

    if st.session_state.get("backend_fingerprint") != current_fingerprint:
        st.session_state["backend_available"] = None
        st.session_state["backend_fingerprint"] = current_fingerprint

    col_status, col_refresh = st.sidebar.columns([3, 1])
    with col_refresh:
        if st.button(
            "",
            icon=":material/refresh:",
            key="btn_refresh_backend_status",
            help="Check availability",
        ):
            with st.spinner(""):
                if backend is not None:
                    st.session_state["backend_available"] = backend.is_available()
                else:
                    st.session_state["backend_available"] = False

    with col_status:
        availability = st.session_state.get("backend_available")
        if availability is None:
            st.info("Status not checked — click refresh.", icon=":material/help:")
        elif availability:
            st.success("Available", icon=":material/check_circle:")
        else:
            st.error("Unavailable", icon=":material/cancel:")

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
    st.caption("Intelligent academic research assistant — Ingestion, Semantic Search & RAG")

    # Demo mode banner (displayed at the very top)
    if _is_demo_mode():
        st.info(
            "🔒 **Public Read-Only Demo** — fixed corpus, Gemini backend. "
            "To index your own documents, install NotaBene locally "
            f"([see README]({DEMO_REPO_URL})).",
            icon=":material/info:",
        )

    backend = configure_backend_sidebar()
    collection = get_cached_collection()
    try:
        library = get_cached_library()
    except LibraryError as err:
        logger.error("Cannot open the document library: %s", err)
        st.error(f"The document library cannot be opened: {err}", icon=":material/error:")
        st.stop()

    tab_add, tab_search, tab_ask, tab_summarize, tab_library = st.tabs([
        ":material/upload_file: Add",
        ":material/search: Search",
        ":material/forum: Ask (RAG)",
        ":material/summarize: Summary",
        ":material/local_library: Library",
    ])

    # ==========================================
    # TAB 1: ADD
    # ==========================================
    with tab_add:
        if _is_demo_mode():
            # Demo mode: Add tab is disabled (fixed pre-indexed corpus)
            st.info(
                "📦 This public demo uses a **fixed pre-indexed corpus**. "
                "Clone the repository to index your own documents locally:\n\n"
                f"```bash\ngit clone {DEMO_REPO_URL}.git\ncd notabene\npip install -e '.[dev]'\n"
                "notab add pdf your_paper.pdf\n```",
                icon=":material/info:",
            )
        else:
            st.subheader("Add a PDF Document")
            uploaded_pdf = st.file_uploader(
                "Select a PDF file",
                type=["pdf"],
                key="tab_add_pdf_uploader",
            )
            force_pdf = st.checkbox("Re-index anyway (force)", key="tab_add_force_pdf")

            if st.button("Index PDF", type="primary", disabled=uploaded_pdf is None, key="btn_index_pdf"):
                with handle_app_errors("PDF indexing"):
                    if uploaded_pdf is not None:
                        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp_file:
                            tmp_file.write(uploaded_pdf.getbuffer())
                            temp_path = Path(tmp_file.name)

                        try:
                            with st.status("Indexing PDF document...", expanded=True) as status:
                                result = ingest_pdf(
                                    temp_path,
                                    collection,
                                    library,
                                    force=force_pdf,
                                    source=uploaded_pdf.name,
                                    on_progress=_ingestion_status_writer(status),
                                )
                                _finish_ingestion_status(status, result)
                            _show_ingestion_result(result, "PDF document", uploaded_pdf.name)
                        finally:
                            temp_path.unlink(missing_ok=True)

            st.divider()

            st.subheader("Add a Web Page")
            url_input = st.text_input(
                "Article or Web page URL",
                placeholder="https://example.com/article",
                key="tab_add_web_url",
            )
            force_web = st.checkbox("Re-index anyway (force)", key="tab_add_force_web")

            if st.button("Index Web Page", type="primary", disabled=not bool(url_input.strip()), key="btn_index_web"):
                with handle_app_errors("Web indexing"):
                    clean_url = url_input.strip()
                    with st.status("Indexing web page...", expanded=True) as status:
                        result = ingest_web(
                            clean_url,
                            collection,
                            library,
                            force=force_web,
                            on_progress=_ingestion_status_writer(status),
                        )
                        _finish_ingestion_status(status, result)
                    _show_ingestion_result(result, "Web page", clean_url)

    # ==========================================
    # TAB 2: SEARCH
    # ==========================================
    with tab_search:
        st.subheader("Semantic Search Across Documents")
        search_query = st.text_input(
            "Search query",
            placeholder="e.g. Transformer architecture and self-attention mechanisms...",
            key="tab_search_query",
        )
        col_k, col_src = st.columns([1, 1])
        with col_k:
            search_top_k = st.slider("Max results (top-k)", min_value=1, max_value=20, value=5, key="tab_search_k")
        with col_src:
            search_src = st.selectbox("Source type", options=["All", "PDF", "Web"], key="tab_search_src")

        if st.button("Run Search", type="primary", disabled=not bool(search_query.strip()), key="btn_run_search"):
            with handle_app_errors("semantic search"):
                src_filter = None if search_src == "All" else search_src.lower()
                with st.spinner("Searching semantic index..."):
                    query_vector = embed_query(search_query.strip())
                    results = chroma_search(
                        query_vector,
                        collection=collection,
                        top_k=search_top_k,
                        source_type=src_filter,
                    )

                if not results:
                    st.info("No results found for this query.", icon=":material/info:")
                else:
                    st.markdown(f"**{len(results)} relevant passage(s) found:**")
                    for res in results:
                        doc_display = res.title if res.title else res.source
                        location = format_chunk_location(res.page_start, res.page_end, res.chunk_index)
                        expander_title = f"[{res.source_type.upper()}] {doc_display} — Score: {res.score:.2f} ({location})"
                        with st.expander(expander_title, expanded=False):
                            st.markdown(f"**Source:** `{res.source}`")
                            if res.author:
                                st.markdown(f"**Author:** {res.author}")
                            st.markdown(f"**Similarity score:** `{res.score:.4f}` | **Distance:** `{res.distance:.4f}`")
                            st.text_area(
                                "Passage content",
                                value=res.text,
                                height=150,
                                disabled=True,
                                key=f"search_chunk_{res.document_id}_{res.chunk_index}",
                            )

    # ==========================================
    # TAB 3: ASK (RAG)
    # ==========================================
    with tab_ask:
        st.subheader("Ask a Question with RAG")
        st.caption("Generate grounded answers strictly based on your indexed documents with citations.")

        rag_question = st.text_area(
            "Your research question",
            placeholder="e.g. What experimental results were obtained by the authors?",
            key="tab_rag_question",
        )
        col_rk, col_rsrc = st.columns([1, 1])
        with col_rk:
            rag_top_k = st.slider("Context chunks (top-k)", min_value=1, max_value=12, value=MAX_CONTEXT_CHUNKS, key="tab_rag_top_k")
        with col_rsrc:
            rag_src = st.selectbox("Filter by type", options=["All", "PDF", "Web"], key="tab_rag_src_filter")

        if st.button("Generate RAG Answer", type="primary", disabled=not bool(rag_question.strip()), key="btn_run_rag"):
            availability = st.session_state.get("backend_available")
            if backend is None:
                st.error(
                    "The generation engine is not configured. Please check the sidebar.",
                    icon=":material/cancel:",
                )
            elif availability is None:
                st.warning(
                    "Please check engine availability first in the sidebar (click the refresh icon).",
                    icon=":material/help:",
                )
            elif not availability:
                st.error(
                    "The generation engine is unreachable. Please check its configuration in the sidebar.",
                    icon=":material/cancel:",
                )
            else:
                with handle_app_errors("RAG generation"):
                    src_filter = None if rag_src == "All" else rag_src.lower()
                    with st.spinner(f"Searching and generating with {backend.model_name}..."):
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
                        rag_answer = locate_quote_pages(rag_answer, get_cached_library())

                    st.markdown("### :material/chat: Answer")
                    st.markdown(rag_answer.answer)

                    if rag_answer.citations:
                        st.markdown("### :material/format_quote: Cited Sources")
                        for cit in rag_answer.citations:
                            title = cit.title if cit.title else Path(cit.source).name if cit.source.endswith(".pdf") else cit.source
                            location = format_chunk_location(cit.page_start, cit.page_end, cit.chunk_index)
                            st.markdown(f"**[Source {cit.source_number}]** `{title}` — *Source: {cit.source}* ({location})")
                            for quote in cit.quotes:
                                mark, note = QUOTE_STATUS_DISPLAY[quote.status]
                                if quote.found_in_source is not None:
                                    mark = ":orange[⚠]"
                                    note = f" — :orange[found word for word in Source {quote.found_in_source}, not in this one]"
                                page = (
                                    f" ({format_page_range(quote.page_start, quote.page_end)})"
                                    if quote.page_start is not None and quote.page_end is not None
                                    else ""
                                )
                                st.caption(f"{mark} “{escape_markdown(quote.text)}”{page}{note}")
                        rate = rag_answer.verified_quote_rate
                        if rate is not None:
                            total = len(rag_answer.quotes)
                            st.caption(f"Quotes found word for word in the sources: {round(rate * total)}/{total}")

                    elif "no information found" not in rag_answer.answer.lower() and "aucune information" not in rag_answer.answer.lower():
                        st.warning(
                            "The model did not cite any specific sources for this answer.",
                            icon=":material/warning:",
                        )

    # ==========================================
    # TAB 4: SUMMARY
    # ==========================================
    with tab_summarize:
        st.subheader("Structured Document Summary")
        summary_mode = st.radio(
            "Document origin",
            options=["Already indexed document", "New PDF file (without indexing)"],
            horizontal=True,
            key="tab_sum_mode",
        )

        if summary_mode == "Already indexed document":
            docs = []  # stays empty if the library cannot be read (the error is shown)
            with handle_app_errors("loading indexed documents"):
                docs = library.list_documents()

            if not docs:
                st.info("No documents indexed yet in the database.", icon=":material/info:")
            else:
                doc_map = {
                    f"{d.title or '(Untitled)'} [{d.source_type.upper()}] ({d.document_id[:10]}...)": d.document_id
                    for d in docs
                }
                selected_label = st.selectbox(
                    "Select document to summarize",
                    options=list(doc_map.keys()),
                    key="tab_sum_selected_doc",
                )
                selected_id = doc_map[selected_label]

                if st.button("Generate Structured Summary", type="primary", key="btn_sum_indexed"):
                    availability = st.session_state.get("backend_available")
                    if backend is None:
                        st.error(
                            "The generation engine is not configured. Please check the sidebar.",
                            icon=":material/cancel:",
                        )
                    elif availability is None:
                        st.warning(
                            "Please check engine availability first in the sidebar (click the refresh icon).",
                            icon=":material/help:",
                        )
                    elif not availability:
                        st.error(
                            "The generation engine is unreachable. Please check its configuration in the sidebar.",
                            icon=":material/cancel:",
                        )
                    else:
                        with handle_app_errors("summary generation"):
                            with st.spinner(f"Retrieving document and generating summary with {backend.model_name}..."):
                                full_text = library.get_full_text(selected_id)
                                if not full_text:
                                    st.error(f"Text not found for document '{selected_id}'.")
                                else:
                                    summary = summarize_document(full_text, backend=backend)
                                    _render_structured_summary(summary)
        else:
            # "New PDF file" mode is disabled in demo mode
            if _is_demo_mode():
                st.info(
                    "📦 Summarizing a new PDF is not available in demo mode. "
                    "Please select an already indexed document above, or install NotaBene locally.",
                    icon=":material/info:",
                )
            else:
                sum_pdf = st.file_uploader(
                    "Select a PDF file to summarize",
                    type=["pdf"],
                    key="tab_sum_pdf_uploader",
                )
                if st.button("Generate Structured Summary", type="primary", disabled=sum_pdf is None, key="btn_sum_uploaded_pdf"):
                    availability = st.session_state.get("backend_available")
                    if backend is None:
                        st.error(
                            "The generation engine is not configured. Please check the sidebar.",
                            icon=":material/cancel:",
                        )
                    elif availability is None:
                        st.warning(
                            "Please check engine availability first in the sidebar (click the refresh icon).",
                            icon=":material/help:",
                        )
                    elif not availability:
                        st.error(
                            "The generation engine is unreachable. Please check its configuration in the sidebar.",
                            icon=":material/cancel:",
                        )
                    else:
                        with handle_app_errors("PDF summary"):
                            if sum_pdf is not None:
                                with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp_file:
                                    tmp_file.write(sum_pdf.getbuffer())
                                    temp_path = Path(tmp_file.name)
                                try:
                                    with st.spinner(f"Extracting and generating summary with {backend.model_name}..."):
                                        extracted = extract_pdf(temp_path)
                                        summary = summarize_document(extracted.full_text, backend=backend)
                                        _render_structured_summary(summary)
                                finally:
                                    temp_path.unlink(missing_ok=True)

    # ==========================================
    # TAB 5: LIBRARY
    # ==========================================
    with tab_library:
        st.subheader("Indexed Documents in NotaBene")
        documents = []  # stays empty if the library cannot be read (the error is shown)
        with handle_app_errors("listing documents"):
            documents = library.list_documents()

        if not documents:
            st.info("No documents indexed yet. Use the 'Add' tab to index your first documents.", icon=":material/info:")
        else:
            st.markdown(f"Total: **{len(documents)}** indexed document(s)")
            table_data = [
                {
                    "ID": d.document_id[:12] + "...",
                    "Title": d.title or "(Untitled)",
                    "Type": d.source_type.upper(),
                    "Source": d.source,
                    "Pages": d.page_count,
                    "Chunks": d.chunk_count,
                }
                for d in documents
            ]
            st.dataframe(table_data, use_container_width=True)

            # Deletion section: disabled in demo mode
            if not _is_demo_mode():
                st.divider()
                st.subheader("Document Management & Deletion")

                del_map = {
                    f"{d.title or '(Untitled)'} [{d.source_type.upper()}] ({d.document_id[:10]}...)": d.document_id
                    for d in documents
                }
                selected_del_label = st.selectbox(
                    "Select a document to delete",
                    options=list(del_map.keys()),
                    key="tab_lib_del_select",
                )
                selected_del_id = del_map[selected_del_label]

                pending_id = st.session_state.get("pending_delete_id")
                if pending_id == selected_del_id:
                    st.warning(
                        f"Are you sure you want to permanently delete document `{selected_del_label}`?",
                        icon=":material/warning:",
                    )
                    col_conf, col_canc = st.columns([1, 1])
                    with col_conf:
                        if st.button(
                            "Confirm permanent deletion",
                            type="primary",
                            icon=":material/delete_forever:",
                            key="btn_confirm_delete",
                        ):
                            with handle_app_errors("document deletion"):
                                removal = remove_document(selected_del_id, collection, library)
                                st.session_state.pop("pending_delete_id", None)
                                st.success(
                                    f"Document deleted successfully ({removal.chunk_count} chunk(s) removed).",
                                    icon=":material/check_circle:",
                                )
                                st.rerun()
                    with col_canc:
                        if st.button("Cancel", icon=":material/close:", key="btn_cancel_delete"):
                            st.session_state.pop("pending_delete_id", None)
                            st.rerun()
                else:
                    if st.button("Delete this document", icon=":material/delete:", key="btn_trigger_delete"):
                        st.session_state["pending_delete_id"] = selected_del_id
                        st.rerun()


if __name__ == "__main__":
    main()

