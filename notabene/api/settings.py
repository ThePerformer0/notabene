"""Server-side configuration of the HTTP API, read from environment variables.

The language model is configured on the server only: clients never send an
API key, so a key cannot leak through a browser or a request log.
"""

from dataclasses import dataclass
import os

from notabene.library import DEFAULT_LIBRARY_PATH
from notabene.storage.chroma_store import DEFAULT_PERSIST_DIR

DEFAULT_CORS_ORIGINS: tuple[str, ...] = ("http://localhost:5173",)
"""Origin of the Vite development server of the future web front end."""

DEFAULT_ALLOWED_HOSTS: tuple[str, ...] = ("localhost", "127.0.0.1", "[::1]")
"""Host names served by default: the local machine only (see ``notabene.api.guards``)."""

DEFAULT_MAX_UPLOAD_MB: int = 50

LLM_BACKENDS: tuple[str, ...] = ("ollama", "api")


@dataclass(frozen=True)
class Settings:
    """Configuration of the API server.

    Attributes:
        library_path: SQLite library file (``NOTABENE_LIBRARY_PATH``).
        chroma_dir: ChromaDB persistence directory (``NOTABENE_CHROMA_DIR``).
        llm_backend: 'ollama' or 'api' (``NOTABENE_LLM_BACKEND``).
        llm_model: Model name, or None for the backend default (``NOTABENE_LLM_MODEL``).
        ollama_host: Ollama server URL, or None for the default (``NOTABENE_OLLAMA_HOST``).
        api_base_url: OpenAI-compatible endpoint, or None for the default (``NOTABENE_API_BASE_URL``).
        api_key: Key of the 'api' backend (``NOTABENE_API_KEY``). Never returned by the API.
        cors_origins: Browser origins allowed to call the API, comma-separated
            in ``NOTABENE_CORS_ORIGINS``.
        allowed_hosts: Host names the server answers to, comma-separated in
            ``NOTABENE_ALLOWED_HOSTS``; '*' for any (behind a trusted proxy).
        max_upload_bytes: Largest accepted PDF upload (``NOTABENE_MAX_UPLOAD_MB``, in MiB).
    """

    library_path: str = DEFAULT_LIBRARY_PATH
    chroma_dir: str = DEFAULT_PERSIST_DIR
    llm_backend: str = "ollama"
    llm_model: str | None = None
    ollama_host: str | None = None
    api_base_url: str | None = None
    api_key: str | None = None
    cors_origins: tuple[str, ...] = DEFAULT_CORS_ORIGINS
    allowed_hosts: tuple[str, ...] = DEFAULT_ALLOWED_HOSTS
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_MB * 1024 * 1024

    def __post_init__(self) -> None:
        if self.llm_backend not in LLM_BACKENDS:
            raise ValueError(f"Unknown LLM backend '{self.llm_backend}': choose one of {', '.join(LLM_BACKENDS)}.")
        if self.max_upload_bytes <= 0:
            raise ValueError("The maximum upload size must be positive.")

    def __repr__(self) -> str:  # keep the API key out of logs and tracebacks
        return (
            f"Settings(library_path={self.library_path!r}, chroma_dir={self.chroma_dir!r}, "
            f"llm_backend={self.llm_backend!r}, llm_model={self.llm_model!r}, "
            f"api_key={'set' if self.api_key else 'unset'})"
        )

    @classmethod
    def from_env(cls, environ: dict[str, str] | None = None) -> "Settings":
        """Build the settings from environment variables; unset or blank ones keep their default.

        Raises:
            ValueError: If a variable holds an invalid value.
        """
        env = os.environ if environ is None else environ

        def get(name: str) -> str | None:
            value = env.get(name, "").strip()
            return value or None

        overrides: dict[str, object] = {}
        for field_name, variable in (
            ("library_path", "NOTABENE_LIBRARY_PATH"),
            ("chroma_dir", "NOTABENE_CHROMA_DIR"),
            ("llm_model", "NOTABENE_LLM_MODEL"),
            ("ollama_host", "NOTABENE_OLLAMA_HOST"),
            ("api_base_url", "NOTABENE_API_BASE_URL"),
            ("api_key", "NOTABENE_API_KEY"),
        ):
            value = get(variable)
            if value is not None:
                overrides[field_name] = value

        backend = get("NOTABENE_LLM_BACKEND")
        if backend is not None:
            overrides["llm_backend"] = backend.lower()

        for field_name, variable in (("cors_origins", "NOTABENE_CORS_ORIGINS"), ("allowed_hosts", "NOTABENE_ALLOWED_HOSTS")):
            listed = get(variable)
            if listed is not None:
                overrides[field_name] = tuple(item.strip() for item in listed.split(",") if item.strip())

        max_upload = get("NOTABENE_MAX_UPLOAD_MB")
        if max_upload is not None:
            try:
                overrides["max_upload_bytes"] = int(max_upload) * 1024 * 1024
            except ValueError as err:
                raise ValueError(f"NOTABENE_MAX_UPLOAD_MB must be a whole number of MiB, not '{max_upload}'.") from err

        return cls(**overrides)  # type: ignore[arg-type]
