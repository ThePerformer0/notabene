"""Local Ollama LLM backend implementation for NotaBene."""

from dataclasses import dataclass
import logging

import httpx

try:
    import ollama
    _OLLAMA_AVAILABLE = True
    _OllamaResponseError: type[Exception] = ollama.ResponseError
    _OllamaRequestError: type[Exception] = ollama.RequestError
except ImportError:
    ollama = None  # type: ignore[assignment]
    _OLLAMA_AVAILABLE = False
    # Classes sentinelles pour les blocs except si ollama n'est pas installé
    class _OllamaResponseError(Exception):  # type: ignore[no-redef]
        pass

    class _OllamaRequestError(Exception):  # type: ignore[no-redef]
        pass

from notabene.generation.exceptions import (
    ModelNotFoundError,
    OllamaUnavailableError,
)

logger = logging.getLogger("notabene.generation.ollama_backend")

DEFAULT_OLLAMA_HOST: str = "http://localhost:11434"
DEFAULT_MODEL_NAME: str = "llama3.1:8b"
DEFAULT_REQUEST_TIMEOUT: float = 120.0


@dataclass(frozen=True)
class OllamaBackend:
    """Generation backend powered by a local Ollama instance.

    Attributes:
        model_name: Ollama model identifier (default: 'llama3.1:8b').
        host: HTTP URL of the Ollama server (default: 'http://localhost:11434').
        timeout: Request timeout in seconds (default: 120.0).
    """

    model_name: str = DEFAULT_MODEL_NAME
    host: str = DEFAULT_OLLAMA_HOST
    timeout: float = DEFAULT_REQUEST_TIMEOUT

    def is_available(self) -> bool:
        """Lightweight check to verify if the local Ollama server is responsive.

        Returns:
            True if the Ollama server responds, False otherwise.
        """
        if not _OLLAMA_AVAILABLE or ollama is None:
            logger.debug("Ollama Python package is not installed.")
            return False

        try:
            client = ollama.Client(host=self.host, timeout=min(self.timeout, 5.0))
            client.list()
            logger.debug("Ollama server at '%s' is reachable and active", self.host)
            return True
        except (
            _OllamaRequestError,
            _OllamaResponseError,
            httpx.HTTPError,
            OSError,
            ConnectionError,
        ) as err:
            logger.debug("Ollama server at '%s' is unreachable: %s", self.host, err)
            return False

    def chat(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        """Send chat messages to Ollama and return the raw textual response.

        Args:
            system_prompt: System instruction prompt.
            user_prompt: User input prompt or context.
            temperature: Sampling temperature (default: 0.1).

        Returns:
            Raw response text from the model.

        Raises:
            ModelNotFoundError: If the requested model is not pulled in Ollama.
            OllamaUnavailableError: If Ollama is unreachable or returns a server error.
        """
        if not _OLLAMA_AVAILABLE or ollama is None:
            raise OllamaUnavailableError(
                self.host,
                "Le paquet Python 'ollama' n'est pas installé dans cet environnement. "
                "Installez-le avec 'pip install ollama' pour utiliser le backend local.",
            )

        logger.debug(
            "Sending chat request to Ollama model '%s' at '%s' (temperature=%.2f)",
            self.model_name,
            self.host,
            temperature,
        )
        try:
            client = ollama.Client(host=self.host, timeout=self.timeout)
            response = client.chat(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                options={"temperature": temperature},
            )
        except _OllamaResponseError as err:
            if getattr(err, "status_code", None) == 404 or "not found" in str(err).lower():
                logger.warning("Model '%s' not found in Ollama: %s", self.model_name, err)
                raise ModelNotFoundError(self.model_name, cause=err) from err
            logger.warning("Ollama response error for model '%s': %s", self.model_name, err)
            raise OllamaUnavailableError(self.host, f"Erreur de réponse Ollama : {err}", cause=err) from err
        except (_OllamaRequestError, httpx.HTTPError, OSError, ConnectionError) as err:
            logger.warning("Failed to connect to Ollama server at '%s': %s", self.host, err)
            raise OllamaUnavailableError(
                self.host, f"Impossible de contacter le serveur Ollama à {self.host} : {err}", cause=err
            ) from err

        raw_content = ""
        if hasattr(response, "message") and hasattr(response.message, "content"):
            raw_content = str(response.message.content)
        elif isinstance(response, dict) and "message" in response and "content" in response["message"]:
            raw_content = str(response["message"]["content"])
        else:
            raw_content = str(response)

        return raw_content
