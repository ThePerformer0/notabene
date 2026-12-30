"""External OpenAI-compatible API generation backend for NotaBene."""

from dataclasses import dataclass, field
import logging
import re
from typing import Any

import httpx
import openai

from notabene.generation.exceptions import (
    APIAuthenticationError,
    APIRateLimitError,
    APIRequestError,
    ModelNotFoundError,
)

logger = logging.getLogger("notabene.generation.api_backend")

DEFAULT_API_BASE_URL: str = "https://api.openai.com/v1"
DEFAULT_API_MODEL_NAME: str = "gpt-4o-mini"
DEFAULT_API_TIMEOUT: float = 60.0


def _schema_name(json_schema: dict[str, Any]) -> str:
    """Name required by ``response_format``: the schema title, restricted to [A-Za-z0-9_-]."""
    title = str(json_schema.get("title") or "response")
    return re.sub(r"[^A-Za-z0-9_-]", "_", title)[:64]


def _is_format_rejection(err: openai.APIStatusError) -> bool:
    """True when a 400/422 error is about structured output, not about the prompt itself.

    Retrying without ``response_format`` only helps in that case; a context
    length or parameter error would just fail a second time.
    """
    text = f"{err} {err.body}".lower()
    return any(marker in text for marker in ("response_format", "json_schema", "schema"))


@dataclass(frozen=True)
class APIBackend:
    """Generation backend using an OpenAI-compatible external API service.

    Ce backend est compatible avec tout fournisseur exposant une API au format
    OpenAI (endpoint /chat/completions), pas seulement OpenAI lui-même :
    Groq, Mistral, DeepSeek, Together AI, ou des modèles locaux (LM Studio, vLLM).

    Pour utiliser Claude (Anthropic) ou Gemini (Google) : une clé API native
    Anthropic/Google NE fonctionnera PAS ici (format de requête incompatible).
    Passez par OpenRouter (https://openrouter.ai), qui expose ces modèles
    derrière une API compatible OpenAI — utilisez alors votre clé OpenRouter
    avec base_url="https://openrouter.ai/api/v1" et le nom de modèle
    correspondant (ex. "anthropic/claude-3.5-sonnet").

    La clé API n'est JAMAIS stockée sur disque par cette classe, ni loggée,
    ni incluse dans un message d'exception — uniquement gardée en mémoire
    pour la durée de vie de l'instance.

    Attributes:
        api_key: Secret API key for external service authentication (masked in repr).
        model_name: Model identifier (default: 'gpt-4o-mini').
        base_url: Base endpoint URL (default: 'https://api.openai.com/v1').
        timeout: Request timeout in seconds (default: 60.0).
    """

    api_key: str = field(repr=False)
    model_name: str = DEFAULT_API_MODEL_NAME
    base_url: str = DEFAULT_API_BASE_URL
    timeout: float = DEFAULT_API_TIMEOUT

    def __post_init__(self) -> None:
        """Validate that the API key is non-empty upon instantiation."""
        if not self.api_key or not self.api_key.strip():
            logger.warning("APIBackend initialization rejected: empty or blank API key")
            raise APIAuthenticationError(
                "Une clé API non vide est requise pour utiliser le backend API."
            )

    def _get_client(self, timeout: float | None = None) -> openai.OpenAI:
        """Instantiate an OpenAI client configured for this backend."""
        return openai.OpenAI(
            api_key=self.api_key.strip(),
            base_url=self.base_url,
            timeout=timeout if timeout is not None else self.timeout,
        )

    def is_available(self) -> bool:
        """Lightweight check to verify API endpoint connectivity and authentication.

        Returns:
            True if the service responds to a models query, False otherwise.
        """
        if not self.api_key or not self.api_key.strip():
            return False

        try:
            client = self._get_client(timeout=min(self.timeout, 5.0))
            client.models.list()
            logger.debug("API backend endpoint at '%s' is reachable and active", self.base_url)
            return True
        except (
            openai.AuthenticationError,
            openai.PermissionDeniedError,
            openai.RateLimitError,
            openai.APIConnectionError,
            openai.APITimeoutError,
            openai.APIStatusError,
            openai.APIError,
            httpx.HTTPError,
            OSError,
            ConnectionError,
        ) as err:
            logger.debug("API backend at '%s' is unavailable: %s", self.base_url, err)
            return False

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        json_schema: dict[str, Any] | None = None,
    ) -> str:
        """Send chat messages to the external API and return the raw textual response.

        Args:
            system_prompt: System instruction prompt.
            user_prompt: User input prompt or context.
            temperature: Sampling temperature (default: 0.1).
            json_schema: Optional JSON schema the reply must follow, sent as
                ``response_format``. Providers that reject that parameter get
                the request again without it (the prompt still asks for JSON).

        Returns:
            Raw response text from the model.

        Raises:
            APIAuthenticationError: If authentication fails (401/403).
            ModelNotFoundError: If the specified model is not found (404).
            APIRateLimitError: If rate limit or quota is exceeded (429).
            APIRequestError: If network, timeout, or server error occurs.
        """
        logger.debug(
            "Sending chat request to API backend model '%s' at '%s' (temperature=%.2f)",
            self.model_name,
            self.base_url,
            temperature,
        )
        request: dict[str, Any] = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
        }
        if json_schema is not None:
            request["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": _schema_name(json_schema),
                    "schema": {key: value for key, value in json_schema.items() if key != "title"},
                },
            }
        try:
            client = self._get_client()
            try:
                response = client.chat.completions.create(**request)
            except (openai.BadRequestError, openai.UnprocessableEntityError) as err:
                if "response_format" not in request or not _is_format_rejection(err):
                    raise
                logger.info(
                    "Endpoint '%s' rejected structured output for '%s'; retrying without response_format",
                    self.base_url,
                    self.model_name,
                )
                del request["response_format"]
                response = client.chat.completions.create(**request)
        except (openai.AuthenticationError, openai.PermissionDeniedError) as err:
            logger.warning("API authentication failed on endpoint '%s'", self.base_url)
            raise APIAuthenticationError(
                "Échec d'authentification API : clé API invalide ou non autorisée.", cause=err
            ) from err
        except openai.NotFoundError as err:
            logger.warning("API model '%s' not found on endpoint '%s'", self.model_name, self.base_url)
            raise ModelNotFoundError(
                self.model_name,
                f"Le modèle '{self.model_name}' est introuvable sur le service API.",
                cause=err,
            ) from err
        except openai.RateLimitError as err:
            logger.warning("API rate limit reached on endpoint '%s'", self.base_url)
            raise APIRateLimitError(
                "Limite de requêtes atteinte (429), réessayez dans quelques instants ou vérifiez votre quota.",
                cause=err,
            ) from err
        except openai.APITimeoutError as err:
            logger.warning("API request timed out on endpoint '%s'", self.base_url)
            raise APIRequestError("La requête vers l'API externe a expiré (timeout).", cause=err) from err
        except openai.APIConnectionError as err:
            logger.warning("API connection error on endpoint '%s'", self.base_url)
            raise APIRequestError("Impossible d'établir la connexion avec l'API externe.", cause=err) from err
        except openai.APIStatusError as err:
            logger.warning("API returned status code %d on endpoint '%s'", err.status_code, self.base_url)
            raise APIRequestError(
                f"L'API externe a retourné une erreur HTTP {err.status_code}.", cause=err
            ) from err
        except openai.APIError as err:
            logger.warning("API error occurred on endpoint '%s': %s", self.base_url, err)
            raise APIRequestError("Erreur lors de la communication avec l'API.", cause=err) from err
        except (httpx.HTTPError, OSError, ConnectionError) as err:
            logger.warning("Network failure during API call to '%s': %s", self.base_url, err)
            raise APIRequestError("Erreur réseau lors de la communication avec l'API.", cause=err) from err

        if response.choices and len(response.choices) > 0:
            choice = response.choices[0]
            if hasattr(choice, "message") and hasattr(choice.message, "content"):
                return str(choice.message.content or "")
        return ""
