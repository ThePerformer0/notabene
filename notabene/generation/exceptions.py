"""Domain exception hierarchy for text generation and LLM backends in NotaBene."""


class GenerationError(Exception):
    """Base exception for all generation and LLM errors."""

    def __init__(self, message: str, cause: Exception | None = None) -> None:
        """Initialize GenerationError.

        Args:
            message: Human-readable error message.
            cause: Optional underlying root exception.
        """
        super().__init__(message)
        self.message = message
        self.cause = cause


class OllamaUnavailableError(GenerationError):
    """Raised when the local Ollama server is unreachable or fails to respond."""

    def __init__(
        self,
        host: str,
        message: str | None = None,
        cause: Exception | None = None,
    ) -> None:
        """Initialize OllamaUnavailableError.

        Args:
            host: Host URL of the unreachable Ollama server.
            message: Optional custom message.
            cause: Optional root cause exception.
        """
        formatted_message = (
            message
            or f"Le serveur Ollama à '{host}' est inaccessible. Vérifiez qu'Ollama est bien lancé."
        )
        super().__init__(formatted_message, cause=cause)
        self.host = host


class ModelNotFoundError(GenerationError):
    """Raised when the requested model is not found in Ollama or on the API service."""

    def __init__(
        self,
        model_name: str,
        message: str | None = None,
        cause: Exception | None = None,
    ) -> None:
        """Initialize ModelNotFoundError.

        Args:
            model_name: Identifier of the missing model.
            message: Optional custom message.
            cause: Optional root cause exception.
        """
        formatted_message = (
            message
            or f"Le modèle '{model_name}' est introuvable. "
            f"Vérifiez l'orthographe ou installez-le avec : ollama pull {model_name}"
        )
        super().__init__(formatted_message, cause=cause)
        self.model_name = model_name


class APIAuthenticationError(GenerationError):
    """Raised when API key is missing, invalid, or unauthorized."""

    def __init__(
        self,
        message: str | None = None,
        cause: Exception | None = None,
    ) -> None:
        """Initialize APIAuthenticationError without exposing sensitive keys.

        Args:
            message: Optional safe error message (must never contain API keys).
            cause: Optional root cause exception.
        """
        formatted_message = (
            message
            or "Échec d'authentification API : clé API absente ou invalide. Vérifiez votre clé API."
        )
        super().__init__(formatted_message, cause=cause)


class APIRequestError(GenerationError):
    """Raised when an external API request fails due to network, timeout, or server (5xx) error."""

    def __init__(
        self,
        message: str | None = None,
        cause: Exception | None = None,
    ) -> None:
        """Initialize APIRequestError.

        Args:
            message: Optional error message.
            cause: Optional root cause exception.
        """
        formatted_message = message or "Échec de la requête vers l'API externe."
        super().__init__(formatted_message, cause=cause)


class APIRateLimitError(GenerationError):
    """Raised when API rate limits or quota are exceeded (HTTP 429)."""

    def __init__(
        self,
        message: str | None = None,
        cause: Exception | None = None,
    ) -> None:
        """Initialize APIRateLimitError.

        Args:
            message: Optional error message.
            cause: Optional root cause exception.
        """
        formatted_message = (
            message
            or "Limite de requêtes atteinte (429), réessayez dans quelques instants ou vérifiez votre quota."
        )
        super().__init__(formatted_message, cause=cause)


class StructuredOutputError(GenerationError):
    """Raised when the model keeps replying with JSON that does not match the expected format."""

    def __init__(
        self,
        expected: str,
        raw_response: str,
        details: str,
        cause: Exception | None = None,
    ) -> None:
        """Initialize StructuredOutputError.

        Args:
            expected: Name of the expected output format.
            raw_response: Last raw reply of the model.
            details: Human-readable validation errors of the last reply.
            cause: Optional root cause exception (the last ValidationError).
        """
        self.expected = expected
        self.raw_response = raw_response
        self.details = details
        super().__init__(
            f"Le modèle n'a pas produit de réponse au format attendu ({expected}) malgré une nouvelle tentative.\n{details}",
            cause=cause,
        )
