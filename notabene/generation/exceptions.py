"""Exception hierarchy for the generation (Ollama LLM & RAG) package."""


class GenerationError(Exception):
    """Base exception for all generation and Ollama LLM errors."""

    def __init__(self, message: str, cause: Exception | None = None) -> None:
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
        formatted_message = message or f"Le serveur Ollama à '{host}' est inaccessible. Vérifiez qu'Ollama est bien lancé."
        super().__init__(formatted_message, cause=cause)
        self.host = host


class ModelNotFoundError(GenerationError):
    """Raised when the requested model is not pulled/available in local Ollama."""

    def __init__(
        self,
        model_name: str,
        message: str | None = None,
        cause: Exception | None = None,
    ) -> None:
        formatted_message = (
            message
            or f"Le modèle '{model_name}' n'est pas installé dans Ollama. Installez-le avec : ollama pull {model_name}"
        )
        super().__init__(formatted_message, cause=cause)
        self.model_name = model_name
