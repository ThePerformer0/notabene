"""Domain exceptions for text processing, chunking, and embeddings in NotaBene."""


# ---------------------------------------------------------------------------
# Chunking Exceptions
# ---------------------------------------------------------------------------


class ChunkingError(Exception):
    """Base exception for all text chunking errors in NotaBene."""

    def __init__(self, message: str) -> None:
        """Initialize ChunkingError.

        Args:
            message: Human-readable error explanation.
        """
        super().__init__(message)


class EmptyTextError(ChunkingError):
    """Raised when the input text provided for chunking is empty or only whitespace."""

    def __init__(self, message: str = "Input text cannot be empty or contain only whitespace.") -> None:
        """Initialize EmptyTextError.

        Args:
            message: Error explanation message.
        """
        super().__init__(message)


class InvalidChunkConfigError(ChunkingError):
    """Raised when chunking parameters (chunk_size, chunk_overlap) are invalid."""

    def __init__(
        self,
        message: str = "Invalid chunking configuration: ensure chunk_size > 0, chunk_overlap >= 0, and chunk_overlap < chunk_size.",
    ) -> None:
        """Initialize InvalidChunkConfigError.

        Args:
            message: Error explanation message detailing the invalid parameters.
        """
        super().__init__(message)


# ---------------------------------------------------------------------------
# Embedding Exceptions
# ---------------------------------------------------------------------------


class EmbeddingError(Exception):
    """Base exception for all embedding generation failures in NotaBene."""

    def __init__(self, message: str) -> None:
        """Initialize EmbeddingError.

        Args:
            message: Human-readable error explanation.
        """
        super().__init__(message)


class ModelLoadError(EmbeddingError):
    """Raised when loading or downloading the SentenceTransformer model fails."""

    def __init__(self, model_name: str, message: str = "", cause: Exception | None = None) -> None:
        """Initialize ModelLoadError.

        Args:
            model_name: Name or path of the model that failed to load.
            message: Context message explaining the loading failure.
            cause: Optional underlying exception (OSError, ValueError, etc.).
        """
        self.model_name = model_name
        self.cause = cause
        err_msg = message or f"Failed to load embedding model: '{model_name}'"
        if cause:
            err_msg = f"{err_msg} (Cause: {cause})"
        super().__init__(err_msg)


class EmptyInputError(EmbeddingError):
    """Raised when an empty list of chunks or an empty query string is provided for embedding."""

    def __init__(self, message: str = "Input provided for embedding generation cannot be empty.") -> None:
        """Initialize EmptyInputError.

        Args:
            message: Error explanation message.
        """
        super().__init__(message)


class EmbeddingDimensionMismatchError(EmbeddingError):
    """Raised when the generated embedding vector length does not match expected model dimension."""

    def __init__(self, expected_dim: int, actual_dim: int, model_name: str) -> None:
        """Initialize EmbeddingDimensionMismatchError.

        Args:
            expected_dim: Model reported sentence embedding dimension.
            actual_dim: Actual dimension (length) of the produced vector.
            model_name: Name of the model.
        """
        self.expected_dim = expected_dim
        self.actual_dim = actual_dim
        self.model_name = model_name
        super().__init__(
            f"Embedding dimension mismatch for model '{model_name}': "
            f"expected dimension {expected_dim}, but got vector of length {actual_dim}."
        )
