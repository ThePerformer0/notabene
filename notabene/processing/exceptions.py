"""Domain exceptions for text processing and chunking in NotaBene."""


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
