"""Domain exceptions for local ChromaDB storage and persistence in NotaBene."""


class StorageError(Exception):
    """Base exception for all storage and vector database errors in NotaBene."""

    def __init__(self, message: str) -> None:
        """Initialize StorageError.

        Args:
            message: Human-readable error explanation.
        """
        super().__init__(message)


class EmptyBatchError(StorageError):
    """Raised when attempting to store an empty list of embedded chunks."""

    def __init__(self, message: str = "Cannot store an empty batch of embedded chunks.") -> None:
        """Initialize EmptyBatchError.

        Args:
            message: Error explanation message.
        """
        super().__init__(message)


class CollectionAccessError(StorageError):
    """Raised when initializing, creating, or accessing a ChromaDB collection fails."""

    def __init__(self, collection_name: str, message: str = "", cause: Exception | None = None) -> None:
        """Initialize CollectionAccessError.

        Args:
            collection_name: Name of the collection that caused the failure.
            message: Context message explaining the failure.
            cause: Optional underlying exception (OSError, ChromaError, etc.).
        """
        self.collection_name = collection_name
        self.cause = cause
        err_msg = message or f"Failed to access or initialize ChromaDB collection '{collection_name}'"
        if cause:
            err_msg = f"{err_msg} (Cause: {cause})"
        super().__init__(err_msg)
