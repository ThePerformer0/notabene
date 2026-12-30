"""Exceptions raised by the document library (SQLite source of truth)."""


class LibraryError(Exception):
    """Base class for document library errors."""


class LibraryAccessError(LibraryError):
    """The library database cannot be opened, read or written."""

    def __init__(self, path: str, reason: str, cause: Exception | None = None) -> None:
        self.path = path
        self.reason = reason
        self.cause = cause
        super().__init__(f"Library database '{path}' is not accessible: {reason}")


class AmbiguousDocumentIdError(LibraryError):
    """A shortened document identifier matches several documents."""

    def __init__(self, prefix: str, matches: list[str]) -> None:
        self.prefix = prefix
        self.matches = matches
        super().__init__(f"Identifier prefix '{prefix}' matches {len(matches)} documents")
