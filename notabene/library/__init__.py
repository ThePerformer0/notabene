"""Document library: SQLite source of truth for documents and their text."""

from notabene.library.exceptions import (
    AmbiguousDocumentIdError,
    LibraryAccessError,
    LibraryError,
)
from notabene.library.store import (
    DEFAULT_LIBRARY_PATH,
    SCHEMA_VERSION,
    Library,
    LibraryDocument,
)

__all__ = [
    "DEFAULT_LIBRARY_PATH",
    "SCHEMA_VERSION",
    "Library",
    "LibraryDocument",
    "LibraryError",
    "LibraryAccessError",
    "AmbiguousDocumentIdError",
]
