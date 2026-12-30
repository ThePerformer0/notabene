"""SQLite document library: the source of truth for every indexed document.

The library keeps what cannot be recomputed: each document's metadata and its
extracted text, page by page. ChromaDB only holds a vector index derived from
it, which can be rebuilt at any time from the library (``notab reindex``),
for instance after changing the chunk size.

A short-lived connection is opened for every operation. SQLite connections are
cheap, and this keeps the library safe to share between Streamlit's threads.
"""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import logging
from pathlib import Path
import sqlite3

from notabene.library.exceptions import AmbiguousDocumentIdError, LibraryAccessError
from notabene.processing.page_mapping import PAGE_SEPARATOR

logger = logging.getLogger("notabene.library.store")

DEFAULT_LIBRARY_PATH: str = "data/notabene.db"
"""Default location of the library database, next to the default ChromaDB directory."""

SCHEMA_VERSION: int = 1
"""Version stored in ``PRAGMA user_version``; bump it with a migration when the schema changes."""

_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS documents (
        document_id TEXT PRIMARY KEY,
        source_type TEXT NOT NULL CHECK (source_type IN ('pdf', 'web')),
        source      TEXT NOT NULL,
        title       TEXT,
        author      TEXT,
        page_count  INTEGER,          -- NULL for sources without pages (web)
        char_count  INTEGER NOT NULL,
        chunk_count INTEGER NOT NULL,
        added_at    TEXT NOT NULL     -- ISO-8601, UTC
    )
    """,
    # Extracted text, one row per page. A source without pages is stored as a
    # single row holding its whole text (and its document has page_count NULL).
    """
    CREATE TABLE IF NOT EXISTS document_pages (
        document_id TEXT NOT NULL REFERENCES documents (document_id) ON DELETE CASCADE,
        page_number INTEGER NOT NULL CHECK (page_number >= 1),
        text        TEXT NOT NULL,
        PRIMARY KEY (document_id, page_number)
    )
    """,
)

_DOCUMENT_COLUMNS = "document_id, source_type, source, title, author, page_count, char_count, chunk_count, added_at"


@dataclass(frozen=True)
class LibraryDocument:
    """A document recorded in the library.

    Attributes:
        document_id: Content hash identifying the document (also its ChromaDB key).
        source_type: Document origin type ('pdf' or 'web').
        source: File path, URL or label the document was imported from.
        title: Document title, or None when unknown.
        author: Document author, or None when unknown.
        page_count: Number of pages, or None for sources without pages (web).
        char_count: Length of the document's full text.
        chunk_count: Number of chunks currently indexed in the vector store.
        added_at: When the document was first added (UTC).
    """

    document_id: str
    source_type: str
    source: str
    title: str | None
    author: str | None
    page_count: int | None
    char_count: int
    chunk_count: int
    added_at: datetime

    @property
    def is_paginated(self) -> bool:
        """True when the document's text is split into pages (PDF)."""
        return self.page_count is not None


def _row_to_document(row: sqlite3.Row) -> LibraryDocument:
    return LibraryDocument(
        document_id=row["document_id"],
        source_type=row["source_type"],
        source=row["source"],
        title=row["title"],
        author=row["author"],
        page_count=row["page_count"],
        char_count=row["char_count"],
        chunk_count=row["chunk_count"],
        added_at=datetime.fromisoformat(row["added_at"]),
    )


class Library:
    """Access to the SQLite document library stored at ``path``.

    The database file and its parent directory are created on first use.

    Raises:
        LibraryAccessError: If the database cannot be opened or was created by
            a newer, incompatible version of NotaBene.
    """

    def __init__(self, path: str | Path = DEFAULT_LIBRARY_PATH) -> None:
        self._path = Path(path)
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as err:
            raise LibraryAccessError(str(self._path), "cannot create its directory", cause=err) from err
        self._initialize_schema()

    @property
    def path(self) -> Path:
        """Location of the database file."""
        return self._path

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open a connection, run one transaction, then close it.

        The transaction is committed when the block succeeds and rolled back
        when it raises, so a failed write never leaves half a document behind.
        """
        try:
            conn = sqlite3.connect(self._path)
        except sqlite3.Error as err:
            raise LibraryAccessError(str(self._path), str(err), cause=err) from err
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            with conn:  # commit on success, rollback on exception
                yield conn
        except sqlite3.Error as err:
            logger.warning("Library operation failed on %s: %s", self._path, err)
            raise LibraryAccessError(str(self._path), str(err), cause=err) from err
        finally:
            conn.close()

    def _initialize_schema(self) -> None:
        """Create the schema if needed, in one transaction.

        ``BEGIN IMMEDIATE`` takes the write lock before reading the version, so
        two processes opening a new library at once (web app and CLI) are
        serialised, and a crash can never leave tables without their version.
        """
        try:
            conn = sqlite3.connect(self._path, isolation_level=None)  # explicit transaction below
        except sqlite3.Error as err:
            raise LibraryAccessError(str(self._path), str(err), cause=err) from err
        try:
            conn.execute("BEGIN IMMEDIATE")
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                conn.execute("ROLLBACK")
                raise LibraryAccessError(
                    str(self._path),
                    f"schema version {version} is newer than supported version {SCHEMA_VERSION}",
                )
            if version < SCHEMA_VERSION:
                for statement in _SCHEMA_STATEMENTS:
                    conn.execute(statement)
                conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                logger.info("Created library schema v%d at %s", SCHEMA_VERSION, self._path)
            conn.execute("COMMIT")
        except sqlite3.Error as err:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise LibraryAccessError(str(self._path), str(err), cause=err) from err
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------

    def save_document(
        self,
        *,
        document_id: str,
        source_type: str,
        source: str,
        title: str | None,
        author: str | None,
        texts: Sequence[str],
        paginated: bool,
        chunk_count: int,
    ) -> LibraryDocument:
        """Record a document and its text, replacing any previous version of it.

        Saving a document that is already recorded (a forced re-import) updates
        it in place and keeps its original ``added_at``.

        Args:
            document_id: Content hash identifying the document.
            source_type: 'pdf' or 'web'.
            source: File path, URL or label.
            title: Title, or None.
            author: Author, or None.
            texts: Text of each page when ``paginated``, otherwise a single text.
            paginated: Whether ``texts`` are pages (PDF) or one unpaginated text (web).
            chunk_count: Number of chunks indexed for the document.

        Returns:
            The document as stored.

        Raises:
            ValueError: If an unpaginated document is not given exactly one text.
            LibraryAccessError: If the database cannot be written.
        """
        if not paginated and len(texts) != 1:
            raise ValueError(f"an unpaginated document needs exactly one text, got {len(texts)}")

        page_count = len(texts) if paginated else None
        char_count = len(PAGE_SEPARATOR.join(texts))
        now = datetime.now(timezone.utc).isoformat()

        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT INTO documents ({_DOCUMENT_COLUMNS})
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (document_id) DO UPDATE SET
                    source_type = excluded.source_type,
                    source      = excluded.source,
                    title       = excluded.title,
                    author      = excluded.author,
                    page_count  = excluded.page_count,
                    char_count  = excluded.char_count,
                    chunk_count = excluded.chunk_count
                """,
                (document_id, source_type, source, title, author, page_count, char_count, chunk_count, now),
            )
            conn.execute("DELETE FROM document_pages WHERE document_id = ?", (document_id,))
            conn.executemany(
                "INSERT INTO document_pages (document_id, page_number, text) VALUES (?, ?, ?)",
                [(document_id, number, text) for number, text in enumerate(texts, start=1)],
            )
            row = conn.execute(
                f"SELECT {_DOCUMENT_COLUMNS} FROM documents WHERE document_id = ?", (document_id,)
            ).fetchone()

        logger.debug("Saved document %s (%d text rows)", document_id[:12], len(texts))
        return _row_to_document(row)

    def set_chunk_count(self, document_id: str, chunk_count: int) -> None:
        """Update the number of chunks indexed for a document (after a reindex)."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE documents SET chunk_count = ? WHERE document_id = ?", (chunk_count, document_id)
            )

    def delete_document(self, document_id: str) -> bool:
        """Delete a document and its text; return False if it was not recorded."""
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))
        return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------

    def has_document(self, document_id: str) -> bool:
        """Return True if the document is recorded in the library."""
        with self._connect() as conn:
            row = conn.execute("SELECT 1 FROM documents WHERE document_id = ?", (document_id,)).fetchone()
        return row is not None

    def get_document(self, document_id: str) -> LibraryDocument | None:
        """Return a document's metadata, or None if it is not recorded."""
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT {_DOCUMENT_COLUMNS} FROM documents WHERE document_id = ?", (document_id,)
            ).fetchone()
        return _row_to_document(row) if row is not None else None

    def list_documents(self) -> list[LibraryDocument]:
        """Return every recorded document, most recently added first."""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {_DOCUMENT_COLUMNS} FROM documents ORDER BY added_at DESC, document_id"
            ).fetchall()
        return [_row_to_document(row) for row in rows]

    def get_texts(self, document_id: str) -> list[str]:
        """Return a document's stored texts in order: its pages, or its single text.

        Returns an empty list when the document is not recorded.
        """
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT text FROM document_pages WHERE document_id = ? ORDER BY page_number",
                (document_id,),
            ).fetchall()
        return [row["text"] for row in rows]

    def get_full_text(self, document_id: str) -> str | None:
        """Return a document's full text, exactly as it was chunked, or None if not recorded."""
        texts = self.get_texts(document_id)
        if not texts:
            return None
        return PAGE_SEPARATOR.join(texts)

    def resolve_document_id(self, id_or_prefix: str) -> str | None:
        """Expand a full or shortened document identifier into the recorded identifier.

        The interfaces display shortened identifiers, so users can paste one back.

        Returns:
            The matching document identifier, or None when nothing matches.

        Raises:
            AmbiguousDocumentIdError: If the prefix matches several documents.
        """
        prefix = id_or_prefix.strip()
        if not prefix:
            return None
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT document_id FROM documents WHERE substr(document_id, 1, ?) = ? ORDER BY document_id",
                (len(prefix), prefix),
            ).fetchall()
        matches = [row["document_id"] for row in rows]
        if len(matches) > 1:
            raise AmbiguousDocumentIdError(prefix, matches)
        return matches[0] if matches else None
