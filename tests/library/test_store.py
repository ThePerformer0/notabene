"""Tests for the SQLite document library, on real database files."""

from pathlib import Path
import sqlite3

import pytest

from notabene.library import (
    SCHEMA_VERSION,
    AmbiguousDocumentIdError,
    Library,
    LibraryAccessError,
)


@pytest.fixture
def library(tmp_path: Path) -> Library:
    return Library(tmp_path / "nested" / "library.db")


def _save_pdf(library: Library, document_id: str = "pdf-doc-1", pages: list[str] | None = None, **overrides: object) -> None:
    fields: dict[str, object] = {
        "document_id": document_id,
        "source_type": "pdf",
        "source": "paper.pdf",
        "title": "A Paper",
        "author": "Someone",
        "texts": pages if pages is not None else ["Page one.", "Page two.", "Page three."],
        "paginated": True,
        "chunk_count": 4,
    }
    fields.update(overrides)
    library.save_document(**fields)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Schema and persistence
# ---------------------------------------------------------------------------


def test_creates_database_with_versioned_schema(tmp_path: Path) -> None:
    path = tmp_path / "deep" / "dir" / "library.db"

    Library(path)

    assert path.is_file()
    with sqlite3.connect(path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert {"documents", "document_pages"} <= tables


def test_documents_persist_across_instances(tmp_path: Path) -> None:
    path = tmp_path / "library.db"
    _save_pdf(Library(path))

    reopened = Library(path)

    assert reopened.has_document("pdf-doc-1")
    assert reopened.get_full_text("pdf-doc-1") == "Page one.\n\nPage two.\n\nPage three."


def test_refuses_database_from_a_newer_version(tmp_path: Path) -> None:
    path = tmp_path / "library.db"
    with sqlite3.connect(path) as conn:
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")

    with pytest.raises(LibraryAccessError, match="newer"):
        Library(path)


def test_opens_a_database_left_with_tables_but_no_version(tmp_path: Path) -> None:
    """State after a crash between table creation and version stamp in a naive implementation."""
    path = tmp_path / "library.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE documents (document_id TEXT PRIMARY KEY, source_type TEXT NOT NULL, "
                     "source TEXT NOT NULL, title TEXT, author TEXT, page_count INTEGER, "
                     "char_count INTEGER NOT NULL, chunk_count INTEGER NOT NULL, added_at TEXT NOT NULL)")

    library = Library(path)

    _save_pdf(library)
    assert library.has_document("pdf-doc-1")
    with sqlite3.connect(path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def test_concurrent_first_opens_all_succeed(tmp_path: Path) -> None:
    """The web app and the CLI may create the same new library at the same moment."""
    from concurrent.futures import ThreadPoolExecutor

    path = tmp_path / "library.db"
    with ThreadPoolExecutor(max_workers=8) as pool:
        libraries = list(pool.map(lambda _: Library(path), range(16)))

    _save_pdf(libraries[0])
    assert all(lib.has_document("pdf-doc-1") for lib in libraries)


def test_unwritable_location_raises_library_error(tmp_path: Path) -> None:
    blocker = tmp_path / "a_file"
    blocker.write_text("not a directory")

    with pytest.raises(LibraryAccessError):
        Library(blocker / "library.db")


# ---------------------------------------------------------------------------
# save / get
# ---------------------------------------------------------------------------


def test_save_and_get_pdf_document(library: Library) -> None:
    _save_pdf(library)

    doc = library.get_document("pdf-doc-1")

    assert doc is not None
    assert (doc.source_type, doc.source, doc.title, doc.author) == ("pdf", "paper.pdf", "A Paper", "Someone")
    assert doc.page_count == 3
    assert doc.is_paginated
    assert doc.char_count == len("Page one.\n\nPage two.\n\nPage three.")
    assert doc.chunk_count == 4
    assert doc.added_at.tzinfo is not None
    assert library.get_texts("pdf-doc-1") == ["Page one.", "Page two.", "Page three."]


def test_save_web_document_without_pages(library: Library) -> None:
    library.save_document(
        document_id="web-doc",
        source_type="web",
        source="https://example.com",
        title=None,
        author=None,
        texts=["The whole article."],
        paginated=False,
        chunk_count=1,
    )

    doc = library.get_document("web-doc")
    assert doc is not None
    assert doc.page_count is None and not doc.is_paginated
    assert doc.title is None and doc.author is None
    assert library.get_full_text("web-doc") == "The whole article."


def test_empty_pages_are_kept_so_page_numbers_stay_right(library: Library) -> None:
    _save_pdf(library, pages=["Cover", "", "Body"])

    assert library.get_texts("pdf-doc-1") == ["Cover", "", "Body"]
    assert library.get_document("pdf-doc-1").page_count == 3  # type: ignore[union-attr]


@pytest.mark.parametrize("texts", [[], ["one", "two"]])
def test_unpaginated_document_needs_exactly_one_text(library: Library, texts: list[str]) -> None:
    with pytest.raises(ValueError):
        library.save_document(
            document_id="web-doc",
            source_type="web",
            source="https://example.com",
            title=None,
            author=None,
            texts=texts,
            paginated=False,
            chunk_count=0,
        )
    assert not library.has_document("web-doc")


def test_resave_replaces_metadata_and_pages_but_keeps_added_at(library: Library) -> None:
    _save_pdf(library, pages=["old 1", "old 2", "old 3"])
    first_added = library.get_document("pdf-doc-1").added_at  # type: ignore[union-attr]

    _save_pdf(library, pages=["new 1"], title="New Title", chunk_count=1)

    doc = library.get_document("pdf-doc-1")
    assert doc is not None
    assert doc.title == "New Title" and doc.page_count == 1 and doc.chunk_count == 1
    assert doc.added_at == first_added
    assert library.get_texts("pdf-doc-1") == ["new 1"]  # stale pages 2 and 3 are gone
    assert len(library.list_documents()) == 1


def test_failed_save_leaves_nothing_behind(library: Library) -> None:
    """The document row and its pages are written in one transaction."""
    # Make SQLite reject page 2, i.e. after the document row was inserted.
    with sqlite3.connect(library.path) as conn:
        conn.execute(
            "CREATE TRIGGER reject_page_two BEFORE INSERT ON document_pages "
            "WHEN NEW.page_number = 2 BEGIN SELECT RAISE(ABORT, 'simulated failure'); END"
        )

    with pytest.raises(LibraryAccessError):
        _save_pdf(library, pages=["fine", "rejected"])

    assert not library.has_document("pdf-doc-1")
    assert library.get_texts("pdf-doc-1") == []
    assert library.list_documents() == []


def test_invalid_source_type_is_rejected_by_schema(library: Library) -> None:
    with pytest.raises(LibraryAccessError):
        _save_pdf(library, source_type="video")


def test_unknown_document_reads(library: Library) -> None:
    assert library.has_document("missing") is False
    assert library.get_document("missing") is None
    assert library.get_texts("missing") == []
    assert library.get_full_text("missing") is None


# ---------------------------------------------------------------------------
# list / update / delete
# ---------------------------------------------------------------------------


def test_list_documents_most_recent_first(library: Library, monkeypatch: pytest.MonkeyPatch) -> None:
    import notabene.library.store as store_mod
    from datetime import datetime, timezone

    times = iter([datetime(2026, 1, 1, tzinfo=timezone.utc), datetime(2026, 6, 1, tzinfo=timezone.utc)])

    class FakeDatetime(datetime):
        @classmethod
        def now(cls, tz: object = None) -> datetime:  # type: ignore[override]
            return next(times)

    monkeypatch.setattr(store_mod, "datetime", FakeDatetime)
    _save_pdf(library, "older")
    _save_pdf(library, "newer")

    assert [d.document_id for d in library.list_documents()] == ["newer", "older"]


def test_set_chunk_count(library: Library) -> None:
    _save_pdf(library)

    library.set_chunk_count("pdf-doc-1", 42)

    assert library.get_document("pdf-doc-1").chunk_count == 42  # type: ignore[union-attr]


def test_delete_document_removes_document_and_pages(library: Library) -> None:
    _save_pdf(library, "to-delete")
    _save_pdf(library, "to-keep")

    assert library.delete_document("to-delete") is True

    assert not library.has_document("to-delete")
    assert library.get_texts("to-delete") == []
    with sqlite3.connect(library.path) as conn:
        orphan_pages = conn.execute(
            "SELECT COUNT(*) FROM document_pages WHERE document_id = 'to-delete'"
        ).fetchone()[0]
    assert orphan_pages == 0
    assert library.get_texts("to-keep") == ["Page one.", "Page two.", "Page three."]


def test_delete_unknown_document_returns_false(library: Library) -> None:
    assert library.delete_document("missing") is False


# ---------------------------------------------------------------------------
# resolve_document_id
# ---------------------------------------------------------------------------


def test_resolve_full_id_and_unique_prefix(library: Library) -> None:
    _save_pdf(library, "abcdef123456")
    _save_pdf(library, "abx999")

    assert library.resolve_document_id("abcdef123456") == "abcdef123456"
    assert library.resolve_document_id("abcd") == "abcdef123456"
    assert library.resolve_document_id("  abcd  ") == "abcdef123456"


def test_resolve_ambiguous_prefix_raises(library: Library) -> None:
    _save_pdf(library, "abc111")
    _save_pdf(library, "abc222")

    with pytest.raises(AmbiguousDocumentIdError) as err:
        library.resolve_document_id("abc")
    assert err.value.matches == ["abc111", "abc222"]


@pytest.mark.parametrize("query", ["zzz", "", "   ", "abc1111"])
def test_resolve_without_match_returns_none(library: Library, query: str) -> None:
    _save_pdf(library, "abc111")

    assert library.resolve_document_id(query) is None


def test_resolve_treats_like_wildcards_literally(library: Library) -> None:
    _save_pdf(library, "abc111")

    assert library.resolve_document_id("a%") is None
    assert library.resolve_document_id("a_c") is None
