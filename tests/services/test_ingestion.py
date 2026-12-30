"""Unit tests for the shared ingestion service (no real model, store or network)."""

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from notabene.ingestion.exceptions import PDFEncryptedError, WebFetchError
from notabene.ingestion.pdf import ExtractedPDF, PDFPage
from notabene.ingestion.web import ExtractedWebPage
from notabene.library import Library, LibraryAccessError
from notabene.processing.chunking import TextChunk
from notabene.processing.embeddings import EmbeddedChunk
from notabene.services import (
    IngestionProgress,
    IngestionStep,
    ingest_pdf,
    ingest_web,
)
from notabene.storage.chroma_store import DocumentMetadata

MODULE = "notabene.services.ingestion"


_PAGE_TEXTS = ["Transformers rely", "on attention."]
_FULL_TEXT = "\n\n".join(_PAGE_TEXTS)  # page 1 = [0, 19), page 2 starts at offset 19


def _make_pdf(path: Path, title: str | None = "Attention Is All You Need", author: str | None = "Vaswani") -> ExtractedPDF:
    return ExtractedPDF(
        source_path=path,
        title=title,
        author=author,
        page_count=len(_PAGE_TEXTS),
        pages=[PDFPage(number=i, text=t, char_count=len(t)) for i, t in enumerate(_PAGE_TEXTS, start=1)],
        full_text=_FULL_TEXT,
        file_hash="pdfhash1234567890",
        extracted_at=datetime.now(timezone.utc),
    )


def _make_web(**overrides: object) -> ExtractedWebPage:
    fields: dict[str, object] = {
        "url": "https://example.com/article",
        "title": "A Web Article",
        "author": "Jane Doe",
        "site_name": None,
        "publish_date": None,
        "text": "Retrieval augmented generation grounds answers.",
        "content_hash": "webhash1234567890",
        "extracted_at": datetime.now(timezone.utc),
    }
    fields.update(overrides)
    return ExtractedWebPage(**fields)  # type: ignore[arg-type]


_CHUNK = TextChunk(index=0, text="chunk text", start_offset=0, end_offset=10, char_count=10)
_EMBEDDED = EmbeddedChunk(chunk=_CHUNK, embedding=[0.1] * 4, model_name="test", embedding_dim=4)


@pytest.fixture
def pdf_file(tmp_path: Path) -> Path:
    path = tmp_path / "paper.pdf"
    path.write_bytes(b"%PDF-1.4 dummy content")
    return path


@pytest.fixture
def pipeline(monkeypatch: pytest.MonkeyPatch) -> dict[str, MagicMock]:
    """Mock every pipeline dependency of the service and return the mocks by name."""
    mocks = {
        "compute_file_hash": MagicMock(return_value="pdfhash1234567890"),
        "extract_pdf": MagicMock(),
        "extract_web_page": MagicMock(return_value=_make_web()),
        "chunk_text": MagicMock(return_value=[_CHUNK, _CHUNK]),
        "embed_chunks": MagicMock(return_value=[_EMBEDDED, _EMBEDDED]),
        "store_embedded_chunks": MagicMock(return_value=2),
        "delete_document": MagicMock(return_value=2),
        "has_chunks": MagicMock(return_value=False),
    }
    for name, mock in mocks.items():
        monkeypatch.setattr(f"{MODULE}.{name}", mock)
    return mocks


@pytest.fixture
def library(tmp_path: Path) -> Library:
    """A real, empty SQLite library in a temporary directory."""
    return Library(tmp_path / "library.db")


def _record(library: Library, document_id: str, source_type: str = "pdf") -> None:
    library.save_document(
        document_id=document_id,
        source_type=source_type,
        source="previous source",
        title="Previous Title",
        author=None,
        texts=["previous text"],
        paginated=source_type == "pdf",
        chunk_count=1,
    )


def _stored_metadata(pipeline: dict[str, MagicMock]) -> DocumentMetadata:
    return pipeline["store_embedded_chunks"].call_args.args[1]


# ---------------------------------------------------------------------------
# ingest_pdf
# ---------------------------------------------------------------------------


def test_ingest_pdf_runs_full_pipeline_and_returns_result(pdf_file: Path, pipeline: dict[str, MagicMock], library: Library) -> None:
    pipeline["extract_pdf"].return_value = _make_pdf(pdf_file)
    collection = MagicMock()

    result = ingest_pdf(pdf_file, collection, library)

    assert result.already_indexed is False
    assert result.document_id == "pdfhash1234567890"
    assert result.source_type == "pdf"
    assert result.source == str(pdf_file.resolve())
    assert result.title == "Attention Is All You Need"
    assert result.chunk_count == 2
    pipeline["chunk_text"].assert_called_once_with(_FULL_TEXT)
    pipeline["embed_chunks"].assert_called_once()
    embedded, metadata, used_collection = pipeline["store_embedded_chunks"].call_args.args
    assert embedded == [_EMBEDDED, _EMBEDDED]
    assert used_collection is collection
    assert metadata == DocumentMetadata(
        document_id="pdfhash1234567890",
        source_type="pdf",
        source=str(pdf_file.resolve()),
        title="Attention Is All You Need",
        author="Vaswani",
    )


def test_ingest_pdf_already_indexed_skips_extraction(pdf_file: Path, pipeline: dict[str, MagicMock], library: Library) -> None:
    _record(library, "pdfhash1234567890")

    result = ingest_pdf(pdf_file, MagicMock(), library)

    assert result.already_indexed is True
    assert result.chunk_count == 0
    assert result.document_id == "pdfhash1234567890"
    pipeline["extract_pdf"].assert_not_called()
    pipeline["store_embedded_chunks"].assert_not_called()


def test_ingest_pdf_force_skips_index_check(pdf_file: Path, pipeline: dict[str, MagicMock], library: Library) -> None:
    _record(library, "pdfhash1234567890")
    pipeline["extract_pdf"].return_value = _make_pdf(pdf_file)

    result = ingest_pdf(pdf_file, MagicMock(), library, force=True)

    assert result.already_indexed is False
    pipeline["compute_file_hash"].assert_not_called()
    pipeline["store_embedded_chunks"].assert_called_once()
    # The recorded document is replaced by the re-imported one.
    recorded = library.get_document("pdfhash1234567890")
    assert recorded is not None and recorded.title == "Attention Is All You Need"
    assert library.get_full_text("pdfhash1234567890") == _FULL_TEXT


def test_ingest_pdf_custom_source_is_stored(pdf_file: Path, pipeline: dict[str, MagicMock], library: Library) -> None:
    pipeline["extract_pdf"].return_value = _make_pdf(pdf_file)

    result = ingest_pdf(pdf_file, MagicMock(), library, source="paper.pdf")

    assert result.source == "paper.pdf"
    assert _stored_metadata(pipeline).source == "paper.pdf"


def test_ingest_pdf_defaults_fill_missing_metadata(pdf_file: Path, pipeline: dict[str, MagicMock], library: Library) -> None:
    pipeline["extract_pdf"].return_value = _make_pdf(pdf_file, title=None, author=None)

    result = ingest_pdf(pdf_file, MagicMock(), library, default_title="Fallback Title", default_author="Fallback Author")

    assert result.title == "Fallback Title"
    assert _stored_metadata(pipeline).author == "Fallback Author"


def test_ingest_pdf_metadata_wins_over_defaults(pdf_file: Path, pipeline: dict[str, MagicMock], library: Library) -> None:
    pipeline["extract_pdf"].return_value = _make_pdf(pdf_file)

    result = ingest_pdf(pdf_file, MagicMock(), library, default_title="Fallback Title", default_author="Fallback Author")

    assert result.title == "Attention Is All You Need"
    assert _stored_metadata(pipeline).author == "Vaswani"


def test_ingest_pdf_reports_progress_in_order(pdf_file: Path, pipeline: dict[str, MagicMock], library: Library) -> None:
    pipeline["extract_pdf"].return_value = _make_pdf(pdf_file)
    events: list[IngestionProgress] = []

    ingest_pdf(pdf_file, MagicMock(), library, on_progress=events.append)

    assert [e.step for e in events] == [
        IngestionStep.CHECKING_INDEX,
        IngestionStep.EXTRACTING,
        IngestionStep.CHUNKING,
        IngestionStep.EMBEDDING,
        IngestionStep.STORING,
    ]
    text_length = len(_FULL_TEXT)
    assert events[2].char_count == text_length
    assert events[3].chunk_count == 2


def test_ingest_pdf_propagates_extraction_errors(pdf_file: Path, pipeline: dict[str, MagicMock], library: Library) -> None:
    pipeline["extract_pdf"].side_effect = PDFEncryptedError(pdf_file)

    with pytest.raises(PDFEncryptedError):
        ingest_pdf(pdf_file, MagicMock(), library)

    pipeline["store_embedded_chunks"].assert_not_called()


# ---------------------------------------------------------------------------
# ingest_web
# ---------------------------------------------------------------------------


def test_ingest_web_runs_full_pipeline_and_returns_result(pipeline: dict[str, MagicMock], library: Library) -> None:
    result = ingest_web("https://example.com/article", MagicMock(), library)

    assert result.already_indexed is False
    assert result.document_id == "webhash1234567890"
    assert result.source_type == "web"
    assert result.source == "https://example.com/article"
    assert result.title == "A Web Article"
    assert result.chunk_count == 2
    pipeline["chunk_text"].assert_called_once_with("Retrieval augmented generation grounds answers.")
    assert _stored_metadata(pipeline) == DocumentMetadata(
        document_id="webhash1234567890",
        source_type="web",
        source="https://example.com/article",
        title="A Web Article",
        author="Jane Doe",
    )


def test_ingest_web_already_indexed_skips_processing(pipeline: dict[str, MagicMock], library: Library) -> None:
    _record(library, "webhash1234567890", source_type="web")

    result = ingest_web("https://example.com/article", MagicMock(), library)

    assert result.already_indexed is True
    assert result.chunk_count == 0
    pipeline["chunk_text"].assert_not_called()
    pipeline["store_embedded_chunks"].assert_not_called()


def test_ingest_web_force_skips_index_check(pipeline: dict[str, MagicMock], library: Library) -> None:
    _record(library, "webhash1234567890", source_type="web")
    events: list[IngestionProgress] = []

    result = ingest_web("https://example.com/article", MagicMock(), library, force=True, on_progress=events.append)

    assert result.already_indexed is False
    assert IngestionStep.CHECKING_INDEX not in [e.step for e in events]
    pipeline["store_embedded_chunks"].assert_called_once()
    assert library.get_full_text("webhash1234567890") == "Retrieval augmented generation grounds answers."


def test_ingest_web_reports_progress_in_order(pipeline: dict[str, MagicMock], library: Library) -> None:
    events: list[IngestionProgress] = []

    ingest_web("https://example.com/article", MagicMock(), library, on_progress=events.append)

    assert [e.step for e in events] == [
        IngestionStep.EXTRACTING,
        IngestionStep.CHECKING_INDEX,
        IngestionStep.CHUNKING,
        IngestionStep.EMBEDDING,
        IngestionStep.STORING,
    ]


def test_ingest_web_propagates_fetch_errors(pipeline: dict[str, MagicMock], library: Library) -> None:
    pipeline["extract_web_page"].side_effect = WebFetchError("https://example.com/article", "timeout")

    with pytest.raises(WebFetchError):
        ingest_web("https://example.com/article", MagicMock(), library)

    pipeline["store_embedded_chunks"].assert_not_called()


# ---------------------------------------------------------------------------
# Page attribution
# ---------------------------------------------------------------------------


def _chunk(index: int, start: int, end: int) -> TextChunk:
    text = _FULL_TEXT[start:end]
    return TextChunk(index=index, text=text, start_offset=start, end_offset=end, char_count=len(text))


def test_ingest_pdf_records_the_pages_of_each_chunk(pdf_file: Path, pipeline: dict[str, MagicMock], library: Library) -> None:
    pipeline["extract_pdf"].return_value = _make_pdf(pdf_file)
    # chunk 0 stays on page 1 (separator included), chunk 1 is on page 2, chunk 2 straddles both.
    pipeline["chunk_text"].return_value = [_chunk(0, 0, 19), _chunk(1, 19, len(_FULL_TEXT)), _chunk(2, 5, 25)]

    ingest_pdf(pdf_file, MagicMock(), library)

    embedded_input = pipeline["embed_chunks"].call_args.args[0]
    assert [(c.page_start, c.page_end) for c in embedded_input] == [(1, 1), (2, 2), (1, 2)]
    assert [c.text for c in embedded_input] == [_FULL_TEXT[0:19], _FULL_TEXT[19:], _FULL_TEXT[5:25]]


def test_ingest_web_leaves_pages_unknown(pipeline: dict[str, MagicMock], library: Library) -> None:
    ingest_web("https://example.com/article", MagicMock(), library)

    embedded_input = pipeline["embed_chunks"].call_args.args[0]
    assert embedded_input == [_CHUNK, _CHUNK]
    assert all(c.page_start is None and c.page_end is None for c in embedded_input)


# ---------------------------------------------------------------------------
# Library recording
# ---------------------------------------------------------------------------


def test_ingest_pdf_records_document_and_pages_in_library(
    pdf_file: Path, pipeline: dict[str, MagicMock], library: Library
) -> None:
    pipeline["extract_pdf"].return_value = _make_pdf(pdf_file)

    ingest_pdf(pdf_file, MagicMock(), library, source="paper.pdf")

    recorded = library.get_document("pdfhash1234567890")
    assert recorded is not None
    assert (recorded.source_type, recorded.source, recorded.title, recorded.author) == (
        "pdf",
        "paper.pdf",
        "Attention Is All You Need",
        "Vaswani",
    )
    assert (recorded.page_count, recorded.char_count, recorded.chunk_count) == (2, len(_FULL_TEXT), 2)
    assert library.get_texts("pdfhash1234567890") == _PAGE_TEXTS
    # The library text is exactly the text that was chunked.
    assert library.get_full_text("pdfhash1234567890") == pipeline["chunk_text"].call_args.args[0]


def test_ingest_web_records_unpaginated_document(pipeline: dict[str, MagicMock], library: Library) -> None:
    ingest_web("https://example.com/article", MagicMock(), library)

    recorded = library.get_document("webhash1234567890")
    assert recorded is not None
    assert recorded.page_count is None
    assert library.get_texts("webhash1234567890") == ["Retrieval augmented generation grounds answers."]


def _failing_save(*args: object, **kwargs: object) -> None:
    raise LibraryAccessError("library.db", "disk I/O error")


def test_library_failure_removes_chunks_of_new_document(
    pdf_file: Path, pipeline: dict[str, MagicMock], library: Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A document must never be searchable without being recorded."""
    pipeline["extract_pdf"].return_value = _make_pdf(pdf_file)
    monkeypatch.setattr(library, "save_document", _failing_save)
    collection = MagicMock()

    with pytest.raises(LibraryAccessError):
        ingest_pdf(pdf_file, collection, library)

    pipeline["store_embedded_chunks"].assert_called_once()
    pipeline["delete_document"].assert_called_once_with("pdfhash1234567890", collection)
    assert not library.has_document("pdfhash1234567890")


def test_library_failure_on_reimport_keeps_existing_chunks(
    pdf_file: Path, pipeline: dict[str, MagicMock], library: Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same id means same content: the chunks just written still match the recorded document."""
    _record(library, "pdfhash1234567890")
    pipeline["extract_pdf"].return_value = _make_pdf(pdf_file)
    monkeypatch.setattr(library, "save_document", _failing_save)

    with pytest.raises(LibraryAccessError):
        ingest_pdf(pdf_file, MagicMock(), library, force=True)

    pipeline["delete_document"].assert_not_called()
    assert library.has_document("pdfhash1234567890")


def test_failed_cleanup_does_not_hide_the_library_error(
    pipeline: dict[str, MagicMock], library: Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    from notabene.storage.exceptions import StorageError

    monkeypatch.setattr(library, "save_document", _failing_save)
    pipeline["delete_document"].side_effect = StorageError("index unavailable")

    with pytest.raises(LibraryAccessError):
        ingest_web("https://example.com/article", MagicMock(), library)


def test_library_failure_keeps_chunks_of_a_document_indexed_before_the_library(
    pdf_file: Path, pipeline: dict[str, MagicMock], library: Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Those chunks are the only copy of the document's text: never delete them on failure."""
    pipeline["has_chunks"].return_value = True
    pipeline["extract_pdf"].return_value = _make_pdf(pdf_file)
    monkeypatch.setattr(library, "save_document", _failing_save)
    collection = MagicMock()

    with pytest.raises(LibraryAccessError):
        ingest_pdf(pdf_file, collection, library)

    pipeline["has_chunks"].assert_called_once_with("pdfhash1234567890", collection)
    pipeline["delete_document"].assert_not_called()
