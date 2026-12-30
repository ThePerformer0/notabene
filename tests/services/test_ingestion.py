"""Unit tests for the shared ingestion service (no real model, store or network)."""

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from notabene.ingestion.exceptions import PDFEncryptedError, WebFetchError
from notabene.ingestion.pdf import ExtractedPDF
from notabene.ingestion.web import ExtractedWebPage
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


def _make_pdf(path: Path, title: str | None = "Attention Is All You Need", author: str | None = "Vaswani") -> ExtractedPDF:
    return ExtractedPDF(
        source_path=path,
        title=title,
        author=author,
        page_count=1,
        pages=[],
        full_text="Transformers rely on attention.",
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
        "document_exists": MagicMock(return_value=False),
        "extract_pdf": MagicMock(),
        "extract_web_page": MagicMock(return_value=_make_web()),
        "chunk_text": MagicMock(return_value=[_CHUNK, _CHUNK]),
        "embed_chunks": MagicMock(return_value=[_EMBEDDED, _EMBEDDED]),
        "store_embedded_chunks": MagicMock(return_value=2),
    }
    for name, mock in mocks.items():
        monkeypatch.setattr(f"{MODULE}.{name}", mock)
    return mocks


def _stored_metadata(pipeline: dict[str, MagicMock]) -> DocumentMetadata:
    return pipeline["store_embedded_chunks"].call_args.args[1]


# ---------------------------------------------------------------------------
# ingest_pdf
# ---------------------------------------------------------------------------


def test_ingest_pdf_runs_full_pipeline_and_returns_result(pdf_file: Path, pipeline: dict[str, MagicMock]) -> None:
    pipeline["extract_pdf"].return_value = _make_pdf(pdf_file)
    collection = MagicMock()

    result = ingest_pdf(pdf_file, collection)

    assert result.already_indexed is False
    assert result.document_id == "pdfhash1234567890"
    assert result.source_type == "pdf"
    assert result.source == str(pdf_file.resolve())
    assert result.title == "Attention Is All You Need"
    assert result.chunk_count == 2
    pipeline["chunk_text"].assert_called_once_with("Transformers rely on attention.")
    pipeline["embed_chunks"].assert_called_once_with([_CHUNK, _CHUNK])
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


def test_ingest_pdf_already_indexed_skips_extraction(pdf_file: Path, pipeline: dict[str, MagicMock]) -> None:
    pipeline["document_exists"].return_value = True

    result = ingest_pdf(pdf_file, MagicMock())

    assert result.already_indexed is True
    assert result.chunk_count == 0
    assert result.document_id == "pdfhash1234567890"
    pipeline["extract_pdf"].assert_not_called()
    pipeline["store_embedded_chunks"].assert_not_called()


def test_ingest_pdf_force_skips_index_check(pdf_file: Path, pipeline: dict[str, MagicMock]) -> None:
    pipeline["document_exists"].return_value = True
    pipeline["extract_pdf"].return_value = _make_pdf(pdf_file)

    result = ingest_pdf(pdf_file, MagicMock(), force=True)

    assert result.already_indexed is False
    pipeline["compute_file_hash"].assert_not_called()
    pipeline["document_exists"].assert_not_called()
    pipeline["store_embedded_chunks"].assert_called_once()


def test_ingest_pdf_custom_source_is_stored(pdf_file: Path, pipeline: dict[str, MagicMock]) -> None:
    pipeline["extract_pdf"].return_value = _make_pdf(pdf_file)

    result = ingest_pdf(pdf_file, MagicMock(), source="paper.pdf")

    assert result.source == "paper.pdf"
    assert _stored_metadata(pipeline).source == "paper.pdf"


def test_ingest_pdf_defaults_fill_missing_metadata(pdf_file: Path, pipeline: dict[str, MagicMock]) -> None:
    pipeline["extract_pdf"].return_value = _make_pdf(pdf_file, title=None, author=None)

    result = ingest_pdf(pdf_file, MagicMock(), default_title="Fallback Title", default_author="Fallback Author")

    assert result.title == "Fallback Title"
    assert _stored_metadata(pipeline).author == "Fallback Author"


def test_ingest_pdf_metadata_wins_over_defaults(pdf_file: Path, pipeline: dict[str, MagicMock]) -> None:
    pipeline["extract_pdf"].return_value = _make_pdf(pdf_file)

    result = ingest_pdf(pdf_file, MagicMock(), default_title="Fallback Title", default_author="Fallback Author")

    assert result.title == "Attention Is All You Need"
    assert _stored_metadata(pipeline).author == "Vaswani"


def test_ingest_pdf_reports_progress_in_order(pdf_file: Path, pipeline: dict[str, MagicMock]) -> None:
    pipeline["extract_pdf"].return_value = _make_pdf(pdf_file)
    events: list[IngestionProgress] = []

    ingest_pdf(pdf_file, MagicMock(), on_progress=events.append)

    assert [e.step for e in events] == [
        IngestionStep.CHECKING_INDEX,
        IngestionStep.EXTRACTING,
        IngestionStep.CHUNKING,
        IngestionStep.EMBEDDING,
        IngestionStep.STORING,
    ]
    text_length = len("Transformers rely on attention.")
    assert events[2].char_count == text_length
    assert events[3].chunk_count == 2


def test_ingest_pdf_propagates_extraction_errors(pdf_file: Path, pipeline: dict[str, MagicMock]) -> None:
    pipeline["extract_pdf"].side_effect = PDFEncryptedError(pdf_file)

    with pytest.raises(PDFEncryptedError):
        ingest_pdf(pdf_file, MagicMock())

    pipeline["store_embedded_chunks"].assert_not_called()


# ---------------------------------------------------------------------------
# ingest_web
# ---------------------------------------------------------------------------


def test_ingest_web_runs_full_pipeline_and_returns_result(pipeline: dict[str, MagicMock]) -> None:
    result = ingest_web("https://example.com/article", MagicMock())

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


def test_ingest_web_already_indexed_skips_processing(pipeline: dict[str, MagicMock]) -> None:
    pipeline["document_exists"].return_value = True

    result = ingest_web("https://example.com/article", MagicMock())

    assert result.already_indexed is True
    assert result.chunk_count == 0
    pipeline["chunk_text"].assert_not_called()
    pipeline["store_embedded_chunks"].assert_not_called()


def test_ingest_web_force_skips_index_check(pipeline: dict[str, MagicMock]) -> None:
    pipeline["document_exists"].return_value = True

    result = ingest_web("https://example.com/article", MagicMock(), force=True)

    assert result.already_indexed is False
    pipeline["document_exists"].assert_not_called()
    pipeline["store_embedded_chunks"].assert_called_once()


def test_ingest_web_reports_progress_in_order(pipeline: dict[str, MagicMock]) -> None:
    events: list[IngestionProgress] = []

    ingest_web("https://example.com/article", MagicMock(), on_progress=events.append)

    assert [e.step for e in events] == [
        IngestionStep.EXTRACTING,
        IngestionStep.CHECKING_INDEX,
        IngestionStep.CHUNKING,
        IngestionStep.EMBEDDING,
        IngestionStep.STORING,
    ]


def test_ingest_web_propagates_fetch_errors(pipeline: dict[str, MagicMock]) -> None:
    pipeline["extract_web_page"].side_effect = WebFetchError("https://example.com/article", "timeout")

    with pytest.raises(WebFetchError):
        ingest_web("https://example.com/article", MagicMock())

    pipeline["document_exists"].assert_not_called()
