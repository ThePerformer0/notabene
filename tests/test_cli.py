"""Unit tests for the notabene.cli Typer command-line interface."""

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from notabene.processing.quote_matching import QuoteStatus
from notabene.cli import app
from notabene.generation import (
    APIAuthenticationError,
    APIRateLimitError,
    APIRequestError,
    CheckedQuote,
    Citation,
    OllamaBackend,
    RAGAnswer,
    StructuredSummary,
)
from notabene.ingestion.exceptions import (
    InvalidURLError,
    PDFEncryptedError,
)
from notabene.ingestion.pdf import ExtractedPDF, PDFPage
from notabene.processing.chunking import TextChunk
from notabene.processing.embeddings import EmbeddedChunk
from notabene.library import Library, LibraryAccessError
from notabene.services import IngestionResult
from notabene.storage.chroma_store import SearchResult

runner = CliRunner()


@pytest.fixture(autouse=True)
def mock_chroma_collection(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Mock the persistent ChromaDB collection to avoid disk/network I/O in CLI unit tests."""
    mock_coll = MagicMock()
    mock_coll.name = "mock_collection"
    monkeypatch.setattr("notabene.cli._get_collection", lambda: mock_coll)
    return mock_coll


@pytest.fixture(autouse=True)
def cli_library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Library:
    """A real, empty SQLite library in a temporary directory, used by the CLI under test."""
    library = Library(tmp_path / "library.db")
    monkeypatch.setattr("notabene.cli._get_library", lambda: library)
    return library


def _record(library: Library, document_id: str, title: str | None = "Recorded Paper", texts: list[str] | None = None) -> None:
    library.save_document(
        document_id=document_id,
        source_type="pdf",
        source="/data/recorded.pdf",
        title=title,
        author=None,
        texts=texts or ["first page", "second page"],
        paginated=True,
        chunk_count=8,
    )


def test_add_pdf_missing_file_shows_error_and_exits_nonzero(tmp_path: Path) -> None:
    """Verify that attempting to ingest a nonexistent PDF file exits with code 1 and error message."""
    missing_file = tmp_path / "nonexistent.pdf"
    result = runner.invoke(app, ["add", "pdf", str(missing_file)])

    assert result.exit_code != 0
    assert "n'existe pas" in result.output


def test_add_pdf_already_indexed_skips_processing_without_force(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_library: Library
) -> None:
    """Verify that an already-indexed PDF skips chunking and embedding if --force is omitted."""
    pdf_file = tmp_path / "sample.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 dummy content")

    _record(cli_library, "abc123hashvalue")
    mock_hash = MagicMock(return_value="abc123hashvalue")
    mock_extract = MagicMock()
    mock_chunk = MagicMock()
    mock_embed = MagicMock()

    monkeypatch.setattr("notabene.services.ingestion.compute_file_hash", mock_hash)
    monkeypatch.setattr("notabene.services.ingestion.extract_pdf", mock_extract)
    monkeypatch.setattr("notabene.services.ingestion.chunk_text", mock_chunk)
    monkeypatch.setattr("notabene.services.ingestion.embed_chunks", mock_embed)

    result = runner.invoke(app, ["add", "pdf", str(pdf_file)])

    assert result.exit_code == 0
    assert "Document déjà indexé" in result.output
    mock_hash.assert_called_once()
    mock_extract.assert_not_called()
    mock_chunk.assert_not_called()
    mock_embed.assert_not_called()


def test_add_pdf_already_indexed_does_not_call_extract_pdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_library: Library
) -> None:
    """Verify that a fast hash-only check avoids calling extract_pdf entirely when already indexed."""
    pdf_file = tmp_path / "sample.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 dummy content")

    _record(cli_library, "quickhash123")
    mock_hash = MagicMock(return_value="quickhash123")
    mock_extract = MagicMock()

    monkeypatch.setattr("notabene.services.ingestion.compute_file_hash", mock_hash)
    monkeypatch.setattr("notabene.services.ingestion.extract_pdf", mock_extract)

    result = runner.invoke(app, ["add", "pdf", str(pdf_file)])

    assert result.exit_code == 0
    assert "Document déjà indexé" in result.output
    mock_hash.assert_called_once()
    mock_extract.assert_not_called()


def test_add_pdf_force_flag_reindexes_even_if_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_library: Library
) -> None:
    """Verify that supplying --force executes the full pipeline even when the document is recorded."""
    _record(cli_library, "abc123hashvalue", title="Old Title")
    pdf_file = tmp_path / "sample.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 dummy content")

    fake_extracted = ExtractedPDF(
        source_path=pdf_file,
        title="Sample Paper",
        author="Author A",
        page_count=1,
        pages=[PDFPage(number=1, text="Sample text", char_count=11)],
        full_text="Sample text",
        file_hash="abc123hashvalue",
        extracted_at=datetime.now(timezone.utc),
    )
    fake_chunk = TextChunk(index=0, text="Sample text", start_offset=0, end_offset=11, char_count=11)
    fake_embedded = EmbeddedChunk(
        chunk=fake_chunk, embedding=[0.1] * 8, model_name="test-model", embedding_dim=8
    )

    mock_hash = MagicMock()
    mock_extract = MagicMock(return_value=fake_extracted)
    mock_chunk = MagicMock(return_value=[fake_chunk])
    mock_embed = MagicMock(return_value=[fake_embedded])
    mock_store = MagicMock(return_value=1)

    monkeypatch.setattr("notabene.services.ingestion.compute_file_hash", mock_hash)
    monkeypatch.setattr("notabene.services.ingestion.extract_pdf", mock_extract)
    monkeypatch.setattr("notabene.services.ingestion.chunk_text", mock_chunk)
    monkeypatch.setattr("notabene.services.ingestion.embed_chunks", mock_embed)
    monkeypatch.setattr("notabene.services.ingestion.store_embedded_chunks", mock_store)

    result = runner.invoke(app, ["add", "pdf", str(pdf_file), "--force"])

    assert result.exit_code == 0
    assert "indexé avec succès" in result.output
    mock_hash.assert_not_called()
    mock_extract.assert_called_once()
    mock_chunk.assert_called_once()
    mock_embed.assert_called_once()
    mock_store.assert_called_once()
    recorded = cli_library.get_document("abc123hashvalue")
    assert recorded is not None and recorded.title == "Sample Paper"


def test_add_pdf_success_full_pipeline_invoked_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_library: Library
) -> None:
    """Verify standard happy-path ingestion of a new PDF document."""
    pdf_file = tmp_path / "paper.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 dummy content")

    fake_extracted = ExtractedPDF(
        source_path=pdf_file,
        title="Attention Is All You Need",
        author="Vaswani et al.",
        page_count=1,
        pages=[PDFPage(number=1, text="Transformers are fast and effective.", char_count=36)],
        full_text="Transformers are fast and effective.",
        file_hash="hash987654321",
        extracted_at=datetime.now(timezone.utc),
    )
    fake_chunk = TextChunk(index=0, text="Transformers are fast and effective.", start_offset=0, end_offset=36, char_count=36)
    fake_embedded = EmbeddedChunk(chunk=fake_chunk, embedding=[0.2] * 4, model_name="test", embedding_dim=4)

    monkeypatch.setattr("notabene.services.ingestion.compute_file_hash", lambda p: "hash987654321")
    monkeypatch.setattr("notabene.services.ingestion.extract_pdf", lambda p: fake_extracted)
    monkeypatch.setattr("notabene.services.ingestion.chunk_text", lambda t: [fake_chunk])
    monkeypatch.setattr("notabene.services.ingestion.embed_chunks", lambda c: [fake_embedded])
    monkeypatch.setattr("notabene.services.ingestion.store_embedded_chunks", lambda e, m, c: 1)

    result = runner.invoke(app, ["add", "pdf", str(pdf_file)])

    assert result.exit_code == 0
    assert "Attention Is All You Need" in result.output
    assert "1 chunks" in result.output
    assert cli_library.get_full_text("hash987654321") == "Transformers are fast and effective."


def test_add_pdf_encrypted_shows_clear_message_and_exits_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that password-protected PDF raises PDFEncryptedError handled with code 1."""
    pdf_file = tmp_path / "protected.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 encrypted")

    def mock_encrypted_extract(p: Path) -> None:
        raise PDFEncryptedError(str(p))

    monkeypatch.setattr("notabene.services.ingestion.compute_file_hash", lambda p: "somehash")
    monkeypatch.setattr("notabene.services.ingestion.extract_pdf", mock_encrypted_extract)

    result = runner.invoke(app, ["add", "pdf", str(pdf_file)])

    assert result.exit_code != 0
    assert "Erreur :" in result.output
    assert "password" in result.output.lower() or "chiffré" in result.output.lower() or "encrypted" in result.output.lower()


def test_add_web_invalid_url_shows_clear_message(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that invalid URL raises InvalidURLError caught gracefully with code 1."""

    def mock_invalid_web(url: str) -> None:
        raise InvalidURLError(url, "Invalid scheme")

    monkeypatch.setattr("notabene.services.ingestion.extract_web_page", mock_invalid_web)

    result = runner.invoke(app, ["add", "web", "ftp://invalid-url.com"])

    assert result.exit_code != 0
    assert "Erreur :" in result.output


def _web_result(*, already_indexed: bool) -> IngestionResult:
    return IngestionResult(
        document_id="webhash1234567890",
        source_type="web",
        source="https://example.com/article",
        title="A Web Article",
        chunk_count=0 if already_indexed else 4,
        already_indexed=already_indexed,
    )


@pytest.mark.parametrize(("args", "expected_force"), [([], False), (["--force"], True)])
def test_add_web_passes_force_flag_to_service(
    monkeypatch: pytest.MonkeyPatch, args: list[str], expected_force: bool
) -> None:
    """Verify that --force is forwarded to the ingestion service, and omitted means False."""
    mock_ingest = MagicMock(return_value=_web_result(already_indexed=False))
    monkeypatch.setattr("notabene.cli.ingest_web", mock_ingest)

    result = runner.invoke(app, ["add", "web", "https://example.com/article", *args])

    assert result.exit_code == 0
    assert mock_ingest.call_args.args[0] == "https://example.com/article"
    assert mock_ingest.call_args.kwargs["force"] is expected_force


def test_add_web_success_shows_title_and_chunk_count(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify the success message of a newly indexed web page."""
    monkeypatch.setattr("notabene.cli.ingest_web", MagicMock(return_value=_web_result(already_indexed=False)))

    result = runner.invoke(app, ["add", "web", "https://example.com/article"])

    assert result.exit_code == 0
    assert "A Web Article" in result.output
    assert "4 chunks" in result.output


def test_add_web_already_indexed_shows_notice(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify the already-indexed notice for a web page."""
    monkeypatch.setattr("notabene.cli.ingest_web", MagicMock(return_value=_web_result(already_indexed=True)))

    result = runner.invoke(app, ["add", "web", "https://example.com/article"])

    assert result.exit_code == 0
    assert "déjà indexé" in result.output
    assert "--force" in result.output


def test_search_displays_results_table(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that search displays a formatted table with scores and document titles."""
    fake_results = [
        SearchResult(
            document_id="doc-123456789012",
            source="paper.pdf",
            source_type="pdf",
            title="Dense Retrieval Overview",
            author="Researcher",
            chunk_index=2,
            text="Passage retrieval maps queries to continuous vectors.",
            score=0.8876,
            distance=0.1124,
            page_start=5,
            page_end=5,
        )
    ]

    monkeypatch.setattr("notabene.cli.embed_query", lambda q: [0.1] * 4)
    monkeypatch.setattr("notabene.cli.chroma_search", lambda q, collection, top_k, source_type: fake_results)

    result = runner.invoke(app, ["search", "How does dense retrieval work?"])

    assert result.exit_code == 0
    assert "Dense Retrieval Overview" in result.output
    assert "0.89" in result.output
    assert "PDF" in result.output
    assert "p. 5" in result.output


def test_search_no_results_shows_clear_message(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that an empty search result set displays an informative message."""
    monkeypatch.setattr("notabene.cli.embed_query", lambda q: [0.1] * 4)
    monkeypatch.setattr("notabene.cli.chroma_search", lambda q, collection, top_k, source_type: [])

    result = runner.invoke(app, ["search", "Unmatched query topic"])

    assert result.exit_code == 0
    assert "Aucun résultat trouvé" in result.output


def test_search_truncates_long_text_without_cutting_words(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that excerpt truncation cleanly cuts at word boundaries rather than slicing mid-word."""
    long_text = (
        "Supercalifragilisticexpialidocious sentence demonstrating academic text segmentation "
        "and proper clean truncation behavior without cutting words in the middle of characters."
    )
    fake_results = [
        SearchResult(
            document_id="doc-trunc",
            source="https://blog.org/article",
            source_type="web",
            title="Truncation Test",
            author=None,
            chunk_index=0,
            text=long_text,
            score=0.92,
            distance=0.08,
        )
    ]

    monkeypatch.setattr("notabene.cli.embed_query", lambda q: [0.1] * 4)
    monkeypatch.setattr("notabene.cli.chroma_search", lambda q, collection, top_k, source_type: fake_results)

    result = runner.invoke(app, ["search", "testing truncation"])

    assert result.exit_code == 0
    assert "..." in result.output
    assert not result.output.endswith("charact...")


def test_remove_document_accepts_the_shortened_id_shown_by_list(
    monkeypatch: pytest.MonkeyPatch, cli_library: Library, mock_chroma_collection: MagicMock
) -> None:
    """`notab list` shows 'doc123456789...': pasting it back must remove the right document."""
    _record(cli_library, "doc1234567890123456", title="Neural Information Retrieval")
    _record(cli_library, "other-document-id")
    mock_delete_chunks = MagicMock(return_value=5)
    monkeypatch.setattr("notabene.services.documents.delete_document", mock_delete_chunks)

    result = runner.invoke(app, ["remove", "doc123456789..."])

    assert result.exit_code == 0
    assert "Neural Information Retrieval" in result.output
    assert "5 chunk(s)" in result.output
    mock_delete_chunks.assert_called_once_with("doc1234567890123456", mock_chroma_collection)
    assert not cli_library.has_document("doc1234567890123456")
    assert cli_library.has_document("other-document-id")


def test_remove_document_ambiguous_prefix_is_refused(monkeypatch: pytest.MonkeyPatch, cli_library: Library) -> None:
    _record(cli_library, "abcdef123456aaaa")
    _record(cli_library, "abcdef123456bbbb")
    mock_delete_chunks = MagicMock(return_value=0)
    monkeypatch.setattr("notabene.services.documents.delete_document", mock_delete_chunks)

    result = runner.invoke(app, ["remove", "abcdef123456..."])

    assert result.exit_code != 0
    assert "Erreur" in result.output
    mock_delete_chunks.assert_not_called()
    assert cli_library.has_document("abcdef123456aaaa") and cli_library.has_document("abcdef123456bbbb")


@pytest.mark.parametrize("typed", ["a", "abcdef12345"])
def test_remove_document_refuses_prefixes_shorter_than_the_listed_id(
    monkeypatch: pytest.MonkeyPatch, cli_library: Library, typed: str
) -> None:
    """A typo or a partial id must not silently delete whichever document it happens to match."""
    _record(cli_library, "abcdef1234567890")
    mock_delete_chunks = MagicMock(return_value=0)
    monkeypatch.setattr("notabene.services.documents.delete_document", mock_delete_chunks)

    result = runner.invoke(app, ["remove", typed])

    assert result.exit_code == 0
    assert "Aucun document trouvé" in result.output
    assert cli_library.has_document("abcdef1234567890")
    assert mock_delete_chunks.call_args.args[0] == typed  # only an exact (legacy) id is tried


def test_remove_document_accepts_a_short_exact_id(monkeypatch: pytest.MonkeyPatch, cli_library: Library) -> None:
    _record(cli_library, "short-id")
    monkeypatch.setattr("notabene.services.documents.delete_document", MagicMock(return_value=2))

    result = runner.invoke(app, ["remove", "short-id"])

    assert result.exit_code == 0
    assert not cli_library.has_document("short-id")


def test_remove_document_only_in_index_is_still_removed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A document indexed before the library existed is removed by its full id."""
    mock_delete_chunks = MagicMock(return_value=3)
    monkeypatch.setattr("notabene.services.documents.delete_document", mock_delete_chunks)

    result = runner.invoke(app, ["remove", "legacy-doc-id"])

    assert result.exit_code == 0
    assert "3 chunk(s)" in result.output
    assert mock_delete_chunks.call_args.args[0] == "legacy-doc-id"


def test_remove_document_not_found_shows_informative_message(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that deleting a nonexistent document ID prints an informative notice."""
    monkeypatch.setattr("notabene.services.documents.delete_document", lambda doc_id, coll: 0)

    result = runner.invoke(app, ["remove", "doc-nonexistent"])

    assert result.exit_code == 0
    assert "Aucun document trouvé" in result.output


def test_list_documents_displays_table(cli_library: Library) -> None:
    """Verify that list displays the documents recorded in the library."""
    _record(cli_library, "doc1234567890123456", title="Neural Information Retrieval", texts=["a", "b", "c"])

    result = runner.invoke(app, ["list"])

    assert result.exit_code == 0
    assert "Neural" in result.output and "Retrieval" in result.output  # the title may wrap
    assert "PDF" in result.output
    assert "8" in result.output  # chunks
    assert "3" in result.output  # pages
    assert "doc123456789..." in result.output


def test_list_documents_empty_shows_clear_message() -> None:
    """Verify that list command on empty library displays a friendly notice."""
    result = runner.invoke(app, ["list"])

    assert result.exit_code == 0
    assert "Aucun document indexé" in result.output


def test_reindex_reports_counts(monkeypatch: pytest.MonkeyPatch, cli_library: Library, mock_chroma_collection: MagicMock) -> None:
    from notabene.services import ReindexResult

    mock_reindex = MagicMock(return_value=ReindexResult(document_count=2, chunk_count=40, removed_chunk_count=37))
    monkeypatch.setattr("notabene.cli.reindex_library", mock_reindex)

    result = runner.invoke(app, ["reindex"])

    assert result.exit_code == 0
    assert "2 document(s)" in result.output and "40 chunk(s)" in result.output and "37" in result.output
    assert mock_reindex.call_args.args == (cli_library, mock_chroma_collection)


def test_summarize_pdf_path_calls_extract_then_summarize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that providing an existing PDF file path calls extract_pdf then summarize_document."""
    pdf_file = tmp_path / "paper.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 dummy")

    fake_extracted = ExtractedPDF(
        source_path=pdf_file,
        title="Attention Paper",
        author="Vaswani",
        page_count=1,
        pages=[],
        full_text="Transformers text content.",
        file_hash="hash123",
        extracted_at=datetime.now(timezone.utc),
    )
    fake_summary = StructuredSummary(
        problem="Problème X",
        method="Méthode Y",
        key_result="Résultat Z",
        limitations="Limites W",
        raw_response="Raw",
    )

    mock_backend = MagicMock()
    mock_backend.is_available.return_value = True
    mock_backend.model_name = "llama3.1:8b"

    mock_create_backend = MagicMock(return_value=mock_backend)
    mock_extract = MagicMock(return_value=fake_extracted)
    mock_summarize = MagicMock(return_value=fake_summary)

    monkeypatch.setattr("notabene.cli.create_backend", mock_create_backend)
    monkeypatch.setattr("notabene.cli.extract_pdf", mock_extract)
    monkeypatch.setattr("notabene.cli.summarize_document", mock_summarize)

    result = runner.invoke(app, ["summarize", str(pdf_file)])

    assert result.exit_code == 0
    mock_create_backend.assert_called_once_with(kind="ollama", model=None, api_key=None)
    mock_extract.assert_called_once_with(pdf_file)
    mock_summarize.assert_called_once_with("Transformers text content.", backend=mock_backend)


def test_summarize_document_id_uses_library_full_text(
    monkeypatch: pytest.MonkeyPatch, cli_library: Library
) -> None:
    """A (shortened) document id summarizes the text stored in the library, pages joined as chunked."""
    _record(cli_library, "doc-hash-abcdef123456", title="Stored Paper", texts=["Page one.", "Page two."])
    fake_summary = StructuredSummary(
        problem="Question de recherche",
        method="RAG local",
        key_result="Performance élevée",
        limitations="Mémoire RAM",
        raw_response="Raw",
    )

    mock_backend = MagicMock()
    mock_backend.is_available.return_value = True
    mock_backend.model_name = "llama3.1:8b"

    mock_extract = MagicMock()
    mock_summarize = MagicMock(return_value=fake_summary)

    monkeypatch.setattr("notabene.cli.create_backend", MagicMock(return_value=mock_backend))
    monkeypatch.setattr("notabene.cli.extract_pdf", mock_extract)
    monkeypatch.setattr("notabene.cli.summarize_document", mock_summarize)

    result = runner.invoke(app, ["summarize", "doc-hash-abc"])

    assert result.exit_code == 0
    assert "Stored Paper" in result.output
    mock_extract.assert_not_called()
    mock_summarize.assert_called_once_with("Page one.\n\nPage two.", backend=mock_backend)


def test_summarize_unknown_document_id_shows_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that an unknown document_id prints an error message, exits with code 1, and skips LLM."""
    mock_backend = MagicMock()
    mock_backend.is_available.return_value = True
    mock_summarize = MagicMock()

    monkeypatch.setattr("notabene.cli.create_backend", lambda **kwargs: mock_backend)
    monkeypatch.setattr("notabene.cli.summarize_document", mock_summarize)

    result = runner.invoke(app, ["summarize", "unknown-doc-id"])

    assert result.exit_code != 0
    assert "Aucun document trouvé" in result.output
    mock_summarize.assert_not_called()


def test_summarize_displays_all_four_sections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that summarize displays all four structured summary sections in output."""
    pdf_file = tmp_path / "paper.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 dummy")

    fake_extracted = ExtractedPDF(
        source_path=pdf_file,
        title="Quantum Computing",
        author="Alice",
        page_count=1,
        pages=[],
        full_text="Quantum text",
        file_hash="hash-quantum",
        extracted_at=datetime.now(timezone.utc),
    )
    fake_summary = StructuredSummary(
        problem="Bruit quantique",
        method="Correction d'erreurs de surface",
        key_result="Seuil de tolérance atteint",
        limitations="Scalabilité matérielle",
        raw_response="Raw",
    )

    mock_backend = MagicMock()
    mock_backend.is_available.return_value = True
    mock_backend.model_name = "test-model"

    monkeypatch.setattr("notabene.cli.create_backend", lambda **kwargs: mock_backend)
    monkeypatch.setattr("notabene.cli.extract_pdf", lambda p: fake_extracted)
    monkeypatch.setattr("notabene.cli.summarize_document", lambda t, backend: fake_summary)

    result = runner.invoke(app, ["summarize", str(pdf_file)])

    assert result.exit_code == 0
    assert "Problème" in result.output
    assert "Bruit quantique" in result.output
    assert "Méthode" in result.output
    assert "Correction d'erreurs de surface" in result.output
    assert "Résultat" in result.output
    assert "Seuil de tolérance atteint" in result.output
    assert "Limites" in result.output
    assert "Scalabilité matérielle" in result.output


def test_summarize_ollama_unavailable_shows_clear_message_without_calling_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that an unavailable Ollama server exits immediately without extracting PDF or invoking LLM."""
    pdf_file = tmp_path / "heavy_paper.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 dummy")

    mock_backend = MagicMock()
    mock_backend.is_available.return_value = False
    mock_extract = MagicMock()
    mock_summarize = MagicMock()

    monkeypatch.setattr("notabene.cli.create_backend", lambda **kwargs: mock_backend)
    monkeypatch.setattr("notabene.cli.extract_pdf", mock_extract)
    monkeypatch.setattr("notabene.cli.summarize_document", mock_summarize)

    result = runner.invoke(app, ["summarize", str(pdf_file)])

    assert result.exit_code != 0
    assert "Ollama n'est pas accessible" in result.output
    mock_extract.assert_not_called()
    mock_summarize.assert_not_called()


def test_summarize_with_api_backend_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify summarize works with --backend api and --api-key flags."""
    pdf_file = tmp_path / "paper.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 dummy")

    fake_extracted = ExtractedPDF(
        source_path=pdf_file,
        title="API Test Paper",
        author="Bob",
        page_count=1,
        pages=[],
        full_text="API text content",
        file_hash="hash-api",
        extracted_at=datetime.now(timezone.utc),
    )
    fake_summary = StructuredSummary(
        problem="P",
        method="M",
        key_result="R",
        limitations="L",
        raw_response="Raw",
    )

    mock_backend = MagicMock()
    mock_backend.is_available.return_value = True
    mock_backend.model_name = "gpt-4o"

    mock_create_backend = MagicMock(return_value=mock_backend)
    mock_summarize = MagicMock(return_value=fake_summary)

    monkeypatch.setattr("notabene.cli.create_backend", mock_create_backend)
    monkeypatch.setattr("notabene.cli.extract_pdf", lambda p: fake_extracted)
    monkeypatch.setattr("notabene.cli.summarize_document", mock_summarize)

    result = runner.invoke(
        app,
        ["summarize", str(pdf_file), "--backend", "api", "--api-key", "sk-test", "--model", "gpt-4o"],
    )

    assert result.exit_code == 0
    mock_create_backend.assert_called_once_with(kind="api", model="gpt-4o", api_key="sk-test")
    mock_summarize.assert_called_once_with("API text content", backend=mock_backend)


def test_ask_displays_answer_and_citations(monkeypatch: pytest.MonkeyPatch, cli_library: Library) -> None:
    """Verify that ask displays the generated answer, cited sources and checked quotes."""
    _record(
        cli_library,
        "doc-1",
        texts=["Intro text.", "The Transformer, relying entirely on self-attention, drops recurrence."],
    )
    fake_citations = [
        Citation(
            document_id="doc-1",
            title="Transformer Paper",
            source="trans.pdf",
            chunk_index=2,
            source_number=3,
            page_start=1,
            page_end=2,
            quotes=(
                CheckedQuote("relying entirely on self-attention", QuoteStatus.VERIFIED, 1.0, 1, 2),
                CheckedQuote("a [b]close[/b] copy of a passage", QuoteStatus.APPROXIMATE, 0.85, 1, 2),
                CheckedQuote("une phrase inventée", QuoteStatus.NOT_FOUND, 0.1),
                CheckedQuote("une phrase d'une autre source", QuoteStatus.NOT_FOUND, 0.2, found_in_source=1),
            ),
            chunk_text="Intro text.\n\nThe Transformer, relying entirely on self-attention, drops recurrence.",
        ),
        Citation(document_id="doc-2", title="BERT [draft] Paper", source="bert.pdf", chunk_index=0, source_number=1),
    ]
    fake_rag_answer = RAGAnswer(
        answer="Les Transformers utilisent l'auto-attention [Source 1] tandis que BERT est bidirectionnel [Source 2].",
        citations=fake_citations,
        context_chunks_used=2,
        model_name="llama3.1:8b",
    )

    mock_backend = MagicMock()
    mock_backend.is_available.return_value = True
    mock_backend.model_name = "llama3.1:8b"

    monkeypatch.setattr("notabene.cli.create_backend", lambda **kwargs: mock_backend)
    monkeypatch.setattr("notabene.cli.embed_query", lambda q: [0.1] * 4)
    monkeypatch.setattr("notabene.cli.chroma_search", lambda q, collection, top_k, source_type: [])
    monkeypatch.setattr("notabene.cli.answer_with_rag", lambda question, search_results, backend: fake_rag_answer)

    result = runner.invoke(app, ["ask", "Quelle est la différence entre Transformer et BERT ?"])

    assert result.exit_code == 0
    assert "Les Transformers utilisent l'auto-attention" in result.output
    assert "Sources citées" in result.output
    assert "Transformer Paper" in result.output
    assert "BERT [draft] Paper" in result.output
    assert "pp. 1–2" in result.output
    assert "chunk #2" not in result.output
    assert "chunk #0" in result.output  # no page known: falls back to the chunk number
    # Numbered like the [Source N] markers of the answer, not by display order.
    assert "[Source 3] Transformer Paper" in result.output
    assert "[Source 1] BERT [draft] Paper" in result.output  # brackets in titles are not eaten as markup
    # Each quote shows its check. The chunk spans pp. 1–2; the library's page texts
    # narrow the verified quote down to page 2. The approximate one is not in the
    # stored pages, so it keeps the chunk's range. Model text is never read as markup.
    assert "✓ « relying entirely on self-attention » (p. 2)" in result.output
    assert "≈ « a [b]close[/b] copy of a passage » (pp. 1–2) — approchante" in result.output
    assert "✗ « une phrase inventée » — introuvable dans la source" in result.output
    unwrapped = " ".join(result.output.split())  # long lines wrap at 80 columns
    assert "⚠ « une phrase d'une autre source » — trouvée mot pour mot dans [Source 1], pas dans celle-ci" in unwrapped
    assert "Phrases retrouvées mot pour mot dans les sources : 1/4" in result.output


def test_ask_no_citations_shows_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that ask displays a warning when answer is generated without citing specific sources."""
    fake_rag_answer = RAGAnswer(
        answer="Une réponse générale sans citation directe.",
        citations=[],
        context_chunks_used=2,
        model_name="llama3.1:8b",
    )

    mock_backend = MagicMock()
    mock_backend.is_available.return_value = True
    mock_backend.model_name = "llama3.1:8b"

    monkeypatch.setattr("notabene.cli.create_backend", lambda **kwargs: mock_backend)
    monkeypatch.setattr("notabene.cli.embed_query", lambda q: [0.1] * 4)
    monkeypatch.setattr("notabene.cli.chroma_search", lambda q, collection, top_k, source_type: [])
    monkeypatch.setattr("notabene.cli.answer_with_rag", lambda question, search_results, backend: fake_rag_answer)

    result = runner.invoke(app, ["ask", "Question générale ?"])

    assert result.exit_code == 0
    assert "Une réponse générale sans citation directe." in result.output
    assert "Le modèle n'a cité aucune source spécifique" in result.output


def test_ask_ollama_unavailable_shows_clear_message_without_calling_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify that ask checks Ollama availability before running semantic search."""
    mock_backend = MagicMock()
    mock_backend.is_available.return_value = False
    mock_embed = MagicMock()
    mock_search = MagicMock()

    monkeypatch.setattr("notabene.cli.create_backend", lambda **kwargs: mock_backend)
    monkeypatch.setattr("notabene.cli.embed_query", mock_embed)
    monkeypatch.setattr("notabene.cli.chroma_search", mock_search)

    result = runner.invoke(app, ["ask", "Une question ?"])

    assert result.exit_code != 0
    assert "Ollama n'est pas accessible" in result.output
    mock_embed.assert_not_called()
    mock_search.assert_not_called()


def test_cli_handles_api_authentication_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that APIAuthenticationError raised from backend is cleanly printed with code 1."""
    def mock_failing_backend(**kwargs: object) -> object:
        raise APIAuthenticationError("Clé API invalide")

    monkeypatch.setattr("notabene.cli.create_backend", mock_failing_backend)

    result = runner.invoke(app, ["ask", "Question ?", "--backend", "api"])

    assert result.exit_code != 0
    assert "Erreur :" in result.output
    assert "Clé API invalide" in result.output


def test_cli_handles_api_rate_limit_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that APIRateLimitError is cleanly handled with code 1."""
    mock_backend = MagicMock()
    mock_backend.is_available.return_value = True

    def mock_rate_limit(*args: object, **kwargs: object) -> object:
        raise APIRateLimitError("Limite atteinte (429)")

    monkeypatch.setattr("notabene.cli.create_backend", lambda **kwargs: mock_backend)
    monkeypatch.setattr("notabene.cli.embed_query", lambda q: [0.1] * 4)
    monkeypatch.setattr("notabene.cli.chroma_search", lambda q, collection, top_k, source_type: [])
    monkeypatch.setattr("notabene.cli.answer_with_rag", mock_rate_limit)

    result = runner.invoke(app, ["ask", "Question ?", "--backend", "api"])

    assert result.exit_code != 0
    assert "Erreur :" in result.output
    assert "Limite atteinte (429)" in result.output


def test_cli_handles_api_request_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that APIRequestError is cleanly handled with code 1."""
    mock_backend = MagicMock()
    mock_backend.is_available.return_value = True

    def mock_request_error(*args: object, **kwargs: object) -> object:
        raise APIRequestError("Timeout de l'API externe")

    monkeypatch.setattr("notabene.cli.create_backend", lambda **kwargs: mock_backend)
    monkeypatch.setattr("notabene.cli.embed_query", lambda q: [0.1] * 4)
    monkeypatch.setattr("notabene.cli.chroma_search", lambda q, collection, top_k, source_type: [])
    monkeypatch.setattr("notabene.cli.answer_with_rag", mock_request_error)

    result = runner.invoke(app, ["ask", "Question ?", "--backend", "api"])

    assert result.exit_code != 0
    assert "Erreur :" in result.output
    assert "Timeout de l'API externe" in result.output


def test_ask_top_k_and_api_key_options_are_independent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that --top-k and --api-key do not conflict and both apply correctly."""
    fake_rag_answer = RAGAnswer(
        answer="Réponse test.",
        citations=[],
        context_chunks_used=3,
        model_name="gpt-4o-mini",
    )

    captured_kwargs: dict[str, object] = {}

    def mock_create_backend(**kwargs: object) -> object:
        captured_kwargs.update(kwargs)
        fake_backend = MagicMock()
        fake_backend.model_name = "gpt-4o-mini"
        fake_backend.is_available.return_value = True
        return fake_backend

    monkeypatch.setattr("notabene.cli.create_backend", mock_create_backend)
    monkeypatch.setattr("notabene.cli.embed_query", lambda q: [0.1] * 4)
    monkeypatch.setattr("notabene.cli.chroma_search", lambda q, collection, top_k, source_type: [])
    monkeypatch.setattr(
        "notabene.cli.answer_with_rag",
        lambda question, search_results, backend: fake_rag_answer,
    )

    result = runner.invoke(
        app,
        ["ask", "Une question ?", "--top-k", "3", "--backend", "api", "--api-key", "sk-test-key-123"],
    )

    assert result.exit_code == 0
    assert captured_kwargs.get("api_key") == "sk-test-key-123"



def test_ask_prints_model_text_without_interpreting_markup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Model output containing Rich-like tags must neither crash nor lose text."""
    answer = RAGAnswer(
        answer="Le tag [bold] reste et [/b] ne casse rien.", citations=[], context_chunks_used=1, model_name="m"
    )
    mock_backend = MagicMock()
    mock_backend.is_available.return_value = True
    monkeypatch.setattr("notabene.cli.create_backend", lambda **kwargs: mock_backend)
    monkeypatch.setattr("notabene.cli.embed_query", lambda q: [0.1] * 4)
    monkeypatch.setattr("notabene.cli.chroma_search", lambda q, collection, top_k, source_type: [])
    monkeypatch.setattr("notabene.cli.answer_with_rag", lambda question, search_results, backend: answer)

    result = runner.invoke(app, ["ask", "Question ?"])

    assert result.exit_code == 0
    assert "Le tag [bold] reste et [/b] ne casse rien." in result.output


def test_ask_keeps_the_answer_when_the_library_cannot_be_opened(monkeypatch: pytest.MonkeyPatch) -> None:
    """The answer is already generated (and maybe paid for): only the page refinement is lost."""
    citation = Citation(
        document_id="doc-1",
        title="Paper",
        source="paper.pdf",
        chunk_index=0,
        source_number=1,
        page_start=1,
        page_end=2,
        quotes=(CheckedQuote("a quoted passage", QuoteStatus.VERIFIED, 1.0, 1, 2),),
        chunk_text="a quoted passage",
    )
    answer = RAGAnswer(answer="Réponse [Source 1].", citations=[citation], context_chunks_used=1, model_name="m")
    mock_backend = MagicMock()
    mock_backend.is_available.return_value = True
    monkeypatch.setattr("notabene.cli.create_backend", lambda **kwargs: mock_backend)
    monkeypatch.setattr("notabene.cli.embed_query", lambda q: [0.1] * 4)
    monkeypatch.setattr("notabene.cli.chroma_search", lambda q, collection, top_k, source_type: [])
    monkeypatch.setattr("notabene.cli.answer_with_rag", lambda question, search_results, backend: answer)

    def unavailable() -> Library:
        raise LibraryAccessError(Path("data/notabene.db"), "read-only file system")

    monkeypatch.setattr("notabene.cli._get_library", unavailable)

    result = runner.invoke(app, ["ask", "Question ?"])

    assert result.exit_code == 0
    assert "Réponse [Source 1]." in result.output
    assert "✓ « a quoted passage » (pp. 1–2)" in result.output
