"""Unit tests for the demo-corpus build script (no network, no model, no real store)."""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import MagicMock

import pytest

from notabene.ingestion.exceptions import PDFEncryptedError
from notabene.library import LibraryAccessError
from notabene.processing.exceptions import EmbeddingError
from notabene.services import IngestionResult
from notabene.storage.exceptions import StorageError

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "build_demo_corpus.py"


@pytest.fixture(scope="module")
def script() -> ModuleType:
    """Load the script as a module without running its main() entry point."""
    spec = importlib.util.spec_from_file_location("build_demo_corpus", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_demo_corpus"] = module
    spec.loader.exec_module(module)
    return module


def _result(*, already_indexed: bool) -> IngestionResult:
    return IngestionResult(
        document_id="demohash1234567890",
        source_type="pdf",
        source="https://arxiv.org/abs/2005.11401",
        title="Retrieval-Augmented Generation",
        chunk_count=0 if already_indexed else 12,
        already_indexed=already_indexed,
    )


def test_ingest_document_forwards_arxiv_metadata(script: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    """The arXiv abstract URL is stored as source; arXiv title and authors fill missing PDF metadata."""
    mock_ingest = MagicMock(return_value=_result(already_indexed=False))
    monkeypatch.setattr(script, "ingest_pdf", mock_ingest)
    doc = script.DemoDocument(arxiv_id="2005.11401", title="Retrieval-Augmented Generation", authors="Lewis et al.")
    collection = MagicMock()
    library = MagicMock()

    ok = script._ingest_document(doc, Path("/tmp/rag.pdf"), collection, library)

    assert ok is True
    args, kwargs = mock_ingest.call_args
    assert args == (Path("/tmp/rag.pdf"), collection, library)
    assert kwargs["source"] == doc.abstract_url
    assert kwargs["default_title"] == "Retrieval-Augmented Generation"
    assert kwargs["default_author"] == "Lewis et al."
    assert kwargs["on_progress"] is not None


def test_ingest_document_treats_already_indexed_as_success(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(script, "ingest_pdf", MagicMock(return_value=_result(already_indexed=True)))
    doc = script.DemoDocument(arxiv_id="2005.11401", title="RAG", authors="Lewis et al.")

    assert script._ingest_document(doc, Path("/tmp/rag.pdf"), MagicMock(), MagicMock()) is True


@pytest.mark.parametrize(
    "error",
    [
        PDFEncryptedError("/tmp/rag.pdf"),
        EmbeddingError("model failure"),
        StorageError("disk full"),
        LibraryAccessError("demo_data/notabene.db", "disk full"),
    ],
)
def test_ingest_document_returns_false_on_pipeline_errors(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    monkeypatch.setattr(script, "ingest_pdf", MagicMock(side_effect=error))
    doc = script.DemoDocument(arxiv_id="2005.11401", title="RAG", authors="Lewis et al.")

    assert script._ingest_document(doc, Path("/tmp/rag.pdf"), MagicMock(), MagicMock()) is False
