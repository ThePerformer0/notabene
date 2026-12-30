"""Single ingestion pipeline shared by every NotaBene interface.

The CLI, the Streamlit web app and the demo-corpus script all index documents
through this module, so the pipeline (deduplication -> extraction -> chunking ->
embedding -> storage) is written exactly once.

The service never prints anything: it reports progress through an optional
callback and returns an :class:`IngestionResult`, leaving all wording (and its
language) to the calling interface. Domain exceptions raised by the underlying
modules (``PDFIngestionError``, ``WebIngestionError``, ``EmbeddingError``,
``StorageError``...) propagate unchanged to the caller.
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
import logging
from pathlib import Path

from chromadb.api.models.Collection import Collection

from notabene.ingestion import compute_file_hash, extract_pdf, extract_web_page
from notabene.processing import assign_pages, chunk_text, embed_chunks
from notabene.storage import DocumentMetadata, document_exists, store_embedded_chunks

logger = logging.getLogger("notabene.services.ingestion")


class IngestionStep(str, Enum):
    """Successive stages of the ingestion pipeline, in execution order."""

    CHECKING_INDEX = "checking_index"
    EXTRACTING = "extracting"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    STORING = "storing"


@dataclass(frozen=True)
class IngestionProgress:
    """Progress notification sent to the ``on_progress`` callback.

    Attributes:
        step: Pipeline stage that is about to start.
        char_count: Length of the extracted text, known from the CHUNKING step on.
        chunk_count: Number of chunks, known from the EMBEDDING step on.
    """

    step: IngestionStep
    char_count: int | None = None
    chunk_count: int | None = None


ProgressCallback = Callable[[IngestionProgress], None]


@dataclass(frozen=True)
class IngestionResult:
    """Outcome of an ingestion request.

    Attributes:
        document_id: Stable content hash identifying the document.
        source_type: Document origin type ('pdf' or 'web').
        source: File path, URL or caller-provided label stored with the chunks.
        title: Document title, or None when neither the document nor the caller provides one.
        chunk_count: Number of chunks stored (0 when the document was skipped).
        already_indexed: True when the document was already indexed and ``force`` was False.
    """

    document_id: str
    source_type: str
    source: str
    title: str | None
    chunk_count: int
    already_indexed: bool


def _notify(on_progress: ProgressCallback | None, progress: IngestionProgress) -> None:
    """Forward a progress notification to the callback, if any."""
    logger.debug("Ingestion step: %s", progress.step.value)
    if on_progress is not None:
        on_progress(progress)


def _index_text(
    text: str,
    metadata: DocumentMetadata,
    collection: Collection,
    on_progress: ProgressCallback | None,
    page_texts: list[str] | None = None,
) -> int:
    """Chunk, embed and store a document's text; return the number of chunks stored.

    When ``page_texts`` is given (paginated sources), each chunk records the
    page range it comes from.
    """
    _notify(on_progress, IngestionProgress(IngestionStep.CHUNKING, char_count=len(text)))
    chunks = chunk_text(text)
    if page_texts is not None:
        chunks = assign_pages(chunks, text, page_texts)

    _notify(
        on_progress,
        IngestionProgress(IngestionStep.EMBEDDING, char_count=len(text), chunk_count=len(chunks)),
    )
    embedded_chunks = embed_chunks(chunks)

    _notify(
        on_progress,
        IngestionProgress(IngestionStep.STORING, char_count=len(text), chunk_count=len(chunks)),
    )
    return store_embedded_chunks(embedded_chunks, metadata, collection)


def ingest_pdf(
    path: Path | str,
    collection: Collection,
    *,
    force: bool = False,
    source: str | None = None,
    default_title: str | None = None,
    default_author: str | None = None,
    on_progress: ProgressCallback | None = None,
) -> IngestionResult:
    """Index a PDF file, skipping it when its content is already indexed.

    The file hash is checked before extraction, so an already-indexed PDF is
    detected without paying for text extraction.

    Args:
        path: Path to the PDF file on disk.
        collection: Target ChromaDB collection.
        force: Re-index even if the document hash is already stored.
        source: Value stored as the document source (defaults to the resolved file path).
        default_title: Title used when the PDF metadata has none.
        default_author: Author used when the PDF metadata has none.
        on_progress: Optional callback notified before each pipeline step.

    Returns:
        IngestionResult describing what was indexed or skipped.

    Raises:
        PDFIngestionError: If the PDF is missing, corrupted, encrypted or empty.
        ChunkingError: If the text cannot be split into chunks.
        EmbeddingError: If the embedding model fails.
        StorageError: If the vector store cannot be read or written.
    """
    pdf_path = Path(path)
    stored_source = source if source is not None else str(pdf_path.resolve())

    if not force:
        _notify(on_progress, IngestionProgress(IngestionStep.CHECKING_INDEX))
        file_hash = compute_file_hash(pdf_path)
        if document_exists(file_hash, collection):
            logger.info("PDF already indexed, skipping: %s", file_hash[:12])
            return IngestionResult(
                document_id=file_hash,
                source_type="pdf",
                source=stored_source,
                title=None,
                chunk_count=0,
                already_indexed=True,
            )

    _notify(on_progress, IngestionProgress(IngestionStep.EXTRACTING))
    extracted = extract_pdf(pdf_path)

    metadata = DocumentMetadata(
        document_id=extracted.file_hash,
        source_type="pdf",
        source=stored_source,
        title=extracted.title or default_title,
        author=extracted.author or default_author,
    )
    stored_count = _index_text(
        extracted.full_text,
        metadata,
        collection,
        on_progress,
        page_texts=[page.text for page in extracted.pages],
    )

    logger.info("Indexed PDF %s (%d chunks)", extracted.file_hash[:12], stored_count)
    return IngestionResult(
        document_id=metadata.document_id,
        source_type="pdf",
        source=stored_source,
        title=metadata.title,
        chunk_count=stored_count,
        already_indexed=False,
    )


def ingest_web(
    url: str,
    collection: Collection,
    *,
    force: bool = False,
    on_progress: ProgressCallback | None = None,
) -> IngestionResult:
    """Index a web page, skipping it when its extracted content is already indexed.

    Unlike PDFs, the deduplication hash is computed from the extracted text, so
    the page is always downloaded before the index is checked.

    Args:
        url: URL of the web page.
        collection: Target ChromaDB collection.
        force: Re-index even if the content hash is already stored.
        on_progress: Optional callback notified before each pipeline step.

    Returns:
        IngestionResult describing what was indexed or skipped.

    Raises:
        WebIngestionError: If the URL is invalid, unreachable or has no readable content.
        ChunkingError: If the text cannot be split into chunks.
        EmbeddingError: If the embedding model fails.
        StorageError: If the vector store cannot be read or written.
    """
    _notify(on_progress, IngestionProgress(IngestionStep.EXTRACTING))
    extracted = extract_web_page(url)

    if not force:
        _notify(on_progress, IngestionProgress(IngestionStep.CHECKING_INDEX))
        if document_exists(extracted.content_hash, collection):
            logger.info("Web page already indexed, skipping: %s", extracted.content_hash[:12])
            return IngestionResult(
                document_id=extracted.content_hash,
                source_type="web",
                source=extracted.url,
                title=extracted.title,
                chunk_count=0,
                already_indexed=True,
            )

    metadata = DocumentMetadata(
        document_id=extracted.content_hash,
        source_type="web",
        source=extracted.url,
        title=extracted.title,
        author=extracted.author,
    )
    stored_count = _index_text(extracted.text, metadata, collection, on_progress)

    logger.info("Indexed web page %s (%d chunks)", extracted.content_hash[:12], stored_count)
    return IngestionResult(
        document_id=metadata.document_id,
        source_type="web",
        source=extracted.url,
        title=metadata.title,
        chunk_count=stored_count,
        already_indexed=False,
    )
