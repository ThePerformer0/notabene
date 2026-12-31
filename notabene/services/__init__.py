"""Services package for NotaBene: business workflows shared by the CLI, web app and scripts."""

from notabene.services.citations import locate_quote_pages
from notabene.services.documents import (
    ReindexProgress,
    ReindexResult,
    RemovalResult,
    reindex_library,
    remove_document,
)
from notabene.services.ingestion import (
    IngestionProgress,
    IngestionResult,
    IngestionStep,
    ProgressCallback,
    ingest_pdf,
    ingest_web,
)

__all__ = [
    "locate_quote_pages",
    "IngestionProgress",
    "IngestionResult",
    "IngestionStep",
    "ProgressCallback",
    "ingest_pdf",
    "ingest_web",
    "RemovalResult",
    "remove_document",
    "ReindexProgress",
    "ReindexResult",
    "reindex_library",
]
