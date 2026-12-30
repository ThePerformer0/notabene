"""Services package for NotaBene: business workflows shared by the CLI, web app and scripts."""

from notabene.services.ingestion import (
    IngestionProgress,
    IngestionResult,
    IngestionStep,
    ProgressCallback,
    ingest_pdf,
    ingest_web,
)

__all__ = [
    "IngestionProgress",
    "IngestionResult",
    "IngestionStep",
    "ProgressCallback",
    "ingest_pdf",
    "ingest_web",
]
