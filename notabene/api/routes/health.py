"""Health of the server and of the resources it depends on."""

import logging

import chromadb.errors
from fastapi import APIRouter

from notabene.api.dependencies import ResourcesDep
from notabene.api.schemas import ComponentHealth, HealthOut, LLMHealth
from notabene.generation import GenerationError
from notabene.library import LibraryError
from notabene.storage import StorageError

logger = logging.getLogger("notabene.api")

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthOut)
def health(resources: ResourcesDep) -> HealthOut:
    """Report whether the library, the vector index and the language model can be used.

    Answers 200 while the server runs: ``status`` is 'degraded' when a
    resource fails. Each failure is logged; the response stays generic.
    """
    document_count: int | None = None
    try:
        document_count = len(resources.library().list_documents())
        library = ComponentHealth(ok=True)
    except LibraryError:
        logger.exception("Health check: library unavailable")
        library = ComponentHealth(ok=False, detail="The document library cannot be read.")

    chunk_count: int | None = None
    try:
        chunk_count = resources.collection().count()
        index = ComponentHealth(ok=True)
    except (StorageError, chromadb.errors.ChromaError):  # count() can fail with an unwrapped Chroma error
        logger.exception("Health check: vector index unavailable")
        index = ComponentHealth(ok=False, detail="The vector index cannot be read.")

    backend_kind = resources.settings.llm_backend
    try:
        backend = resources.backend()
        available = backend.is_available()
        llm = LLMHealth(
            ok=available,
            backend=backend_kind,
            model=backend.model_name,
            detail=None if available else "The language model is not reachable.",
        )
    except GenerationError:
        logger.exception("Health check: language model backend cannot be created")
        llm = LLMHealth(ok=False, backend=backend_kind, detail="The language model backend is misconfigured.")

    status = "ok" if library.ok and index.ok and llm.ok else "degraded"
    return HealthOut(
        status=status,
        library=library,
        index=index,
        llm=llm,
        document_count=document_count,
        chunk_count=chunk_count,
    )
