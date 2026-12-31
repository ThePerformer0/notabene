"""Library documents: list, read, upload, delete, summarize."""

from pathlib import Path, PureWindowsPath
import shutil
import tempfile

from fastapi import APIRouter, Response, UploadFile, status

from notabene.api.dependencies import CollectionDep, LibraryDep, ResourcesDep, get_available_backend
from notabene.api.errors import ApiError
from notabene.api.schemas import DocumentListOut, DocumentOut, ErrorOut, IngestionOut, RemovalOut, SummaryOut
from notabene.generation import summarize_document
from notabene.ingestion import compute_file_hash
from notabene.services import ingest_pdf, remove_document

router = APIRouter(prefix="/documents", tags=["documents"])

DEFAULT_UPLOAD_NAME: str = "document.pdf"
_COPY_BLOCK_SIZE: int = 1024 * 1024

_NOT_FOUND = {404: {"model": ErrorOut, "description": "No document has this identifier"}}


def _document_not_found(document_id: str) -> ApiError:
    return ApiError(404, "document_not_found", f"No document has the identifier '{document_id}'.")


def upload_name(filename: str | None) -> str:
    """Return the bare file name of an upload, without any client-side folder.

    Browsers send a bare name, but other clients may send a full path, with
    either kind of separator: only its last part is kept as the source label.
    """
    name = PureWindowsPath(filename or "").name.strip()  # splits on both '/' and '\\'
    return name or DEFAULT_UPLOAD_NAME


def _save_upload(upload: UploadFile, destination: Path, max_bytes: int) -> None:
    """Copy an upload to ``destination``, refusing it beyond ``max_bytes``."""
    size = 0
    with destination.open("wb") as out:
        while block := upload.file.read(_COPY_BLOCK_SIZE):
            size += len(block)
            if size > max_bytes:
                raise ApiError(
                    413, "upload_too_large", f"The file exceeds the {max_bytes // (1024 * 1024)} MiB upload limit."
                )
            out.write(block)


@router.get("", response_model=DocumentListOut)
def list_documents(library: LibraryDep) -> DocumentListOut:
    """List every document of the library, most recently added first."""
    return DocumentListOut(documents=[DocumentOut.from_document(d) for d in library.list_documents()])


@router.get("/{document_id}", response_model=DocumentOut, responses=_NOT_FOUND)
def get_document(document_id: str, library: LibraryDep) -> DocumentOut:
    """Return one document, by its full identifier."""
    document = library.get_document(document_id)
    if document is None:
        raise _document_not_found(document_id)
    return DocumentOut.from_document(document)


@router.post(
    "",
    response_model=IngestionOut,
    status_code=status.HTTP_201_CREATED,
    responses={
        200: {"model": IngestionOut, "description": "The same PDF was already in the library: nothing changed"},
        413: {"model": ErrorOut, "description": "The file is larger than the upload limit"},
        422: {"model": ErrorOut, "description": "The file is not a readable PDF"},
    },
)
def upload_document(
    file: UploadFile,
    response: Response,
    resources: ResourcesDep,
    library: LibraryDep,
    collection: CollectionDep,
) -> IngestionOut:
    """Add a PDF to the library: extract, chunk, embed and index it.

    A PDF whose content is already in the library is not indexed again
    (200 instead of 201).
    """
    name = upload_name(file.filename)
    with tempfile.TemporaryDirectory(prefix="notabene-upload-") as tmp:
        path = Path(tmp) / "upload.pdf"
        _save_upload(file, path, resources.settings.max_upload_bytes)
        with resources.document_lock(compute_file_hash(path)):
            result = ingest_pdf(path, collection, library, source=name, default_title=Path(name).stem)
            document = library.get_document(result.document_id)

    if document is None:  # ingestion records every document it indexes or skips
        raise ApiError(500, "internal_error", "The document was indexed but is missing from the library.")
    if result.already_indexed:
        response.status_code = status.HTTP_200_OK
    return IngestionOut(document=DocumentOut.from_document(document), already_indexed=result.already_indexed)


@router.delete("/{document_id}", response_model=RemovalOut, responses=_NOT_FOUND)
def delete_document(
    document_id: str, resources: ResourcesDep, library: LibraryDep, collection: CollectionDep
) -> RemovalOut:
    """Remove a document from the library and its chunks from the vector index."""
    with resources.document_lock(document_id):
        removal = remove_document(document_id, collection, library)
    if not removal.found:
        raise _document_not_found(document_id)
    return RemovalOut(document_id=document_id, chunks_removed=removal.chunk_count)


@router.post(
    "/{document_id}/summary",
    response_model=SummaryOut,
    responses={**_NOT_FOUND, 503: {"model": ErrorOut, "description": "The language model is not reachable"}},
)
def summarize(document_id: str, resources: ResourcesDep, library: LibraryDep) -> SummaryOut:
    """Generate a structured summary (problem, method, key result, limitations) of a document."""
    text = library.get_full_text(document_id)
    if text is None:
        raise _document_not_found(document_id)
    backend = get_available_backend(resources)  # after the lookup: an unknown document is a 404, not a 503
    summary = summarize_document(text, backend=backend)
    return SummaryOut.from_summary(document_id, backend.model_name, summary)
