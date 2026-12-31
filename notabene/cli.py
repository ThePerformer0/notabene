"""Command line interface (CLI) for NotaBene: Academic research assistant."""

from collections.abc import Callable
import functools
import logging
from pathlib import Path
from typing import Any, ParamSpec, TypeVar

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.text import Text
from rich.status import Status
from rich.table import Table
import typer

from notabene.generation import (
    MAX_CONTEXT_CHUNKS,
    APIAuthenticationError,
    APIRateLimitError,
    APIRequestError,
    CheckedQuote,
    GenerationError,
    ModelNotFoundError,
    OllamaUnavailableError,
    answer_with_rag,
    create_backend,
    summarize_document,
)
from notabene.ingestion import (
    InvalidURLError,
    PDFCorruptedError,
    PDFEmptyContentError,
    PDFEncryptedError,
    PDFIngestionError,
    PDFNotFoundError,
    WebEmptyContentError,
    WebFetchError,
    WebIngestionError,
    extract_pdf,
)
from notabene.processing import (
    ChunkingError,
    EmbeddingDimensionMismatchError,
    EmbeddingError,
    EmptyInputError,
    EmptyTextError,
    InvalidChunkConfigError,
    ModelLoadError,
    embed_query,
    format_chunk_location,
    format_page_range,
)
from notabene.processing.quote_matching import QuoteStatus
from notabene.storage import (
    CollectionAccessError,
    EmptyBatchError,
    StorageError,
    get_chroma_client,
    get_or_create_collection,
    search as chroma_search,
)
from notabene.library import Library, LibraryDocument, LibraryError
from notabene.services import (
    locate_quote_pages,
    IngestionProgress,
    IngestionResult,
    IngestionStep,
    ProgressCallback,
    ReindexProgress,
    ingest_pdf,
    ingest_web,
    reindex_library,
    remove_document,
)

logger = logging.getLogger("notabene.cli")
console = Console()

app = typer.Typer(
    name="notab",
    help="NotaBene: Local academic research assistant with semantic search and RAG.",
    no_args_is_help=True,
)
add_app = typer.Typer(
    name="add",
    help="Ingest and index documents (PDF files or web articles).",
    no_args_is_help=True,
)
app.add_typer(add_app, name="add")

_client = None
_collection = None
_library: Library | None = None


def _get_collection() -> Any:
    """Lazily initialize and return the persistent ChromaDB collection."""
    global _client, _collection
    if _collection is None:
        _client = get_chroma_client()
        _collection = get_or_create_collection(_client)
    return _collection


def _get_library() -> Library:
    """Lazily open and return the SQLite document library."""
    global _library
    if _library is None:
        _library = Library()
    return _library


MIN_ID_PREFIX_LENGTH: int = 12
"""Shortest identifier prefix accepted: the length `notab list` displays.

A shorter prefix (a typo, a single character) could silently match, and then
delete, an unintended document, so it matches nothing. Real identifiers are
64-character hashes; `notab remove` still tries the text as-is on the index,
for documents indexed before the library existed.
"""


def _resolve_document(id_or_prefix: str) -> LibraryDocument | None:
    """Find a library document from its full or shortened identifier (as `notab list` shows it)."""
    library = _get_library()
    candidate = id_or_prefix.strip().removesuffix("...")
    if len(candidate) < MIN_ID_PREFIX_LENGTH:
        return None
    document_id = library.resolve_document_id(candidate)
    return library.get_document(document_id) if document_id is not None else None


P = ParamSpec("P")
R = TypeVar("R")


def handle_cli_errors(func: Callable[P, R]) -> Callable[P, R]:
    """Decorator catching domain exceptions and printing formatted Rich errors."""

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return func(*args, **kwargs)
        except (
            PDFNotFoundError,
            PDFCorruptedError,
            PDFEncryptedError,
            PDFEmptyContentError,
            PDFIngestionError,
            InvalidURLError,
            WebFetchError,
            WebEmptyContentError,
            WebIngestionError,
            ChunkingError,
            EmptyTextError,
            InvalidChunkConfigError,
            EmbeddingError,
            ModelLoadError,
            EmptyInputError,
            EmbeddingDimensionMismatchError,
            StorageError,
            EmptyBatchError,
            CollectionAccessError,
            GenerationError,
            ModelNotFoundError,
            OllamaUnavailableError,
            APIAuthenticationError,
            APIRequestError,
            APIRateLimitError,
            LibraryError,
        ) as err:
            console.print(f"[red]Erreur :[/red] {err}")
            raise typer.Exit(code=1) from err
        except KeyboardInterrupt as err:
            console.print("\n[yellow]Opération annulée.[/yellow]")
            raise typer.Exit(code=130) from err

    return wrapper


def _truncate_text(text: str, max_length: int = 150) -> str:
    """Truncate text cleanly without cutting words in the middle."""
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_length:
        return cleaned
    truncated = cleaned[:max_length]
    last_space = truncated.rfind(" ")
    if last_space != -1:
        truncated = truncated[:last_space]
    return f"{truncated}..."


_INGESTION_MESSAGES: dict[IngestionStep, str] = {
    IngestionStep.CHECKING_INDEX: "Vérification de l'index...",
    IngestionStep.EXTRACTING: "Extraction du document...",
    IngestionStep.CHUNKING: "Découpage du texte en chunks...",
    IngestionStep.EMBEDDING: "Génération des embeddings pour {chunk_count} chunks...",
    IngestionStep.STORING: "Stockage dans la base vectorielle ChromaDB...",
}


def _ingestion_status_updater(status: Status) -> ProgressCallback:
    """Build a progress callback that rewrites the Rich status line for each pipeline step."""

    def update(progress: IngestionProgress) -> None:
        message = _INGESTION_MESSAGES[progress.step].format(chunk_count=progress.chunk_count)
        status.update(f"[cyan]{message}[/cyan]")

    return update


def _print_ingestion_result(result: IngestionResult, kind_label: str, fallback_title: str) -> None:
    """Print the outcome of an ingestion request."""
    if result.already_indexed:
        console.print(
            f"[yellow]Document déjà indexé[/yellow] (hash: [bold]{result.document_id[:12]}...[/bold]). "
            "Utilisez [bold]--force[/bold] pour ré-indexer."
        )
        return

    display_title = result.title or fallback_title
    console.print(
        f"[green]✓[/green] {kind_label} avec succès : [bold]{display_title}[/bold] "
        f"({result.chunk_count} chunks, ID: [dim]{result.document_id[:12]}...[/dim])"
    )


@add_app.command(name="pdf")
@handle_cli_errors
def add_pdf(
    path: Path = typer.Argument(..., help="Path to the PDF file to ingest.", exists=False),
    force: bool = typer.Option(False, "--force", "-f", help="Re-index even if the document hash is already stored."),
) -> None:
    """Ingest, chunk, embed, and index a PDF document."""
    if not path.is_file():
        console.print(f"[red]Erreur :[/red] Le fichier '{path}' n'existe pas.")
        raise typer.Exit(code=1)

    collection = _get_collection()

    with console.status("[cyan]Préparation...[/cyan]") as status:
        result = ingest_pdf(
            path, collection, _get_library(), force=force, on_progress=_ingestion_status_updater(status)
        )

    _print_ingestion_result(result, "Document PDF indexé", path.name)


@add_app.command(name="web")
@handle_cli_errors
def add_web(
    url: str = typer.Argument(..., help="URL of the web page to ingest."),
    force: bool = typer.Option(False, "--force", "-f", help="Re-index even if the content hash is already stored."),
) -> None:
    """Ingest, chunk, embed, and index a web page."""
    collection = _get_collection()

    with console.status("[cyan]Préparation...[/cyan]") as status:
        result = ingest_web(
            url, collection, _get_library(), force=force, on_progress=_ingestion_status_updater(status)
        )

    _print_ingestion_result(result, "Page web indexée", result.source)


@app.command(name="search")
@handle_cli_errors
def search_documents(
    query: str = typer.Argument(..., help="Search query or question."),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Maximum number of search results to return."),
    source_type: str | None = typer.Option(
        None, "--source-type", "-s", help="Filter by source type ('pdf' or 'web')."
    ),
) -> None:
    """Perform semantic similarity search across all indexed document chunks."""
    if source_type is not None and source_type.lower() not in ("pdf", "web"):
        console.print(f"[red]Erreur :[/red] Type de source invalide '{source_type}'. Valeurs permises : 'pdf', 'web'.")
        raise typer.Exit(code=1)

    normalized_source_type = source_type.lower() if source_type is not None else None
    collection = _get_collection()

    with console.status("[cyan]Recherche sémantique en cours...[/cyan]"):
        query_vector = embed_query(query)
        results = chroma_search(
            query_vector,
            collection=collection,
            top_k=top_k,
            source_type=normalized_source_type,
        )

    if not results:
        console.print("[yellow]Aucun résultat trouvé pour cette requête.[/yellow]")
        return

    table = Table(title=f"Résultats de recherche pour : [bold]{query}[/bold]", show_lines=True)
    table.add_column("Score", justify="center", style="cyan", no_wrap=True)
    table.add_column("Titre / Source", style="bold green", max_width=30)
    table.add_column("Type", justify="center", style="magenta", no_wrap=True)
    table.add_column("Page", justify="center", style="dim", no_wrap=True)
    table.add_column("Extrait", style="white")

    for res in results:
        doc_display = res.title if res.title else Path(res.source).name if res.source_type == "pdf" else res.source
        excerpt = _truncate_text(res.text, max_length=150)
        table.add_row(
            f"{res.score:.2f}",
            doc_display,
            res.source_type.upper(),
            format_chunk_location(res.page_start, res.page_end, res.chunk_index),
            excerpt,
        )

    console.print(table)


@app.command(name="remove")
@handle_cli_errors
def remove_doc(
    document_id: str = typer.Argument(..., help="Document identifier, full or shortened as shown by `notab list`."),
) -> None:
    """Delete a document from the library and all its chunks from the vector index."""
    document = _resolve_document(document_id)
    # A document indexed before the library existed is only known to the index: try its raw id.
    target_id = document.document_id if document is not None else document_id

    with console.status(f"[cyan]Suppression du document {target_id[:12]}...[/cyan]"):
        removal = remove_document(target_id, _get_collection(), _get_library())

    if removal.found:
        label = document.title if document is not None and document.title else f"{target_id[:12]}..."
        console.print(f"[green]✓[/green] Document '{label}' supprimé ({removal.chunk_count} chunk(s) retiré(s) de l'index).")
    else:
        console.print(f"[yellow]Information :[/yellow] Aucun document trouvé avec l'identifiant '{document_id}'.")


@app.command(name="list")
@handle_cli_errors
def list_indexed_documents() -> None:
    """List all documents recorded in the library."""
    documents = _get_library().list_documents()

    if not documents:
        console.print("[yellow]Aucun document indexé pour le moment.[/yellow]")
        return

    table = Table(title="Documents indexés dans NotaBene", show_lines=True)
    table.add_column("ID", style="dim", no_wrap=True)
    table.add_column("Titre", style="bold green", ratio=3)
    table.add_column("Type", justify="center", style="magenta", no_wrap=True)
    table.add_column("Source", style="blue", ratio=2, overflow="fold")
    table.add_column("Pages", justify="center", style="cyan", no_wrap=True)
    table.add_column("Chunks", justify="center", style="cyan", no_wrap=True)

    for doc in documents:
        display_id = f"{doc.document_id[:12]}..." if len(doc.document_id) > 12 else doc.document_id
        display_title = doc.title if doc.title else "(Sans titre)"
        table.add_row(
            display_id,
            display_title,
            doc.source_type.upper(),
            doc.source,
            str(doc.page_count) if doc.page_count is not None else "—",
            str(doc.chunk_count),
        )

    console.print(table)


@app.command(name="reindex")
@handle_cli_errors
def reindex() -> None:
    """Rebuild the vector index of every library document, without re-downloading anything."""
    with console.status("[cyan]Préparation de la réindexation...[/cyan]") as status:

        def show(progress: ReindexProgress) -> None:
            title = progress.document.title or progress.document.source
            status.update(f"[cyan]Réindexation {progress.position}/{progress.total} : {title}[/cyan]")

        result = reindex_library(_get_library(), _get_collection(), on_progress=show)

    console.print(
        f"[green]✓[/green] Index reconstruit : {result.document_count} document(s), "
        f"{result.chunk_count} chunk(s), {result.removed_chunk_count} chunk(s) obsolète(s) retiré(s)."
    )


@app.command(name="summarize")
@handle_cli_errors
def summarize_doc(
    target: str = typer.Argument(..., help="Path to a PDF file on disk or unique indexed document_id."),
    backend: str = typer.Option("ollama", "--backend", "-b", help="Generation backend ('ollama' or 'api')."),
    model: str | None = typer.Option(None, "--model", "-m", help="LLM model name (default depends on backend)."),
    api_key: str | None = typer.Option(None, "--api-key", "-k", help="API key for API backend (or set NOTABENE_API_KEY)."),
) -> None:
    """Generate a structured, research-oriented summary of a PDF file or indexed document."""
    gen_backend = create_backend(kind=backend, model=model, api_key=api_key)

    if not gen_backend.is_available():
        if backend.lower() == "ollama":
            console.print(
                "[red]Erreur :[/red] Ollama n'est pas accessible. "
                "Vérifiez qu'il est lancé (commande : ollama serve)."
            )
        else:
            console.print(
                "[red]Erreur :[/red] Le service API externe n'est pas accessible ou la clé est invalide."
            )
        raise typer.Exit(code=1)

    target_path = Path(target)
    if target_path.is_file():
        with console.status("[cyan]Extraction du document PDF...[/cyan]"):
            extracted = extract_pdf(target_path)
            text_to_summarize = extracted.full_text
            display_title = extracted.title or target_path.name
    else:
        document = _resolve_document(target)
        full_text = _get_library().get_full_text(document.document_id) if document is not None else None

        if document is None or not full_text:
            console.print(
                f"[red]Erreur :[/red] Aucun document trouvé avec cet identifiant ou ce chemin : '{target}'."
            )
            raise typer.Exit(code=1)

        text_to_summarize = full_text
        display_title = document.title or f"Document ID: {document.document_id[:12]}..."

    with console.status(f"[cyan]Génération du résumé structuré avec {gen_backend.model_name}...[/cyan]"):
        summary = summarize_document(text_to_summarize, backend=gen_backend)

    panel_content = (
        f"[bold cyan]Problème :[/bold cyan]\n{summary.problem}\n\n"
        f"[bold magenta]Méthode :[/bold magenta]\n{summary.method}\n\n"
        f"[bold green]Résultat clé :[/bold green]\n{summary.key_result}\n\n"
        f"[bold yellow]Limites :[/bold yellow]\n{summary.limitations}"
    )
    panel = Panel(
        panel_content,
        title=f"[bold]Résumé structuré : {display_title}[/bold]",
        expand=False,
        border_style="cyan",
    )
    console.print(panel)


@app.command(name="ask")
@handle_cli_errors
def ask_question(
    question: str = typer.Argument(..., help="Question to ask based on indexed research documents."),
    top_k: int = typer.Option(
        MAX_CONTEXT_CHUNKS,
        "--top-k",
        "-k",
        help="Maximum number of context chunks to retrieve.",
    ),
    source_type: str | None = typer.Option(
        None, "--source-type", "-s", help="Filter by source type ('pdf' or 'web')."
    ),
    backend: str = typer.Option("ollama", "--backend", "-b", help="Generation backend ('ollama' or 'api')."),
    model: str | None = typer.Option(None, "--model", "-m", help="LLM model name (default depends on backend)."),
    api_key: str | None = typer.Option(None, "--api-key", help="API key for API backend (or set NOTABENE_API_KEY)."),
) -> None:
    """Answer a research question using RAG grounded strictly on indexed documents."""
    if source_type is not None and source_type.lower() not in ("pdf", "web"):
        console.print(f"[red]Erreur :[/red] Type de source invalide '{source_type}'. Valeurs permises : 'pdf', 'web'.")
        raise typer.Exit(code=1)

    gen_backend = create_backend(kind=backend, model=model, api_key=api_key)

    if not gen_backend.is_available():
        if backend.lower() == "ollama":
            console.print(
                "[red]Erreur :[/red] Ollama n'est pas accessible. "
                "Vérifiez qu'il est lancé (commande : ollama serve)."
            )
        else:
            console.print(
                "[red]Erreur :[/red] Le service API externe n'est pas accessible ou la clé est invalide."
            )
        raise typer.Exit(code=1)

    normalized_source_type = source_type.lower() if source_type is not None else None
    collection = _get_collection()

    with console.status("[cyan]Recherche sémantique des passages pertinents...[/cyan]"):
        query_vector = embed_query(question)
        search_results = chroma_search(
            query_vector,
            collection=collection,
            top_k=top_k,
            source_type=normalized_source_type,
        )

    with console.status(f"[cyan]Génération de la réponse RAG avec {gen_backend.model_name}...[/cyan]"):
        rag_answer = answer_with_rag(
            question=question,
            search_results=search_results,
            backend=gen_backend,
        )
    try:
        rag_answer = locate_quote_pages(rag_answer, _get_library())
    except LibraryError as err:  # the library could not even be opened: keep the chunk pages
        logger.warning("Library unavailable to locate quote pages: %s", err)

    console.print("\n[bold cyan]Réponse :[/bold cyan]")
    console.print(rag_answer.answer, markup=False, highlight=False)

    if rag_answer.citations:
        console.print("\n[bold green]Sources citées :[/bold green]")
        for cit in rag_answer.citations:
            doc_title = cit.title if cit.title else Path(cit.source).name if cit.source.endswith(".pdf") else cit.source
            location = format_chunk_location(cit.page_start, cit.page_end, cit.chunk_index)
            console.print(
                f"  \\[Source {cit.source_number}] [bold]{escape(doc_title)}[/bold] "
                f"(source: {escape(cit.source)}, {location})"
            )
            for quote in cit.quotes:
                console.print(_quote_line(quote), highlight=False)
        rate = rag_answer.verified_quote_rate
        if rate is not None:
            verified = round(rate * len(rag_answer.quotes))
            console.print(
                f"\n[dim]Phrases retrouvées mot pour mot dans les sources : {verified}/{len(rag_answer.quotes)}[/dim]"
            )

    elif "aucune information trouvée" not in rag_answer.answer.lower():
        console.print("\n[yellow]⚠ Le modèle n'a cité aucune source spécifique pour cette réponse.[/yellow]")


_QUOTE_STATUS_DISPLAY: dict[QuoteStatus, tuple[str, str, str]] = {
    QuoteStatus.VERIFIED: ("✓", "green", ""),
    QuoteStatus.APPROXIMATE: ("≈", "yellow", "approchante"),
    QuoteStatus.NOT_FOUND: ("✗", "red", "introuvable dans la source"),
}


def _quote_line(quote: CheckedQuote) -> Text:
    """Render a checked quote: status mark, the quote (never read as markup), page and note."""
    mark, color, note = _QUOTE_STATUS_DISPLAY[quote.status]
    if quote.found_in_source is not None:
        mark, color, note = "⚠", "yellow", f"trouvée mot pour mot dans [Source {quote.found_in_source}], pas dans celle-ci"
    line = Text("      ")
    line.append(mark, style=f"bold {color}")
    line.append(f" « {quote.text} »", style="italic")
    if quote.page_start is not None and quote.page_end is not None:
        line.append(f" ({format_page_range(quote.page_start, quote.page_end)})")
    if note:
        line.append(f" — {note}", style=color)
    return line


_ALL_INTERFACES: frozenset[str] = frozenset({"0.0.0.0", "::"})


@app.command(name="serve")
def serve(
    host: str = typer.Option(
        "127.0.0.1",
        "--host",
        help="Interface to listen on. To accept other machines (0.0.0.0), also list the names they use "
        "in NOTABENE_ALLOWED_HOSTS.",
    ),
    port: int = typer.Option(8000, "--port", "-p", help="Port to listen on."),
    reload: bool = typer.Option(False, "--reload", help="Restart on code changes (development)."),
) -> None:
    """Start the HTTP API (documentation at /docs), configured by NOTABENE_* environment variables."""
    import uvicorn  # only needed by this command

    from notabene.api.settings import Settings

    allowed_hosts = Settings.from_env().allowed_hosts
    display_host = "127.0.0.1" if host in _ALL_INTERFACES else host
    console.print(f"[cyan]API NotaBene sur http://{display_host}:{port} (documentation : /docs)[/cyan]")
    if "*" not in allowed_hosts and (host in _ALL_INTERFACES or display_host not in allowed_hosts):
        console.print(
            f"[yellow]Attention :[/yellow] seuls les noms d'hôte {', '.join(allowed_hosts)} sont servis. "
            "Pour joindre l'API par un autre nom ou une autre adresse, ajoutez-les à NOTABENE_ALLOWED_HOSTS."
        )
    uvicorn.run("notabene.api.app:create_app", factory=True, host=host, port=port, reload=reload)


if __name__ == "__main__":
    app()
