"""Command line interface (CLI) for NotaBene: Academic research assistant."""

from collections.abc import Callable
import functools
import logging
from pathlib import Path
from typing import Any, ParamSpec, TypeVar

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
import typer

from notabene.generation import (
    MAX_CONTEXT_CHUNKS,
    APIAuthenticationError,
    APIRateLimitError,
    APIRequestError,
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
    compute_file_hash,
    extract_pdf,
    extract_web_page,
)
from notabene.processing import (
    ChunkingError,
    EmbeddingDimensionMismatchError,
    EmbeddingError,
    EmptyInputError,
    EmptyTextError,
    InvalidChunkConfigError,
    ModelLoadError,
    chunk_text,
    embed_chunks,
    embed_query,
)
from notabene.storage import (
    CollectionAccessError,
    DocumentMetadata,
    EmptyBatchError,
    StorageError,
    delete_document,
    document_exists,
    get_chroma_client,
    get_document_full_text,
    get_or_create_collection,
    list_documents,
    search as chroma_search,
    store_embedded_chunks,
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


def _get_collection() -> Any:
    """Lazily initialize and return the persistent ChromaDB collection."""
    global _client, _collection
    if _collection is None:
        _client = get_chroma_client()
        _collection = get_or_create_collection(_client)
    return _collection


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

    # Fast hash-based deduplication check before expensive PDF extraction
    if not force:
        with console.status("[cyan]Vérification de l'index...[/cyan]"):
            quick_hash = compute_file_hash(path)
        if document_exists(quick_hash, collection):
            console.print(
                f"[yellow]Document déjà indexé[/yellow] (hash: [bold]{quick_hash[:12]}...[/bold]). "
                "Utilisez [bold]--force[/bold] pour ré-indexer."
            )
            return

    with console.status("[cyan]Extraction du document PDF...[/cyan]"):
        extracted = extract_pdf(path)

    doc_id = extracted.file_hash

    with console.status("[cyan]Découpage du texte en chunks...[/cyan]"):
        chunks = chunk_text(extracted.full_text)

    with console.status(f"[cyan]Génération des embeddings pour {len(chunks)} chunks...[/cyan]"):
        embedded_chunks = embed_chunks(chunks)

    metadata = DocumentMetadata(
        document_id=doc_id,
        source_type="pdf",
        source=str(path.resolve()),
        title=extracted.title,
        author=extracted.author,
    )

    with console.status("[cyan]Stockage dans la base vectorielle ChromaDB...[/cyan]"):
        stored_count = store_embedded_chunks(embedded_chunks, metadata, collection)

    display_title = extracted.title or path.name
    console.print(
        f"[green]✓[/green] Document PDF indexé avec succès : [bold]{display_title}[/bold] "
        f"({stored_count} chunks, ID: [dim]{doc_id[:12]}...[/dim])"
    )


@add_app.command(name="web")
@handle_cli_errors
def add_web(
    url: str = typer.Argument(..., help="URL of the web page to ingest."),
    force: bool = typer.Option(False, "--force", "-f", help="Re-index even if the content hash is already stored."),
) -> None:
    """Ingest, chunk, embed, and index a web page."""
    collection = _get_collection()

    with console.status("[cyan]Téléchargement et extraction de la page web...[/cyan]"):
        extracted = extract_web_page(url)

    doc_id = extracted.content_hash
    if not force and document_exists(doc_id, collection):
        console.print(
            f"[yellow]Document déjà indexé[/yellow] (hash: [bold]{doc_id[:12]}...[/bold]). "
            "Utilisez [bold]--force[/bold] pour ré-indexer."
        )
        return

    with console.status("[cyan]Découpage du texte en chunks...[/cyan]"):
        chunks = chunk_text(extracted.text)

    with console.status(f"[cyan]Génération des embeddings pour {len(chunks)} chunks...[/cyan]"):
        embedded_chunks = embed_chunks(chunks)

    metadata = DocumentMetadata(
        document_id=doc_id,
        source_type="web",
        source=extracted.url,
        title=extracted.title,
        author=extracted.author,
    )

    with console.status("[cyan]Stockage dans la base vectorielle ChromaDB...[/cyan]"):
        stored_count = store_embedded_chunks(embedded_chunks, metadata, collection)

    display_title = extracted.title or extracted.url
    console.print(
        f"[green]✓[/green] Page web indexée avec succès : [bold]{display_title}[/bold] "
        f"({stored_count} chunks, ID: [dim]{doc_id[:12]}...[/dim])"
    )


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
    table.add_column("Chunk", justify="center", style="dim", no_wrap=True)
    table.add_column("Extrait", style="white")

    for res in results:
        doc_display = res.title if res.title else Path(res.source).name if res.source_type == "pdf" else res.source
        excerpt = _truncate_text(res.text, max_length=150)
        table.add_row(
            f"{res.score:.2f}",
            doc_display,
            res.source_type.upper(),
            str(res.chunk_index),
            excerpt,
        )

    console.print(table)


@app.command(name="remove")
@handle_cli_errors
def remove_document(
    document_id: str = typer.Argument(..., help="Unique document identifier hash to remove."),
) -> None:
    """Delete an indexed document and all its chunks from the vector database."""
    collection = _get_collection()

    with console.status(f"[cyan]Suppression du document {document_id}...[/cyan]"):
        deleted_count = delete_document(document_id, collection)

    if deleted_count > 0:
        console.print(f"[green]✓[/green] {deleted_count} chunk(s) supprimé(s) pour le document '{document_id}'.")
    else:
        console.print(f"[yellow]Information :[/yellow] Aucun document trouvé avec l'identifiant '{document_id}'.")


@app.command(name="list")
@handle_cli_errors
def list_indexed_documents() -> None:
    """List all distinct documents indexed in the vector database."""
    collection = _get_collection()

    with console.status("[cyan]Récupération des documents indexés...[/cyan]"):
        documents = list_documents(collection)

    if not documents:
        console.print("[yellow]Aucun document indexé pour le moment.[/yellow]")
        return

    table = Table(title="Documents indexés dans NotaBene", show_lines=True)
    table.add_column("ID", style="dim", no_wrap=True)
    table.add_column("Titre", style="bold green", max_width=35)
    table.add_column("Type", justify="center", style="magenta", no_wrap=True)
    table.add_column("Source", style="blue", max_width=40)
    table.add_column("Chunks", justify="center", style="cyan", no_wrap=True)

    for doc in documents:
        display_id = f"{doc.document_id[:12]}..." if len(doc.document_id) > 12 else doc.document_id
        display_title = doc.title if doc.title else "(Sans titre)"
        table.add_row(
            display_id,
            display_title,
            doc.source_type.upper(),
            doc.source,
            str(doc.chunk_count),
        )

    console.print(table)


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
        collection = _get_collection()
        with console.status(f"[cyan]Récupération du document indexé '{target}'...[/cyan]"):
            text_to_summarize = get_document_full_text(target, collection)

        if not text_to_summarize:
            console.print(
                f"[red]Erreur :[/red] Aucun document trouvé avec cet identifiant ou ce chemin : '{target}'."
            )
            raise typer.Exit(code=1)

        display_title = f"Document ID: {target[:12]}..." if len(target) > 12 else f"Document ID: {target}"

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

    console.print("\n[bold cyan]Réponse :[/bold cyan]")
    console.print(rag_answer.answer)

    if rag_answer.citations:
        console.print("\n[bold green]Sources citées :[/bold green]")
        for i, cit in enumerate(rag_answer.citations, start=1):
            doc_title = cit.title if cit.title else Path(cit.source).name if cit.source.endswith(".pdf") else cit.source
            console.print(
                f"  [{i}] [bold]{doc_title}[/bold] (source: {cit.source}, chunk #{cit.chunk_index})"
            )
    elif "aucune information trouvée" not in rag_answer.answer.lower():
        console.print("\n[yellow]⚠ Le modèle n'a cité aucune source spécifique pour cette réponse.[/yellow]")


if __name__ == "__main__":
    app()
