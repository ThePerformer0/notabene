"""Request and response bodies of the HTTP API.

They are kept apart from the internal dataclasses on purpose: the internal
model can change (a field renamed, the raw LLM reply added) without changing
what clients receive, and nothing internal reaches a client by accident.
"""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

from notabene.generation import MAX_CONTEXT_CHUNKS, CheckedQuote, Citation, RAGAnswer, StructuredSummary
from notabene.library import LibraryDocument
from notabene.processing.quote_matching import QuoteStatus

MAX_QUESTION_LENGTH: int = 2000

Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_LENGTH)]


class DocumentOut(BaseModel):
    """A document of the library."""

    document_id: str
    source_type: Literal["pdf", "web"]
    source: str
    title: str | None
    author: str | None
    page_count: int | None = Field(description="Number of pages; null for web pages")
    char_count: int
    chunk_count: int
    added_at: datetime

    @classmethod
    def from_document(cls, document: LibraryDocument) -> "DocumentOut":
        return cls(
            document_id=document.document_id,
            source_type=document.source_type,  # type: ignore[arg-type]
            source=document.source,
            title=document.title,
            author=document.author,
            page_count=document.page_count,
            char_count=document.char_count,
            chunk_count=document.chunk_count,
            added_at=document.added_at,
        )


class DocumentListOut(BaseModel):
    documents: list[DocumentOut]


class IngestionOut(BaseModel):
    """Outcome of an upload: the document, and whether it was already in the library."""

    document: DocumentOut
    already_indexed: bool


class RemovalOut(BaseModel):
    document_id: str
    chunks_removed: int


class SummaryOut(BaseModel):
    """Structured summary of a document; a field the model left empty is '—'."""

    document_id: str
    model: str
    problem: str
    method: str
    key_result: str
    limitations: str

    @classmethod
    def from_summary(cls, document_id: str, model: str, summary: StructuredSummary) -> "SummaryOut":
        return cls(
            document_id=document_id,
            model=model,
            problem=summary.problem,
            method=summary.method,
            key_result=summary.key_result,
            limitations=summary.limitations,
        )


class AskIn(BaseModel):
    """A question about the indexed documents."""

    question: Question
    top_k: int = Field(MAX_CONTEXT_CHUNKS, ge=1, le=MAX_CONTEXT_CHUNKS, description="Passages given to the model")
    source_type: Literal["pdf", "web"] | None = Field(None, description="Only search this kind of document")


class QuoteOut(BaseModel):
    """A passage the model says it copied from a source, and what checking it found."""

    text: str
    status: QuoteStatus = Field(description="verified: found word for word; approximate: close; not_found")
    score: float = Field(description="Share of the passage's words found in order in the source")
    page_start: int | None = Field(description="First page of the passage, when located")
    page_end: int | None
    found_in_source: int | None = Field(
        description="When not found in its source: the other source N holding it word for word (misattributed)"
    )

    @classmethod
    def from_quote(cls, quote: CheckedQuote) -> "QuoteOut":
        return cls(
            text=quote.text,
            status=quote.status,
            score=quote.score,
            page_start=quote.page_start,
            page_end=quote.page_end,
            found_in_source=quote.found_in_source,
        )


class CitationOut(BaseModel):
    """A source passage cited in an answer as [Source N]."""

    source_number: int
    document_id: str
    title: str | None
    source: str
    chunk_index: int
    page_start: int | None
    page_end: int | None
    excerpt: str = Field(description="The passage given to the model")
    quotes: list[QuoteOut]

    @classmethod
    def from_citation(cls, citation: Citation) -> "CitationOut":
        return cls(
            source_number=citation.source_number,
            document_id=citation.document_id,
            title=citation.title,
            source=citation.source,
            chunk_index=citation.chunk_index,
            page_start=citation.page_start,
            page_end=citation.page_end,
            excerpt=citation.chunk_text,
            quotes=[QuoteOut.from_quote(q) for q in citation.quotes],
        )


class AskOut(BaseModel):
    """A grounded answer, its sources and the check of its quotes."""

    answer: str
    model: str
    context_chunks_used: int
    citations: list[CitationOut]
    verified_quote_rate: float | None = Field(
        description="Share of quotes found word for word in their source; null when nothing is quoted"
    )

    @classmethod
    def from_answer(cls, answer: RAGAnswer) -> "AskOut":
        return cls(
            answer=answer.answer,
            model=answer.model_name,
            context_chunks_used=answer.context_chunks_used,
            citations=[CitationOut.from_citation(c) for c in answer.citations],
            verified_quote_rate=answer.verified_quote_rate,
        )


class ComponentHealth(BaseModel):
    ok: bool
    detail: str | None = None


class LLMHealth(ComponentHealth):
    backend: str
    model: str | None = None


class HealthOut(BaseModel):
    """State of the server and of each resource it depends on."""

    status: Literal["ok", "degraded"]
    library: ComponentHealth
    index: ComponentHealth
    llm: LLMHealth
    document_count: int | None
    chunk_count: int | None


class ErrorBody(BaseModel):
    code: str
    message: str
    details: list[dict[str, object]] | None = None


class ErrorOut(BaseModel):
    """Shape of every error response."""

    error: ErrorBody
