"""Tests for narrowing down the page of checked quotes with the library."""

from pathlib import Path

import pytest

from notabene.generation.rag_service import CheckedQuote, Citation, RAGAnswer
from notabene.library.exceptions import LibraryAccessError
from notabene.library.store import Library
from notabene.processing.quote_matching import QuoteStatus
from notabene.services.citations import locate_quote_pages

PAGES = [
    "Page one is an introduction.",
    "Table 1 shows the results. Page two ends with the first half of a sentence that",
    "continues on page three, which also holds the key result of the paper. Table 1 shows the results.",
    "Page four lists limitations.",
]
# The chunk under test: end of page 2 and start of page 3 (separator "\n\n" included),
# as the chunker cuts it from the document's full text.
CHUNK = "Page two ends with the first half of a sentence that\n\ncontinues on page three, which also holds the key result of the paper. Table 1 shows the results."


@pytest.fixture
def library(tmp_path: Path) -> Library:
    library = Library(tmp_path / "library.db")
    library.save_document(
        document_id="doc",
        source_type="pdf",
        source="paper.pdf",
        title="Paper",
        author=None,
        texts=PAGES,
        paginated=True,
        chunk_count=2,
    )
    return library


def _answer(
    *quotes: CheckedQuote,
    page_start: int | None = 2,
    page_end: int | None = 3,
    document_id: str = "doc",
    chunk_text: str = CHUNK,
) -> RAGAnswer:
    citation = Citation(
        document_id=document_id,
        title="Paper",
        source="paper.pdf",
        chunk_index=1,
        source_number=1,
        page_start=page_start,
        page_end=page_end,
        quotes=quotes,
        chunk_text=chunk_text,
    )
    return RAGAnswer(answer="A [Source 1].", citations=[citation], context_chunks_used=1, model_name="m")


def _found(text: str, status: QuoteStatus = QuoteStatus.VERIFIED) -> CheckedQuote:
    return CheckedQuote(text, status, 1.0, 2, 3)


def _pages(answer: RAGAnswer) -> list[tuple[int | None, int | None]]:
    return [(q.page_start, q.page_end) for q in answer.citations[0].quotes]


def test_each_found_quote_gets_the_page_it_comes_from(library: Library) -> None:
    answer = _answer(
        _found("holds the key result of the paper"),
        _found("Page two ends with the first half"),
        _found("the first half of a sentence that continues on page three"),
    )

    located = locate_quote_pages(answer, library)

    assert _pages(located) == [(3, 3), (2, 2), (2, 3)]
    # Everything else is kept.
    assert located.citations[0].page_start == 2 and located.citations[0].page_end == 3
    assert [q.text for q in located.citations[0].quotes] == [q.text for q in answer.citations[0].quotes]
    assert located.answer == answer.answer


def test_approximate_quotes_are_located_too(library: Library) -> None:
    answer = _answer(_found("which also keeps the key result of the paper", QuoteStatus.APPROXIMATE))

    assert _pages(locate_quote_pages(answer, library)) == [(3, 3)]


def test_not_found_quotes_stay_without_page(library: Library) -> None:
    answer = _answer(CheckedQuote("Page four lists limitations", QuoteStatus.NOT_FOUND, 0.0), _found("holds the key result"))

    assert _pages(locate_quote_pages(answer, library)) == [(None, None), (3, 3)]


def test_search_stays_within_the_chunk(library: Library) -> None:
    """The quoted sentence also opens page 2, outside the chunk: the chunk's copy, on page 3, is the one cited."""
    answer = _answer(_found("Table 1 shows the results"))

    assert _pages(locate_quote_pages(answer, library)) == [(3, 3)]


def test_chunk_ending_with_the_separator_after_its_last_page_is_found(library: Library) -> None:
    """Chunks may end with the blank separator that follows their last page (seen in the demo corpus)."""
    answer = _answer(_found("Table 1 shows the results"), chunk_text=CHUNK + "\n\n")

    assert _pages(locate_quote_pages(answer, library)) == [(3, 3)]


def test_chunk_not_found_in_its_pages_keeps_the_range(library: Library) -> None:
    """Index and library out of step (e.g. document re-imported): no guess."""
    # The quote is in the chunk, but the chunk is not in the stored pages: its position there is unknown.
    answer = _answer(_found("holds the key result"), chunk_text="An older version: it holds the key result of the paper.")

    assert locate_quote_pages(answer, library) == answer


def test_citation_without_chunk_text_is_kept(library: Library) -> None:
    answer = _answer(_found("holds the key result"), chunk_text=" \n ")

    assert locate_quote_pages(answer, library) == answer


@pytest.mark.parametrize(
    ("page_start", "page_end", "document_id"),
    [
        (None, None, "doc"),  # web page
        (3, 3, "doc"),  # already a single page
        (2, 3, "unknown"),  # document not recorded (indexed before the library)
        (4, 5, "doc"),  # pages beyond the stored ones
    ],
)
def test_citation_pages_are_kept_when_the_library_cannot_help(
    library: Library, page_start: int | None, page_end: int | None, document_id: str
) -> None:
    quote = CheckedQuote("holds the key result", QuoteStatus.VERIFIED, 1.0, page_start, page_end)
    answer = _answer(quote, page_start=page_start, page_end=page_end, document_id=document_id)

    assert locate_quote_pages(answer, library) == answer


def test_the_library_is_read_only_when_a_page_can_be_narrowed(library: Library, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(document_id: str) -> list[str]:
        raise AssertionError("library read")

    monkeypatch.setattr(library, "get_texts", fail)
    answer = _answer(CheckedQuote("invented", QuoteStatus.NOT_FOUND, 0.0))
    single_page = _answer(_found("holds the key result"), page_start=3, page_end=3)

    assert locate_quote_pages(answer, library) == answer
    assert locate_quote_pages(_answer(), library) == _answer()
    assert locate_quote_pages(single_page, library) == single_page  # nothing to narrow down


def test_library_errors_leave_the_answer_unchanged(library: Library, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(document_id: str) -> list[str]:
        raise LibraryAccessError(Path("library.db"), "disk I/O error")

    monkeypatch.setattr(library, "get_texts", broken)
    answer = _answer(_found("holds the key result"))

    assert locate_quote_pages(answer, library) == answer
