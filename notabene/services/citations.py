"""Narrowing down the page of each verified quote with the document library.

A chunk may straddle a page break, so its citation can only say "pp. 3–4".
Once a quote has been found in the chunk, looking it up in the stored page
texts of those pages gives the page it actually comes from. This is a
refinement: when the library cannot help (web page, document not recorded,
library unavailable), the chunk's pages are kept.
"""

import logging
from dataclasses import replace

from notabene.generation.rag_service import CheckedQuote, Citation, RAGAnswer
from notabene.library.exceptions import LibraryError
from notabene.library.store import Library
from notabene.processing.page_mapping import PAGE_SEPARATOR, compute_page_starts, page_range_for_span
from notabene.processing.quote_matching import QuoteStatus, match_quote

logger = logging.getLogger(__name__)


def locate_quote_pages(answer: RAGAnswer, library: Library) -> RAGAnswer:
    """Return ``answer`` with each found quote attributed to the page(s) it comes from.

    The chunk's text is first found in the stored text of its pages, then each
    quote found in the chunk is located inside it: a copy of the same words
    elsewhere on those pages is never used. Library errors are logged and
    leave the answer unchanged.
    """
    try:
        citations = [_locate_in_citation(citation, library) for citation in answer.citations]
    except LibraryError as err:
        logger.warning("Could not read page texts to locate quotes: %s", err)
        return answer
    return replace(answer, citations=citations)


def _locate_in_citation(citation: Citation, library: Library) -> Citation:
    if citation.page_start is None or citation.page_end is None or citation.page_start == citation.page_end:
        return citation  # unpaginated, or already a single page
    if all(quote.status is QuoteStatus.NOT_FOUND for quote in citation.quotes):
        return citation  # nothing to locate: spare the library read

    pages = library.get_texts(citation.document_id)[citation.page_start - 1 : citation.page_end]
    text = PAGE_SEPARATOR.join(pages)
    # Search only inside the chunk: the same words may also appear elsewhere on these pages.
    # Its surrounding whitespace is left out: a chunk may end with the blank separator
    # that follows its last page, which the joined pages do not include.
    chunk_text = citation.chunk_text.strip()
    chunk_offset = text.find(chunk_text)
    if chunk_offset == -1:
        # Document not recorded, pages missing, or index and library out of step: no guess.
        logger.info("Chunk %s#%d not found in its pages; keeping its page range", citation.document_id, citation.chunk_index)
        return citation
    starts = compute_page_starts(pages)
    quotes = tuple(
        _locate_quote(quote, chunk_text, chunk_offset, text, starts, citation.page_start)
        for quote in citation.quotes
    )
    return replace(citation, quotes=quotes)


def _locate_quote(
    quote: CheckedQuote, chunk_text: str, chunk_offset: int, text: str, page_starts: list[int], first_page: int
) -> CheckedQuote:
    match = match_quote(quote.text, chunk_text)  # same text as the first check: a not-found quote stays so
    if match.start is None or match.end is None:
        return quote
    first, last = page_range_for_span(text, page_starts, chunk_offset + match.start, chunk_offset + match.end)
    return replace(quote, page_start=first_page + first - 1, page_end=first_page + last - 1)
