"""Page attribution for chunks of a paginated document.

Chunking works on a document's full text, so a chunk only knows its character
offsets. For a PDF, the full text is the concatenation of its pages joined by a
fixed separator; knowing where each page starts in that text is enough to tell
which page(s) every chunk comes from, without changing the chunking algorithm.

A chunk may straddle a page break: it then reports both its first and its last
page ("pp. 3-4"), which is the honest citation for that passage. The range
covers the chunk's whole text, overlap prefix included, because that is the
text the language model reads and may quote.
"""

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import replace

from notabene.processing.chunking import TextChunk

PAGE_SEPARATOR: str = "\n\n"
"""Separator used by the PDF extractor between consecutive pages."""


def compute_page_starts(page_texts: Sequence[str], separator: str = PAGE_SEPARATOR) -> list[int]:
    """Return the offset at which each page begins in ``separator.join(page_texts)``.

    Args:
        page_texts: Text of every page, in order (empty pages included).
        separator: String inserted between consecutive pages.

    Returns:
        One strictly increasing offset per page; the first is always 0.
    """
    starts: list[int] = []
    offset = 0
    for text in page_texts:
        starts.append(offset)
        offset += len(text) + len(separator)
    return starts


def _page_at(page_starts: Sequence[int], offset: int) -> int:
    """Return the 1-indexed page containing ``offset``.

    A separator belongs to the page it follows, so every offset maps to a page.
    """
    return bisect_right(page_starts, offset)


def page_range_for_span(
    full_text: str,
    page_starts: Sequence[int],
    start_offset: int,
    end_offset: int,
) -> tuple[int, int]:
    """Return the (first, last) 1-indexed pages covered by ``full_text[start_offset:end_offset]``.

    Leading and trailing whitespace is ignored, so that a chunk ending with the
    blank separator before a page break is not attributed to the next page.

    Args:
        full_text: Text the offsets refer to.
        page_starts: Output of :func:`compute_page_starts` for that text.
        start_offset: Start of the span (inclusive).
        end_offset: End of the span (exclusive); must be greater than ``start_offset``.

    Returns:
        A ``(page_start, page_end)`` tuple with ``page_start <= page_end``.
    """
    span = full_text[start_offset:end_offset]
    stripped = span.strip()
    if stripped:
        first = start_offset + (len(span) - len(span.lstrip()))
        last = start_offset + len(span.rstrip()) - 1
    else:
        first, last = start_offset, end_offset - 1
    return _page_at(page_starts, first), _page_at(page_starts, last)


def assign_pages(
    chunks: Sequence[TextChunk],
    full_text: str,
    page_texts: Sequence[str],
    separator: str = PAGE_SEPARATOR,
) -> list[TextChunk]:
    """Return copies of ``chunks`` with ``page_start`` and ``page_end`` filled in.

    The range covers the whole chunk text: its overlap prefix (copied from the
    end of the previous chunk, possibly from the previous page) plus its core.
    Since that text is ``full_text[end_offset - len(text):end_offset]``, the
    overlap length need not be known here.

    Args:
        chunks: Chunks produced by ``chunk_text(full_text)``.
        full_text: The text that was chunked.
        page_texts: Text of every page, such that ``separator.join(page_texts) == full_text``.
        separator: String inserted between consecutive pages.

    Returns:
        New TextChunk objects, in the same order, carrying their page range.

    Raises:
        ValueError: If ``full_text`` is not the pages joined by ``separator``,
            since every page number would then be wrong.
    """
    if separator.join(page_texts) != full_text:
        raise ValueError("full_text does not match the given pages joined by the separator")

    page_starts = compute_page_starts(page_texts, separator)
    paged: list[TextChunk] = []
    for chunk in chunks:
        text_start = chunk.end_offset - len(chunk.text)
        first, last = page_range_for_span(full_text, page_starts, text_start, chunk.end_offset)
        paged.append(replace(chunk, page_start=first, page_end=last))
    return paged


def format_page_range(page_start: int | None, page_end: int | None) -> str | None:
    """Format a page range for display: ``"p. 3"``, ``"pp. 3–4"``, or None when unknown."""
    if page_start is None:
        return None
    if page_end is None or page_end == page_start:
        return f"p. {page_start}"
    return f"pp. {page_start}–{page_end}"


def format_chunk_location(page_start: int | None, page_end: int | None, chunk_index: int) -> str:
    """Describe where a chunk sits: its page range when known, otherwise its chunk number.

    Web pages and documents indexed before pages were recorded have no page
    range, so they fall back to ``"chunk #N"``.
    """
    return format_page_range(page_start, page_end) or f"chunk #{chunk_index}"
