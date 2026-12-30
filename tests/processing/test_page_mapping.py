"""Tests for page attribution of chunks (notabene.processing.page_mapping)."""

import random

import pytest

from notabene.processing.chunking import TextChunk, chunk_text
from notabene.processing.page_mapping import (
    PAGE_SEPARATOR,
    assign_pages,
    compute_page_starts,
    format_chunk_location,
    format_page_range,
    page_range_for_span,
)


def _page_of_each_char(page_texts: list[str]) -> list[int]:
    """Independent oracle: build the joined text char by char, recording each char's page.

    Separator characters are attributed to the page they follow.
    """
    owners: list[int] = []
    for number, text in enumerate(page_texts, start=1):
        owners.extend([number] * len(text))
        if number < len(page_texts):
            owners.extend([number] * len(PAGE_SEPARATOR))
    return owners


def _chunk(full_text: str, start: int, end: int) -> TextChunk:
    text = full_text[start:end]
    return TextChunk(index=0, text=text, start_offset=start, end_offset=end, char_count=len(text))


# ---------------------------------------------------------------------------
# compute_page_starts
# ---------------------------------------------------------------------------


def test_compute_page_starts_matches_positions_in_joined_text() -> None:
    pages = ["abc", "defgh", "ij"]
    joined = PAGE_SEPARATOR.join(pages)

    starts = compute_page_starts(pages)

    assert starts == [0, 5, 12]
    assert [joined[s : s + len(p)] for s, p in zip(starts, pages)] == pages


def test_compute_page_starts_keeps_empty_pages_distinct() -> None:
    assert compute_page_starts(["abc", "", "", "d"]) == [0, 5, 7, 9]


# ---------------------------------------------------------------------------
# page_range_for_span
# ---------------------------------------------------------------------------


def test_span_inside_one_page() -> None:
    pages = ["first page text", "second page text"]
    full = PAGE_SEPARATOR.join(pages)
    starts = compute_page_starts(pages)

    assert page_range_for_span(full, starts, 0, 5) == (1, 1)
    second = full.index("second")
    assert page_range_for_span(full, starts, second, second + 6) == (2, 2)


def test_span_ending_with_page_separator_stays_on_its_page() -> None:
    pages = ["first page text", "second page text"]
    full = PAGE_SEPARATOR.join(pages)
    starts = compute_page_starts(pages)

    # The chunker keeps the "\n\n" separator at the end of a paragraph segment.
    assert page_range_for_span(full, starts, 0, starts[1]) == (1, 1)


def test_span_crossing_a_page_break_reports_both_pages() -> None:
    pages = ["first page text", "second page text", "third"]
    full = PAGE_SEPARATOR.join(pages)
    starts = compute_page_starts(pages)

    assert page_range_for_span(full, starts, 6, starts[1] + 3) == (1, 2)
    assert page_range_for_span(full, starts, 0, len(full)) == (1, 3)


def test_span_skips_empty_pages_between_text() -> None:
    pages = ["intro", "", "", "body"]
    full = PAGE_SEPARATOR.join(pages)
    starts = compute_page_starts(pages)

    assert page_range_for_span(full, starts, starts[3], len(full)) == (4, 4)
    assert page_range_for_span(full, starts, 0, len(full)) == (1, 4)


def test_span_ending_on_last_char_of_a_page_without_separator() -> None:
    """With no separator, the char right after a page is already on the next page."""
    pages = ["abc", "def"]
    full = "".join(pages)
    starts = compute_page_starts(pages, separator="")

    assert page_range_for_span(full, starts, 0, 3) == (1, 1)
    assert page_range_for_span(full, starts, 3, 6) == (2, 2)


def test_span_with_leading_whitespace_uses_first_visible_character() -> None:
    pages = ["page one", "   page two"]
    full = PAGE_SEPARATOR.join(pages)
    starts = compute_page_starts(pages)

    # Starts on the separator of page 1, but its first visible char is on page 2.
    assert page_range_for_span(full, starts, len("page one"), len(full)) == (2, 2)


def test_whitespace_only_span_still_maps_to_a_page() -> None:
    pages = ["text", "   ", "more"]
    full = PAGE_SEPARATOR.join(pages)
    starts = compute_page_starts(pages)

    assert page_range_for_span(full, starts, starts[1], starts[1] + 3) == (2, 2)


# ---------------------------------------------------------------------------
# assign_pages
# ---------------------------------------------------------------------------


def test_assign_pages_keeps_chunks_identical_except_pages() -> None:
    pages = ["alpha beta", "gamma delta"]
    full = PAGE_SEPARATOR.join(pages)
    chunks = [_chunk(full, 0, 12), _chunk(full, 12, len(full))]

    paged = assign_pages(chunks, full, pages)

    assert [(c.page_start, c.page_end) for c in paged] == [(1, 1), (2, 2)]
    for original, result in zip(chunks, paged):
        assert (result.index, result.text, result.start_offset, result.end_offset, result.char_count) == (
            original.index,
            original.text,
            original.start_offset,
            original.end_offset,
            original.char_count,
        )
    assert all(c.page_start is None for c in chunks), "input chunks must not be mutated"


def test_assign_pages_rejects_text_that_does_not_match_pages() -> None:
    with pytest.raises(ValueError):
        assign_pages([], "some other text", ["page one", "page two"])


def test_assign_pages_rejects_pages_joined_with_another_separator() -> None:
    pages = ["page one", "page two"]
    with pytest.raises(ValueError):
        assign_pages([], "\n".join(pages), pages)


def test_assign_pages_includes_the_overlap_prefix_from_the_previous_page() -> None:
    """The model reads the overlap prefix too, so a fact quoted from it must be cited
    with the page it really comes from (found by a real end-to-end run)."""
    pages = ["Photosynthesis turns light into sugar.", "Chess openings are studied."]
    full = PAGE_SEPARATOR.join(pages)
    core_start = full.index("Chess")
    overlap = full[core_start - 10 : core_start]
    chunk = TextChunk(
        index=1,
        text=overlap + full[core_start:],
        start_offset=core_start,
        end_offset=len(full),
        char_count=len(overlap) + len(full) - core_start,
    )

    [paged] = assign_pages([chunk], full, pages)

    assert (paged.page_start, paged.page_end) == (1, 2)


@pytest.mark.parametrize("seed", range(25))
def test_assign_pages_agrees_with_char_by_char_oracle_on_real_chunks(seed: int) -> None:
    """On random multi-page documents chunked for real, every visible character of a
    chunk's text (overlap included) must belong to a page in [page_start, page_end],
    and both bounds must be reached by some visible character."""
    rng = random.Random(seed)
    words = ["attention", "retrieval", "model.", "dense", "vector", "Results", "table", "x"]
    pages: list[str] = []
    for _ in range(rng.randint(1, 8)):
        if rng.random() < 0.15:
            pages.append("")
            continue
        paragraphs = [
            " ".join(rng.choice(words) for _ in range(rng.randint(1, 120))) for _ in range(rng.randint(1, 4))
        ]
        pages.append("\n\n".join(paragraphs))
    if not any(p.strip() for p in pages):
        pages.append("fallback page")
    full = PAGE_SEPARATOR.join(pages)
    owners = _page_of_each_char(pages)
    assert len(owners) == len(full)

    chunks = chunk_text(full, chunk_size=rng.choice([60, 200, 1000]), chunk_overlap=rng.choice([0, 20, 50]))
    paged = assign_pages(chunks, full, pages)

    for chunk in paged:
        # Locate the chunk text independently: it is the slice of full ending at end_offset.
        text_start = full.rindex(chunk.text, 0, chunk.end_offset)
        assert text_start + len(chunk.text) == chunk.end_offset
        visible = [owners[i] for i in range(text_start, chunk.end_offset) if not full[i].isspace()]
        assert chunk.page_start is not None and chunk.page_end is not None
        if visible:
            assert chunk.page_start == min(visible)
            assert chunk.page_end == max(visible)


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        (3, 3, "p. 3"),
        (3, None, "p. 3"),
        (3, 4, "pp. 3–4"),
        (None, None, None),
    ],
)
def test_format_page_range(start: int | None, end: int | None, expected: str | None) -> None:
    assert format_page_range(start, end) == expected


def test_format_chunk_location_prefers_pages_and_falls_back_to_chunk_number() -> None:
    assert format_chunk_location(7, 8, 12) == "pp. 7–8"
    assert format_chunk_location(None, None, 12) == "chunk #12"
