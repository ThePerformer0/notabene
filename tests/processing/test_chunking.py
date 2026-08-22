"""Unit tests for notabene.processing.chunking module."""

import pytest

from notabene.processing.chunking import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    TextChunk,
    chunk_text,
)
from notabene.processing.exceptions import (
    EmptyTextError,
    InvalidChunkConfigError,
)


@pytest.fixture
def multi_paragraph_text() -> str:
    """Fixture providing a structured multi-paragraph text."""
    return (
        "Paragraph one introduces the core concepts of information retrieval.\n\n"
        "Paragraph two discusses vector embeddings and distance metrics in high dimensions.\n\n"
        "Paragraph three highlights fast approximate nearest neighbor search techniques.\n\n"
        "Paragraph four summarizes the experimental findings and future directions."
    )


def test_chunk_text_simple_paragraphs(multi_paragraph_text: str) -> None:
    """Verify that multiple short paragraphs are merged into coherent chunks respecting chunk_size."""
    # With a chunk_size of 200, 4 paragraphs of ~80 chars each will produce 2-3 chunks
    chunks = chunk_text(multi_paragraph_text, chunk_size=200, chunk_overlap=30)

    assert len(chunks) > 1
    assert all(isinstance(c, TextChunk) for c in chunks)
    assert chunks[0].index == 0
    assert "Paragraph one introduces" in chunks[0].text
    assert "Paragraph four summarizes" in chunks[-1].text


def test_chunk_text_offsets_are_contiguous(multi_paragraph_text: str) -> None:
    """Verify that core ranges [start_offset, end_offset) are strictly contiguous and non-overlapping."""
    chunks = chunk_text(multi_paragraph_text, chunk_size=120, chunk_overlap=25)

    assert len(chunks) >= 2
    assert chunks[0].start_offset == 0
    assert chunks[-1].end_offset == len(multi_paragraph_text)

    for i in range(len(chunks) - 1):
        assert chunks[i].end_offset == chunks[i + 1].start_offset


def test_chunk_text_core_never_exceeds_chunk_size(multi_paragraph_text: str) -> None:
    """Verify that core content length (end_offset - start_offset) never exceeds chunk_size."""
    target_chunk_size = 100
    chunks = chunk_text(multi_paragraph_text, chunk_size=target_chunk_size, chunk_overlap=20)

    for chunk in chunks:
        core_length = chunk.end_offset - chunk.start_offset
        assert core_length <= target_chunk_size
        assert core_length > 0


def test_chunk_text_overlap_matches_previous_content(multi_paragraph_text: str) -> None:
    """Verify that overlap prefix for chunk i > 0 matches exactly the preceding text."""
    overlap = 35
    chunks = chunk_text(multi_paragraph_text, chunk_size=150, chunk_overlap=overlap)

    # Chunk 0 has no overlap prefix
    assert chunks[0].text == multi_paragraph_text[chunks[0].start_offset : chunks[0].end_offset]

    for i in range(1, len(chunks)):
        chunk = chunks[i]
        expected_overlap_len = min(overlap, chunk.start_offset)
        expected_prefix = multi_paragraph_text[chunk.start_offset - expected_overlap_len : chunk.start_offset]
        actual_prefix = chunk.text[:expected_overlap_len]

        assert actual_prefix == expected_prefix
        assert chunk.char_count == len(chunk.text)


def test_chunk_text_start_offset_content_matches(multi_paragraph_text: str) -> None:
    """Verify that text[start_offset:end_offset] is cleanly contained in chunk.text."""
    chunks = chunk_text(multi_paragraph_text, chunk_size=130, chunk_overlap=30)

    for chunk in chunks:
        core_text = multi_paragraph_text[chunk.start_offset : chunk.end_offset]
        assert chunk.text.endswith(core_text)


def test_chunk_text_oversized_paragraph_falls_back_to_sentences() -> None:
    """Verify that an oversized paragraph falls back to sentence boundary splitting."""
    long_single_paragraph = (
        "First sentence sets up the context. "
        "Second sentence adds significant theoretical background. "
        "Third sentence details the empirical methodology. "
        "Fourth sentence discusses limitations. "
        "Fifth sentence concludes the analysis."
    )

    # chunk_size smaller than the full paragraph, but larger than individual sentences
    chunks = chunk_text(long_single_paragraph, chunk_size=90, chunk_overlap=15)

    assert len(chunks) >= 3
    # Check that boundaries align with sentence endings (spaces after periods)
    for chunk in chunks[:-1]:
        core_text = long_single_paragraph[chunk.start_offset : chunk.end_offset]
        assert core_text.endswith(". ") or core_text.endswith(".")


def test_chunk_text_unbreakable_text_falls_back_to_fixed_windows() -> None:
    """Verify that unbreakable text (no punctuation or spaces) splits into fixed windows of chunk_size."""
    unbreakable_string = "A" * 350
    target_chunk_size = 100
    chunks = chunk_text(unbreakable_string, chunk_size=target_chunk_size, chunk_overlap=20)

    # 350 chars with chunk_size 100 -> 4 chunks (100, 100, 100, 50)
    assert len(chunks) == 4
    assert (chunks[0].end_offset - chunks[0].start_offset) == 100
    assert (chunks[1].end_offset - chunks[1].start_offset) == 100
    assert (chunks[2].end_offset - chunks[2].start_offset) == 100
    assert (chunks[3].end_offset - chunks[3].start_offset) == 50

    reconstructed = "".join(unbreakable_string[c.start_offset : c.end_offset] for c in chunks)
    assert reconstructed == unbreakable_string


@pytest.mark.parametrize(
    "empty_input",
    [
        "",
        "   ",
        "\n\n",
        "\t  \r\n",
    ],
)
def test_chunk_text_empty_text_raises(empty_input: str) -> None:
    """Verify that empty or whitespace-only text raises EmptyTextError."""
    with pytest.raises(EmptyTextError):
        chunk_text(empty_input)


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [
        (0, 0),
        (-10, 0),
        (100, -5),
        (100, 100),
        (100, 150),
    ],
)
def test_chunk_text_invalid_config_raises(chunk_size: int, chunk_overlap: int) -> None:
    """Verify that invalid configurations raise InvalidChunkConfigError."""
    sample = "Valid textual content for chunking."
    with pytest.raises(InvalidChunkConfigError):
        chunk_text(sample, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def test_chunk_text_indices_are_sequential(multi_paragraph_text: str) -> None:
    """Verify that chunk indices are strictly sequential starting from 0."""
    chunks = chunk_text(multi_paragraph_text, chunk_size=80, chunk_overlap=15)

    assert len(chunks) > 1
    indices = [c.index for c in chunks]
    assert indices == list(range(len(chunks)))
