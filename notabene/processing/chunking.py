"""Text chunking module for NotaBene with natural boundary preservation.

This module splits long text documents into ordered, overlapping TextChunk
objects using a hierarchical strategy:
  1. Paragraph splitting (on double newlines).
  2. Sentence splitting (on punctuation and single newlines) for oversized paragraphs.
  3. Fixed-window fallback slicing for oversized unbroken tokens.
"""

from dataclasses import dataclass
import logging
import re

from notabene.processing.exceptions import (
    EmptyTextError,
    InvalidChunkConfigError,
)

logger = logging.getLogger("notabene.processing.chunking")

DEFAULT_CHUNK_SIZE: int = 1000  # characters
DEFAULT_CHUNK_OVERLAP: int = 150  # characters
_PARAGRAPH_SEPARATOR: str = "\n\n"
_SENTENCE_SEPARATOR_PATTERN: re.Pattern[str] = re.compile(r"(?<=[.!?])\s+|\n")


@dataclass(frozen=True)
class TextChunk:
    """Represents an extracted text chunk with position offsets.

    Attributes:
        index: 0-indexed sequential position of the chunk in the document.
        text: Full textual content of the chunk, including any overlap prefix.
        start_offset: Absolute start index of the core (non-overlapped) content in source text.
        end_offset: Absolute end index (exclusive) of the core content in source text.
        char_count: Total length of text (including overlap prefix).
        page_start: 1-indexed page where the chunk text (overlap prefix included)
            begins, or None when the source has no pages (web) or pages were not assigned.
        page_end: 1-indexed page where the chunk text ends, or None (see page_start).
    """

    index: int
    text: str
    start_offset: int
    end_offset: int
    char_count: int
    page_start: int | None = None
    page_end: int | None = None


def _split_with_offsets(text: str, separator: str, start: int, end: int) -> list[tuple[int, int]]:
    """Split text[start:end] on occurrences of separator using forward search.

    Uses sequential forward searching (str.find) with a monotonically advancing
    cursor to determine absolute character offset ranges in O(n) time.

    Args:
        text: Full source text.
        separator: String delimiter to split on (e.g. "\n\n").
        start: Start offset in text.
        end: End offset in text.

    Returns:
        List of contiguous (segment_start, segment_end) absolute offset tuples.
    """
    if start >= end:
        return []

    segments: list[tuple[int, int]] = []
    cursor = start
    sep_len = len(separator)

    while cursor < end:
        pos = text.find(separator, cursor, end)
        if pos == -1:
            segments.append((cursor, end))
            break

        segment_end = pos + sep_len
        if segment_end < end:
            if segment_end > cursor:
                segments.append((cursor, segment_end))
            cursor = segment_end
        else:
            segments.append((cursor, end))
            break

    return segments


def _split_sentences_with_offsets(
    text: str,
    pattern: re.Pattern[str],
    start: int,
    end: int,
) -> list[tuple[int, int]]:
    """Split text[start:end] into sentence segments using regex matching.

    Args:
        text: Full source text.
        pattern: Compiled regex pattern matching sentence boundaries.
        start: Start offset in text.
        end: End offset in text.

    Returns:
        List of contiguous (segment_start, segment_end) absolute offset tuples.
    """
    if start >= end:
        return []

    segments: list[tuple[int, int]] = []
    cursor = start

    for match in pattern.finditer(text, start, end):
        match_end = match.end()
        if match_end > cursor and match_end <= end:
            segments.append((cursor, match_end))
            cursor = match_end

    if cursor < end:
        segments.append((cursor, end))

    return segments


def _split_fixed_windows(start: int, end: int, chunk_size: int) -> list[tuple[int, int]]:
    """Split a range [start, end) into fixed-size contiguous windows of chunk_size.

    Used as a fallback for unbreakable text sequences without whitespace or punctuation.

    Args:
        start: Start offset.
        end: End offset.
        chunk_size: Maximum window length.

    Returns:
        List of contiguous (window_start, window_end) tuples.
    """
    segments: list[tuple[int, int]] = []
    cursor = start
    while cursor < end:
        next_cursor = min(cursor + chunk_size, end)
        segments.append((cursor, next_cursor))
        cursor = next_cursor
    return segments


def _greedy_merge(segments: list[tuple[int, int]], chunk_size: int) -> list[tuple[int, int]]:
    """Merge contiguous atomic segments into maximal core chunks without exceeding chunk_size.

    Args:
        segments: List of contiguous (start, end) atomic segment ranges.
        chunk_size: Maximum allowed length for a merged core chunk.

    Returns:
        List of merged (start, end) ranges.
    """
    if not segments:
        return []

    merged: list[tuple[int, int]] = []
    current_start, current_end = segments[0]

    for s, e in segments[1:]:
        if (e - current_start) <= chunk_size:
            current_end = e
        else:
            merged.append((current_start, current_end))
            current_start, current_end = s, e

    merged.append((current_start, current_end))
    return merged


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[TextChunk]:
    """Split long text into ordered TextChunk objects with overlap and boundary preservation.

    The algorithm operates hierarchically:
      1. Validates input text and configuration parameters.
      2. Splits text into paragraph segments.
      3. For any paragraph exceeding chunk_size, falls back to sentence splitting.
      4. For any sentence exceeding chunk_size, falls back to fixed-size slicing.
      5. Greedily merges contiguous atomic segments into core ranges (<= chunk_size).
      6. Attaches the overlap prefix to each chunk from index 1 onwards.

    Args:
        text: Source text to be chunked.
        chunk_size: Maximum character count for core chunk content (default: 1000).
        chunk_overlap: Number of characters from preceding chunk to prepend as context
            (default: 150). Must satisfy 0 <= chunk_overlap < chunk_size.

    Returns:
        A list of TextChunk objects covering the entire text.

    Raises:
        EmptyTextError: If text is empty or contains only whitespace.
        InvalidChunkConfigError: If chunk_size <= 0, chunk_overlap < 0,
            or chunk_overlap >= chunk_size.
    """
    if not isinstance(text, str) or not text.strip():
        logger.warning("Chunking rejected: input text is empty or blank")
        raise EmptyTextError()

    if chunk_size <= 0:
        logger.warning("Invalid chunk_size: %d (must be > 0)", chunk_size)
        raise InvalidChunkConfigError(f"chunk_size must be positive, got {chunk_size}")

    if chunk_overlap < 0:
        logger.warning("Invalid chunk_overlap: %d (must be >= 0)", chunk_overlap)
        raise InvalidChunkConfigError(f"chunk_overlap cannot be negative, got {chunk_overlap}")

    if chunk_overlap >= chunk_size:
        logger.warning(
            "Invalid overlap configuration: chunk_overlap (%d) >= chunk_size (%d)",
            chunk_overlap,
            chunk_size,
        )
        raise InvalidChunkConfigError(
            f"chunk_overlap ({chunk_overlap}) must be strictly less than chunk_size ({chunk_size})"
        )

    text_len = len(text)
    logger.debug("Chunking text of length %d (size=%d, overlap=%d)", text_len, chunk_size, chunk_overlap)

    # 1. Split into paragraphs
    para_segments = _split_with_offsets(text, _PARAGRAPH_SEPARATOR, 0, text_len)

    # 2. Hierarchical fallback for oversized paragraphs/sentences
    atomic_segments: list[tuple[int, int]] = []
    for p_start, p_end in para_segments:
        if (p_end - p_start) <= chunk_size:
            atomic_segments.append((p_start, p_end))
        else:
            sent_segments = _split_sentences_with_offsets(
                text, _SENTENCE_SEPARATOR_PATTERN, p_start, p_end
            )
            for s_start, s_end in sent_segments:
                if (s_end - s_start) <= chunk_size:
                    atomic_segments.append((s_start, s_end))
                else:
                    win_segments = _split_fixed_windows(s_start, s_end, chunk_size)
                    atomic_segments.extend(win_segments)

    # 3. Greedy merge of atomic segments into core ranges
    core_ranges = _greedy_merge(atomic_segments, chunk_size)

    # 4. Construct final TextChunk objects with overlap
    chunks: list[TextChunk] = []
    for idx, (start_i, end_i) in enumerate(core_ranges):
        overlap_prefix = text[max(0, start_i - chunk_overlap) : start_i]
        chunk_text_value = overlap_prefix + text[start_i:end_i]
        chunks.append(
            TextChunk(
                index=idx,
                text=chunk_text_value,
                start_offset=start_i,
                end_offset=end_i,
                char_count=len(chunk_text_value),
            )
        )

    logger.debug("Successfully generated %d text chunks", len(chunks))
    return chunks
