"""Checking that a passage quoted by a language model really comes from a source text.

A RAG answer lists, for each source it cites, sentences the model claims to
have copied word for word. This module checks the claim without any model:
the quote's words are looked up in the source text after both are normalized,
because text extracted from PDFs is noisy and a faithful quote rarely matches
it character for character:

- ligatures and compatibility characters are decomposed (``ﬁ`` → ``fi``);
- accents are ignored, because PDFs store them either inside the letter
  (``é``) or as a separate combining mark after it (``e`` + ``◌́``);
- case is ignored, and so is punctuation (only words are compared);
- hyphens inside words are ignored, so that a word cut at a line end
  (``infor-\\nmation``, or with an invisible soft hyphen), a compound split the same way (``Pre-\\ntrained``) and
  its copy by the model (``information``, ``pre-trained``) compare equal.

A quote is *verified* when its words appear in the source, consecutively and
in order (or, for a quote shortened with an ellipsis, each part does);
*approximate* when most of them do (the model trimmed or slightly reworded the
passage) and no negation or number differs (never for scripts written without
spaces, compared character by character); *not found* otherwise, which
usually means the model made it up.
"""

import math
import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from enum import StrEnum

APPROXIMATE_THRESHOLD: float = 0.8
"""Share of the quote's words found in order in the source to call it approximate."""

MIN_APPROXIMATE_WORDS: int = 8
"""Shorter quotes are verified or not found.

In a short quote one different word is often the one that matters (a number,
a negation): "chunk 0" quoted from a passage saying "chunk 1" is 4 words out
of 5, yet not a near copy.
"""

WINDOW_SLACK: float = 0.25
"""Extra source words allowed around an approximate match, as a share of the quote's length."""

_HYPHENS: frozenset[str] = frozenset("-\u00ad\u2010\u2011\u2012\u2013\u2212")
"""Characters read as a hyphen: hyphen-minus, soft hyphen, hyphen, non-breaking hyphen,
figure dash, en dash (``English–to–German``) and minus sign (``−2.1``).

Between two letters they join the parts of a word; elsewhere they stay a ``-``.
The em dash is left out: written without spaces, it separates words.
"""

_NO_SPACE_SCRIPTS: str = "\u0e00-\u0e7f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
"""Thai, kana and CJK ideographs: scripts written without spaces between words."""

_WORD = re.compile(rf"[{_NO_SPACE_SCRIPTS}]|(?:(?<!\w)-(?=\d))?[^\W{_NO_SPACE_SCRIPTS}]+")
"""A word: one character of a script written without spaces (its words cannot be
told apart, so each character counts as a word), or a run of word characters,
with the minus sign of a negative number kept (``-2`` is not ``2``)."""

_NO_SPACE_CHAR = re.compile(rf"[{_NO_SPACE_SCRIPTS}]")

_ELLIPSIS = re.compile(r"\.{3,}|\u2026")

_MEANING_WORDS: frozenset[str] = frozenset(
    {
        # English (contractions split into "isn" + "t")
        "not", "no", "never", "none", "nor", "neither", "nothing", "without", "cannot", "t",
        # French
        "ne", "pas", "jamais", "aucun", "aucune", "sans", "non", "ni", "rien", "nul", "nulle",
    }
)
"""Words that reverse a statement: a quote differing by one of them is not a near copy."""


class QuoteStatus(StrEnum):
    """Outcome of checking a quote against its source."""

    VERIFIED = "verified"
    APPROXIMATE = "approximate"
    NOT_FOUND = "not_found"


@dataclass(frozen=True)
class QuoteMatch:
    """Result of :func:`match_quote`.

    Attributes:
        status: Whether the quote was found, nearly found, or not found.
        score: Share of the quote's words matched in order, from 0.0 to 1.0
            (1.0 for a verified quote).
        start: Offset in the source text where the matched passage starts,
            or None when the quote was not found.
        end: Offset (exclusive) where the matched passage ends, or None.
    """

    status: QuoteStatus
    score: float
    start: int | None = None
    end: int | None = None


@dataclass(frozen=True)
class _Word:
    text: str
    start: int
    end: int


def normalize_with_offsets(text: str) -> tuple[str, list[int]]:
    """Normalize ``text`` for comparison, keeping track of where each character came from.

    Returns:
        The normalized text (compatibility-decomposed, without accents,
        case-folded, in-word hyphens removed, whitespace collapsed to single
        spaces and stripped) and, for each of its characters, the offset in
        ``text`` of the character it comes from.
    """
    chars: list[tuple[str, int]] = []
    for offset, char in enumerate(text):
        if char in _HYPHENS:
            chars.append(("-", offset))
            continue
        # Each character is decomposed on its own, so that every output character
        # maps back to one input character; dropping the combining marks then makes
        # "é" and "e" + U+0301 equal, whichever form the text uses.
        for normalized in unicodedata.normalize("NFKD", char).casefold():
            if not unicodedata.combining(normalized):
                chars.append((normalized, offset))

    out: list[str] = []
    offsets: list[int] = []
    i = 0
    while i < len(chars):
        char, offset = chars[i]
        if char.isspace():
            j = i
            while j < len(chars) and chars[j][0].isspace():
                j += 1
            if out and j < len(chars):
                out.append(" ")
                offsets.append(offset)
            i = j
            continue
        if char == "-" and out and out[-1].isalpha():
            j = i + 1
            while j < len(chars) and chars[j][0].isspace():
                j += 1
            if j < len(chars) and chars[j][0].isalpha():
                i = j  # join the two parts of the word
                continue
        out.append(char)
        offsets.append(offset)
        i += 1
    return "".join(out), offsets


def _words(text: str) -> list[_Word]:
    """Split ``text`` into normalized words, each with its span in ``text``."""
    normalized, offsets = normalize_with_offsets(text)
    return [
        _Word(m.group(), offsets[m.start()], offsets[m.end() - 1] + 1) for m in _WORD.finditer(normalized)
    ]


def _find_consecutive(needle: list[str], haystack: list[str], start: int = 0) -> int:
    """Return the index where ``needle`` appears in ``haystack`` as a run (from ``start``), or -1."""
    size = len(needle)
    first = needle[0]
    for i in range(start, len(haystack) - size + 1):
        if haystack[i] == first and haystack[i : i + size] == needle:
            return i
    return -1


def _changes_meaning(word: str) -> bool:
    """True for words whose change alters what a passage states: negations and numbers."""
    return word in _MEANING_WORDS or any(char.isdigit() for char in word)


def _match_elided(quote: str, source_words: list[str], source_spans: list[_Word]) -> QuoteMatch | None:
    """Verify a quote shortened with an ellipsis: each part must appear, in order.

    Returns None when the quote has no ellipsis or a part is missing.
    """
    parts = [[w.text for w in _words(part)] for part in _ELLIPSIS.split(quote)]
    parts = [part for part in parts if part]
    if len(parts) < 2:
        return None
    position, first = 0, -1
    for part in parts:
        found = _find_consecutive(part, source_words, position)
        if found == -1:
            return None
        if first == -1:
            first = found
        position = found + len(part)
    return QuoteMatch(QuoteStatus.VERIFIED, 1.0, source_spans[first].start, source_spans[position - 1].end)


def match_quote(quote: str, source: str) -> QuoteMatch:
    """Check whether ``quote`` was copied from ``source``.

    A quote shortened with an ellipsis (``…`` or ``...``) is verified when each
    of its parts appears in the source, in order. A quote is approximate only
    if no differing word is a negation or a number, on either side: "not
    significant" quoted as "significant" says the opposite.

    Args:
        quote: Passage the model claims to have copied.
        source: Text it claims to have copied it from (a chunk, or pages).

    Returns:
        A :class:`QuoteMatch`; its span locates the passage in ``source``.
    """
    quote_words = [w.text for w in _words(quote)]
    if not quote_words:
        return QuoteMatch(QuoteStatus.NOT_FOUND, 0.0)
    source_spans = _words(source)
    source_words = [w.text for w in source_spans]

    position = _find_consecutive(quote_words, source_words)
    if position != -1:
        last = position + len(quote_words) - 1
        return QuoteMatch(QuoteStatus.VERIFIED, 1.0, source_spans[position].start, source_spans[last].end)
    elided = _match_elided(quote, source_words, source_spans)
    if elided is not None:
        return elided

    # Best window of the source: the one sharing the most words with the quote, in order.
    size = len(quote_words)
    window = math.ceil(size * (1 + WINDOW_SLACK))
    best_matched, best_start, best_first, best_last = 0, 0, -1, -1
    for start in range(max(1, len(source_words) - window + 1)):
        candidate = source_words[start : start + window]
        blocks = [b for b in SequenceMatcher(None, quote_words, candidate, autojunk=False).get_matching_blocks() if b.size]
        matched = sum(b.size for b in blocks)
        if matched > best_matched:
            best_matched, best_start = matched, start
            best_first = start + blocks[0].b
            best_last = start + blocks[-1].b + blocks[-1].size - 1

    score = best_matched / size
    if size < MIN_APPROXIMATE_WORDS or score < APPROXIMATE_THRESHOLD or _NO_SPACE_CHAR.search(quote):
        # Text without spaces is compared character by character, where one different
        # character (新しい "new" / 古い "old") can reverse the meaning: verified or nothing.
        return QuoteMatch(QuoteStatus.NOT_FOUND, score)

    # Words that differ: the quote's unmatched words, and the source's within the matched passage.
    candidate = source_words[best_start : best_start + window]
    differing: list[str] = []
    for tag, q1, q2, s1, s2 in SequenceMatcher(None, quote_words, candidate, autojunk=False).get_opcodes():
        if tag != "equal":
            differing += quote_words[q1:q2]
            differing += [w for j, w in enumerate(candidate[s1:s2], start=best_start + s1) if best_first <= j <= best_last]
    if any(_changes_meaning(word) for word in differing):
        return QuoteMatch(QuoteStatus.NOT_FOUND, score)
    return QuoteMatch(QuoteStatus.APPROXIMATE, score, source_spans[best_first].start, source_spans[best_last].end)
