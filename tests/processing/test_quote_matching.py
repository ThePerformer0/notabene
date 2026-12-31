"""Tests for checking model quotes against noisy PDF text."""

import pytest

from notabene.processing.quote_matching import (
    APPROXIMATE_THRESHOLD,
    QuoteMatch,
    QuoteStatus,
    match_quote,
    normalize_with_offsets,
)

# Text exactly as PyMuPDF extracts it from the demo corpus (RAG paper, page 1):
# ligatures, words cut at line ends, compounds split at line ends, an em dash.
RAG_PAGE_1 = (
    "Large pre-trained language models have been shown to store factual knowledge\n"
    "in their parameters, and achieve state-of-the-art results when \ufb01ne-tuned on down-\n"
    "stream NLP tasks. However, their ability to access and precisely manipulate knowl-\n"
    "edge is still limited, and hence on knowledge-intensive tasks, their performance\n"
    "lags behind task-speci\ufb01c architectures. Additionally, providing provenance for their\n"
    "decisions and updating their world knowledge remain open research problems. Pre-\n"
    "trained models with a differentiable access mechanism to explicit non-parametric\n"
    "memory have so far been only investigated for extractive downstream tasks. "
    "(RAG) \u2014 models which combine pre-trained parametric and non-parametric mem-\n"
    "ory for language generation."
)


def _passage(match: QuoteMatch, source: str = RAG_PAGE_1) -> str:
    assert match.start is not None and match.end is not None
    return source[match.start : match.end]


@pytest.mark.parametrize(
    "quote",
    [
        # Ligature "ﬁ" and word cut at a line end ("down-\nstream").
        "achieve state-of-the-art results when fine-tuned on downstream NLP tasks",
        # Word cut at a line end, copied as one word.
        "their ability to access and precisely manipulate knowledge is still limited",
        # Compound split at a line end ("Pre-\ntrained"), copied with its hyphen...
        "Pre-trained models with a differentiable access mechanism",
        # ... or without it.
        "pretrained models with a differentiable access mechanism",
        # Case, punctuation and typographic dash ignored.
        "LAGS BEHIND TASK-SPECIFIC ARCHITECTURES; additionally providing provenance",
        "(RAG) - models which combine pre-trained parametric and non-parametric memory",
    ],
)
def test_faithful_quotes_of_noisy_pdf_text_are_verified(quote: str) -> None:
    match = match_quote(quote, RAG_PAGE_1)

    assert match.status is QuoteStatus.VERIFIED
    assert match.score == 1.0


def test_accented_quotes_match_whichever_form_the_pdf_uses() -> None:
    """LaTeX and macOS PDFs often store "é" as "e" followed by a combining accent."""
    import unicodedata

    source = unicodedata.normalize("NFD", "Les résultats ont été décisifs pour l'équipe.")

    match = match_quote("Les résultats ont été décisifs", source)

    assert match.status is QuoteStatus.VERIFIED
    assert _passage(match, source) == unicodedata.normalize("NFD", "Les résultats ont été décisifs")


def test_verified_match_locates_the_passage_in_the_original_text() -> None:
    match = match_quote("precisely manipulate knowledge is still", RAG_PAGE_1)

    assert _passage(match) == "precisely manipulate knowl-\nedge is still"


def test_location_covers_ligatures_at_the_edges() -> None:
    match = match_quote("fine-tuned on downstream", RAG_PAGE_1)

    assert _passage(match) == "\ufb01ne-tuned on down-\nstream"


def test_a_slightly_reworded_quote_is_approximate() -> None:
    # One word changed out of ten ("store" -> "keep").
    quote = "pre-trained language models have been shown to keep factual knowledge in"

    match = match_quote(quote, RAG_PAGE_1)

    assert match.status is QuoteStatus.APPROXIMATE
    assert APPROXIMATE_THRESHOLD <= match.score < 1.0
    assert _passage(match) == "pre-trained language models have been shown to store factual knowledge\nin"


def test_an_approximate_quote_at_the_very_end_of_the_source() -> None:
    """The last window of the source is searched too."""
    quote = "models which combine pre-trained parametric and non-parametric memory for text generation"

    match = match_quote(quote, RAG_PAGE_1)

    assert match.status is QuoteStatus.APPROXIMATE
    assert match.score == pytest.approx(10 / 11)
    assert _passage(match) == "models which combine pre-trained parametric and non-parametric mem-\nory for language generation"


def test_a_trimmed_quote_with_a_skipped_word_is_approximate() -> None:
    quote = "decisions and updating their knowledge remain open research problems"  # "world" dropped

    match = match_quote(quote, RAG_PAGE_1)

    assert match.status is QuoteStatus.APPROXIMATE
    assert match.score == 1.0  # every quoted word is there, in order, but not consecutively
    assert _passage(match) == "decisions and updating their world knowledge remain open research problems"


@pytest.mark.parametrize(
    "quote",
    [
        "Les licornes vivent dans les bibliothèques numériques",  # invented
        "language models never store any factual knowledge whatsoever in their weights",  # reworded too much
        "models factual have language knowledge store shown",  # right words, wrong order
    ],
)
def test_invented_or_heavily_changed_quotes_are_not_found(quote: str) -> None:
    match = match_quote(quote, RAG_PAGE_1)

    assert match.status is QuoteStatus.NOT_FOUND
    assert match.score < APPROXIMATE_THRESHOLD
    assert match.start is None and match.end is None


def test_short_quotes_are_never_approximate() -> None:
    """Seven words with one changed: in a short quote that word is often the one that matters."""
    match = match_quote("been shown to store factual memory in", RAG_PAGE_1)

    assert match.status is QuoteStatus.NOT_FOUND
    assert match.score == pytest.approx(6 / 7)


def test_short_quotes_can_be_verified() -> None:
    assert match_quote("non-parametric memory", RAG_PAGE_1).status is QuoteStatus.VERIFIED


def test_words_must_match_whole_not_as_fragments() -> None:
    """"ledge is" must not be found inside "knowl-\\nedge is": words are compared whole."""
    assert match_quote("tasks their performance lags", RAG_PAGE_1).status is QuoteStatus.VERIFIED
    assert match_quote("ledge is still limited", RAG_PAGE_1).status is QuoteStatus.NOT_FOUND


@pytest.mark.parametrize("quote", ["", "   ", "« … »"])
def test_quotes_without_words_are_not_found(quote: str) -> None:
    assert match_quote(quote, RAG_PAGE_1) == QuoteMatch(QuoteStatus.NOT_FOUND, 0.0)


def test_quote_longer_than_the_source() -> None:
    match = match_quote("one two three four five six", "one two three")

    assert match.status is QuoteStatus.NOT_FOUND
    assert match.score == 0.5


def test_empty_source() -> None:
    assert match_quote("some quote here", "").status is QuoteStatus.NOT_FOUND


class TestNormalizeWithOffsets:
    def test_offsets_point_back_to_the_original_characters(self) -> None:
        text = "  The \ufb01rst  knowl\u00ad\n edge\u2011base  "

        normalized, offsets = normalize_with_offsets(text)

        assert normalized == "the first knowledgebase"
        assert len(offsets) == len(normalized)
        assert [text[o] for o in offsets[:4]] == ["T", "h", "e", " "]
        # Both letters of the ligature come from the ligature character.
        assert text[offsets[4]] == text[offsets[5]] == "\ufb01"
        assert offsets == sorted(offsets)

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("well-\nknown", "wellknown"),
            ("well - known", "well - known"),  # a spaced dash is not a hyphen in a word
            ("2019-2020", "2019-2020"),  # nor between numbers
            # Only letter-letter is rejoined: "4D-" then "61" are a figure label and a number
            # (seen in the demo corpus), and "1-bit" keeps its parts.
            ("Arithmetic 4D-\n61", "arithmetic 4d- 61"),
            ("a 1-bit model", "a 1-bit model"),
            ("end-", "end-"),
            ("-start", "-start"),
            ("a\u2010b", "ab"),  # Unicode hyphen
            ("infor\u00ad\nmation", "information"),  # soft hyphen at a line end
            ("d\u00e9cisif", "decisif"),  # accent inside the letter...
            ("de\u0301cisif", "decisif"),  # ... or as a separate combining mark
            ("Stra\u00dfe", "strasse"),  # case folding may lengthen the text
        ],
    )
    def test_hyphens_and_case(self, text: str, expected: str) -> None:
        assert normalize_with_offsets(text)[0] == expected


# --- Cases where one word changes the meaning (second review) -----------------

SIGNIFICANCE = "Overall, the results are statistically significant across all four datasets we tested."


@pytest.mark.parametrize(
    ("quote", "source"),
    [
        # The model adds a negation...
        ("the results are not statistically significant across all four datasets", SIGNIFICANCE),
        ("les résultats ne sont pas significatifs sur les quatre jeux de données testés",
         "Au total, les résultats sont significatifs sur les quatre jeux de données testés."),
        # ... or drops one.
        ("the results are statistically significant across all four datasets",
         SIGNIFICANCE.replace("are statistically", "are not statistically")),
        # A number differs.
        ("the results are statistically significant across all five datasets we tested",
         SIGNIFICANCE.replace("four", "5")),
        ("the model improves accuracy by 4.2 points on the full benchmark suite",
         "Overall the model improves accuracy by 2.4 points on the full benchmark suite."),
    ],
)
def test_a_changed_negation_or_number_is_never_approximate(quote: str, source: str) -> None:
    match = match_quote(quote, source)

    assert match.status is QuoteStatus.NOT_FOUND
    assert match.score >= APPROXIMATE_THRESHOLD  # close enough in words, yet not the same claim


def test_a_harmless_change_is_still_approximate() -> None:
    quote = "the results are clearly significant across all four datasets we tested"

    assert match_quote(quote, SIGNIFICANCE).status is QuoteStatus.APPROXIMATE


def test_differences_outside_the_matched_passage_do_not_count() -> None:
    """A negation in the source just before the passage is not a change made by the model."""
    source = "This is not new. The encoder maps every input sentence to a fixed vector of real numbers here."
    quote = "The encoder maps every input sentence to a single vector of real numbers"

    assert match_quote(quote, source).status is QuoteStatus.APPROXIMATE


@pytest.mark.parametrize(
    ("quote", "source", "status"),
    [
        ("accuracy changed by 2.1 points", "accuracy changed by \u22122.1 points", QuoteStatus.NOT_FOUND),
        ("accuracy changed by -2.1 points", "accuracy changed by 2.1 points", QuoteStatus.NOT_FOUND),
        ("accuracy changed by -2.1 points", "accuracy changed by \u22122.1 points", QuoteStatus.VERIFIED),
        ("the years 2019-2020", "during the years 2019\u20132020", QuoteStatus.VERIFIED),  # a range, not a sign
    ],
)
def test_the_sign_of_a_number_counts(quote: str, source: str, status: QuoteStatus) -> None:
    assert match_quote(quote, source).status is status


def test_en_dashes_inside_words_match_hyphens() -> None:
    source = "We evaluate on the WMT 2014 English\u2013to\u2013German translation task."

    assert match_quote("English-to-German translation task", source).status is QuoteStatus.VERIFIED


ATTENTION = "The model achieves 28.4 BLEU on the WMT 2014 English-to-German translation task, improving results."


@pytest.mark.parametrize(
    "quote",
    ["achieves 28.4 BLEU \u2026 translation task", "achieves 28.4 BLEU [...] translation task", "The model ... task, improving"],
)
def test_a_quote_shortened_with_an_ellipsis_is_verified(quote: str) -> None:
    match = match_quote(quote, ATTENTION)

    assert match.status is QuoteStatus.VERIFIED
    assert _passage(match, ATTENTION).startswith(quote.split()[0])
    assert _passage(match, ATTENTION).endswith(quote.split()[-1])


@pytest.mark.parametrize(
    "quote",
    [
        "translation task \u2026 achieves 28.4 BLEU",  # parts in the wrong order
        "achieves 28.4 BLEU \u2026 summarization task",  # a part missing
    ],
)
def test_an_elided_quote_needs_every_part_in_order(quote: str) -> None:
    assert match_quote(quote, ATTENTION).status is QuoteStatus.NOT_FOUND


def test_an_elided_quote_never_reuses_words() -> None:
    """The second part is searched after the first: "task … task" needs two occurrences."""
    assert match_quote("translation task \u2026 translation task", ATTENTION).status is QuoteStatus.NOT_FOUND


def test_scripts_written_without_spaces_match_inside_sentences() -> None:
    source = "本研究では新しい手法を提案し、実験により有効性を確認した。"

    match = match_quote("新しい手法を提案し", source)

    assert match.status is QuoteStatus.VERIFIED
    assert _passage(match, source) == "新しい手法を提案し"
    # One character differs ("old" instead of "new"): never approximate in such scripts.
    changed = match_quote("本研究では古い手法を提案し、実験により有効性を確認した", source)
    assert changed.status is QuoteStatus.NOT_FOUND
    assert changed.score >= APPROXIMATE_THRESHOLD
