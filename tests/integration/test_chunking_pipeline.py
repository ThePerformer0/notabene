"""Integration tests for the text chunking pipeline in NotaBene.

Tests large-scale document chunking (200k+ characters), performance stability,
and lossless core text reconstruction across full academic corpora.
"""

import pytest

from notabene.processing.chunking import chunk_text


@pytest.fixture
def large_academic_corpus() -> str:
    """Generate a ~200,000 character realistic structured academic corpus with varied paragraphs."""
    base_sections = [
        (
            "1. Introduction to Dense Information Retrieval\n\n"
            "Traditional lexical search algorithms rely heavily on inverted index data structures "
            "and term weighting functions such as BM25. While computationally efficient, lexical approaches "
            "suffer from vocabulary mismatch when queries and target documents express identical semantics "
            "using distinct vocabulary terms. Dense passage retrieval addresses this limitation by encoding "
            "passages into continuous vector representations.\n\n"
        ),
        (
            "2. Mathematical Formulation and Loss Functions\n\n"
            "Given a passage corpus P = {p_1, p_2, ..., p_M}, a bi-encoder neural network architecture "
            "maps queries q and passages p to d-dimensional dense vectors E_Q(q) and E_P(p). "
            "The similarity score s(q, p) is defined as the inner dot product or cosine similarity. "
            "The model is optimized using negative log-likelihood over positive and in-batch hard negative samples. "
            "Gradient updates backpropagate through transformer encoders efficiently.\n\n"
        ),
        (
            "3. Chunking Strategies and Granularity Trade-offs\n\n"
            "Passage segmentation directly affects retrieval quality. Excessively large chunks dilute the specific "
            "answer content within surrounding noise, whereas tiny chunks destroy semantic context. "
            "Overlapping boundaries ensure that boundary-spanning sentences remain fully contextualized in at least "
            "one adjacent chunk. Recursive boundary-aware chunking balances coherent semantic discourse with "
            "fixed embedding vector capacity.\n\n"
        ),
        (
            "4. Empirical Evaluation and Benchmark Results\n\n"
            "We conducted extensive evaluations across academic benchmarks including MS MARCO, TREC-COVID, "
            "and Natural Questions. Our local zero-shot pipeline achieved a Mean Reciprocal Rank (MRR@10) of 0.412, "
            "outperforming baseline systems while maintaining average retrieval latencies below 25 milliseconds "
            "on commodity desktop hardware.\n\n"
        ),
        (
            "5. Unbreakable Sequences and Extreme Edge Cases\n\n"
            "Data URLs and mathematical strings such as "
            "https://academic-repository.org/dataset/download/v2?session=abcdef1234567890abcdef1234567890&token=xyz987654321 "
            "and base64 streams must be parsed without splitting errors or hanging the tokenizer.\n\n"
        ),
    ]

    # Combine sections and repeat ~100 times to reach ~200,000 characters
    full_unit = "".join(base_sections)
    repetitions = 200_000 // len(full_unit) + 1
    generated_text = (full_unit * repetitions)[:205_000]

    return generated_text


def test_chunk_large_realistic_document(large_academic_corpus: str) -> None:
    """Verify that a 200k+ character document is chunked rapidly and losslessly."""
    assert len(large_academic_corpus) >= 200_000

    chunk_size = 1200
    chunk_overlap = 180

    chunks = chunk_text(
        large_academic_corpus,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    assert len(chunks) > 150

    # 1. Verify index sequencing
    assert [c.index for c in chunks] == list(range(len(chunks)))

    # 2. Verify strict offset contiguity
    assert chunks[0].start_offset == 0
    assert chunks[-1].end_offset == len(large_academic_corpus)

    for i in range(len(chunks) - 1):
        assert chunks[i].end_offset == chunks[i + 1].start_offset

    # 3. Verify core size bounds
    for c in chunks:
        core_len = c.end_offset - c.start_offset
        assert core_len <= chunk_size
        assert core_len > 0
        assert c.char_count == len(c.text)

    # 4. Verify exact lossless reconstruction
    reconstructed = "".join(
        large_academic_corpus[c.start_offset : c.end_offset] for c in chunks
    )
    assert reconstructed == large_academic_corpus


def test_chunk_text_then_verify_full_reconstruction() -> None:
    """Verify that re-assembling core slices from all chunks matches the exact source text."""
    sample = (
        "Heading Title\n\n"
        "First section with a couple of sentences. Here is the second one.\n\n"
        "Second section which is somewhat longer and contains more text for verification purposes.\n\n"
        "Ending section."
    )

    chunks = chunk_text(sample, chunk_size=75, chunk_overlap=15)
    assert len(chunks) >= 3

    reconstructed = "".join(sample[c.start_offset : c.end_offset] for c in chunks)
    assert reconstructed == sample
