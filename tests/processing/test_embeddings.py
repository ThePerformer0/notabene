"""Unit tests for notabene.processing.embeddings module.

All SentenceTransformer model instances and encoding operations are fully mocked
to ensure fast, deterministic unit testing without downloading model weights or
requiring GPU hardware.
"""

from collections.abc import Generator
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from notabene.processing.chunking import TextChunk
from notabene.processing.embeddings import (
    DEFAULT_MODEL_NAME,
    EmbeddedChunk,
    _load_model,
    _resolve_device,
    embed_chunks,
    embed_query,
)
from notabene.processing.exceptions import (
    EmbeddingDimensionMismatchError,
    EmptyInputError,
    ModelLoadError,
)


@pytest.fixture(autouse=True)
def clear_model_cache() -> Generator[None, None, None]:
    """Fixture ensuring the LRU model cache is wiped before and after each test."""
    _load_model.cache_clear()
    yield
    _load_model.cache_clear()


@pytest.fixture
def sample_chunks() -> list[TextChunk]:
    """Provide a standard list of TextChunk objects for testing."""
    return [
        TextChunk(
            index=0,
            text="First chunk about academic retrieval systems.",
            start_offset=0,
            end_offset=46,
            char_count=46,
        ),
        TextChunk(
            index=1,
            text="Second chunk about vector index compression.",
            start_offset=46,
            end_offset=90,
            char_count=44,
        ),
    ]


class MockSentenceTransformer:
    """Mock implementation of SentenceTransformer producing deterministic vectors."""

    def __init__(self, model_name: str, device: str = "cpu", dimension: int = 16) -> None:
        self.model_name = model_name
        self.device = device
        self.dimension = dimension
        self.vector_dim = dimension
        self.encode_mock = MagicMock(side_effect=self._mock_encode)

    def get_sentence_embedding_dimension(self) -> int:
        return self.dimension

    def _mock_encode(
        self,
        sentences: list[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
    ) -> np.ndarray:
        # Produce normalized vectors with length equal to vector_dim
        num_sentences = len(sentences)
        raw_vecs = np.ones((num_sentences, self.vector_dim), dtype=np.float32)
        if normalize_embeddings:
            norms = np.linalg.norm(raw_vecs, axis=1, keepdims=True)
            raw_vecs = raw_vecs / norms
        return raw_vecs

    def encode(self, *args: object, **kwargs: object) -> np.ndarray:
        return self.encode_mock(*args, **kwargs)


def test_embed_chunks_returns_correct_count_and_dimension(
    sample_chunks: list[TextChunk], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that embed_chunks returns identical chunk count and matching vector dimension."""
    mock_model = MockSentenceTransformer(DEFAULT_MODEL_NAME)
    monkeypatch.setattr(
        "notabene.processing.embeddings.SentenceTransformer",
        lambda *args, **kwargs: mock_model,
    )

    embedded = embed_chunks(sample_chunks, batch_size=8)

    assert len(embedded) == len(sample_chunks)
    assert all(isinstance(ec, EmbeddedChunk) for ec in embedded)

    assert embedded[0].chunk == sample_chunks[0]
    assert embedded[0].embedding_dim == 16
    assert len(embedded[0].embedding) == 16
    assert embedded[0].model_name == DEFAULT_MODEL_NAME

    assert embedded[1].chunk == sample_chunks[1]
    assert embedded[1].embedding_dim == 16


def test_embed_chunks_applies_passage_prefix(
    sample_chunks: list[TextChunk], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that E5 passage prefix ('passage: ') is prepended to each chunk text."""
    mock_model = MockSentenceTransformer(DEFAULT_MODEL_NAME)
    monkeypatch.setattr(
        "notabene.processing.embeddings.SentenceTransformer",
        lambda *args, **kwargs: mock_model,
    )

    embed_chunks(sample_chunks, use_e5_prefixes=True)

    call_args, call_kwargs = mock_model.encode_mock.call_args
    encoded_texts = call_args[0]

    assert len(encoded_texts) == 2
    assert encoded_texts[0] == f"passage: {sample_chunks[0].text}"
    assert encoded_texts[1] == f"passage: {sample_chunks[1].text}"


def test_embed_query_applies_query_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that E5 query prefix ('query: ') is prepended to search queries."""
    mock_model = MockSentenceTransformer(DEFAULT_MODEL_NAME)
    monkeypatch.setattr(
        "notabene.processing.embeddings.SentenceTransformer",
        lambda *args, **kwargs: mock_model,
    )

    query_str = "What are dense embeddings?"
    result_vec = embed_query(query_str, use_e5_prefixes=True)

    call_args, _ = mock_model.encode_mock.call_args
    encoded_texts = call_args[0]

    assert encoded_texts == ["query: What are dense embeddings?"]
    assert len(result_vec) == 16


def test_embed_chunks_prefix_disabled(
    sample_chunks: list[TextChunk], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that disabling use_e5_prefixes transmits raw chunk text without prefixes."""
    mock_model = MockSentenceTransformer("other-bert-model")
    monkeypatch.setattr(
        "notabene.processing.embeddings.SentenceTransformer",
        lambda *args, **kwargs: mock_model,
    )

    embed_chunks(sample_chunks, model_name="other-bert-model", use_e5_prefixes=False)

    call_args, _ = mock_model.encode_mock.call_args
    encoded_texts = call_args[0]

    assert encoded_texts[0] == sample_chunks[0].text
    assert encoded_texts[1] == sample_chunks[1].text


def test_embed_chunks_empty_list_raises() -> None:
    """Verify that passing an empty list of chunks raises EmptyInputError."""
    with pytest.raises(EmptyInputError):
        embed_chunks([])


@pytest.mark.parametrize(
    "empty_query",
    [
        "",
        "   ",
        "\t\n",
    ],
)
def test_embed_query_empty_string_raises(empty_query: str) -> None:
    """Verify that passing an empty or whitespace-only query string raises EmptyInputError."""
    with pytest.raises(EmptyInputError):
        embed_query(empty_query)


def test_model_load_failure_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that constructor failures (OSError/ValueError) raise ModelLoadError."""

    def mock_constructor_fail(*args: object, **kwargs: object) -> None:
        raise OSError("Model checkpoint file not found on disk")

    monkeypatch.setattr(
        "notabene.processing.embeddings.SentenceTransformer",
        mock_constructor_fail,
    )

    with pytest.raises(ModelLoadError) as exc_info:
        _load_model("invalid/non-existent-model", "cpu")

    assert "invalid/non-existent-model" in str(exc_info.value)
    assert isinstance(exc_info.value.cause, OSError)


def test_embed_chunks_unexpected_exception_propagates(
    sample_chunks: list[TextChunk], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that unhandled system errors (e.g. MemoryError) propagate unwrapped."""
    mock_model = MockSentenceTransformer(DEFAULT_MODEL_NAME)

    def mock_encode_oom(*args: object, **kwargs: object) -> None:
        raise MemoryError("CUDA out of memory error")

    mock_model.encode_mock.side_effect = mock_encode_oom
    monkeypatch.setattr(
        "notabene.processing.embeddings.SentenceTransformer",
        lambda *args, **kwargs: mock_model,
    )

    with pytest.raises(MemoryError):
        embed_chunks(sample_chunks)


def test_model_is_cached_across_calls(
    sample_chunks: list[TextChunk], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that SentenceTransformer is instantiated only once across repeated calls."""
    constructor_mock = MagicMock(side_effect=lambda name, device: MockSentenceTransformer(name, device))
    monkeypatch.setattr(
        "notabene.processing.embeddings.SentenceTransformer",
        constructor_mock,
    )

    # Call twice with the same model parameters
    embed_chunks(sample_chunks, model_name=DEFAULT_MODEL_NAME, device="cpu")
    embed_chunks(sample_chunks, model_name=DEFAULT_MODEL_NAME, device="cpu")

    # Constructor must have been invoked exactly once thanks to @lru_cache
    constructor_mock.assert_called_once()


def test_embedding_dimension_mismatch_raises(
    sample_chunks: list[TextChunk], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that mismatched reported vs actual vector length raises EmbeddingDimensionMismatchError."""
    mock_model = MockSentenceTransformer(DEFAULT_MODEL_NAME)
    # Model reports dimension 384, but encode actually produces vectors of length 16
    mock_model.dimension = 384
    mock_model.vector_dim = 16

    monkeypatch.setattr(
        "notabene.processing.embeddings.SentenceTransformer",
        lambda *args, **kwargs: mock_model,
    )

    with pytest.raises(EmbeddingDimensionMismatchError) as exc_info:
        embed_chunks(sample_chunks)

    assert exc_info.value.expected_dim == 384
    assert exc_info.value.actual_dim == 16


def test_resolve_device_defaults_correctly(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify device selection logic: auto-detect CUDA/CPU or preserve explicit device string."""
    # When cuda is available -> "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert _resolve_device(None) == "cuda"

    # When cuda is not available -> "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert _resolve_device(None) == "cpu"

    # Explicit device overrides auto-detection
    cuda_mock = MagicMock()
    monkeypatch.setattr(torch.cuda, "is_available", cuda_mock)
    assert _resolve_device("cuda:1") == "cuda:1"
    assert _resolve_device("cpu") == "cpu"
    cuda_mock.assert_not_called()
