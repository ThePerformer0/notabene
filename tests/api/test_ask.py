"""Tests of the /ask route: retrieval, grounded answer, checked quotes."""

from fastapi.testclient import TestClient
import pytest

from notabene.generation import MAX_CONTEXT_CHUNKS
from notabene.library import Library, LibraryAccessError
from notabene.storage import SearchResult
from tests.api.conftest import PAGE_TEXTS, FakeResources, assert_error, rag_reply, record

CHUNK_TEXT = "\n\n".join(PAGE_TEXTS)  # one chunk spanning both pages
VERIFIED = "the sparse model matches the dense baseline within one point"
INVENTED = "sparse attention was first proposed by the authors in this very paper"


def _result(document_id: str = "a" * 64, text: str = CHUNK_TEXT, chunk_index: int = 0) -> SearchResult:
    return SearchResult(
        document_id=document_id,
        source="sparse.pdf",
        source_type="pdf",
        title="Sparse Attention",
        author="Doe",
        chunk_index=chunk_index,
        text=text,
        score=0.9,
        distance=0.1,
        page_start=1,
        page_end=2,
    )


@pytest.fixture
def answered(resources: FakeResources, library: Library) -> FakeResources:
    record(library)
    resources.search_results = [_result()]
    resources.backend_double.replies = [
        rag_reply("Sparse attention matches dense attention [Source 1].", [(1, VERIFIED), (1, INVENTED)])
    ]
    return resources


def test_answer_with_checked_quotes(client: TestClient, answered: FakeResources) -> None:
    response = client.post("/ask", json={"question": "  Does sparse attention hurt accuracy?  "})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["answer"] == "Sparse attention matches dense attention [Source 1]."
    assert body["model"] == "fake-model"
    assert body["context_chunks_used"] == 1
    assert body["verified_quote_rate"] == 0.5

    [citation] = body["citations"]
    assert citation["source_number"] == 1
    assert citation["document_id"] == "a" * 64
    assert citation["title"] == "Sparse Attention"
    assert citation["source"] == "sparse.pdf"
    assert citation["chunk_index"] == 0
    assert (citation["page_start"], citation["page_end"]) == (1, 2)
    assert citation["excerpt"] == CHUNK_TEXT

    verified, invented = citation["quotes"]
    assert verified["text"] == VERIFIED
    assert verified["status"] == "verified"
    assert verified["score"] == 1.0
    assert (verified["page_start"], verified["page_end"]) == (2, 2)  # located through the library
    assert verified["found_in_source"] is None
    assert invented["status"] == "not_found"
    assert (invented["page_start"], invented["page_end"]) == (None, None)

    assert answered.retrieve_calls == [("Does sparse attention hurt accuracy?", MAX_CONTEXT_CHUNKS, None)]


def test_question_options_reach_the_retrieval(client: TestClient, answered: FakeResources) -> None:
    client.post("/ask", json={"question": "q", "top_k": 3, "source_type": "web"})
    assert answered.retrieve_calls == [("q", 3, "web")]


def test_misattributed_quote(client: TestClient, resources: FakeResources, library: Library) -> None:
    record(library)
    resources.search_results = [_result(text="Unrelated text about tokenizers.", chunk_index=1), _result()]
    resources.backend_double.replies = [rag_reply("Answer [Source 1].", [(1, VERIFIED)])]

    quote = client.post("/ask", json={"question": "q"}).json()["citations"][0]["quotes"][0]

    assert quote["status"] == "not_found"
    assert quote["found_in_source"] == 2


def test_answer_without_quotes_has_no_rate(client: TestClient, answered: FakeResources) -> None:
    answered.backend_double.replies = [rag_reply("Yes [Source 1].", [(1, "")])]
    body = client.post("/ask", json={"question": "q"}).json()
    assert body["verified_quote_rate"] is None


def test_no_passage_found(client: TestClient, resources: FakeResources) -> None:
    body = client.post("/ask", json={"question": "q"}).json()

    assert body["citations"] == []
    assert body["context_chunks_used"] == 0
    assert body["verified_quote_rate"] is None
    assert body["answer"].startswith("Aucune information")
    assert resources.backend_double.calls == 0


def test_without_a_reachable_model_nothing_is_searched(client: TestClient, answered: FakeResources) -> None:
    answered.backend_double.available = False
    assert_error(client.post("/ask", json={"question": "q"}), 503, "llm_unavailable")
    assert answered.retrieve_calls == []


def test_quotes_keep_chunk_pages_when_the_library_is_unavailable(client: TestClient, answered: FakeResources) -> None:
    answered.failures["library"] = LibraryAccessError("library.db", "locked")

    response = client.post("/ask", json={"question": "q"})

    assert response.status_code == 200
    quote = response.json()["citations"][0]["quotes"][0]
    assert quote["status"] == "verified"
    assert (quote["page_start"], quote["page_end"]) == (1, 2)


@pytest.mark.parametrize(
    ("body", "field"),
    [
        ({}, "question"),
        ({"question": "   "}, "question"),
        ({"question": "x" * 2001}, "question"),
        ({"question": "q", "top_k": 0}, "top_k"),
        ({"question": "q", "top_k": MAX_CONTEXT_CHUNKS + 1}, "top_k"),
        ({"question": "q", "source_type": "doc"}, "source_type"),
    ],
)
def test_invalid_questions(client: TestClient, answered: FakeResources, body: dict, field: str) -> None:
    error = assert_error(client.post("/ask", json=body), 422, "invalid_request")
    assert error["details"][0]["loc"] == ["body", field]
    assert "input" not in error["details"][0]  # the rejected value is not echoed back
    assert answered.retrieve_calls == []


def test_longest_question_and_widest_context_are_accepted(client: TestClient, answered: FakeResources) -> None:
    response = client.post("/ask", json={"question": "x" * 2000, "top_k": MAX_CONTEXT_CHUNKS})
    assert response.status_code == 200
