"""Tests of the /documents routes, through the real ingestion and removal services."""

import pytest
from fastapi.testclient import TestClient

from notabene.api.routes.documents import DEFAULT_UPLOAD_NAME, upload_name
from notabene.library import Library
from tests.api.conftest import PAGE_TEXTS, FakeResources, assert_error, make_pdf, record

SUMMARY_REPLY = (
    '{"problem": "Long inputs are costly.", "method": "Sparse attention.", '
    '"key_result": "Matches the dense baseline.", "limitations": ""}'
)


def _upload(client: TestClient, data: bytes, filename: str = "sparse-attention.pdf"):
    return client.post("/documents", files={"file": (filename, data, "application/pdf")})


# ---------------------------------------------------------------- list / get


def test_list_is_empty_for_a_new_library(client: TestClient) -> None:
    response = client.get("/documents")
    assert response.status_code == 200
    assert response.json() == {"documents": []}


def test_list_returns_every_document_with_its_fields(client: TestClient, library: Library) -> None:
    record(library, "a" * 64, title="First")
    record(library, "b" * 64, title=None)

    documents = client.get("/documents").json()["documents"]

    assert {d["document_id"] for d in documents} == {"a" * 64, "b" * 64}
    first = next(d for d in documents if d["document_id"] == "a" * 64)
    assert first["title"] == "First"
    assert first["author"] == "Doe"
    assert first["source_type"] == "pdf"
    assert first["source"] == "sparse.pdf"
    assert first["page_count"] == 2
    assert first["char_count"] == len("\n\n".join(PAGE_TEXTS))
    assert first["chunk_count"] == 1
    assert first["added_at"]
    assert next(d for d in documents if d["document_id"] == "b" * 64)["title"] is None


def test_get_returns_one_document(client: TestClient, library: Library) -> None:
    record(library)
    response = client.get(f"/documents/{'a' * 64}")
    assert response.status_code == 200
    assert response.json()["title"] == "Sparse Attention"


def test_get_unknown_document_is_a_404(client: TestClient, library: Library) -> None:
    record(library)
    error = assert_error(client.get("/documents/" + "a" * 12), 404, "document_not_found")
    assert "a" * 12 in error["message"]  # prefixes are not resolved: the API takes full identifiers


# ---------------------------------------------------------------- upload


def test_upload_indexes_the_pdf_and_records_it(client: TestClient, library: Library, resources: FakeResources) -> None:
    response = _upload(client, make_pdf())

    assert response.status_code == 201, response.text
    body = response.json()
    assert body["already_indexed"] is False
    document = body["document"]
    assert document["source"] == "sparse-attention.pdf"
    assert document["title"] == "sparse-attention"  # no title in the PDF: the file name stands in
    assert document["page_count"] == 2
    assert document["chunk_count"] >= 1

    recorded = library.get_document(document["document_id"])
    assert recorded is not None
    assert library.get_texts(recorded.document_id)[1].startswith("On the benchmark")
    assert resources.collection().count() == document["chunk_count"]


def test_upload_keeps_the_title_of_the_pdf(client: TestClient) -> None:
    response = _upload(client, make_pdf(title="Sparse Attention at Scale"))
    assert response.json()["document"]["title"] == "Sparse Attention at Scale"


def test_uploading_the_same_pdf_again_changes_nothing(client: TestClient, resources: FakeResources) -> None:
    data = make_pdf()
    first = _upload(client, data).json()["document"]
    chunk_count = resources.collection().count()

    response = _upload(client, data, filename="renamed.pdf")

    assert response.status_code == 200
    body = response.json()
    assert body["already_indexed"] is True
    assert body["document"] == first  # the stored record, not the new file name
    assert resources.collection().count() == chunk_count
    assert len(client.get("/documents").json()["documents"]) == 1


def test_upload_keeps_only_the_bare_file_name(client: TestClient) -> None:
    response = _upload(client, make_pdf(), filename="C:\\Users\\me\\papers\\sparse.pdf")
    assert response.json()["document"]["source"] == "sparse.pdf"


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("paper.pdf", "paper.pdf"),
        ("../../etc/paper.pdf", "paper.pdf"),
        ("dir\\sub\\paper.pdf", "paper.pdf"),
        ("  paper.pdf  ", "paper.pdf"),
        ("", DEFAULT_UPLOAD_NAME),
        (None, DEFAULT_UPLOAD_NAME),
    ],
)
def test_upload_name(filename: str | None, expected: str) -> None:
    assert upload_name(filename) == expected


def test_a_file_that_is_not_a_pdf_is_refused(client: TestClient, library: Library, resources: FakeResources) -> None:
    error = assert_error(_upload(client, b"just some text, not a PDF"), 422, "pdf_unreadable")

    assert "notabene-upload" not in error["message"]  # the server's temporary path never leaks
    assert library.list_documents() == []
    assert resources.collection().count() == 0


def test_a_pdf_without_text_is_refused(client: TestClient, library: Library) -> None:
    assert_error(_upload(client, make_pdf(pages=[""])), 422, "pdf_empty")
    assert library.list_documents() == []


def test_a_file_over_the_limit_is_refused(settings, library: Library) -> None:
    from dataclasses import replace

    from notabene.api import create_app

    data = make_pdf()
    resources = FakeResources(replace(settings, max_upload_bytes=len(data) - 1))
    with TestClient(create_app(resources=resources)) as small_client:
        error = assert_error(_upload(small_client, data), 413, "upload_too_large")
    assert "MiB" in error["message"]
    assert library.list_documents() == []


def test_a_file_exactly_at_the_limit_is_accepted(settings) -> None:
    from dataclasses import replace

    from notabene.api import create_app

    data = make_pdf()
    resources = FakeResources(replace(settings, max_upload_bytes=len(data)))
    with TestClient(create_app(resources=resources)) as exact_client:
        assert _upload(exact_client, data).status_code == 201


def test_an_upload_without_a_file_is_invalid(client: TestClient) -> None:
    error = assert_error(client.post("/documents"), 422, "invalid_request")
    assert error["details"][0]["loc"] == ["body", "file"]


# ---------------------------------------------------------------- delete


def test_delete_removes_the_document_and_its_chunks(client: TestClient, library: Library, resources: FakeResources) -> None:
    document = _upload(client, make_pdf()).json()["document"]
    other = _upload(client, make_pdf(pages=["Another paper entirely."])).json()["document"]

    response = client.delete(f"/documents/{document['document_id']}")

    assert response.status_code == 200
    assert response.json() == {"document_id": document["document_id"], "chunks_removed": document["chunk_count"]}
    assert library.get_document(document["document_id"]) is None
    assert library.get_document(other["document_id"]) is not None
    assert resources.collection().count() == other["chunk_count"]


def test_delete_unknown_document_is_a_404(client: TestClient) -> None:
    assert_error(client.delete("/documents/" + "c" * 64), 404, "document_not_found")


def test_delete_document_known_only_to_the_index(client: TestClient, resources: FakeResources) -> None:
    # Indexed before the library existed: the index still holds its chunks.
    resources.collection().add(
        ids=["legacy_0"], embeddings=[[1.0, 0.0, 0.0, 0.0]], documents=["old"], metadatas=[{"document_id": "legacy"}]
    )

    response = client.delete("/documents/legacy")

    assert response.status_code == 200
    assert response.json()["chunks_removed"] == 1
    assert resources.collection().count() == 0


def test_delete_when_the_index_is_unavailable(client: TestClient, library: Library, resources: FakeResources) -> None:
    from notabene.storage import StorageError

    record(library)
    resources.failures["collection"] = StorageError("disk gone")
    assert_error(client.delete(f"/documents/{'a' * 64}"), 503, "index_unavailable")
    assert library.get_document("a" * 64) is not None


# ---------------------------------------------------------------- summary


def test_summary_of_a_document(client: TestClient, library: Library, resources: FakeResources) -> None:
    record(library)
    resources.backend_double.replies = [SUMMARY_REPLY]

    response = client.post(f"/documents/{'a' * 64}/summary")

    assert response.status_code == 200, response.text
    assert response.json() == {
        "document_id": "a" * 64,
        "model": "fake-model",
        "problem": "Long inputs are costly.",
        "method": "Sparse attention.",
        "key_result": "Matches the dense baseline.",
        "limitations": "—",
    }


def test_summary_of_an_unknown_document_is_a_404_even_without_a_model(
    client: TestClient, resources: FakeResources
) -> None:
    resources.backend_double.available = False
    assert_error(client.post("/documents/" + "c" * 64 + "/summary"), 404, "document_not_found")


def test_summary_without_a_reachable_model_is_a_503(client: TestClient, library: Library, resources: FakeResources) -> None:
    record(library)
    resources.backend_double.available = False
    resources.backend_double.replies = [SUMMARY_REPLY]

    assert_error(client.post(f"/documents/{'a' * 64}/summary"), 503, "llm_unavailable")
    assert resources.backend_double.calls == 0


def test_summary_when_the_model_never_returns_valid_json(client: TestClient, library: Library, resources: FakeResources) -> None:
    record(library)
    resources.backend_double.replies = ["I cannot do that."]

    assert_error(client.post(f"/documents/{'a' * 64}/summary"), 502, "llm_invalid_reply")
    assert resources.backend_double.calls == 2  # one corrective retry
