"""Tests of the protections against hostile web pages, huge bodies and concurrent writes."""

from dataclasses import replace
import threading

from fastapi.testclient import TestClient
import pytest

from notabene.api import Settings, create_app
from notabene.api.app import MULTIPART_OVERHEAD_BYTES
from notabene.api.guards import host_without_port
from notabene.ingestion import compute_file_hash
from notabene.library import Library
from notabene.services import ingest_pdf, remove_document
from tests.api.conftest import FakeResources, assert_error, make_pdf, rag_reply, record

EVIL = "https://evil.example"
ALLOWED = "http://localhost:5173"


# ---------------------------------------------------------------- Host (DNS rebinding)


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("localhost", "localhost"),
        ("LocalHost:8000", "localhost"),
        ("127.0.0.1:8000", "127.0.0.1"),
        ("[::1]:8000", "[::1]"),
        ("[::1]", "[::1]"),
        ("[::1", "[::1"),
        (" example.com ", "example.com"),
    ],
)
def test_host_without_port(header: str, expected: str) -> None:
    assert host_without_port(header) == expected


def test_unknown_host_is_refused(client: TestClient) -> None:
    assert_error(client.get("/health", headers={"host": "rebound.evil.example"}), 400, "untrusted_host")


def test_allowed_host_with_a_port_is_served(client: TestClient) -> None:
    assert client.get("/health", headers={"host": "localhost:8000"}).status_code == 200


def test_any_host_when_configured(settings: Settings) -> None:
    resources = FakeResources(replace(settings, allowed_hosts=("*",)))
    with TestClient(create_app(resources=resources)) as any_client:
        assert any_client.get("/health", headers={"host": "api.example"}).status_code == 200


def test_default_settings_serve_only_the_local_machine(settings: Settings) -> None:
    resources = FakeResources(replace(settings, allowed_hosts=Settings().allowed_hosts))
    with TestClient(create_app(resources=resources), base_url="http://127.0.0.1") as local_client:
        assert local_client.get("/health").status_code == 200
        assert_error(local_client.get("/health", headers={"host": "testserver"}), 400, "untrusted_host")


# ---------------------------------------------------------------- Origin (cross-site requests)


def test_cross_site_question_is_refused_before_any_work(client: TestClient, resources: FakeResources) -> None:
    assert_error(client.post("/ask", json={"question": "q"}, headers={"Origin": EVIL}), 403, "forbidden_origin")
    assert resources.retrieve_calls == []


def test_cross_site_form_upload_is_refused(client: TestClient, library: Library) -> None:
    response = client.post("/documents", files={"file": ("x.pdf", make_pdf())}, headers={"Origin": EVIL})
    assert_error(response, 403, "forbidden_origin")
    assert library.list_documents() == []


def test_cross_site_delete_is_refused(client: TestClient, library: Library) -> None:
    record(library)
    assert_error(client.delete(f"/documents/{'a' * 64}", headers={"Origin": EVIL}), 403, "forbidden_origin")
    assert library.get_document("a" * 64) is not None


def test_allowed_origin_and_no_origin_pass(client: TestClient, resources: FakeResources) -> None:
    assert client.post("/ask", json={"question": "q"}, headers={"Origin": ALLOWED}).status_code == 200
    assert client.post("/ask", json={"question": "q"}).status_code == 200  # curl, scripts
    assert len(resources.retrieve_calls) == 2


def test_reads_from_another_origin_are_left_to_cors(client: TestClient) -> None:
    response = client.get("/documents", headers={"Origin": EVIL})
    assert response.status_code == 200
    assert "access-control-allow-origin" not in response.headers  # the browser hides the response


# ---------------------------------------------------------------- body size


@pytest.fixture
def small_limit(settings: Settings) -> tuple[TestClient, FakeResources, int]:
    limit = 1024
    resources = FakeResources(replace(settings, max_upload_bytes=limit))
    with TestClient(create_app(resources=resources)) as small_client:
        yield small_client, resources, limit


def test_declared_oversized_body_is_refused_before_reading(small_limit, library: Library) -> None:
    small_client, _, limit = small_limit
    body = b"x" * (limit + MULTIPART_OVERHEAD_BYTES + 1)
    response = small_client.post("/documents", content=body, headers={"content-type": "multipart/form-data; boundary=b"})
    error = assert_error(response, 413, "upload_too_large")
    assert "MiB" in error["message"]
    assert library.list_documents() == []


def test_streamed_oversized_body_is_cut_off(small_limit, library: Library) -> None:
    small_client, _, limit = small_limit
    block = b"--b\r\n" + b"x" * 8192
    total = limit + MULTIPART_OVERHEAD_BYTES

    def chunks():  # no Content-Length: the size is only known as bytes arrive
        for _ in range(total // len(block) + 2):
            yield block

    response = small_client.post(
        "/documents", content=chunks(), headers={"content-type": "multipart/form-data; boundary=b"}
    )
    assert_error(response, 413, "upload_too_large")
    assert library.list_documents() == []


def test_body_within_the_envelope_allowance_reaches_the_route(small_limit) -> None:
    small_client, _, limit = small_limit
    # Past the file limit but within the multipart allowance: the route's own check answers.
    response = small_client.post("/documents", files={"file": ("big.pdf", b"x" * (limit + 1))})
    assert_error(response, 413, "upload_too_large")


def test_body_at_the_exact_limit_is_read(small_limit) -> None:
    small_client, resources, limit = small_limit
    exact = b"x" * (limit + MULTIPART_OVERHEAD_BYTES)
    response = small_client.post("/ask", content=exact, headers={"content-type": "application/json"})
    assert_error(response, 422, "invalid_request")  # read in full, then rejected as invalid JSON


# ---------------------------------------------------------------- concurrent writes


def test_same_document_writes_wait_for_each_other(resources: FakeResources) -> None:
    entered = threading.Event()

    def other_request() -> None:
        with resources.document_lock("doc"):
            entered.set()

    with resources.document_lock("doc"):
        thread = threading.Thread(target=other_request)
        thread.start()
        assert not entered.wait(0.2)
        with resources.document_lock("another-doc"):  # other documents are not blocked
            pass
    assert entered.wait(2)
    thread.join()


def test_upload_holds_the_document_lock_while_indexing(
    client: TestClient, resources: FakeResources, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    data = make_pdf()
    (tmp_path / "copy.pdf").write_bytes(data)
    document_id = compute_file_hash(tmp_path / "copy.pdf")
    held: list[bool] = []

    def spy(*args, **kwargs):
        held.append(resources._document_locks[document_id].locked())
        return ingest_pdf(*args, **kwargs)

    monkeypatch.setattr("notabene.api.routes.documents.ingest_pdf", spy)
    assert client.post("/documents", files={"file": ("p.pdf", data)}).status_code == 201
    assert held == [True]
    assert not resources._document_locks[document_id].locked()


def test_delete_holds_the_document_lock(
    client: TestClient, resources: FakeResources, library: Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    record(library)
    held: list[bool] = []

    def spy(document_id, *args, **kwargs):
        held.append(resources._document_locks[document_id].locked())
        return remove_document(document_id, *args, **kwargs)

    monkeypatch.setattr("notabene.api.routes.documents.remove_document", spy)
    assert client.delete(f"/documents/{'a' * 64}").status_code == 200
    assert held == [True]


def test_ask_is_not_blocked_by_writes(client: TestClient, resources: FakeResources, library: Library) -> None:
    record(library)
    resources.backend_double.replies = [rag_reply("ok", [])]
    with resources.document_lock("a" * 64):
        assert client.post("/ask", json={"question": "q"}).status_code == 200


# ---------------------------------------------------------------- guard errors readable by the front end


@pytest.mark.parametrize(
    ("request_kwargs", "status", "code"),
    [
        ({"method": "DELETE", "url": "/documents/x", "headers": {"Origin": ALLOWED, "host": "rebound.evil.example"}}, 400, "untrusted_host"),
        ({"method": "POST", "url": "/ask", "content": b"x" * (2 * 1024 * 1024), "headers": {"Origin": ALLOWED}}, 413, "upload_too_large"),
    ],
)
def test_guard_errors_carry_cors_headers(settings: Settings, request_kwargs: dict, status: int, code: str) -> None:
    resources = FakeResources(replace(settings, max_upload_bytes=1024 * 1024))
    with TestClient(create_app(resources=resources)) as guarded_client:
        response = guarded_client.request(**request_kwargs)
    assert_error(response, status, code)
    assert response.headers["access-control-allow-origin"] == ALLOWED


# ---------------------------------------------------------------- ASGI level


async def _run(middleware, scope: dict, body_messages: list[dict]) -> tuple[list[dict], list[str]]:
    sent: list[dict] = []
    events: list[str] = []
    pending = list(body_messages)

    async def receive() -> dict:
        events.append("receive")
        return pending.pop(0) if pending else {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict) -> None:
        sent.append(message)

    await middleware(scope, receive, send)
    return sent, events


def _scope(headers: list[tuple[bytes, bytes]]) -> dict:
    return {"type": "http", "method": "POST", "path": "/documents", "headers": headers, "query_string": b""}


@pytest.mark.anyio
async def test_declared_oversized_body_is_answered_without_reading_it() -> None:
    from notabene.api.guards import BodySizeLimitMiddleware

    called: list[bool] = []

    async def app(scope, receive, send) -> None:
        called.append(True)

    middleware = BodySizeLimitMiddleware(app, max_body_bytes=10)
    sent, events = await _run(middleware, _scope([(b"content-length", b"11")]), [])

    assert called == []
    assert events == []  # not one byte of the body was read
    assert sent[0]["status"] == 413


@pytest.mark.anyio
async def test_declared_body_at_the_limit_reaches_the_app() -> None:
    from notabene.api.guards import BodySizeLimitMiddleware

    received: list[bytes] = []

    async def app(scope, receive, send) -> None:
        received.append((await receive())["body"])

    middleware = BodySizeLimitMiddleware(app, max_body_bytes=10)
    await _run(middleware, _scope([(b"content-length", b"10")]), [{"type": "http.request", "body": b"x" * 10}])

    assert received == [b"x" * 10]


@pytest.mark.anyio
async def test_error_after_the_response_started_is_not_answered_twice() -> None:
    from notabene.api.guards import UnexpectedErrorMiddleware

    async def app(scope, receive, send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        raise RuntimeError("mid-stream")

    with pytest.raises(RuntimeError, match="mid-stream"):
        await _run(UnexpectedErrorMiddleware(app), _scope([]), [])


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"
