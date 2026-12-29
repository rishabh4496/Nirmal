from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from nirmal.api.app import _SecurityMiddleware, _parse_allowed_origins, create_app
from nirmal.core import JobCreateRequest, JobState, JobStore, JobSettings, WholeSelection


def test_allowed_origins_are_exact_and_support_dev_and_tauri() -> None:
    origins = _parse_allowed_origins("http://localhost:1420, http://tauri.localhost")
    assert origins == ("http://localhost:1420", "http://tauri.localhost")
    assert _parse_allowed_origins(None) is None
    with pytest.raises(ValueError):
        _parse_allowed_origins("http://localhost:1420,")
    with pytest.raises(ValueError):
        _parse_allowed_origins("http://localhost:1420,https://*")
    with pytest.raises(ValueError):
        _parse_allowed_origins("http://localhost:1420,http://localhost:1420")


@pytest.mark.parametrize(
    "origin,accepted",
    [
        (b"http://localhost:1420", True),
        (b"http://tauri.localhost", True),
        (b"http://localhost:14200", False),
        (b"http://localhost:1420.evil.invalid", False),
    ],
)
def test_websocket_origin_allowlist_is_exact(origin: bytes, accepted: bool) -> None:
    forwarded = False

    async def inner(scope, receive, send):
        nonlocal forwarded
        forwarded = True
        await send({"type": "websocket.accept"})

    middleware = _SecurityMiddleware(
        inner,
        session_token="s" * 64,
        bound_port=43123,
        allowed_origins=("http://localhost:1420", "http://tauri.localhost"),
        max_body_bytes=1024,
    )
    messages = []

    async def run() -> None:
        async def send(message):
            messages.append(message)

        scope = {
            "type": "websocket",
            "asgi": {"version": "3.0"},
            "headers": [(b"host", b"127.0.0.1:43123"), (b"origin", origin)],
            "query_string": b"",
        }
        await middleware(scope, lambda: None, send)

    asyncio.run(run())
    assert forwarded is accepted
    assert (messages[0]["type"] == "websocket.accept") is accepted
    if not accepted:
        assert messages[0] == {"type": "websocket.close", "code": 1008}


def test_http_cors_preflight_allows_only_exact_origin_and_required_headers() -> None:
    async def inner(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    middleware = _SecurityMiddleware(
        inner,
        session_token="s" * 64,
        bound_port=43123,
        allowed_origins=("http://localhost:1420", "http://tauri.localhost"),
        max_body_bytes=1024,
    )

    async def run(origin: bytes, requested_headers: bytes = b"authorization,content-type") -> list[dict]:
        messages: list[dict] = []

        async def send(message):
            messages.append(message)

        scope = {
            "type": "http",
            "method": "OPTIONS",
            "path": "/api/v1/jobs",
            "headers": [
                (b"host", b"127.0.0.1:43123"),
                (b"origin", origin),
                (b"access-control-request-method", b"POST"),
                (b"access-control-request-headers", requested_headers),
            ],
        }
        await middleware(scope, lambda: None, send)
        return messages

    accepted = asyncio.run(run(b"http://localhost:1420"))
    assert accepted[0]["status"] == 204
    accepted_headers = dict(accepted[0]["headers"])
    assert accepted_headers[b"access-control-allow-origin"] == b"http://localhost:1420"
    assert b"authorization" in accepted_headers[b"access-control-allow-headers"].lower()
    assert accepted_headers[b"vary"] == b"Origin"

    rejected_origin = asyncio.run(run(b"http://localhost:14200"))
    assert rejected_origin[0]["status"] == 403
    assert b"access-control-allow-origin" not in dict(rejected_origin[0]["headers"])

    rejected_header = asyncio.run(run(b"http://localhost:1420", b"authorization,x-unexpected"))
    assert rejected_header[0]["status"] == 400


def test_http_cors_headers_wrap_authenticated_api_responses() -> None:
    async def inner(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": b"{}"})

    middleware = _SecurityMiddleware(
        inner,
        session_token="s" * 64,
        bound_port=43123,
        allowed_origins=("http://tauri.localhost",),
        max_body_bytes=1024,
    )
    messages: list[dict] = []

    async def send(message):
        messages.append(message)

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def run() -> None:
        await middleware(
            {
                "type": "http",
                "method": "GET",
                "path": "/api/v1/health",
                "headers": [
                    (b"host", b"127.0.0.1:43123"),
                    (b"origin", b"http://tauri.localhost"),
                    (b"authorization", b"Bearer " + b"s" * 64),
                ],
            },
            receive,
            send,
        )

    asyncio.run(run())
    response_headers = dict(messages[0]["headers"])
    assert messages[0]["status"] == 200
    assert response_headers[b"access-control-allow-origin"] == b"http://tauri.localhost"
    assert response_headers[b"content-type"] == b"application/json; charset=utf-8"
    assert response_headers[b"vary"] == b"Origin"


def test_create_job_dispatches_real_detector_and_persists_clear_failure_when_weights_missing(tmp_path: Path) -> None:
    source = tmp_path / "source.mkv"
    source.write_bytes(b"fixture source; detector load fails before video decode")
    weights_root = tmp_path / "empty-weights"
    output_root = tmp_path / "output"
    weights_root.mkdir()
    output_root.mkdir()
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    app = create_app(
        store=store,
        session_token="s" * 64,
        bound_port=43123,
        session_id="api-test-session",
        on_shutdown=lambda: None,
    )
    request = JobCreateRequest(
        input=str(source),
        output=str(output_root / "restored.mkv"),
        selection=WholeSelection(kind="whole"),
        settings=JobSettings(weights_root=str(weights_root), output_root=str(output_root)),
    )
    route = next(route for route in app.routes if getattr(route, "path", None) == "/api/v1/jobs")

    async def run_request_and_wait() -> str:
        response = await route.endpoint(request)
        assert response.status_code == 202
        job_id = json.loads(response.body)["job_id"]
        for _ in range(250):
            if store.get_job(job_id).state is JobState.FAILED:
                break
            await asyncio.sleep(0.02)
        else:
            pytest.fail("background scan worker did not persist its detector load failure")
        return job_id

    try:
        job_id = asyncio.run(run_request_and_wait())
        failed = store.get_job(job_id)
        assert failed.state is JobState.FAILED
        assert failed.error is not None
        assert failed.error["code"] == "scan_worker_failed"
        assert "verified detector" in failed.error["message"]
        assert str(weights_root) not in json.dumps(failed.error)
    finally:
        store.close()

