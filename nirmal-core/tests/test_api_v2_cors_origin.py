"""Exact-origin CORS for Tauri and localhost, layered inside the bearer boundary.

The allowed origin comes from NIRMAL_ALLOWED_ORIGIN, which the Tauri runtime sets to the
exact webview origin. Tests cover: the allowed origin with v2 preflight and actual
requests; rejection of other origins, disallowed methods and headers, and a bad Host;
the configured v1 Studio client receiving only its exact origin; and rejection of
wildcard, external, or malformed origin values through the startup parser.
"""

from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from nirmal.api.app import _parse_allowed_origins, _validated_allowed_origin, create_app
from nirmal.core import JobStore

TOKEN = "c" * 43
BOUND_PORT = 43129
BASE_URL = f"http://127.0.0.1:{BOUND_PORT}"
ALLOWED = "http://tauri.localhost"


@pytest.fixture
def client_factory(tmp_path, monkeypatch):
    def make(origin):
        if origin is None:
            monkeypatch.delenv("NIRMAL_ALLOWED_ORIGIN", raising=False)
        else:
            monkeypatch.setenv("NIRMAL_ALLOWED_ORIGIN", origin)
        store = JobStore(tmp_path / f"cors-{uuid4().hex}.sqlite3")
        app = create_app(store=store, session_token=TOKEN, bound_port=BOUND_PORT, session_id=str(uuid4()), on_shutdown=lambda: None)
        return TestClient(app, base_url=BASE_URL), store

    return make


def _auth(origin=ALLOWED):
    return {"Origin": origin, "Authorization": f"Bearer {TOKEN}"}


def _preflight(origin=ALLOWED, method="GET", headers="authorization", host=None):
    request_headers = {"Origin": origin, "Access-Control-Request-Method": method, "Access-Control-Request-Headers": headers}
    if host is not None:
        request_headers["Host"] = host
    return request_headers


def test_allowed_origin_v2_preflight_returns_exact_origin_and_allowed_methods_headers(client_factory):
    client, store = client_factory(ALLOWED)
    with client, store:
        response = client.request("OPTIONS", "/api/v2/health", headers=_preflight())
        assert response.status_code == 204
        assert response.headers["access-control-allow-origin"] == ALLOWED
        assert response.headers["access-control-allow-methods"] == "GET, POST"
        assert response.headers["access-control-allow-headers"] == "Authorization, Content-Type"
        assert response.headers["access-control-max-age"] == "600"
        assert "*" not in response.headers["access-control-allow-origin"]


def test_allowed_origin_v2_preflight_for_post_with_content_type_is_accepted(client_factory):
    client, store = client_factory(ALLOWED)
    with client, store:
        response = client.request("OPTIONS", "/api/v2/batches", headers=_preflight(method="POST", headers="authorization, content-type"))
        assert response.status_code == 204


def test_v2_preflight_rejects_disallowed_method_with_exact_origin_header(client_factory):
    client, store = client_factory(ALLOWED)
    with client, store:
        response = client.request("OPTIONS", "/api/v2/batches", headers=_preflight(method="DELETE"))
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "cors_rejected"
        assert response.headers["access-control-allow-origin"] == ALLOWED


def test_v2_preflight_rejects_disallowed_header(client_factory):
    client, store = client_factory(ALLOWED)
    with client, store:
        response = client.request("OPTIONS", "/api/v2/health", headers=_preflight(headers="authorization, x-evil"))
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "cors_rejected"


def test_v2_preflight_from_other_origin_gets_no_cors_grant(client_factory):
    client, store = client_factory(ALLOWED)
    with client, store:
        response = client.request("OPTIONS", "/api/v2/health", headers=_preflight(origin="http://evil.example"))
        assert response.status_code != 204
        assert "access-control-allow-origin" not in response.headers


def test_v2_preflight_with_bad_host_is_rejected(client_factory):
    client, store = client_factory(ALLOWED)
    with client, store:
        response = client.request("OPTIONS", "/api/v2/health", headers=_preflight(host="evil.example:43129"))
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "host_rejected"


def test_actual_v2_request_from_allowed_origin_carries_exact_origin_and_vary(client_factory):
    client, store = client_factory(ALLOWED)
    with client, store:
        response = client.get("/api/v2/health", headers=_auth())
        assert response.status_code == 200
        assert response.headers["access-control-allow-origin"] == ALLOWED
        assert "Origin" in response.headers["vary"]


def test_actual_v2_request_without_bearer_still_401_and_readable_by_allowed_origin(client_factory):
    client, store = client_factory(ALLOWED)
    with client, store:
        response = client.get("/api/v2/health", headers={"Origin": ALLOWED})
        assert response.status_code == 401
        assert response.json()["error"]["code"] == "unauthorized"
        assert response.headers["access-control-allow-origin"] == ALLOWED


def test_actual_v2_request_with_wrong_bearer_is_rejected_even_from_allowed_origin(client_factory):
    client, store = client_factory(ALLOWED)
    with client, store:
        response = client.get("/api/v2/health", headers={"Origin": ALLOWED, "Authorization": "Bearer wrong"})
        assert response.status_code == 401


def test_actual_v2_request_from_other_origin_is_rejected_without_cors_grant(client_factory):
    client, store = client_factory(ALLOWED)
    with client, store:
        response = client.get("/api/v2/health", headers={"Origin": "http://evil.example", "Authorization": f"Bearer {TOKEN}"})
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "origin_rejected"
        assert "access-control-allow-origin" not in response.headers


def test_v1_studio_client_receives_only_configured_exact_origin(client_factory):
    client, store = client_factory(ALLOWED)
    with client, store:
        preflight = client.request("OPTIONS", "/api/v1/health", headers=_preflight())
        assert preflight.status_code == 204
        assert preflight.headers["access-control-allow-origin"] == ALLOWED
        actual = client.get("/api/v1/health", headers=_auth())
        assert actual.status_code == 200
        assert actual.json()["protocol_version"] == 1
        assert actual.headers["access-control-allow-origin"] == ALLOWED


def test_no_allowed_origin_configured_means_no_cors_at_all(client_factory):
    client, store = client_factory(None)
    with client, store:
        response = client.request("OPTIONS", "/api/v2/health", headers=_preflight())
        assert response.status_code != 204
        assert "access-control-allow-origin" not in response.headers


@pytest.mark.parametrize("value", ["*", "http://tauri.localhost/", "http://evil.example", "http://tauri.localhost/path", "tauri://localhost", "http://user@tauri.localhost", "http://localhost:0", "http://localhost:99999"])
def test_wildcard_and_malformed_origins_fail_closed(value):
    with pytest.raises(ValueError):
        _validated_allowed_origin(value)


@pytest.mark.parametrize("value", ["http://tauri.localhost", "https://tauri.localhost", "http://localhost:1420", "https://localhost"])
def test_exact_tauri_and_localhost_origins_are_accepted(value):
    assert _validated_allowed_origin(value) == value


def test_unset_origin_is_none():
    assert _validated_allowed_origin(None) is None
    assert _validated_allowed_origin("") is None


def test_startup_parser_accepts_only_exact_tauri_and_localhost_origins():
    assert _parse_allowed_origins("http://localhost:1420, https://tauri.localhost") == (
        "http://localhost:1420",
        "https://tauri.localhost",
    )
    with pytest.raises(ValueError):
        _parse_allowed_origins("http://evil.example")
    with pytest.raises(ValueError):
        _parse_allowed_origins("tauri://localhost")
