from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from nirmal.api.app import create_app
from nirmal.core import JobStore


TOKEN = "t" * 43
BOUND_PORT = 43127
BASE_URL = f"http://127.0.0.1:{BOUND_PORT}"


@pytest.fixture
def api(tmp_path):
    store = JobStore(tmp_path / "api.sqlite3")
    app = create_app(
        store=store,
        session_token=TOKEN,
        bound_port=BOUND_PORT,
        session_id=str(uuid4()),
        on_shutdown=lambda: None,
    )
    with TestClient(app, base_url=BASE_URL) as client:
        yield client, store


def auth():
    return {"Authorization": f"Bearer {TOKEN}"}


def job_payload(tmp_path, *, output_name="restored.mkv"):
    source = tmp_path / "source.mkv"
    source.write_bytes(b"placeholder input used only for path validation")
    output_root = tmp_path / "output"
    weights_root = tmp_path / "weights"
    output_root.mkdir(exist_ok=True)
    weights_root.mkdir(exist_ok=True)
    return {
        "input": str(source),
        "output": str(output_root / output_name),
        "selection": {"kind": "range", "start": "00:00:01.000", "end": "00:00:02.000"},
        "settings": {"weights_root": str(weights_root), "output_root": str(output_root)},
    }


def assert_error_envelope(response, status, code=None):
    assert response.status_code == status
    body = response.json()
    assert set(body) == {"error"}
    assert set(body["error"]) == {"code", "message", "retryable", "details"}
    if code is not None:
        assert body["error"]["code"] == code
    return body["error"]


def test_health_authentication_host_and_error_envelope(api):
    client, _ = api
    unauthenticated = client.get("/api/v1/health")
    assert_error_envelope(unauthenticated, 401, "unauthorized")

    health = client.get("/api/v1/health", headers=auth())
    assert health.status_code == 200
    assert health.json() == {
        "protocol_version": 1,
        "session_id": health.json()["session_id"],
        "state": "ready",
        "core_version": "0.1.0",
    }

    unknown = client.get("/api/v1/no-such-route", headers=auth())
    assert_error_envelope(unknown, 404, "not_found")
    wrong_host = client.get("/api/v1/health", headers={**auth(), "Host": "elsewhere.example"})
    assert_error_envelope(wrong_host, 400, "host_rejected")


def test_job_create_validation_snapshot_and_cancel_are_real_store_operations(api, tmp_path):
    client, store = api
    created = client.post("/api/v1/jobs", headers=auth(), json=job_payload(tmp_path))
    assert created.status_code == 202
    body = created.json()
    assert set(body) == {"job_id", "state", "created_at", "event_cursor"}
    assert body["state"] == "queued"
    assert body["event_cursor"] == 0

    snapshot = client.get(f"/api/v1/jobs/{body['job_id']}", headers=auth())
    assert snapshot.status_code == 200
    assert snapshot.json()["state"] == "queued"
    assert snapshot.json()["request"]["settings"]["ltx_window_frames"] == 96

    cancelled = client.post(f"/api/v1/jobs/{body['job_id']}/cancel", headers=auth())
    assert cancelled.status_code == 202
    assert cancelled.json()["state"] == "cancelled"
    repeated = client.post(f"/api/v1/jobs/{body['job_id']}/cancel", headers=auth())
    assert repeated.status_code == 200
    assert repeated.json()["state"] == "cancelled"
    assert store.get_job(body["job_id"]).state.value == "cancelled"


def test_invalid_job_json_uses_error_envelope_and_leaves_no_job(api, tmp_path):
    client, store = api
    malformed = client.post("/api/v1/jobs", headers=auth(), content=b"{nope")
    assert_error_envelope(malformed, 400, "validation_error")

    invalid = job_payload(tmp_path)
    invalid["unexpected"] = True
    rejected = client.post("/api/v1/jobs", headers=auth(), json=invalid)
    error = assert_error_envelope(rejected, 400, "validation_error")
    assert error["details"].get("field") == "unexpected"
    assert store.list_jobs() == []


def test_model_and_capability_routes_report_stage1_without_claiming_workers(api):
    client, _ = api
    models = client.get("/api/v1/models", headers=auth())
    assert models.status_code == 200
    assert {model["model_id"] for model in models.json()["models"]} >= {
        "kiyo-ltx-v1.2",
        "open-jasna-ltx",
        "seedvr2-3b",
        "flashvsr-plus",
        "ltx-2.5-ic-loras",
        "kiyo-v4",
    }

    capabilities = client.get("/api/v1/capabilities", headers=auth())
    assert capabilities.status_code == 200
    assert capabilities.json()["pipeline"]["available"] is False
    assert "No stage worker" in capabilities.json()["pipeline"]["reason"]
