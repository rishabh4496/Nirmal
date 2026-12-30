import json
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from nirmal.api.app import create_app
from nirmal.api.jobs import ScanJobDispatcher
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

    from nirmal import __version__ as core_version

    health = client.get("/api/v1/health", headers=auth())
    assert health.status_code == 200
    assert health.json() == {
        "protocol_version": 1,
        "session_id": health.json()["session_id"],
        "state": "ready",
        "core_version": core_version,
    }

    unknown = client.get("/api/v1/no-such-route", headers=auth())
    assert_error_envelope(unknown, 404, "not_found")
    wrong_host = client.get("/api/v1/health", headers={**auth(), "Host": "elsewhere.example"})
    assert_error_envelope(wrong_host, 400, "host_rejected")


def test_job_create_validation_snapshot_and_cancel_are_real_store_operations(api, tmp_path, monkeypatch):
    client, store = api

    async def hold_in_queue(_self, _job_id):
        return None

    # This test checks the store's cancel transition. Keep the independently
    # tested scan dispatcher from racing the immediate snapshot assertion.
    monkeypatch.setattr(ScanJobDispatcher, "submit", hold_in_queue)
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


def test_optional_lora_status_routes_keep_video_and_nemo_separate(api, tmp_path):
    client, _ = api
    headers = auth()

    status = client.get("/api/v1/lora/modules", headers=headers)
    assert status.status_code == 200
    payload = status.json()
    assert payload["video"]["adapter_family"] == "ltx_video_lora"
    assert payload["video"]["inference_available"] is False
    assert payload["nemo_rl"]["adapter_family"] == "nemo_rl_llm_vlm_lora"
    assert payload["nemo_rl"]["container_plan_available"] is True
    assert payload["nemo_framework_qlora"]["available"] is False

    root = tmp_path / "video-adapters"
    root.mkdir()
    manifest = root / "stack.json"
    manifest.write_text(json.dumps({
        "manifest_version": 1,
        "workflow": "video_restoration",
        "base_model": {
            "model_id": "kiyo-ltx-v1.2",
            "revision": "rev-2026-12-01",
            "model_family": "ltx-2.5",
        },
        "adapters": [],
    }), encoding="utf-8")
    verified = client.post(
        "/api/v1/video-adapters/verify",
        headers=headers,
        json={"manifest_path": str(manifest), "allowed_root": str(root)},
    )
    assert verified.status_code == 200
    assert verified.json()["inference_available"] is False
    assert verified.json()["descriptor"]["weights_loaded"] is False

    plan = client.post(
        "/api/v1/nemo-lora/plan",
        headers=headers,
        json={"workflow": "sft", "backend": "automodel", "model_id": "Qwen/Qwen3-8B"},
    )
    assert plan.status_code == 200
    assert plan.json()["shell_free"] is True
    assert plan.json()["qlora_available"] is False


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
    pipeline = capabilities.json()["pipeline"]
    assert pipeline["available"] is False
    assert pipeline["reason_code"] == "v2_video_workers_unavailable"
    assert "No verified video model is ready" in pipeline["reason"]
    assert pipeline["modes"]["restore_only"]["available"] is False
    assert pipeline["modes"]["upscale_only"]["available"] is False
