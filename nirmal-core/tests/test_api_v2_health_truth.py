"""v2 health must not imply that processing workers or models are ready.

v1 health keeps its exact existing key set. v2 health reports HTTP readiness
separately from processing readiness and counts only registry engines whose status is
``available``. Every shipped model is unverified, so the count must be zero.
"""

from uuid import uuid4

from fastapi.testclient import TestClient
from nirmal.api.app import create_app
from nirmal.core import JobStore

TOKEN = "h" * 43
BOUND_PORT = 43128
BASE_URL = f"http://127.0.0.1:{BOUND_PORT}"


def _client(tmp_path):
    store = JobStore(tmp_path / "health.sqlite3")
    app = create_app(
        store=store,
        session_token=TOKEN,
        bound_port=BOUND_PORT,
        session_id=str(uuid4()),
        on_shutdown=lambda: None,
    )
    return TestClient(app, base_url=BASE_URL), store


def test_v2_health_reports_http_ready_but_not_processing_ready(tmp_path):
    client, store = _client(tmp_path)
    with client, store:
        response = client.get("/api/v2/health", headers={"Authorization": f"Bearer {TOKEN}"})
        assert response.status_code == 200
        body = response.json()
        assert body["protocol_version"] == 2
        assert body["state"] == "ready"
        assert body["http_ready"] is True
        assert body["processing_workers_ready"] is False
        assert body["available_engine_count"] == 0
        assert isinstance(body["session_id"], str) and body["session_id"]


def test_v2_health_requires_bearer_token(tmp_path):
    client, store = _client(tmp_path)
    with client, store:
        assert client.get("/api/v2/health").status_code == 401
        assert client.get("/api/v2/health", headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_v1_health_shape_is_unchanged(tmp_path):
    client, store = _client(tmp_path)
    with client, store:
        response = client.get("/api/v1/health", headers={"Authorization": f"Bearer {TOKEN}"})
        assert response.status_code == 200
        assert set(response.json()) == {"protocol_version", "session_id", "state", "core_version"}
        assert response.json()["protocol_version"] == 1
