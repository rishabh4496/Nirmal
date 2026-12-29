from __future__ import annotations

import asyncio
from uuid import uuid4

from fastapi.testclient import TestClient

from nirmal.api.app import create_app
from nirmal.api.v2_dispatch import V2JobDispatcher, V2WorkerUnavailable
from nirmal.core import JobStore

TOKEN = "v2-dispatch-test-token"
PORT = 46217


def _create_batch(store: JobStore, tmp_path, count: int = 1) -> tuple[str, list[str]]:
    source = tmp_path / "input.mkv"
    source.write_bytes(b"non-inference lifecycle fixture")
    batch_id = str(uuid4())
    job_ids = [str(uuid4()) for _ in range(count)]
    request = {
        "sources": [{"kind": "file", "path": str(source)}],
        "mode": "upscale_only",
        "restoration_settings": None,
        "upscale": {
            "model_id": "unverified-test-model",
            "segmentation": {"enabled": "auto"},
        },
        "output": {"output_root": str(tmp_path / "out")},
    }
    manifest = [
        {
            "input": str(source),
            "size_bytes": source.stat().st_size,
            "mtime_ns": source.stat().st_mtime_ns,
            "state": "queued",
            "job_id": job_id,
            "error": None,
            "output_path": str(tmp_path / "out" / f"output-{index}.mkv"),
            "probe": {"width": 16, "height": 16, "frame_count": 1},
        }
        for index, job_id in enumerate(job_ids)
    ]
    store.create_v2_batch(batch_id, request, manifest)
    return batch_id, job_ids


def test_v2_startup_recovers_interrupted_state_without_claiming_worker_readiness(tmp_path):
    store = JobStore(tmp_path / "recovery.sqlite3")
    store.initialize()
    batch_id, (active_id, stopping_id, queued_id) = _create_batch(store, tmp_path, count=3)
    with store._tx() as (connection, _events):
        connection.execute(
            "UPDATE v2_jobs SET state='upscaling',stage='upscale' WHERE job_id=?", (active_id,)
        )
        connection.execute(
            "UPDATE v2_stage_runs SET state='running' WHERE job_id=? AND stage='upscale'", (active_id,)
        )
        connection.execute("UPDATE v2_jobs SET state='stopping' WHERE job_id=?", (stopping_id,))

    dispatcher = V2JobDispatcher(store)
    assert dispatcher.processing_workers_ready is False
    recovered = asyncio.run(dispatcher.startup())

    assert active_id in recovered["recovered"]
    assert stopping_id in recovered["recovered"]
    assert recovered["queued"] == [queued_id]
    assert store.get_v2_job(active_id)["state"] == "paused"
    active_stages = {stage["stage"]: stage for stage in store.get_v2_job(active_id)["stages"]}
    assert active_stages["upscale"]["state"] == "paused"
    assert store.get_v2_job(stopping_id)["state"] == "stopped"
    assert store.queued_v2_job_ids() == [queued_id]
    try:
        asyncio.run(dispatcher.submit(queued_id))
    except V2WorkerUnavailable:
        pass
    else:
        raise AssertionError("queued v2 work must not dispatch without a real worker")
    asyncio.run(dispatcher.close())
    store.close()


def test_api_keeps_v2_unavailable_and_routes_store_only_controls(tmp_path):
    store = JobStore(tmp_path / "lifecycle.sqlite3")
    store.initialize()
    batch_id, [job_id, sibling_id] = _create_batch(store, tmp_path, count=2)
    app = create_app(
        store=store,
        session_token=TOKEN,
        bound_port=PORT,
        session_id="v2-dispatch-test",
        on_shutdown=lambda: None,
    )
    with TestClient(app, base_url=f"http://127.0.0.1:{PORT}") as client:
        headers = {"Authorization": f"Bearer {TOKEN}"}
        health = client.get("/api/v2/health", headers=headers)
        assert health.status_code == 200
        assert health.json()["processing_workers_ready"] is False

        paused = client.post(f"/api/v2/jobs/{job_id}/pause", headers=headers)
        assert paused.status_code == 202
        assert paused.json()["state"] == "paused"

        resumed = client.post(f"/api/v2/jobs/{job_id}/resume", headers=headers)
        assert resumed.status_code == 503
        assert resumed.json()["error"]["code"] == "workers_not_ready"
        assert store.get_v2_job(job_id)["state"] == "paused"

        stopped = client.post(f"/api/v2/jobs/{job_id}/stop", headers=headers)
        assert stopped.status_code == 202
        assert stopped.json()["state"] == "stopped"

        batch_pause = client.post(f"/api/v2/batches/{batch_id}/pause", headers=headers)
        assert batch_pause.status_code == 202
        assert batch_pause.json()["state"] == "paused"
        assert store.get_v2_job(sibling_id)["state"] == "paused"

        batch_resume = client.post(f"/api/v2/batches/{batch_id}/resume", headers=headers)
        assert batch_resume.status_code == 503
        assert batch_resume.json()["error"]["code"] == "workers_not_ready"
        assert store.get_v2_job(sibling_id)["state"] == "paused"

        batch_stop = client.post(f"/api/v2/batches/{batch_id}/stop", headers=headers)
        assert batch_stop.status_code == 202
        assert batch_stop.json()["state"] == "stopped"
        assert store.get_v2_job(sibling_id)["state"] == "stopped"

        create = client.post(
            "/api/v2/jobs",
            headers=headers,
            json={
                "source": {"kind": "file", "path": str(tmp_path / "input.mkv")},
                "mode": "restore_only",
                "restoration_settings": {"model_id": "kiyo-ltx-v1.2"},
                "upscale": None,
                "output": {
                    "output_root": str(tmp_path / "new-out"),
                    "container": "auto",
                    "codec": "h264",
                    "quality": "same_as_source",
                    "overwrite": "reject",
                    "color_policy": "sdr_bt709_only",
                },
            },
        )
        assert create.status_code == 503
        assert create.json()["error"]["code"] == "workers_not_ready"
        assert store.get_v2_job(job_id)["state"] == "stopped"
        assert len(store.queued_v2_job_ids()) == 0
    store.close()
