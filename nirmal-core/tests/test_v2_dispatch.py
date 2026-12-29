from __future__ import annotations

import asyncio
from fractions import Fraction
from pathlib import Path
from typing import Any
from uuid import uuid4

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient

from nirmal.api.app import create_app
from nirmal.api.v2_dispatch import V2JobDispatcher, V2WorkerUnavailable
from nirmal.core import JobStore

TOKEN = "v2-dispatch-test-token"
PORT = 46217


class _TestOnlyExecutor:
    """Test-only lifecycle stub; it never performs production inference."""

    def __init__(self, store: JobStore, *, finish_on_submit: bool = True, fail_sources=()) -> None:
        self.store = store
        self.finish_on_submit = finish_on_submit
        self.fail_sources = {str(path) for path in fail_sources}
        self.submitted: list[tuple[str, str]] = []
        self.stop_requests: list[str] = []
        self._finish_callbacks = {}

    def _record_state(self, job_id: str, state: str, stage: str | None = None) -> None:
        with self.store._tx() as (connection, _events):
            row = connection.execute("SELECT batch_id FROM v2_jobs WHERE job_id=?", (job_id,)).fetchone()
            assert row is not None
            batch_id = str(row["batch_id"])
            connection.execute("UPDATE v2_jobs SET state=?,stage=? WHERE job_id=?", (state, stage, job_id))
            manifest_state = "completed" if state == "completed" else "active"
            self.store._write_v2_manifest_item(connection, job_id, manifest_state)
            self.store._v2_emit(
                connection,
                batch_id,
                "job.state",
                {"job_id": job_id, "state": state, "test_only_executor": True},
                job_id=job_id,
            )

    async def submit(self, job_id: str, snapshot: dict[str, Any], on_finished) -> None:
        source = str(snapshot["request"]["source"]["path"])
        self.submitted.append((job_id, source))
        if source in self.fail_sources:
            raise RuntimeError("test-only rejected submission")
        self._finish_callbacks[job_id] = on_finished
        if not self.finish_on_submit:
            self._record_state(job_id, "upscaling", "upscale")
            return
        self._record_state(job_id, "scanning", "scan")
        self._record_state(job_id, "upscaling", "upscale")
        self._record_state(job_id, "completed")
        await on_finished(job_id)

    async def finish(self, job_id: str) -> dict[str, Any]:
        return await self._finish_callbacks.pop(job_id)(job_id)

    async def request_stop(self, job_id: str) -> None:
        self.stop_requests.append(job_id)


def _write_sdr_clip(path: Path) -> None:
    if "ffv1" not in av.codecs_available:
        pytest.skip("PyAV FFV1 encoder is unavailable")
    from av.video.reformatter import ColorPrimaries, Colorspace, ColorTrc

    with av.open(path, mode="w", format="matroska") as output:
        video = output.add_stream("ffv1", rate=25)
        video.width = 32
        video.height = 24
        video.pix_fmt = "yuv420p"
        video.codec_context.color_primaries = ColorPrimaries.BT709
        video.codec_context.color_trc = ColorTrc.BT709
        video.codec_context.colorspace = Colorspace.ITU709
        for index in range(4):
            rgb = np.full((24, 32, 3), index * 20, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = index
            frame.time_base = Fraction(1, 25)
            frame.color_primaries = ColorPrimaries.BT709
            frame.color_trc = ColorTrc.BT709
            frame.colorspace = Colorspace.ITU709
            for packet in video.encode(frame):
                output.mux(packet)
        for packet in video.encode(None):
            output.mux(packet)


def _restore_only_body(sources: list[Path], output_root: Path) -> dict[str, Any]:
    return {
        "sources": [{"kind": "file", "path": str(path)} for path in sources],
        "recursive": False,
        "on_error": "continue",
        "mode": "restore_only",
        "restoration_settings": {"model_id": "test-only-restoration-model"},
        "upscale": None,
        "output": {
            "output_root": str(output_root),
            "temp_root": None,
            "container": "auto",
            "codec": "h264",
            "quality": "same_as_source",
            "overwrite": "reject",
            "color_policy": "sdr_bt709_only",
        },
    }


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
        cancelled = client.post(f"/api/v2/jobs/{job_id}/cancel", headers=headers)
        assert cancelled.status_code == 200
        assert cancelled.json()["state"] == "stopped"
        stopped_batch = store.get_v2_batch(batch_id)
        assert stopped_batch["manifest"][0]["state"] == "stopped"
        assert stopped_batch["counts"]["stopped"] == 1
        assert stopped_batch["counts"]["cancelled"] == 0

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


def test_api_batch_and_job_submission_use_explicit_test_only_executor_and_record_failures(tmp_path):
    store = JobStore(tmp_path / "executor-api.sqlite3")
    store.initialize()
    good_source = tmp_path / "good.mkv"
    rejected_source = tmp_path / "worker-rejects.mkv"
    direct_source = tmp_path / "direct.mkv"
    for source in (good_source, rejected_source, direct_source):
        _write_sdr_clip(source)
    executor = _TestOnlyExecutor(store, fail_sources=[rejected_source])
    app = create_app(
        store=store,
        session_token=TOKEN,
        bound_port=PORT,
        session_id="v2-test-only-executor",
        on_shutdown=lambda: None,
        v2_executor=executor,
        # This selector is an explicit test seam. Production derives readiness
        # from verified available models and has no executor by default.
        v2_model_is_selectable=lambda: True,
    )
    with TestClient(app, base_url=f"http://127.0.0.1:{PORT}") as client:
        headers = {"Authorization": f"Bearer {TOKEN}"}
        batch = client.post(
            "/api/v2/batches",
            headers=headers,
            json=_restore_only_body([good_source, rejected_source], tmp_path / "batch-out"),
        )
        assert batch.status_code == 202
        batch_body = batch.json()
        assert batch_body["accepted_count"] == 1
        assert sorted(item["state"] for item in batch_body["items"]) == ["completed", "failed"]
        failed_item = next(item for item in batch_body["items"] if item["state"] == "failed")
        assert failed_item["error"]["code"] == "worker_submission_failed"

        direct_request = _restore_only_body([direct_source], tmp_path / "direct-out")
        direct_request["source"] = direct_request.pop("sources")[0]
        direct_request.pop("recursive")
        direct_request.pop("on_error")
        direct = client.post("/api/v2/jobs", headers=headers, json=direct_request)
        assert direct.status_code == 202
        assert direct.json()["state"] == "completed"

        assert {source for _job_id, source in executor.submitted} == {
            str(good_source), str(rejected_source), str(direct_source)
        }
        batch_id = batch_body["batch_id"]
        batch_snapshot = store.get_v2_batch(batch_id)
        assert batch_snapshot["counts"]["queued"] == 0
        assert batch_snapshot["counts"]["completed"] == 1
        assert batch_snapshot["counts"]["failed"] == 1
        events = store.v2_events_after(batch_id, 0)
        assert any(event["type"] == "job.state" and event["data"]["state"] == "scanning" for event in events)
        assert any(event["type"] == "job.state" and event["data"]["state"] == "upscaling" for event in events)
        assert any(event["type"] == "job.state" and event["data"]["state"] == "completed" for event in events)
        assert any(event["type"] == "job.state" and event["data"].get("reason") == "worker_submission_failed" for event in events)


@pytest.mark.parametrize("stop_kind", ["job", "batch"])
def test_active_stop_waits_for_executor_drain_and_notifies_owner(tmp_path, stop_kind):
    store = JobStore(tmp_path / f"active-stop-{stop_kind}.sqlite3")
    store.initialize()
    batch_id, job_ids = _create_batch(store, tmp_path, count=2 if stop_kind == "batch" else 1)
    executor = _TestOnlyExecutor(store, finish_on_submit=False)
    dispatcher = V2JobDispatcher(store, executor=executor, model_is_selectable=lambda: True)
    active_id = job_ids[0]

    async def exercise() -> None:
        await dispatcher.submit(active_id)
        assert store.get_v2_job(active_id)["state"] == "upscaling"
        if stop_kind == "job":
            result = await dispatcher.control_job(active_id, "stop")
            assert result["snapshot"]["state"] == "stopping"
        else:
            result = await dispatcher.control_batch(batch_id, "stop")
            assert result["snapshot"]["state"] == "stopping"
            assert store.get_v2_job(job_ids[1])["state"] == "stopped"
        assert executor.stop_requests == [active_id]
        assert store.get_v2_job(active_id)["state"] == "stopping"
        drained = await executor.finish(active_id)
        assert drained["state"] == "stopped"

    asyncio.run(exercise())
    store.close()


def test_queued_and_paused_stop_complete_without_executor_ownership(tmp_path):
    store = JobStore(tmp_path / "inactive-stop.sqlite3")
    store.initialize()
    queued_batch, [queued_id] = _create_batch(store, tmp_path)
    paused_batch, [paused_id] = _create_batch(store, tmp_path)
    executor = _TestOnlyExecutor(store)
    dispatcher = V2JobDispatcher(store, executor=executor, model_is_selectable=lambda: True)

    async def exercise() -> None:
        queued = await dispatcher.control_job(queued_id, "stop")
        assert queued["snapshot"]["state"] == "stopped"
        await asyncio.to_thread(store.control_v2_job, paused_id, "pause")
        paused = await dispatcher.control_job(paused_id, "stop")
        assert paused["snapshot"]["state"] == "stopped"

    asyncio.run(exercise())
    assert store.get_v2_batch(queued_batch)["state"] == "stopped"
    assert store.get_v2_batch(paused_batch)["state"] == "stopped"
    assert executor.stop_requests == []
    store.close()


def test_stop_on_paused_executor_is_delivered_and_preserves_checkpoint(tmp_path):
    store = JobStore(tmp_path / "paused-owner-stop.sqlite3")
    store.initialize()
    _batch_id, [job_id] = _create_batch(store, tmp_path)
    executor = _TestOnlyExecutor(store, finish_on_submit=False)
    dispatcher = V2JobDispatcher(store, executor=executor, model_is_selectable=lambda: True)

    async def exercise() -> None:
        await dispatcher.submit(job_id)
        store.save_upscale_checkpoint(
            job_id,
            attempt=1,
            window_index=0,
            window_start=0,
            window_end=9,
            pts=0,
            time_base_num=1,
            time_base_den=25,
            identity={"job_id": job_id, "model_id": "paused-owner-stop"},
            output_relpath="parts/window-0000.bin",
            output_sha256="c" * 64,
        )
        with store._tx() as (connection, _events):
            connection.execute("UPDATE v2_jobs SET state='paused' WHERE job_id=?", (job_id,))
            connection.execute(
                "UPDATE v2_stage_runs SET state='paused' WHERE job_id=? AND stage='upscale'", (job_id,)
            )

        stopping = await dispatcher.control_job(job_id, "stop")
        assert stopping["snapshot"]["state"] == "stopping"
        assert executor.stop_requests == [job_id]
        stopped = await executor.finish(job_id)
        assert stopped["state"] == "stopped"
        assert stopped["resume_eligible"] is True
        assert store.list_upscale_checkpoints(job_id)[0]["output_relpath"] == "parts/window-0000.bin"

    asyncio.run(exercise())
    store.close()


def test_recovered_active_job_resumes_to_queued_and_is_dispatched(tmp_path):
    store = JobStore(tmp_path / "resume-recovered.sqlite3")
    store.initialize()
    _batch_id, [job_id] = _create_batch(store, tmp_path)
    with store._tx() as (connection, _events):
        connection.execute(
            "UPDATE v2_jobs SET state='upscaling',stage='upscale' WHERE job_id=?", (job_id,)
        )
        connection.execute(
            "UPDATE v2_stage_runs SET state='running' WHERE job_id=? AND stage='upscale'", (job_id,)
        )
    part = store.create_job_part(job_id, 0, 0, 9, 0, 9, 1, 25, 0, 9, "resume-part.mkv")
    assert store.recover_interrupted_v2() == [job_id]
    assert store.get_v2_job(job_id)["state"] == "paused"
    assert store._require_connection().execute(
        "SELECT paused_from_state FROM v2_jobs WHERE job_id=?", (job_id,)
    ).fetchone()[0] == "upscaling"

    executor = _TestOnlyExecutor(store, finish_on_submit=False)
    dispatcher = V2JobDispatcher(store, executor=executor, model_is_selectable=lambda: True)

    async def exercise() -> None:
        resumed = await dispatcher.control_job(job_id, "resume")
        assert resumed["snapshot"]["state"] == "upscaling"

    asyncio.run(exercise())
    assert executor.submitted == [(job_id, str(tmp_path / "input.mkv"))]
    assert store.get_v2_job(job_id)["state"] == "upscaling"
    assert [saved["part_id"] for saved in store.get_v2_job(job_id)["parts"]] == [part["part_id"]]
    store.close()


def test_recovered_in_flight_part_is_reusable_when_resumed_job_dispatches(tmp_path):
    store = JobStore(tmp_path / "resume-inflight-part.sqlite3")
    store.initialize()
    _batch_id, [job_id] = _create_batch(store, tmp_path)
    with store._tx() as (connection, _events):
        connection.execute(
            "UPDATE v2_jobs SET state='upscaling',stage='upscale' WHERE job_id=?", (job_id,)
        )
        connection.execute(
            "UPDATE v2_stage_runs SET state='running' WHERE job_id=? AND stage='upscale'", (job_id,)
        )
    part = store.create_job_part(job_id, 0, 0, 9, 0, 9, 1, 25, 0, 9, "resume-part.mkv")
    store.transition_job_part(part["part_id"], "processing")
    assert store.recover_interrupted_v2() == [job_id]
    interrupted = store.get_job_part(part["part_id"])
    assert interrupted["state"] == "failed"
    assert interrupted["failure_details"]["code"] == "interrupted_after_restart"

    class _RecreatingExecutor(_TestOnlyExecutor):
        def __init__(self, store):
            super().__init__(store, finish_on_submit=False)
            self.recreated_part = None

        async def submit(self, submitted_job_id, snapshot, on_finished):
            self.recreated_part = self.store.create_job_part(
                submitted_job_id, 0, 0, 9, 0, 9, 1, 25, 0, 9, "resume-part.mkv"
            )
            await super().submit(submitted_job_id, snapshot, on_finished)

    executor = _RecreatingExecutor(store)
    dispatcher = V2JobDispatcher(store, executor=executor, model_is_selectable=lambda: True)
    asyncio.run(dispatcher.control_job(job_id, "resume"))

    assert executor.recreated_part["part_id"] == part["part_id"]
    assert executor.recreated_part["state"] == "queued"
    assert store.get_v2_job(job_id)["state"] == "upscaling"
    store.close()


def test_repeated_resume_is_idempotent_for_queued_job_and_batch_without_worker(tmp_path):
    store = JobStore(tmp_path / "repeat-resume-queued.sqlite3")
    store.initialize()
    batch_id, [job_id] = _create_batch(store, tmp_path)
    dispatcher = V2JobDispatcher(store)

    async def exercise() -> None:
        job_result = await dispatcher.control_job(job_id, "resume")
        batch_result = await dispatcher.control_batch(batch_id, "resume")
        assert job_result["changed"] is False
        assert job_result["snapshot"]["state"] == "queued"
        assert batch_result["changed"] is False
        assert batch_result["snapshot"]["state"] == "queued"

    asyncio.run(exercise())
    store.close()
