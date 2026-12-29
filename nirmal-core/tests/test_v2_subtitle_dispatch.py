"""Stage-dispatch boundary for subtitle jobs: subtitle work is deferred, never faked."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import pytest

from nirmal.api.v2_dispatch import V2JobDispatcher, V2WorkerUnavailable
from nirmal.core import JobStore


class _RecordingExecutor:
    """Test-only hand-off recorder; performs no processing."""

    def __init__(self) -> None:
        self.submitted: list[str] = []

    async def submit(self, job_id: str, _snapshot: dict[str, Any], _on_finished) -> None:
        self.submitted.append(job_id)

    async def request_stop(self, _job_id: str) -> None:
        return None


def _initialized_store(path) -> JobStore:
    store = JobStore(path)
    store.initialize()
    return store


def _create_job(store: JobStore, mode: str, subtitle: dict | None) -> str:
    batch_id = str(uuid.uuid4())
    job_id = str(uuid.uuid4())
    marker = f"dispatch-{mode}-{uuid.uuid4().hex[:6]}"
    request = {
        "sources": [{"kind": "file", "path": f"C:\\media\\{marker}.mkv"}],
        "recursive": False,
        "on_error": "continue",
        "mode": mode,
        "profile_id": None,
        "restoration_settings": None if mode == "subtitle_only" else {"model_id": marker},
        "upscale": None,
        "subtitle": subtitle,
        "segmentation": {"enabled": "auto", "target_part_duration_seconds": 300, "hard_cut_snap_tolerance_seconds": 30, "keep_parts": True},
        "output": {"output_root": f"C:\\out\\{marker}", "temp_root": None, "container": "auto", "codec": "h264", "quality": "same_as_source", "overwrite": "reject", "color_policy": "sdr_bt709_only"},
    }
    probe = {"width": 320, "height": 180, "fps_num": 25, "fps_den": 1, "frame_count": 75, "duration_seconds": 3.0}
    store.create_v2_batch(batch_id, request, [{
        "input": request["sources"][0]["path"],
        "size_bytes": 100,
        "mtime_ns": 200,
        "state": "queued",
        "job_id": job_id,
        "error": None,
        "output_path": f"C:\\out\\{marker}\\{marker}.mkv",
        "probe": probe,
    }])
    return job_id


def test_subtitle_job_is_deferred_not_handed_off_when_engine_not_ready(tmp_path) -> None:
    store = _initialized_store(tmp_path / "deferred.sqlite3")
    job_id = _create_job(store, "subtitle_only", {"checkpoint": "tiny", "device": "cpu"})
    executor = _RecordingExecutor()
    dispatcher = V2JobDispatcher(
        store,
        executor=executor,
        model_is_selectable=lambda: True,
        subtitle_engine_is_ready=lambda _subtitle: False,
    )

    with pytest.raises(V2WorkerUnavailable, match="subtitle engine"):
        asyncio.run(dispatcher.submit(job_id))

    assert executor.submitted == []
    assert store.get_v2_job(job_id)["state"] == "queued"


def test_startup_leaves_deferred_subtitle_jobs_queued_without_failing(tmp_path) -> None:
    store = _initialized_store(tmp_path / "startup.sqlite3")
    job_id = _create_job(store, "subtitle_only", {"checkpoint": "tiny", "device": "cpu"})
    executor = _RecordingExecutor()
    dispatcher = V2JobDispatcher(
        store,
        executor=executor,
        model_is_selectable=lambda: True,
        subtitle_engine_is_ready=lambda _subtitle: False,
    )

    report = asyncio.run(dispatcher.startup())

    assert job_id in report["queued"]
    assert executor.submitted == []
    assert store.get_v2_job(job_id)["state"] == "queued"


def test_subtitle_readiness_is_checked_for_each_jobs_own_selection(tmp_path) -> None:
    store = _initialized_store(tmp_path / "per-job.sqlite3")
    tiny_job = _create_job(store, "subtitle_only", {"checkpoint": "tiny", "device": "cpu"})
    medium_job = _create_job(store, "subtitle_only", {"checkpoint": "medium", "device": "cpu"})
    seen: list[dict[str, Any]] = []

    def _ready_for_tiny_only(subtitle: dict[str, Any]) -> bool:
        seen.append(dict(subtitle))
        return subtitle == {"checkpoint": "tiny", "device": "cpu"}

    executor = _RecordingExecutor()
    dispatcher = V2JobDispatcher(
        store,
        executor=executor,
        model_is_selectable=lambda: True,
        subtitle_engine_is_ready=_ready_for_tiny_only,
    )

    asyncio.run(dispatcher.submit(tiny_job))
    with pytest.raises(V2WorkerUnavailable):
        asyncio.run(dispatcher.submit(medium_job))

    assert executor.submitted == [tiny_job]
    assert {"checkpoint": "medium", "device": "cpu"} in seen
    assert store.get_v2_job(medium_job)["state"] == "queued"


def test_subtitle_readiness_exception_fails_closed(tmp_path) -> None:
    store = _initialized_store(tmp_path / "raising.sqlite3")
    job_id = _create_job(store, "subtitle_only", {"checkpoint": "tiny", "device": "cpu"})

    def _boom(_subtitle: dict[str, Any]) -> bool:
        raise RuntimeError("engine detail must not matter")

    executor = _RecordingExecutor()
    dispatcher = V2JobDispatcher(
        store,
        executor=executor,
        model_is_selectable=lambda: True,
        subtitle_engine_is_ready=_boom,
    )
    with pytest.raises(V2WorkerUnavailable):
        asyncio.run(dispatcher.submit(job_id))
    assert executor.submitted == []


def test_non_subtitle_jobs_do_not_depend_on_subtitle_readiness(tmp_path) -> None:
    store = _initialized_store(tmp_path / "restore.sqlite3")
    job_id = _create_job(store, "restore_only", None)
    executor = _RecordingExecutor()
    dispatcher = V2JobDispatcher(
        store,
        executor=executor,
        model_is_selectable=lambda: True,
        subtitle_engine_is_ready=lambda _subtitle: False,
    )

    asyncio.run(dispatcher.submit(job_id))

    assert executor.submitted == [job_id]
