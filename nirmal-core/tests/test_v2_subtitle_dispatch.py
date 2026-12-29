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


def _create_job(
    store: JobStore,
    mode: str,
    subtitle: dict | None,
    *,
    subtitle_action: str | None = None,
) -> tuple[str, str]:
    batch_id = str(uuid.uuid4())
    job_id = str(uuid.uuid4())
    marker = f"dispatch-{mode}-{uuid.uuid4().hex[:6]}"
    has_restoration = mode in {
        "restore_only",
        "restore_only_and_subtitle",
        "restore_then_upscale",
        "restore_then_upscale_and_subtitle",
    }
    has_upscale = mode in {
        "upscale_only",
        "upscale_only_and_subtitle",
        "restore_then_upscale",
        "restore_then_upscale_and_subtitle",
    }
    request = {
        "sources": [{"kind": "file", "path": f"C:\\media\\{marker}.mkv"}],
        "recursive": False,
        "on_error": "continue",
        "mode": mode,
        "profile_id": None,
        "restoration_settings": {"model_id": marker} if has_restoration else None,
        "upscale": {"model_id": marker, "scale": {"kind": "factor", "value": 2.0}} if has_upscale else None,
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
        "subtitle_action": subtitle_action,
    }])
    return batch_id, job_id


ALL_SUBTITLE_MODES = [
    "subtitle_only",
    "restore_only_and_subtitle",
    "upscale_only_and_subtitle",
    "restore_then_upscale_and_subtitle",
]
COMBINED_SUBTITLE_MODES = [
    "restore_only_and_subtitle",
    "upscale_only_and_subtitle",
    "restore_then_upscale_and_subtitle",
]


@pytest.mark.parametrize("mode", ALL_SUBTITLE_MODES)
def test_subtitle_job_is_deferred_not_handed_off_when_engine_not_ready(tmp_path, mode: str) -> None:
    store = _initialized_store(tmp_path / "deferred.sqlite3")
    _batch_id, job_id = _create_job(store, mode, {"checkpoint": "faster-whisper-small", "device": "cpu"})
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


@pytest.mark.parametrize("mode", ALL_SUBTITLE_MODES)
def test_startup_leaves_deferred_subtitle_jobs_queued_without_failing(tmp_path, mode: str) -> None:
    store = _initialized_store(tmp_path / "startup.sqlite3")
    _batch_id, job_id = _create_job(store, mode, {"checkpoint": "faster-whisper-small", "device": "cpu"})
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
    _b1, cpu_job = _create_job(store, "subtitle_only", {"checkpoint": "faster-whisper-small", "device": "cpu"})
    _b2, cuda_job = _create_job(store, "subtitle_only", {"checkpoint": "faster-whisper-small", "device": "cuda"})
    seen: list[dict[str, Any]] = []

    def _ready_for_cpu_only(subtitle: dict[str, Any]) -> bool:
        seen.append(dict(subtitle))
        return subtitle == {"checkpoint": "faster-whisper-small", "device": "cpu"}

    executor = _RecordingExecutor()
    dispatcher = V2JobDispatcher(
        store,
        executor=executor,
        model_is_selectable=lambda: True,
        subtitle_engine_is_ready=_ready_for_cpu_only,
    )

    asyncio.run(dispatcher.submit(cpu_job))
    with pytest.raises(V2WorkerUnavailable):
        asyncio.run(dispatcher.submit(cuda_job))

    assert executor.submitted == [cpu_job]
    assert {"checkpoint": "faster-whisper-small", "device": "cuda"} in seen
    assert store.get_v2_job(cuda_job)["state"] == "queued"


def test_subtitle_only_readiness_does_not_authorize_video_or_combined_modes(tmp_path) -> None:
    store = _initialized_store(tmp_path / "subtitle-only-auth.sqlite3")
    restore_batch, restore_job = _create_job(store, "restore_only", None)
    upscale_batch, upscale_job = _create_job(store, "upscale_only", None)
    combined_batch, combined_job = _create_job(
        store,
        "restore_then_upscale_and_subtitle",
        {"checkpoint": "faster-whisper-small", "device": "cpu"},
        subtitle_action="generate",
    )
    restore_sub_batch, restore_sub_job = _create_job(
        store,
        "restore_only_and_subtitle",
        {"checkpoint": "faster-whisper-small", "device": "cpu"},
        subtitle_action="generate",
    )
    upscale_sub_batch, upscale_sub_job = _create_job(
        store,
        "upscale_only_and_subtitle",
        {"checkpoint": "faster-whisper-small", "device": "cpu"},
        subtitle_action="generate",
    )
    sub_batch, sub_job = _create_job(
        store,
        "subtitle_only",
        {"checkpoint": "faster-whisper-small", "device": "cpu"},
        subtitle_action="generate",
    )
    executor = _RecordingExecutor()
    dispatcher = V2JobDispatcher(
        store,
        executor=executor,
        model_is_selectable=lambda: False,
        subtitle_engine_is_ready=lambda _subtitle: True,
    )

    # Shared video worker readiness stays False even when subtitle engine is ready.
    assert dispatcher.processing_workers_ready is False

    # startup dispatches only subtitle_only; all video and combined jobs remain queued.
    report = asyncio.run(dispatcher.startup())
    assert executor.submitted == [sub_job]
    for blocked in (restore_job, upscale_job, combined_job, restore_sub_job, upscale_sub_job):
        assert blocked in report["queued"]
        assert store.get_v2_job(blocked)["state"] == "queued"

    # Direct submit and paused resume reject video and combined modes without dispatch.
    for blocked_batch, blocked_job in (
        (restore_batch, restore_job),
        (upscale_batch, upscale_job),
        (combined_batch, combined_job),
        (restore_sub_batch, restore_sub_job),
        (upscale_sub_batch, upscale_sub_job),
    ):
        with pytest.raises(V2WorkerUnavailable):
            asyncio.run(dispatcher.submit(blocked_job))
        store.control_v2_job(blocked_job, "pause")
        with pytest.raises(V2WorkerUnavailable):
            asyncio.run(dispatcher.control_job(blocked_job, "resume"))
        assert store.get_v2_job(blocked_job)["state"] == "paused"
        with pytest.raises(V2WorkerUnavailable):
            asyncio.run(dispatcher.control_batch(blocked_batch, "resume"))
        assert store.get_v2_job(blocked_job)["state"] == "paused"

    assert executor.submitted == [sub_job]

    # Paused subtitle_only job and batch CAN resume when executor + subtitle engine are ready.
    store.control_v2_job(sub_job, "pause")
    resumed = asyncio.run(dispatcher.control_job(sub_job, "resume"))
    assert resumed["changed"] is True
    assert executor.submitted == [sub_job, sub_job]

    store.control_v2_batch(sub_batch, "pause")
    batch_resumed = asyncio.run(dispatcher.control_batch(sub_batch, "resume"))
    assert batch_resumed["changed"] is True
    assert executor.submitted == [sub_job, sub_job, sub_job]


def test_subtitle_readiness_exception_fails_closed(tmp_path) -> None:
    store = _initialized_store(tmp_path / "raising.sqlite3")
    _batch_id, job_id = _create_job(store, "subtitle_only", {"checkpoint": "faster-whisper-small", "device": "cpu"})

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


@pytest.mark.parametrize("mode", COMBINED_SUBTITLE_MODES)
def test_preserve_only_combined_job_skips_subtitle_readiness_check(tmp_path, mode: str) -> None:
    store = _initialized_store(tmp_path / f"preserve-{mode}.sqlite3")
    _batch_id, job_id = _create_job(
        store,
        mode,
        {"checkpoint": "faster-whisper-small", "device": "cpu"},
        subtitle_action="preserve_existing",
    )
    subtitle_calls: list[dict[str, Any]] = []

    def _must_not_be_called(subtitle: dict[str, Any]) -> bool:
        subtitle_calls.append(dict(subtitle))
        return False

    executor = _RecordingExecutor()
    dispatcher = V2JobDispatcher(
        store,
        executor=executor,
        model_is_selectable=lambda: True,
        subtitle_engine_is_ready=_must_not_be_called,
    )

    asyncio.run(dispatcher.submit(job_id))
    assert executor.submitted == [job_id]
    assert subtitle_calls == []


def test_preserve_only_subtitle_only_job_is_never_dispatched(tmp_path) -> None:
    store = _initialized_store(tmp_path / "preserve-sub-only.sqlite3")
    _batch_id, job_id = _create_job(
        store,
        "subtitle_only",
        {"checkpoint": "faster-whisper-small", "device": "cpu"},
        subtitle_action="preserve_existing",
    )
    subtitle_calls: list[dict[str, Any]] = []
    executor = _RecordingExecutor()
    dispatcher = V2JobDispatcher(
        store,
        executor=executor,
        model_is_selectable=lambda: True,
        subtitle_engine_is_ready=lambda s: subtitle_calls.append(dict(s)) or True,
    )

    with pytest.raises(V2WorkerUnavailable, match="skipped"):
        asyncio.run(dispatcher.submit(job_id))
    assert executor.submitted == []
    assert subtitle_calls == []


def test_non_subtitle_jobs_do_not_depend_on_subtitle_readiness(tmp_path) -> None:
    store = _initialized_store(tmp_path / "restore.sqlite3")
    _batch_id, job_id = _create_job(store, "restore_only", None)
    executor = _RecordingExecutor()
    dispatcher = V2JobDispatcher(
        store,
        executor=executor,
        model_is_selectable=lambda: True,
        subtitle_engine_is_ready=lambda _subtitle: False,
    )

    asyncio.run(dispatcher.submit(job_id))

    assert executor.submitted == [job_id]
