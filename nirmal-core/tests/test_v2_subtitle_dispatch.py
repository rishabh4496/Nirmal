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
        self.stop_requests: list[str] = []
        self.callbacks: dict[str, Any] = {}

    async def submit(self, job_id: str, _snapshot: dict[str, Any], on_finished) -> None:
        self.submitted.append(job_id)
        self.callbacks[job_id] = on_finished

    async def request_stop(self, job_id: str) -> None:
        self.stop_requests.append(job_id)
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
]
COMBINED_SUBTITLE_MODES = [
    "restore_only_and_subtitle",
    "upscale_only_and_subtitle",
]
UNSUPPORTED_MODES = [
    "restore_then_upscale",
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
    # Release executor ownership first, as a real V2Executor must before re-dispatch.
    asyncio.run(executor.callbacks[sub_job](sub_job))
    store.control_v2_job(sub_job, "pause")
    resumed = asyncio.run(dispatcher.control_job(sub_job, "resume"))
    assert resumed["changed"] is True
    assert executor.submitted == [sub_job, sub_job]

    asyncio.run(executor.callbacks[sub_job](sub_job))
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


def test_concurrent_duplicate_submit_dispatches_job_once(tmp_path) -> None:
    store = _initialized_store(tmp_path / "concurrent-submit.sqlite3")
    _batch_id, job_id = _create_job(store, "subtitle_only", {"checkpoint": "faster-whisper-small", "device": "cpu"})

    class _BlockingExecutor:
        def __init__(self) -> None:
            self.submitted: list[str] = []
            self.entered = asyncio.Event()
            self.release = asyncio.Event()

        async def submit(self, submitted_id: str, _snapshot: dict[str, Any], _on_finished) -> None:
            self.submitted.append(submitted_id)
            self.entered.set()
            await self.release.wait()

        async def request_stop(self, _job_id: str) -> None:
            return None

    async def exercise() -> None:
        executor = _BlockingExecutor()
        dispatcher = V2JobDispatcher(
            store,
            executor=executor,
            model_is_selectable=lambda: True,
            subtitle_engine_is_ready=lambda _subtitle: True,
        )
        # Race 1: both submit() calls start before get_v2_job yields back.
        first = asyncio.create_task(dispatcher.submit(job_id))
        second = asyncio.create_task(dispatcher.submit(job_id))
        await executor.entered.wait()
        # Race 2: a third submit() arrives while the first executor.submit() is blocked.
        await dispatcher.submit(job_id)
        executor.release.set()
        await asyncio.gather(first, second)
        # Race 3: a sequential submit() while ownership is still active also no-ops.
        await dispatcher.submit(job_id)
        assert executor.submitted == [job_id]

    asyncio.run(exercise())


def test_submission_error_and_stale_callback_cannot_discard_new_owner(tmp_path) -> None:
    store = _initialized_store(tmp_path / "ownership-race.sqlite3")
    _batch_id, job_id = _create_job(store, "restore_only", None)

    class _RacyExecutor:
        def __init__(self) -> None:
            self.calls = 0
            self.callbacks: list[Any] = []
            self.stop_requests: list[str] = []
            self.fail_first_ready = asyncio.Event()
            self.first_released = asyncio.Event()

        async def submit(self, submitted_id: str, _snapshot: dict[str, Any], on_finished) -> None:
            self.calls += 1
            self.callbacks.append(on_finished)
            if self.calls == 1:
                # Release submission 1 ownership early so a second submission can take over.
                await on_finished(submitted_id)
                self.first_released.set()
                await self.fail_first_ready.wait()
                raise RuntimeError("late failure from superseded submission")
            # Submission 2 accepts ownership and transitions the job to active.
            with store._tx() as (connection, _events):
                connection.execute("UPDATE v2_jobs SET state='upscaling',stage='upscale' WHERE job_id=?", (submitted_id,))

        async def request_stop(self, stopped_id: str) -> None:
            self.stop_requests.append(stopped_id)

    async def exercise() -> None:
        executor = _RacyExecutor()
        dispatcher = V2JobDispatcher(
            store,
            executor=executor,
            model_is_selectable=lambda: True,
        )
        first = asyncio.create_task(dispatcher.submit(job_id))
        await executor.first_released.wait()
        # Simulate a second submission taking ownership while submission 1 is unwinding.
        token_2 = object()
        dispatcher._active_jobs[job_id] = token_2
        with store._v2_claim_lock:
            store._v2_dispatch_claims[job_id] = {
                "token": token_2,
                "phase": "active",
                "stop_requested": False,
                "stop_notified": False,
            }
        executor.fail_first_ready.set()
        with pytest.raises(Exception):
            await first
        # Submission 1's late exception must NOT discard token_2 or fail the job.
        assert dispatcher._active_jobs.get(job_id) is token_2
        assert store.get_v2_job(job_id)["state"] == "queued"

        # Stale callback from submission 1 must NOT discard token_2 or complete stop.
        await executor.callbacks[0](job_id)
        assert dispatcher._active_jobs.get(job_id) is token_2

        # Real stop request must still route to executor.request_stop while token_2 owns it.
        with store._tx() as (connection, _events):
            connection.execute("UPDATE v2_jobs SET state='upscaling',stage='upscale' WHERE job_id=?", (job_id,))
        stopped = await dispatcher.control_job(job_id, "stop")
        assert stopped["snapshot"]["state"] == "stopping"
        assert executor.stop_requests == [job_id]

    asyncio.run(exercise())


def test_executor_raising_worker_unavailable_preserves_queued_state(tmp_path) -> None:
    store = _initialized_store(tmp_path / "executor-unavailable.sqlite3")
    _batch_id, job_id = _create_job(store, "subtitle_only", {"checkpoint": "faster-whisper-small", "device": "cpu"})

    class _UnavailableExecutor:
        async def submit(self, _job_id: str, _snapshot: dict[str, Any], _on_finished) -> None:
            raise V2WorkerUnavailable("temporarily unavailable")

        async def request_stop(self, _job_id: str) -> None:
            return None

    dispatcher = V2JobDispatcher(
        store,
        executor=_UnavailableExecutor(),
        model_is_selectable=lambda: True,
        subtitle_engine_is_ready=lambda _subtitle: True,
    )
    with pytest.raises(V2WorkerUnavailable):
        asyncio.run(dispatcher.submit(job_id))
    assert store.get_v2_job(job_id)["state"] == "queued"
    assert job_id not in dispatcher._active_jobs


@pytest.mark.parametrize("terminal_state", ["stopped", "completed", "failed", "cancelled"])
def test_dispatcher_batch_resume_ignores_terminal_batches(tmp_path, terminal_state: str) -> None:
    store = _initialized_store(tmp_path / f"terminal-{terminal_state}.sqlite3")
    batch_id, job_id = _create_job(store, "restore_only", None)
    with store._tx() as (connection, _events):
        connection.execute(
            "UPDATE v2_jobs SET state=?,resume_eligible=0 WHERE job_id=?",
            (terminal_state, job_id),
        )
        connection.execute("UPDATE v2_batches SET state=? WHERE batch_id=?", (terminal_state, batch_id))

    dispatcher = V2JobDispatcher(store)
    result = asyncio.run(dispatcher.control_batch(batch_id, "resume"))
    assert result["changed"] is False
    assert result["snapshot"]["state"] == terminal_state
    assert store.get_v2_job(job_id)["state"] == terminal_state


@pytest.mark.parametrize("mode", UNSUPPORTED_MODES)
@pytest.mark.parametrize("subtitle_action", [None, "generate", "preserve_existing"])
def test_unsupported_combined_modes_stay_undispatchable_even_when_all_ready(
    tmp_path, mode: str, subtitle_action: str | None
) -> None:
    subtitle = {"checkpoint": "faster-whisper-small", "device": "cpu"} if mode.endswith("_subtitle") else None
    store = _initialized_store(tmp_path / f"unsupported-{mode}-{subtitle_action}.sqlite3")
    batch_id, job_id = _create_job(store, mode, subtitle, subtitle_action=subtitle_action)
    executor = _RecordingExecutor()
    dispatcher = V2JobDispatcher(
        store,
        executor=executor,
        model_is_selectable=lambda: True,
        subtitle_engine_is_ready=lambda _subtitle: True,
    )

    ready, reason = dispatcher.mode_ready_for(store.get_v2_job(job_id))
    assert ready is False
    assert mode in reason

    report = asyncio.run(dispatcher.startup())
    assert job_id in report["queued"]
    assert executor.submitted == []

    with pytest.raises(V2WorkerUnavailable, match=mode):
        asyncio.run(dispatcher.submit(job_id))
    assert executor.submitted == []
    assert store.get_v2_job(job_id)["state"] == "queued"

    store.control_v2_job(job_id, "pause")
    with pytest.raises(V2WorkerUnavailable, match=mode):
        asyncio.run(dispatcher.control_job(job_id, "resume"))
    assert store.get_v2_job(job_id)["state"] == "paused"
    with pytest.raises(V2WorkerUnavailable, match=mode):
        asyncio.run(dispatcher.control_batch(batch_id, "resume"))
    assert store.get_v2_job(job_id)["state"] == "paused"
    assert executor.submitted == []


@pytest.mark.parametrize("stop_via", ["job", "batch", "store"])
def test_submit_stop_race_between_claim_and_handoff_never_reaches_executor(tmp_path, stop_via: str) -> None:
    store = _initialized_store(tmp_path / f"submit-stop-race-{stop_via}.sqlite3")
    batch_id, job_id = _create_job(store, "subtitle_only", {"checkpoint": "faster-whisper-small", "device": "cpu"})
    executor = _RecordingExecutor()
    dispatcher = V2JobDispatcher(
        store,
        executor=executor,
        model_is_selectable=lambda: True,
        subtitle_engine_is_ready=lambda _subtitle: True,
    )

    stop_done = False

    def _stop_during_readiness(_subtitle: dict[str, Any]) -> bool:
        nonlocal stop_done
        if not stop_done:
            stop_done = True
            if stop_via == "job":
                result = store.request_v2_stop(job_id)
                assert result["snapshot"]["state"] == "stopped"
            elif stop_via == "batch":
                result = store.control_v2_batch(batch_id, "stop")
                assert result["snapshot"]["state"] == "stopped"
            else:
                result = store.request_v2_stop(job_id)
                assert result["snapshot"]["state"] == "stopped"
        return True

    dispatcher._subtitle_engine_is_ready = _stop_during_readiness

    asyncio.run(dispatcher.submit(job_id))

    assert executor.submitted == []
    assert job_id not in dispatcher._active_jobs
    assert job_id not in dispatcher._submitting_jobs
    assert job_id not in store._v2_dispatch_claims
    snapshot = store.get_v2_job(job_id)
    assert snapshot["state"] == "stopped"
    assert snapshot["resume_eligible"] is False


@pytest.mark.parametrize("stop_via", ["job", "batch"])
def test_stop_during_executor_handoff_is_not_lost_before_acceptance(tmp_path, stop_via: str) -> None:
    store = _initialized_store(tmp_path / "stop-during-submit.sqlite3")
    batch_id, job_id = _create_job(store, "restore_only", None)

    class _SlowExecutor:
        def __init__(self) -> None:
            self.entered = asyncio.Event()
            self.release = asyncio.Event()
            self.stop_requests: list[str] = []
            self.on_finished = None

        async def submit(self, _job_id: str, _snapshot: dict[str, Any], on_finished) -> None:
            self.on_finished = on_finished
            self.entered.set()
            await self.release.wait()

        async def request_stop(self, stopped_id: str) -> None:
            self.stop_requests.append(stopped_id)

    async def exercise() -> None:
        executor = _SlowExecutor()
        dispatcher = V2JobDispatcher(store, executor=executor, model_is_selectable=lambda: True)
        submit_task = asyncio.create_task(dispatcher.submit(job_id))
        await executor.entered.wait()

        # The public dispatcher path sees an active token here, but the executor
        # has not accepted ownership. It must leave Stop pending for handoff.
        if stop_via == "job":
            stop_result = await dispatcher.control_job(job_id, "stop")
            assert stop_result["snapshot"]["state"] == "stopping"
        else:
            stop_result = await dispatcher.control_batch(batch_id, "stop")
            assert stop_result["snapshot"]["state"] == "stopping"

        # Once executor.submit returns, dispatcher must forward the stop notification once.
        executor.release.set()
        await submit_task
        assert executor.stop_requests == [job_id]
        assert store.get_v2_job(job_id)["state"] == "stopping"

        assert executor.on_finished is not None
        finished = await executor.on_finished(job_id)
        assert finished["state"] == "stopped"
        assert job_id not in dispatcher._active_jobs
        assert job_id not in store._v2_dispatch_claims

    asyncio.run(exercise())


def test_cancelled_executor_handoff_completes_pending_stop(tmp_path) -> None:
    store = _initialized_store(tmp_path / "cancel-stopping-submit.sqlite3")
    _batch_id, job_id = _create_job(store, "restore_only", None)

    class _CancellableExecutor:
        def __init__(self) -> None:
            self.entered = asyncio.Event()
            self.never = asyncio.Event()
            self.stop_requests = 0

        async def submit(self, _job_id: str, _snapshot: dict[str, Any], _on_finished) -> None:
            self.entered.set()
            await self.never.wait()

        async def request_stop(self, _job_id: str) -> None:
            self.stop_requests += 1

    async def exercise() -> None:
        executor = _CancellableExecutor()
        dispatcher = V2JobDispatcher(store, executor=executor, model_is_selectable=lambda: True)
        submit_task = asyncio.create_task(dispatcher.submit(job_id))
        await executor.entered.wait()
        stopping = await dispatcher.control_job(job_id, "stop")
        assert stopping["snapshot"]["state"] == "stopping"
        assert executor.stop_requests == 0  # ownership not accepted yet
        submit_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await submit_task

        assert store.get_v2_job(job_id)["state"] == "stopped"
        assert job_id not in dispatcher._active_jobs
        assert job_id not in store._v2_dispatch_claims

    asyncio.run(exercise())


@pytest.mark.parametrize("stop_via", ["job", "batch"])
def test_failed_active_stop_notification_can_be_retried(tmp_path, stop_via: str) -> None:
    store = _initialized_store(tmp_path / f"retry-stop-{stop_via}.sqlite3")
    batch_id, job_id = _create_job(store, "restore_only", None)

    class _RetryExecutor:
        def __init__(self) -> None:
            self.stop_requests = 0

        async def submit(self, _job_id: str, _snapshot: dict[str, Any], _on_finished) -> None:
            return None

        async def request_stop(self, _job_id: str) -> None:
            self.stop_requests += 1
            if self.stop_requests == 1:
                raise RuntimeError("executor did not accept the first Stop notification")

    async def exercise() -> None:
        executor = _RetryExecutor()
        dispatcher = V2JobDispatcher(store, executor=executor, model_is_selectable=lambda: True)
        await dispatcher.submit(job_id)

        with pytest.raises(RuntimeError, match="did not accept"):
            if stop_via == "job":
                await dispatcher.control_job(job_id, "stop")
            else:
                await dispatcher.control_batch(batch_id, "stop")
        assert executor.stop_requests == 1
        assert store.get_v2_job(job_id)["state"] == "stopping"

        if stop_via == "job":
            result = await dispatcher.control_job(job_id, "stop")
        else:
            result = await dispatcher.control_batch(batch_id, "stop")
        assert result["snapshot"]["state"] in {"stopping", "stopped"}
        assert executor.stop_requests == 2

    asyncio.run(exercise())


def test_failed_stop_notification_after_handoff_can_be_retried(tmp_path) -> None:
    store = _initialized_store(tmp_path / "retry-handoff-stop.sqlite3")
    _batch_id, job_id = _create_job(store, "restore_only", None)

    class _HandoffExecutor:
        def __init__(self) -> None:
            self.entered = asyncio.Event()
            self.release = asyncio.Event()
            self.stop_requests = 0

        async def submit(self, _job_id: str, _snapshot: dict[str, Any], _on_finished) -> None:
            self.entered.set()
            await self.release.wait()

        async def request_stop(self, _job_id: str) -> None:
            self.stop_requests += 1
            if self.stop_requests == 1:
                raise RuntimeError("executor did not accept the first Stop notification")

    async def exercise() -> None:
        executor = _HandoffExecutor()
        dispatcher = V2JobDispatcher(store, executor=executor, model_is_selectable=lambda: True)
        task = asyncio.create_task(dispatcher.submit(job_id))
        await executor.entered.wait()
        result = await dispatcher.control_job(job_id, "stop")
        assert result["snapshot"]["state"] == "stopping"
        executor.release.set()
        with pytest.raises(RuntimeError, match="did not accept"):
            await task
        assert executor.stop_requests == 1

        await dispatcher.control_job(job_id, "stop")
        assert executor.stop_requests == 2
        assert store.get_v2_job(job_id)["state"] == "stopping"

    asyncio.run(exercise())


@pytest.mark.parametrize("stop_via", ["job", "batch"])
def test_concurrent_stop_waiter_retries_failed_notification(tmp_path, stop_via: str) -> None:
    store = _initialized_store(tmp_path / f"concurrent-retry-{stop_via}.sqlite3")
    batch_id, job_id = _create_job(store, "restore_only", None)

    class _ConcurrentRetryExecutor:
        def __init__(self) -> None:
            self.first_entered = asyncio.Event()
            self.release_first = asyncio.Event()
            self.stop_requests = 0

        async def submit(self, _job_id: str, _snapshot: dict[str, Any], _on_finished) -> None:
            return None

        async def request_stop(self, _job_id: str) -> None:
            self.stop_requests += 1
            if self.stop_requests == 1:
                self.first_entered.set()
                await self.release_first.wait()
                raise RuntimeError("first concurrent Stop delivery failed")

    async def stop(dispatcher: V2JobDispatcher) -> dict[str, Any]:
        if stop_via == "job":
            return await dispatcher.control_job(job_id, "stop")
        return await dispatcher.control_batch(batch_id, "stop")

    async def exercise() -> None:
        executor = _ConcurrentRetryExecutor()
        dispatcher = V2JobDispatcher(store, executor=executor, model_is_selectable=lambda: True)
        await dispatcher.submit(job_id)
        first = asyncio.create_task(stop(dispatcher))
        await executor.first_entered.wait()
        second = asyncio.create_task(stop(dispatcher))
        await asyncio.sleep(0)  # Let the second Stop attach to the first in-flight delivery.
        assert not second.done()
        executor.release_first.set()

        first_result, second_result = await asyncio.gather(first, second, return_exceptions=True)
        assert isinstance(first_result, RuntimeError)
        assert isinstance(second_result, dict)
        assert second_result["snapshot"]["state"] in {"stopping", "stopped"}
        assert executor.stop_requests == 2

    asyncio.run(exercise())


def test_stop_after_resume_does_not_join_prior_submission_notification(tmp_path) -> None:
    store = _initialized_store(tmp_path / "stop-resume-stop-notification.sqlite3")
    _batch_id, job_id = _create_job(store, "restore_only", None)
    store.save_upscale_checkpoint(
        job_id,
        attempt=1,
        window_index=0,
        window_start=0,
        window_end=8,
        pts=0,
        time_base_num=1,
        time_base_den=24,
        identity={"source_sha256": "a" * 64},
        output_relpath="checkpoint-000.bin",
        output_sha256="b" * 64,
    )

    class _UnwindingStopExecutor:
        def __init__(self) -> None:
            self.callbacks: list[Any] = []
            self.stop_requests = 0
            self.first_finished = asyncio.Event()
            self.second_entered = asyncio.Event()
            self.release_first = asyncio.Event()

        async def submit(self, _job_id: str, _snapshot: dict[str, Any], on_finished) -> None:
            self.callbacks.append(on_finished)

        async def request_stop(self, stopped_id: str) -> None:
            self.stop_requests += 1
            callback = self.callbacks[self.stop_requests - 1]
            if self.stop_requests == 1:
                await callback(stopped_id)
                self.first_finished.set()
                await self.release_first.wait()
                return
            self.second_entered.set()
            await callback(stopped_id)

    async def exercise() -> None:
        executor = _UnwindingStopExecutor()
        dispatcher = V2JobDispatcher(store, executor=executor, model_is_selectable=lambda: True)
        await dispatcher.submit(job_id)

        first_stop = asyncio.create_task(dispatcher.control_job(job_id, "stop"))
        await executor.first_finished.wait()
        assert store.get_v2_job(job_id)["state"] == "stopped"
        assert store.get_v2_job(job_id)["resume_eligible"] is True

        resumed = await dispatcher.control_job(job_id, "resume")
        assert resumed["snapshot"]["state"] == "queued"
        assert len(executor.callbacks) == 2

        second_stop = asyncio.create_task(dispatcher.control_job(job_id, "stop"))
        try:
            await asyncio.wait_for(executor.second_entered.wait(), timeout=1)
            await second_stop
            assert executor.stop_requests == 2
            assert store.get_v2_job(job_id)["state"] == "stopped"
        finally:
            executor.release_first.set()
            await asyncio.gather(first_stop, second_stop, return_exceptions=True)

    asyncio.run(exercise())


def test_cancelled_submit_releases_ownership_without_swallowing_cancellation(tmp_path) -> None:
    store = _initialized_store(tmp_path / "cancel-submit.sqlite3")
    _batch_id, job_id = _create_job(store, "subtitle_only", {"checkpoint": "faster-whisper-small", "device": "cpu"})

    class _CancellableExecutor:
        def __init__(self) -> None:
            self.entered = asyncio.Event()
            self.submitted = 0
            self.never = asyncio.Event()

        async def submit(self, _job_id: str, _snapshot: dict[str, Any], _on_finished) -> None:
            self.submitted += 1
            if self.submitted == 1:
                self.entered.set()
                await self.never.wait()

        async def request_stop(self, _job_id: str) -> None:
            return None

    async def exercise() -> None:
        executor = _CancellableExecutor()
        dispatcher = V2JobDispatcher(
            store,
            executor=executor,
            model_is_selectable=lambda: True,
            subtitle_engine_is_ready=lambda _subtitle: True,
        )
        task = asyncio.create_task(dispatcher.submit(job_id))
        await executor.entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert job_id not in dispatcher._active_jobs
        assert job_id not in dispatcher._submitting_jobs
        assert job_id not in store._v2_dispatch_claims
        assert store.get_v2_job(job_id)["state"] == "queued"

        # A subsequent submit must not be blocked by any stuck token.
        await dispatcher.submit(job_id)
        assert executor.submitted == 2
        assert job_id in dispatcher._active_jobs

    asyncio.run(exercise())


def test_cancelled_claim_does_not_leak_store_claim(tmp_path) -> None:
    import threading

    store = _initialized_store(tmp_path / "cancel-claim.sqlite3")
    _batch_id, job_id = _create_job(store, "subtitle_only", {"checkpoint": "faster-whisper-small", "device": "cpu"})
    executor = _RecordingExecutor()
    dispatcher = V2JobDispatcher(
        store,
        executor=executor,
        model_is_selectable=lambda: True,
        subtitle_engine_is_ready=lambda _subtitle: True,
    )

    real_claim = store.claim_v2_dispatch
    entered = threading.Event()
    release = threading.Event()

    def _delayed_claim(target_id: str, token: object, *, cancel_event=None):
        entered.set()
        release.wait(timeout=5)
        return real_claim(target_id, token, cancel_event=cancel_event)

    async def exercise() -> None:
        store.claim_v2_dispatch = _delayed_claim  # type: ignore[method-assign]
        task = asyncio.create_task(dispatcher.submit(job_id))
        await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release.set()
        await asyncio.sleep(0.05)

        assert job_id not in dispatcher._active_jobs
        assert job_id not in dispatcher._submitting_jobs
        assert job_id not in store._v2_dispatch_claims
        assert executor.submitted == []

        store.claim_v2_dispatch = real_claim  # type: ignore[method-assign]
        await dispatcher.submit(job_id)
        assert executor.submitted == [job_id]

    asyncio.run(exercise())


def test_worker_finished_requires_matching_submission_token(tmp_path) -> None:
    store = _initialized_store(tmp_path / "worker-finished-token.sqlite3")
    _batch_id, job_id = _create_job(store, "restore_only", None)
    executor = _RecordingExecutor()
    dispatcher = V2JobDispatcher(store, executor=executor, model_is_selectable=lambda: True)

    async def exercise() -> None:
        await dispatcher.submit(job_id)
        active_token = dispatcher._active_jobs[job_id]
        with store._tx() as (connection, _events):
            connection.execute("UPDATE v2_jobs SET state='upscaling',stage='upscale' WHERE job_id=?", (job_id,))
        stopping = await dispatcher.control_job(job_id, "stop")
        assert stopping["snapshot"]["state"] == "stopping"

        # Tokenless call and wrong-token call must NOT evict the active owner or complete stop.
        after_none = await dispatcher.worker_finished(job_id)
        assert after_none["state"] == "stopping"
        assert dispatcher._active_jobs.get(job_id) is active_token

        after_wrong = await dispatcher.worker_finished(job_id, object())
        assert after_wrong["state"] == "stopping"
        assert dispatcher._active_jobs.get(job_id) is active_token

        # Matching token releases ownership and completes the pending stop.
        after_match = await dispatcher.worker_finished(job_id, active_token)
        assert after_match["state"] == "stopped"
        assert job_id not in dispatcher._active_jobs
        assert job_id not in store._v2_dispatch_claims

    asyncio.run(exercise())
