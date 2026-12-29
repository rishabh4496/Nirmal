"""Regression tests for Stage 3/4 dispatcher lifecycle hazards (NIR-005).

Covers bounded assembly progress, pause/cancel races at the restore and assembly
boundaries, durable replacement-spill recovery and cleanup, and fail-closed
assembly when a span has not been verified. Frame muxing and Stage 2 restoration
are replaced by deterministic fakes; no model, runtime, or media decoding is used.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
import pytest

import nirmal.api.jobs as jobs_module
import nirmal.muxer.verified as verified_module
from nirmal.api.jobs import ScanJobDispatcher
from nirmal.core import (
    EventType,
    JobCreateRequest,
    JobSettings,
    JobState,
    JobStore,
    SpanKind,
    SpanRecord,
    SpanState,
    Stage,
    StageRunState,
    WholeSelection,
)
from nirmal.muxer.frame_mux import FrameMuxStatus, ReplacementFrameStore
from nirmal.verifier import (
    CheckStatus,
    MetricCheck,
    RetryRecommendation,
    VerificationResult,
    VerificationStatus,
)

SOURCE_BYTES = b"source fixture for stage 3 and 4 lifecycle tests"
SOURCE_SHA256 = hashlib.sha256(SOURCE_BYTES).hexdigest()
FRAME_RGB = np.array([[[10, 20, 30]]], dtype=np.uint8)
FRAME_SHA256 = hashlib.sha256(FRAME_RGB.tobytes()).hexdigest()
ORPHAN_NAME = ".frame_00000001.rgb." + "a" * 32 + ".tmp"


def _passing_result() -> VerificationResult:
    return VerificationResult(
        status=VerificationStatus.PASS,
        metrics={
            name: MetricCheck(CheckStatus.PASS, 0.0, 0.1)
            for name in ("residual_mosaic_fraction", "sharpness_gain", "temporal_excess", "seam_edge_excess")
        },
        frame_count=1,
        start_frame=0,
        source_sha256=SOURCE_SHA256,
        retry=RetryRecommendation(False, 0, 0, "no retry needed"),
    )


def temp_root(tmp_path: Path) -> Path:
    """Keep spill storage under tmp_path; JobSettings.temp_root defaults to a fixed drive."""
    return tmp_path / "temp"


def _assembling_job(store: JobStore, tmp_path: Path, *, span_state: SpanState = SpanState.VERIFIED) -> tuple[str, Path]:
    """Create a job that has finished Stage 3 and is ready for assembly.

    The store refuses to enter ASSEMBLING with an unverified span, so a non-VERIFIED
    ``span_state`` is applied after the transition to model later manifest drift.
    """
    source = tmp_path / "source.mkv"
    source.write_bytes(SOURCE_BYTES)
    weights_root = tmp_path / "weights"
    output_root = tmp_path / "output"
    weights_root.mkdir()
    output_root.mkdir()
    snapshot = store.create_job(
        JobCreateRequest(
            input=str(source),
            output=str(output_root / "restored.mkv"),
            selection=WholeSelection(kind="whole"),
            settings=JobSettings(
                weights_root=str(weights_root),
                output_root=str(output_root),
                temp_root=str(temp_root(tmp_path)),
            ),
        )
    )
    job_id = snapshot.job_id
    store.transition_job(job_id, JobState.PROBING)
    store.transition_job(job_id, JobState.SCANNING)
    store.start_stage(job_id, Stage.SCAN, 1)
    store.finish_stage(job_id, Stage.SCAN, 1, StageRunState.COMPLETED, checkpoint={"checkpoint_version": 1, "complete": True})
    store.transition_job(job_id, JobState.RESTORING)
    store.start_stage(job_id, Stage.RESTORE, 1)
    store.finish_stage(job_id, Stage.RESTORE, 1, StageRunState.COMPLETED, checkpoint={"checkpoint_version": 1, "complete": True})
    store.transition_job(job_id, JobState.VERIFYING)
    store.start_stage(job_id, Stage.VERIFY, 1)
    store.finish_stage(
        job_id,
        Stage.VERIFY,
        1,
        StageRunState.COMPLETED,
        checkpoint={
            "checkpoint_version": 1,
            "complete": True,
            "source_sha256": SOURCE_SHA256,
            "replacement_sha256_by_frame": {"0": FRAME_SHA256},
            "results": [ScanJobDispatcher._verification_json(_passing_result())],
        },
    )
    span = SpanRecord(span_id=str(uuid.uuid4()), start_frame=0, end_frame=0, kind=SpanKind.MOSAIC_LTX, state=SpanState.VERIFIED)
    store.replace_spans(job_id, [span])
    store.transition_job(job_id, JobState.ASSEMBLING)
    if span_state is not SpanState.VERIFIED:
        store.replace_spans(job_id, [span.model_copy(update={"state": span_state})])
    return job_id, output_root / "restored.mkv"


def _seed_restored_frame(tmp_path: Path, job_id: str) -> Path:
    work_dir = temp_root(tmp_path) / "nirmal-restored-frames" / job_id
    work_dir.mkdir(parents=True)
    (work_dir / "frame_00000000.rgb").write_bytes(FRAME_RGB.tobytes())
    return work_dir


def _mux_result(*, ok: bool, status: FrameMuxStatus, output_path: str | None, error_code: str | None) -> SimpleNamespace:
    """Carry every field the dispatcher reads from a FrameMuxResult."""
    return SimpleNamespace(
        ok=ok,
        status=status,
        output_path=output_path,
        error_code=error_code,
        total_video_frames=1,
        replaced_frame_count=1,
        passthrough_frame_count=0,
        video_reencoded=True,
        clean_passthrough_packet_copied=False,
        timeline_verified=ok,
        audio_streams_copied=0,
        subtitle_streams_copied=0,
    )


def _publish_or_refuse(output_path: Path) -> SimpleNamespace:
    """Mirror the real muxer contract: overwrite=False refuses an existing output."""
    if output_path.exists():
        return _mux_result(ok=False, status=FrameMuxStatus.FAILED, output_path=None, error_code="output_exists")
    output_path.write_bytes(b"verified output")
    return _mux_result(ok=True, status=FrameMuxStatus.COMPLETED, output_path=str(output_path), error_code=None)


def _install_fake_mux(monkeypatch: pytest.MonkeyPatch, behavior: Callable[[Path, dict[str, Any]], SimpleNamespace]) -> list[int]:
    calls: list[int] = []

    def fake_assemble(source_path, output_path, replacements, verification, **kwargs):
        calls.append(1)
        return behavior(Path(output_path), kwargs)

    monkeypatch.setattr(verified_module, "assemble_verified_output", fake_assemble)
    monkeypatch.setattr(jobs_module, "probe_video_stream", lambda _path: SimpleNamespace(height=1, width=1))
    return calls


def _assembly_stage(store: JobStore, job_id: str):
    return next(stage for stage in store.get_job(job_id).stage_runs if stage.stage is Stage.ASSEMBLE)


def _all_events(store: JobStore, job_id: str) -> list:
    events: list = []
    after = 0
    while True:
        batch = store.events_after(job_id, after, limit=500)
        if not batch:
            return events
        events.extend(batch)
        after = batch[-1].seq


def test_assembly_progress_events_are_throttled_to_a_bounded_count(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        journal = tmp_path / "journals"
        job_id, output = _assembling_job(store, tmp_path)
        _seed_restored_frame(tmp_path, job_id)
        total_frames = 3000

        def behavior(output_path: Path, kwargs: dict[str, Any]) -> SimpleNamespace:
            progress = kwargs["progress_callback"]
            for done in range(1, total_frames + 1):
                progress(done, done)
            result = _publish_or_refuse(output_path)
            result.total_video_frames = total_frames
            return result

        _install_fake_mux(monkeypatch, behavior)
        dispatcher = ScanJobDispatcher(store, journal_root=journal)
        asyncio.run(dispatcher._run_assemble_stage(job_id))

        assert store.get_job(job_id).state is JobState.COMPLETED
        progress_events = [event for event in _all_events(store, job_id) if event.type is EventType.ASSEMBLY_PROGRESS]
        # The throttle admits frames 1, 301, ..., 2701 (ten events). The final event on
        # success reports the true total, so the last partial window is never dropped.
        assert [event.data["total_video_frames"] for event in progress_events] == [
            *range(1, 2702, 300),
            total_frames,
        ]
    finally:
        store.close()


def test_pause_that_lands_after_publish_does_not_strand_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        journal = tmp_path / "journals"
        job_id, output = _assembling_job(store, tmp_path)
        _seed_restored_frame(tmp_path, job_id)

        def behavior(output_path: Path, kwargs: dict[str, Any]) -> SimpleNamespace:
            result = _publish_or_refuse(output_path)
            # The pause arrives after the atomic publish, while the worker is still inside assembly.
            store.request_pause(job_id)
            deadline = time.monotonic() + 5
            while store.get_job(job_id).state is not JobState.PAUSED and time.monotonic() < deadline:
                time.sleep(0.01)
            return result

        _install_fake_mux(monkeypatch, behavior)
        dispatcher = ScanJobDispatcher(store, journal_root=journal)
        asyncio.run(dispatcher._run_assemble_stage(job_id))

        snapshot = store.get_job(job_id)
        assert snapshot.state is JobState.COMPLETED
        assert _assembly_stage(store, job_id).state is StageRunState.COMPLETED
        assert output.exists()
    finally:
        store.close()


def test_pause_acknowledged_between_post_publish_read_and_finish_stage_still_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        journal = tmp_path / "journals"
        job_id, output = _assembling_job(store, tmp_path)
        _seed_restored_frame(tmp_path, job_id)
        _install_fake_mux(monkeypatch, lambda output_path, _kwargs: _publish_or_refuse(output_path))

        original_finish_stage = store.finish_stage
        injected: list[int] = []

        def finish_stage_after_late_pause(target_job_id, stage, attempt, state, checkpoint=None, error=None):
            if stage is Stage.ASSEMBLE and state is StageRunState.COMPLETED and not injected:
                injected.append(1)
                # The pause lands after the post-publish read. The monitor must not be
                # running to acknowledge it, or the job would be PAUSED when COMPLETED
                # is recorded and the transition would be refused.
                store.request_pause(target_job_id)
                time.sleep(0.3)
            return original_finish_stage(target_job_id, stage, attempt, state, checkpoint, error)

        monkeypatch.setattr(store, "finish_stage", finish_stage_after_late_pause)
        dispatcher = ScanJobDispatcher(store, journal_root=journal)
        asyncio.run(dispatcher._run_assemble_stage(job_id))

        assert injected == [1]
        snapshot = store.get_job(job_id)
        assert snapshot.state is JobState.COMPLETED
        assert snapshot.requested_action is None
        assert _assembly_stage(store, job_id).state is StageRunState.COMPLETED
        assert output.exists()
    finally:
        store.close()


def test_pause_then_resume_before_acknowledgement_does_not_wedge_assembly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        journal = tmp_path / "journals"
        job_id, output = _assembling_job(store, tmp_path)
        _seed_restored_frame(tmp_path, job_id)

        original_ack = store.acknowledge_pause
        ack_attempted = threading.Event()

        def ack_after_resume(target_job_id: str):
            # The user resumes between the monitor seeing the pause and acknowledging it.
            store.request_resume(target_job_id)
            ack_attempted.set()
            return original_ack(target_job_id)  # refuses: no pending pause remains

        monkeypatch.setattr(store, "acknowledge_pause", ack_after_resume)

        def behavior(output_path: Path, kwargs: dict[str, Any]) -> SimpleNamespace:
            store.request_pause(job_id)
            assert ack_attempted.wait(5), "the monitor never attempted the pause acknowledgement"
            time.sleep(0.2)  # let the monitor run again after the refused acknowledgement
            if kwargs["cancel_event"].is_set():
                # Before the fix the refused acknowledgement released the worker as if it
                # were cancelled, and nothing then ran the stage to a terminal state.
                return _mux_result(ok=False, status=FrameMuxStatus.CANCELLED, output_path=None, error_code=None)
            return _publish_or_refuse(output_path)

        _install_fake_mux(monkeypatch, behavior)
        dispatcher = ScanJobDispatcher(store, journal_root=journal)
        asyncio.run(dispatcher._run_assemble_stage(job_id))

        snapshot = store.get_job(job_id)
        assert snapshot.state is JobState.COMPLETED
        assert snapshot.requested_action is None
        assert output.exists()
    finally:
        store.close()


def test_control_lost_without_a_durable_request_fails_assembly_instead_of_exiting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        journal = tmp_path / "journals"
        job_id, output = _assembling_job(store, tmp_path)
        _seed_restored_frame(tmp_path, job_id)

        def behavior(output_path: Path, kwargs: dict[str, Any]) -> SimpleNamespace:
            # A control signal with no durable pause or cancel behind it.
            kwargs["cancel_event"].set()
            return _mux_result(ok=False, status=FrameMuxStatus.CANCELLED, output_path=None, error_code=None)

        _install_fake_mux(monkeypatch, behavior)
        dispatcher = ScanJobDispatcher(store, journal_root=journal)
        asyncio.run(dispatcher._run_assemble_stage(job_id))

        snapshot = store.get_job(job_id)
        assert snapshot.state is JobState.FAILED
        assert _assembly_stage(store, job_id).state is StageRunState.FAILED
        assert not output.exists()
    finally:
        store.close()


def test_restore_cancel_that_wins_pause_acknowledgement_finishes_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        source = tmp_path / "source.mkv"
        source.write_bytes(SOURCE_BYTES)
        output_root = tmp_path / "output"
        output_root.mkdir()
        snapshot = store.create_job(
            JobCreateRequest(
                input=str(source),
                output=str(output_root / "restored.mkv"),
                selection=WholeSelection(kind="whole"),
                settings=JobSettings(
                    weights_root=str(tmp_path),
                    output_root=str(output_root),
                    temp_root=str(temp_root(tmp_path)),
                ),
            )
        )
        job_id = snapshot.job_id
        store.transition_job(job_id, JobState.PROBING)
        store.transition_job(job_id, JobState.SCANNING)
        store.start_stage(job_id, Stage.SCAN, 1)
        store.finish_stage(job_id, Stage.SCAN, 1, StageRunState.COMPLETED, checkpoint={"checkpoint_version": 1, "complete": True})
        store.transition_job(job_id, JobState.RESTORING)

        monkeypatch.setattr(jobs_module, "_restore_worker", lambda _settings: object())

        async def no_watcher(self, _job_id, _cancel_event) -> None:  # the race is driven explicitly below
            return

        monkeypatch.setattr(ScanJobDispatcher, "_watch_restore_controls", no_watcher)

        def fake_restore(**_kwargs):
            store.request_pause(job_id)
            return SimpleNamespace(status="completed", span_results=(), total_inference_calls=0, error_code=None)

        monkeypatch.setattr(jobs_module, "restore_manifest", fake_restore)

        original_ack = store.acknowledge_pause

        def cancel_lands_before_ack(target_job_id: str):
            store.request_cancel(target_job_id)
            return original_ack(target_job_id)

        monkeypatch.setattr(store, "acknowledge_pause", cancel_lands_before_ack)
        dispatcher = ScanJobDispatcher(store, journal_root=tmp_path / "journals")
        asyncio.run(dispatcher._run_restore_stage(job_id))

        assert store.get_job(job_id).state is JobState.CANCELLED
    finally:
        store.close()


def test_worker_exit_never_leaves_cancelled_job_pending_and_cancel_releases_spills(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        journal = tmp_path / "journals"
        job_id, _ = _assembling_job(store, tmp_path)
        work_dir = _seed_restored_frame(tmp_path, job_id)
        (work_dir / ORPHAN_NAME).write_bytes(b"partial spill")
        spills = ReplacementFrameStore(
            expected_hw=(1, 1), max_memory_frames=0, max_memory_bytes=0, spill_dir=work_dir, allow_overwrite=True
        )
        spills.index_existing_spill(0)
        dispatcher = ScanJobDispatcher(store, journal_root=journal)
        dispatcher._replacement_stores[job_id] = spills

        store.start_stage(job_id, Stage.ASSEMBLE, 1)
        store.request_cancel(job_id)
        assert store.get_job(job_id).state is JobState.CANCELLING
        asyncio.run(dispatcher._settle_cancelling(job_id))

        snapshot = store.get_job(job_id)
        assert snapshot.state is JobState.CANCELLED
        assembly = _assembly_stage(store, job_id)
        assert assembly.state is StageRunState.FAILED
        assert assembly.error is not None and assembly.error["code"] == "stage_cancelled"
        assert job_id not in dispatcher._replacement_stores
        assert not work_dir.exists()
    finally:
        store.close()


def test_worker_run_on_cancelling_job_settles_running_stage_and_releases_spills_and_gpu(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        journal = tmp_path / "journals"
        job_id, _ = _assembling_job(store, tmp_path)
        work_dir = _seed_restored_frame(tmp_path, job_id)
        spills = ReplacementFrameStore(
            expected_hw=(1, 1), max_memory_frames=0, max_memory_bytes=0, spill_dir=work_dir, allow_overwrite=True
        )
        spills.index_existing_spill(0)
        dispatcher = ScanJobDispatcher(store, journal_root=journal)
        dispatcher._replacement_stores[job_id] = spills

        store.start_stage(job_id, Stage.ASSEMBLE, 1)
        store.request_cancel(job_id)
        assert store.get_job(job_id).state is JobState.CANCELLING

        # Drive the real worker entry point, not the settle helper directly.
        asyncio.run(dispatcher._run(job_id))

        snapshot = store.get_job(job_id)
        assert snapshot.state is JobState.CANCELLED
        assembly = _assembly_stage(store, job_id)
        assert assembly.state is StageRunState.FAILED
        assert assembly.error is not None and assembly.error["code"] == "stage_cancelled"
        assert job_id not in dispatcher._replacement_stores
        assert not work_dir.exists()
        # The GPU reservation taken by the worker must have been released.
        assert dispatcher._gpu_gate.try_acquire("probe-owner")
        assert dispatcher._gpu_gate.release("probe-owner")
    finally:
        store.close()


@pytest.mark.parametrize("path", ["closing_before_gpu_wait", "gpu_busy_then_cancelled"])
def test_early_gpu_wait_exit_settles_a_cancelling_job(tmp_path: Path, path: str) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        journal = tmp_path / "journals"
        job_id, _ = _assembling_job(store, tmp_path)
        dispatcher = ScanJobDispatcher(store, journal_root=journal)
        store.start_stage(job_id, Stage.ASSEMBLE, 1)
        store.request_cancel(job_id)
        assert store.get_job(job_id).state is JobState.CANCELLING

        if path == "closing_before_gpu_wait":
            dispatcher._closing = True
        else:
            # Another owner holds the GPU, so the worker takes the wait path and sees the cancel.
            assert dispatcher._gpu_gate.try_acquire("other-owner")

        asyncio.run(dispatcher._run(job_id))

        snapshot = store.get_job(job_id)
        assert snapshot.state is JobState.CANCELLED
        assembly = _assembly_stage(store, job_id)
        assert assembly.state is StageRunState.FAILED
        assert assembly.error is not None and assembly.error["code"] == "stage_cancelled"
    finally:
        store.close()


def test_settle_failure_is_logged_as_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        job_id, _ = _assembling_job(store, tmp_path)
        store.request_cancel(job_id)
        dispatcher = ScanJobDispatcher(store, journal_root=tmp_path / "journals")

        def broken_finish_cancel(_target_job_id: str):
            raise RuntimeError("store unavailable")

        monkeypatch.setattr(store, "finish_cancel", broken_finish_cancel)
        with caplog.at_level(logging.DEBUG, logger="nirmal.api.jobs"):
            asyncio.run(dispatcher._settle_cancelling(job_id))

        records = [record for record in caplog.records if "Could not settle cancellation" in record.getMessage()]
        assert records and all(record.levelno == logging.WARNING for record in records)
    finally:
        store.close()


def test_gpu_gate_is_released_even_when_settling_is_interrupted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        job_id, _ = _assembling_job(store, tmp_path)
        store.request_cancel(job_id)
        dispatcher = ScanJobDispatcher(store, journal_root=tmp_path / "journals")

        class _Interrupted(BaseException):
            """Stands in for cancellation arriving while the worker settles."""

        async def interrupted_settle(_self, _job_id: str) -> None:
            raise _Interrupted()

        monkeypatch.setattr(ScanJobDispatcher, "_settle_cancelling", interrupted_settle)
        with pytest.raises(_Interrupted):
            asyncio.run(dispatcher._run(job_id))

        assert dispatcher._gpu_gate.try_acquire("probe-owner")
        assert dispatcher._gpu_gate.release("probe-owner")
    finally:
        store.close()


def test_recovery_removes_orphan_spill_temporaries_and_release_removes_the_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        journal = tmp_path / "journals"
        job_id, _ = _assembling_job(store, tmp_path)
        work_dir = _seed_restored_frame(tmp_path, job_id)
        orphan = work_dir / ORPHAN_NAME
        orphan.write_bytes(b"partial spill from an interrupted write")
        monkeypatch.setattr(jobs_module, "probe_video_stream", lambda _path: SimpleNamespace(height=1, width=1))

        dispatcher = ScanJobDispatcher(store, journal_root=journal)
        recovered = dispatcher._replacement_store_for_job(store.get_job(job_id))

        assert recovered.frame_indices == (0,)
        assert not orphan.exists()
        dispatcher._release_replacement_store(job_id)
        assert not work_dir.exists()
    finally:
        store.close()


def test_assembly_refuses_active_span_that_was_never_verified(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        journal = tmp_path / "journals"
        job_id, output = _assembling_job(store, tmp_path, span_state=SpanState.RESTORING)
        calls = _install_fake_mux(monkeypatch, lambda output_path, _kwargs: _publish_or_refuse(output_path))
        dispatcher = ScanJobDispatcher(store, journal_root=journal)
        asyncio.run(dispatcher._run_assemble_stage(job_id))

        snapshot = store.get_job(job_id)
        assert snapshot.state is JobState.FAILED
        assert calls == []
        assert not output.exists()
    finally:
        store.close()


def test_inflight_pause_acknowledgement_cannot_land_after_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A pause acknowledgement still running in its worker thread must not strand a published job.

    Before the fix the monitor task was cancelled while its acknowledgement was still in a
    thread. That acknowledgement then landed between the post-publish read and COMPLETED,
    leaving a published job PAUSED, where the COMPLETED transition is refused.
    """
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        journal = tmp_path / "journals"
        job_id, output = _assembling_job(store, tmp_path)
        _seed_restored_frame(tmp_path, job_id)

        original_ack = store.acknowledge_pause
        ack_started = threading.Event()
        release_ack = threading.Event()
        ack_done = threading.Event()

        def slow_ack(target_job_id: str):
            ack_started.set()
            # Held in flight until the stage releases it. The timeout only bounds a stage
            # that never reaches the release point, so the test cannot hang.
            release_ack.wait(timeout=1.0)
            try:
                return original_ack(target_job_id)
            finally:
                ack_done.set()

        monkeypatch.setattr(store, "acknowledge_pause", slow_ack)

        def behavior(output_path: Path, _kwargs: dict[str, Any]) -> SimpleNamespace:
            store.request_pause(job_id)
            assert ack_started.wait(5), "the monitor never began the pause acknowledgement"
            return _publish_or_refuse(output_path)

        _install_fake_mux(monkeypatch, behavior)
        original_finish_stage = store.finish_stage

        def finish_stage_after_ack_lands(target_job_id, stage, attempt, state, checkpoint=None, error=None):
            if stage is Stage.ASSEMBLE and state is StageRunState.COMPLETED:
                # The window between the post-publish read and COMPLETED: release the
                # in-flight acknowledgement here so it can land in that window.
                release_ack.set()
                assert ack_done.wait(5)
            return original_finish_stage(target_job_id, stage, attempt, state, checkpoint, error)

        monkeypatch.setattr(store, "finish_stage", finish_stage_after_ack_lands)
        dispatcher = ScanJobDispatcher(store, journal_root=journal)
        asyncio.run(dispatcher._run_assemble_stage(job_id))

        snapshot = store.get_job(job_id)
        assert snapshot.state is JobState.COMPLETED
        assert snapshot.requested_action is None
        assert _assembly_stage(store, job_id).state is StageRunState.COMPLETED
        assert output.exists()
    finally:
        store.close()


def test_control_monitor_stop_waits_for_inflight_acknowledgement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        job_id, _ = _assembling_job(store, tmp_path)
        original_ack = store.acknowledge_pause
        ack_started = threading.Event()
        release_ack = threading.Event()

        def slow_ack(target_job_id: str):
            ack_started.set()
            release_ack.wait(timeout=5)
            return original_ack(target_job_id)

        monkeypatch.setattr(store, "acknowledge_pause", slow_ack)
        store.request_pause(job_id)
        dispatcher = ScanJobDispatcher(store, journal_root=tmp_path / "journals")

        async def scenario() -> None:
            cancel_event = threading.Event()
            monitor = asyncio.create_task(dispatcher._watch_restore_controls(job_id, cancel_event))
            assert await asyncio.to_thread(ack_started.wait, 5)
            stop = asyncio.create_task(dispatcher._stop_control_monitor(monitor, cancel_event))
            await asyncio.sleep(0.1)
            # Stopping must not abandon the acknowledgement thread that is still running.
            assert not stop.done()
            release_ack.set()
            await stop
            assert monitor.done()

        asyncio.run(scenario())
        # The acknowledgement landed before the stop returned.
        assert store.get_job(job_id).state is JobState.PAUSED
    finally:
        store.close()


def test_submit_during_shutdown_is_refused_and_never_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        ran: list[str] = []

        async def fake_run(self, job_id: str) -> None:
            ran.append(job_id)
            while not self._closing:
                await asyncio.sleep(0.01)

        monkeypatch.setattr(ScanJobDispatcher, "_run", fake_run)
        dispatcher = ScanJobDispatcher(store, journal_root=tmp_path / "journals")

        async def scenario() -> None:
            await dispatcher.submit("job-a")
            shutdown_began = asyncio.Event()
            release = asyncio.Event()

            async def stalled_cancel(self, _job_id: str) -> None:
                shutdown_began.set()
                await release.wait()

            monkeypatch.setattr(ScanJobDispatcher, "_request_shutdown_cancel", stalled_cancel)
            closing = asyncio.create_task(dispatcher.close(timeout_seconds=5))
            await asyncio.wait_for(shutdown_began.wait(), 5)
            # close() is suspended in its awaits here. A submit must not slip past its snapshot.
            await dispatcher.submit("job-b")
            release.set()
            await closing
            assert "job-b" not in dispatcher._tasks

        asyncio.run(scenario())
        assert ran == ["job-a"]
    finally:
        store.close()


def test_close_returns_within_its_timeout_when_a_shutdown_request_stalls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:

        async def ignores_shutdown(self, _job_id: str) -> None:
            await asyncio.Event().wait()

        async def stalled_cancel(self, _job_id: str) -> None:
            await asyncio.Event().wait()

        monkeypatch.setattr(ScanJobDispatcher, "_run", ignores_shutdown)
        monkeypatch.setattr(ScanJobDispatcher, "_request_shutdown_cancel", stalled_cancel)
        dispatcher = ScanJobDispatcher(store, journal_root=tmp_path / "journals")

        async def scenario() -> float:
            await dispatcher.submit("job-a")
            started = time.monotonic()
            # The outer timeout makes a regression fail the test instead of hanging it.
            await asyncio.wait_for(dispatcher.close(timeout_seconds=0.2), timeout=5)
            return time.monotonic() - started

        elapsed = asyncio.run(scenario())
        assert elapsed < 2.0
    finally:
        store.close()


@pytest.mark.parametrize(
    ("start_state", "expected_state"),
    [(JobState.PROBING, JobState.CANCELLED), (JobState.QUEUED, JobState.QUEUED)],
)
def test_shutdown_timeout_does_not_strand_a_job_parked_behind_the_gpu_slot(
    tmp_path: Path, start_state: JobState, expected_state: JobState
) -> None:
    """A worker parked on the GPU slot must not leave its cancelled job CANCELLING.

    The holder stalls past the shutdown deadline and never releases the slot. The parked
    worker holds no slot, reservation, or stage, so it must settle its own cancellation
    before close() returns. A job that was only queued is not cancelled by shutdown and
    stays QUEUED, so a restart can resubmit it.
    """
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        source = tmp_path / "source.mkv"
        source.write_bytes(SOURCE_BYTES)
        job_id = store.create_job(
            JobCreateRequest(
                input=str(source),
                output=str(tmp_path / "out.mkv"),
                selection=WholeSelection(kind="whole"),
                settings=JobSettings(weights_root=str(tmp_path), output_root=str(tmp_path), temp_root=str(tmp_path)),
            )
        ).job_id
        if start_state is not JobState.QUEUED:
            store.transition_job(job_id, start_state)
        dispatcher = ScanJobDispatcher(store, journal_root=tmp_path / "journals")

        async def scenario() -> None:
            # A stalled holder keeps the in-process slot and a GPU reservation throughout.
            await dispatcher._gpu_slot.acquire()
            assert dispatcher._gpu_gate.try_acquire("video:holder")
            await dispatcher.submit(job_id)
            for _ in range(1000):
                if job_id in dispatcher._parked:
                    break
                await asyncio.sleep(0)
            else:
                pytest.fail("worker never parked behind the GPU slot")

            await asyncio.wait_for(dispatcher.close(timeout_seconds=0.2), timeout=5)

            assert store.get_job(job_id).state is expected_state
            assert job_id not in dispatcher._parked
            # Settling the parked job must not touch the holder's slot or reservation.
            assert dispatcher._gpu_slot.locked()
            assert not dispatcher._gpu_gate.try_acquire("probe-owner")
            assert dispatcher._gpu_gate.release("video:holder")
            dispatcher._gpu_slot.release()

        asyncio.run(scenario())
    finally:
        store.close()


@pytest.mark.parametrize("wait_location", ["gpu_slot", "gpu_reservation"])
def test_late_shutdown_cancel_cannot_strand_a_worker_after_its_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wait_location: str
) -> None:
    """A timed-out request_cancel thread must not commit after its waiting worker exits."""
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    release_cancel = threading.Event()
    cancel_started = threading.Event()
    cancel_finished = threading.Event()
    try:
        source = tmp_path / "source.mkv"
        source.write_bytes(SOURCE_BYTES)
        job_id = store.create_job(
            JobCreateRequest(
                input=str(source),
                output=str(tmp_path / "out.mkv"),
                selection=WholeSelection(kind="whole"),
                settings=JobSettings(weights_root=str(tmp_path), output_root=str(tmp_path), temp_root=str(tmp_path)),
            )
        ).job_id
        store.transition_job(job_id, JobState.PROBING)
        dispatcher = ScanJobDispatcher(store, journal_root=tmp_path / "journals")
        original_request_cancel = store.request_cancel

        def delayed_request_cancel(target_job_id: str):
            cancel_started.set()
            if not release_cancel.wait(timeout=5):
                raise TimeoutError("test did not release delayed shutdown cancellation")
            try:
                return original_request_cancel(target_job_id)
            finally:
                cancel_finished.set()

        monkeypatch.setattr(store, "request_cancel", delayed_request_cancel)

        async def scenario() -> None:
            if wait_location == "gpu_slot":
                await dispatcher._gpu_slot.acquire()
            assert dispatcher._gpu_gate.try_acquire("video:holder")
            await dispatcher.submit(job_id)
            for _ in range(1000):
                parked_on_slot = job_id in dispatcher._parked
                holding_slot = dispatcher._gpu_slot.locked()
                if (wait_location == "gpu_slot" and parked_on_slot) or (
                    wait_location == "gpu_reservation" and holding_slot and not parked_on_slot
                ):
                    break
                await asyncio.sleep(0)
            else:
                pytest.fail(f"worker never reached its {wait_location} wait")

            closing = asyncio.create_task(dispatcher.close(timeout_seconds=0.2))
            assert await asyncio.to_thread(cancel_started.wait, 2)
            await asyncio.wait_for(closing, timeout=5)

            # The worker remains pending until its tracked shutdown request returns.
            assert (job_id in dispatcher._parked) is (wait_location == "gpu_slot")
            assert not dispatcher._tasks[job_id].done()
            assert store.get_job(job_id).state is JobState.PROBING

            # Let the shutdown and worker-side requests complete, then settle cancellation.
            release_cancel.set()
            assert await asyncio.to_thread(cancel_finished.wait, 2)
            await asyncio.wait_for(
                asyncio.gather(dispatcher._tasks[job_id], return_exceptions=True), timeout=2
            )
            assert job_id not in dispatcher._parked
            snapshot = store.get_job(job_id)
            assert snapshot.state is JobState.CANCELLED

            # Cancellation settlement must leave the stalled holder's GPU reservation alone.
            assert not dispatcher._gpu_gate.try_acquire("probe-owner")
            assert dispatcher._gpu_slot.locked() is (wait_location == "gpu_slot")
            assert dispatcher._gpu_gate.release("video:holder")
            if wait_location == "gpu_slot":
                dispatcher._gpu_slot.release()

        asyncio.run(scenario())
    finally:
        release_cancel.set()
        store.close()


def test_shutdown_cancels_a_parked_resumed_scan_stage(tmp_path: Path) -> None:
    """A resumed scan waiting for the GPU slot keeps its checkpoint and settles on shutdown."""
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        source = tmp_path / "source.mkv"
        source.write_bytes(SOURCE_BYTES)
        job_id = store.create_job(
            JobCreateRequest(
                input=str(source),
                output=str(tmp_path / "out.mkv"),
                selection=WholeSelection(kind="whole"),
                settings=JobSettings(weights_root=str(tmp_path), output_root=str(tmp_path), temp_root=str(tmp_path)),
            )
        ).job_id
        store.transition_job(job_id, JobState.PROBING)
        store.transition_job(job_id, JobState.SCANNING)
        scan = store.start_stage(job_id, Stage.SCAN, 1)
        checkpoint = {"checkpoint_version": 1, "complete": False, "cursor": 12}
        store.checkpoint_stage(job_id, Stage.SCAN, scan.attempt, checkpoint)
        store.request_pause(job_id)
        store.acknowledge_pause(job_id)
        assert store.get_job(job_id).state is JobState.PAUSED
        resumed = store.request_resume(job_id).snapshot
        assert resumed.state is JobState.SCANNING
        assert resumed.stage_runs[-1].state is StageRunState.RUNNING
        assert resumed.stage_runs[-1].checkpoint == checkpoint

        dispatcher = ScanJobDispatcher(store, journal_root=tmp_path / "journals")

        async def scenario() -> None:
            await dispatcher._gpu_slot.acquire()
            assert dispatcher._gpu_gate.try_acquire("video:holder")
            await dispatcher.submit(job_id)
            for _ in range(1000):
                if job_id in dispatcher._parked:
                    break
                await asyncio.sleep(0)
            else:
                pytest.fail("resumed scan worker never parked behind the GPU slot")

            await asyncio.wait_for(dispatcher.close(timeout_seconds=1), timeout=5)

            snapshot = store.get_job(job_id)
            assert snapshot.state is JobState.CANCELLED
            assert snapshot.stage_runs[-1].state is StageRunState.FAILED
            assert snapshot.stage_runs[-1].checkpoint == checkpoint
            assert snapshot.stage_runs[-1].error is not None
            assert snapshot.stage_runs[-1].error["code"] == "stage_cancelled"
            assert dispatcher._gpu_slot.locked()
            assert not dispatcher._gpu_gate.try_acquire("probe-owner")
            assert dispatcher._gpu_gate.release("video:holder")
            dispatcher._gpu_slot.release()

        asyncio.run(scenario())
    finally:
        store.close()


def test_cancel_landing_after_publication_keeps_output_and_records_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        journal = tmp_path / "journals"
        job_id, output = _assembling_job(store, tmp_path)
        _seed_restored_frame(tmp_path, job_id)

        def behavior(output_path: Path, _kwargs: dict[str, Any]) -> SimpleNamespace:
            result = _publish_or_refuse(output_path)
            # The cancel arrives after the atomic publish, when it can no longer stop it.
            store.request_cancel(job_id)
            return result

        _install_fake_mux(monkeypatch, behavior)
        dispatcher = ScanJobDispatcher(store, journal_root=journal)
        asyncio.run(dispatcher._run_assemble_stage(job_id))

        assert store.get_job(job_id).state is JobState.CANCELLED
        # The verified output is kept, not erased silently, and the stage says it exists.
        assert output.read_bytes() == b"verified output"
        assembly = _assembly_stage(store, job_id)
        assert assembly.state is StageRunState.FAILED
        assert assembly.error is not None and assembly.error["code"] == "assembly_cancelled"
        assert assembly.checkpoint is not None
        assert assembly.checkpoint["output_published"] is True
        assert assembly.checkpoint["complete"] is False
        assert assembly.checkpoint["output_path"] == str(output)
    finally:
        store.close()


def test_clean_copy_honours_cancel_before_publication(tmp_path: Path) -> None:
    source = tmp_path / "source.mkv"
    source.write_bytes(SOURCE_BYTES)
    output = tmp_path / "output" / "restored.mkv"
    cancel_event = threading.Event()
    cancel_event.set()

    with pytest.raises(jobs_module.CleanCopyCancelled):
        ScanJobDispatcher._copy_clean_source(str(source), str(output), SOURCE_SHA256, cancel_event=cancel_event)

    assert not output.exists()
    assert not list(output.parent.glob(".*.partial"))


def test_final_assembly_progress_is_not_repeated_when_the_last_admitted_total_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        journal = tmp_path / "journals"
        job_id, output = _assembling_job(store, tmp_path)
        _seed_restored_frame(tmp_path, job_id)
        total_frames = 301  # frames 1 and 301 are both admitted, and 301 is also the final total

        def behavior(output_path: Path, kwargs: dict[str, Any]) -> SimpleNamespace:
            progress = kwargs["progress_callback"]
            for done in range(1, total_frames + 1):
                progress(done, done)
            result = _publish_or_refuse(output_path)
            result.total_video_frames = total_frames
            result.replaced_frame_count = total_frames
            return result

        _install_fake_mux(monkeypatch, behavior)
        dispatcher = ScanJobDispatcher(store, journal_root=journal)
        asyncio.run(dispatcher._run_assemble_stage(job_id))

        assert store.get_job(job_id).state is JobState.COMPLETED
        progress_events = [event for event in _all_events(store, job_id) if event.type is EventType.ASSEMBLY_PROGRESS]
        assert [event.data["total_video_frames"] for event in progress_events] == [1, total_frames]
    finally:
        store.close()
