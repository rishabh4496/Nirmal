from __future__ import annotations

import asyncio
import uuid
from pathlib import Path

import pytest

import nirmal.api.jobs as jobs_module
from nirmal.api.jobs import ScanJobDispatcher
from nirmal.core import (
    EventType,
    JobCreateRequest,
    JobSettings,
    JobState,
    JobStore,
    SpanKind,
    SpanRecord,
    Stage,
    StageRunState,
    WholeSelection,
)
from nirmal.restore.types import (
    ManifestRestoreResult,
    RestoreCheckpoint,
    RestoreSpanStatus,
)


def _ready_scan_job(store: JobStore, tmp_path: Path) -> tuple[str, Path]:
    source = tmp_path / "source.mkv"
    source.write_bytes(b"source fixture")
    weights_root = tmp_path / "weights"
    output_root = tmp_path / "output"
    weights_root.mkdir()
    output_root.mkdir()
    snapshot = store.create_job(
        JobCreateRequest(
            input=str(source),
            output=str(output_root / "restored.mkv"),
            selection=WholeSelection(kind="whole"),
            settings=JobSettings(weights_root=str(weights_root), output_root=str(output_root)),
        )
    )
    store.transition_job(snapshot.job_id, JobState.PROBING)
    store.transition_job(snapshot.job_id, JobState.SCANNING)
    store.start_stage(snapshot.job_id, Stage.SCAN, 1)
    store.finish_stage(
        snapshot.job_id,
        Stage.SCAN,
        1,
        StageRunState.COMPLETED,
        checkpoint={"checkpoint_version": 1, "complete": True},
    )
    return snapshot.job_id, source


def _checkpoint(job_id: str) -> RestoreCheckpoint:
    return RestoreCheckpoint(
        job_id=job_id,
        span_id=str(uuid.uuid4()),
        window_index=0,
        window_count=1,
        start_frame=0,
        end_frame=3,
        last_completed_frame=3,
        phase="span_completed",
        status=RestoreSpanStatus.RESTORED,
    )


def _add_clean_span(store: JobStore, job_id: str) -> None:
    store.replace_spans(
        job_id,
        [
            SpanRecord(
                span_id=str(uuid.uuid4()),
                start_frame=0,
                end_frame=3,
                kind=SpanKind.CLEAN_PASSTHROUGH,
            )
        ],
    )


def test_dispatcher_starts_restore_immediately_after_scan_completion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        source = tmp_path / "source.mkv"
        source.write_bytes(b"source fixture")
        weights_root = tmp_path / "weights"
        output_root = tmp_path / "output"
        weights_root.mkdir()
        output_root.mkdir()
        job = store.create_job(
            JobCreateRequest(
                input=str(source),
                output=str(output_root / "restored.mkv"),
                selection=WholeSelection(kind="whole"),
                settings=JobSettings(weights_root=str(weights_root), output_root=str(output_root)),
            )
        )

        monkeypatch.setattr(jobs_module.RfdetrDetector, "load_verified", lambda *args, **kwargs: object())

        def fake_scan_stage(store_arg, job_id, detector, *, journal_path, **kwargs):
            store_arg.transition_job(job_id, JobState.SCANNING)
            store_arg.start_stage(job_id, Stage.SCAN, 1)
            store_arg.finish_stage(
                job_id,
                Stage.SCAN,
                1,
                StageRunState.COMPLETED,
                checkpoint={"checkpoint_version": 1, "complete": True},
            )
            _add_clean_span(store_arg, job_id)

        monkeypatch.setattr(jobs_module, "run_scan_stage", fake_scan_stage)
        dispatcher = ScanJobDispatcher(store, journal_root=tmp_path / "journals")
        asyncio.run(dispatcher._run(job.job_id))

        snapshot = store.get_job(job.job_id)
        assert snapshot.state is JobState.COMPLETED
        assert next(stage for stage in snapshot.stage_runs if stage.stage is Stage.SCAN).state is StageRunState.COMPLETED
        assert next(stage for stage in snapshot.stage_runs if stage.stage is Stage.RESTORE).state is StageRunState.COMPLETED
        assert next(stage for stage in snapshot.stage_runs if stage.stage is Stage.VERIFY).state is StageRunState.COMPLETED
        assert next(stage for stage in snapshot.stage_runs if stage.stage is Stage.ASSEMBLE).state is StageRunState.COMPLETED
        assert Path(snapshot.output_path).read_bytes() == source.read_bytes()
    finally:
        store.close()


def test_dispatcher_persists_restore_checkpoints_and_stops_at_verification_gate(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        job_id, _ = _ready_scan_job(store, tmp_path)
        _add_clean_span(store, job_id)
        dispatcher = ScanJobDispatcher(store, journal_root=tmp_path / "journals")
        asyncio.run(dispatcher._run_restore_stage(job_id))

        snapshot = store.get_job(job_id)
        assert snapshot.state is JobState.VERIFYING
        restore_stage = next(stage for stage in snapshot.stage_runs if stage.stage is Stage.RESTORE)
        assert restore_stage.state is StageRunState.COMPLETED
        assert restore_stage.checkpoint == {
            "checkpoint_version": 1,
            "complete": True,
            "span_count": 1,
            "span_status_counts": {"skipped_clean": 1},
            "status": "completed",
            "total_inference_calls": 0,
        }
        progress = [event for event in store.events_after(job_id, 0) if event.type is EventType.RESTORE_PROGRESS]
        assert len(progress) == 1
        assert progress[0].data["phase"] == "span_skipped"
        assert progress[0].data["last_completed_frame"] == -1
        assert not [stage for stage in snapshot.stage_runs if stage.stage is Stage.VERIFY]
        assert not Path(snapshot.output_path).exists()
    finally:
        store.close()


def test_dispatcher_fails_closed_when_ltx_runtime_or_weights_are_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        job_id, _ = _ready_scan_job(store, tmp_path)
        monkeypatch.setattr(jobs_module, "_restore_worker", lambda _settings: object())
        monkeypatch.setattr(
            jobs_module,
            "restore_manifest",
            lambda **_kwargs: ManifestRestoreResult(
                job_id=job_id,
                status="unavailable",
                span_results=(),
                total_inference_calls=0,
                error_code="weights_unavailable",
                error_message="private local path omitted",
            ),
        )
        dispatcher = ScanJobDispatcher(store, journal_root=tmp_path / "journals")
        asyncio.run(dispatcher._run_restore_stage(job_id))

        snapshot = store.get_job(job_id)
        assert snapshot.state is JobState.FAILED
        assert snapshot.error is not None
        assert snapshot.error["code"] == "weights_unavailable"
        assert "private local path" not in snapshot.error["message"]
        restore_stage = next(stage for stage in snapshot.stage_runs if stage.stage is Stage.RESTORE)
        assert restore_stage.state is StageRunState.FAILED
        assert restore_stage.checkpoint is not None
        assert restore_stage.checkpoint["status"] == "unavailable"
        assert not Path(snapshot.output_path).exists()
    finally:
        store.close()


def test_restore_worker_is_disabled_without_an_explicit_isolated_python(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("NIRMAL_LTX_WORKER_PYTHON", raising=False)
    worker = jobs_module._restore_worker({"model_id": "kiyo-ltx-v1.2", "weights_root": "C:/weights"})
    availability = worker.check_availability()
    assert not availability.available
    assert availability.code == "worker_disabled"


@pytest.mark.parametrize("action", ["pause", "cancel"])
def test_dispatcher_acknowledges_restore_pause_and_cancel_at_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    store = JobStore(tmp_path / f"jobs-{action}.sqlite3")
    store.initialize()
    try:
        job_id, _ = _ready_scan_job(store, tmp_path)
        monkeypatch.setattr(jobs_module, "_restore_worker", lambda _settings: object())

        def fake_restore_manifest(*, checkpoint_callback, **kwargs):
            getattr(store, f"request_{action}")(job_id)
            checkpoint_callback(_checkpoint(job_id))
            raise AssertionError("checkpoint control should stop restoration")

        monkeypatch.setattr(jobs_module, "restore_manifest", fake_restore_manifest)
        dispatcher = ScanJobDispatcher(store, journal_root=tmp_path / "journals")
        asyncio.run(dispatcher._run_restore_stage(job_id))

        snapshot = store.get_job(job_id)
        restore_stage = next(stage for stage in snapshot.stage_runs if stage.stage is Stage.RESTORE)
        if action == "pause":
            assert snapshot.state is JobState.PAUSED
            assert restore_stage.state is StageRunState.PAUSED
            assert restore_stage.checkpoint is not None
            assert restore_stage.checkpoint["progress"]["phase"] == "span_completed"
        else:
            assert snapshot.state is JobState.CANCELLED
            assert restore_stage.state is StageRunState.FAILED
            assert restore_stage.error is not None
            assert restore_stage.error["code"] == "restore_cancelled"
        assert not Path(snapshot.output_path).exists()
    finally:
        store.close()
