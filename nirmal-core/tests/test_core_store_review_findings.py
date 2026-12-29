from __future__ import annotations

import uuid
from pathlib import Path

import pytest
from pydantic import ValidationError

from nirmal.core import (
    ConflictError,
    EventType,
    JobCreateRequest,
    JobSettings,
    JobState,
    JobStore,
    ResolvedMedia,
    Stage,
    StageRunState,
    WholeSelection,
)
from nirmal.core.errors import ValidationFailure


def _create_job(store: JobStore, root: Path) -> str:
    source = root / "source.mkv"
    source.write_bytes(b"source")
    snapshot = store.create_job(
        JobCreateRequest(
            input=str(source),
            output=str(root / "output.mkv"),
            selection=WholeSelection(kind="whole"),
            settings=JobSettings(
                weights_root=str(root),
                output_root=str(root),
                temp_root=str(root),
            ),
        )
    )
    return snapshot.job_id


def _start_scan(store: JobStore, job_id: str) -> None:
    store.transition_job(job_id, JobState.PROBING)
    store.transition_job(job_id, JobState.SCANNING)
    store.start_stage(job_id, Stage.SCAN, 1)


def test_profile_is_validated_and_invalid_merged_settings_do_not_create_job(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        profile_id = str(uuid.uuid4())
        store.upsert_settings_profile(
            profile_id,
            "Kiyo profile",
            {
                "model_id": "kiyo-ltx-v1.2",
                "ltx_window_frames": 96,
                "ltx_overlap_frames": 12,
                "weights_root": str(tmp_path),
                "output_root": str(tmp_path),
            },
        )
        source = tmp_path / "profile-source.mkv"
        source.write_bytes(b"source")
        request = JobCreateRequest(
            input=str(source),
            output=str(tmp_path / "profile-output.mkv"),
            selection=WholeSelection(kind="whole"),
            profile_id=profile_id,
            settings=JobSettings(model_id="open-jasna-ltx"),
        )

        with pytest.raises(ValidationFailure, match="Effective profile settings are invalid"):
            store.create_job(request)
        assert store.list_jobs() == []

        invalid_profile_id = str(uuid.uuid4())
        with pytest.raises(ValidationFailure, match="Settings profile is invalid"):
            store.upsert_settings_profile(
                invalid_profile_id,
                "Invalid Open Jasna profile",
                {"model_id": "open-jasna-ltx", "ltx_window_frames": 96, "ltx_overlap_frames": 12},
            )
    finally:
        store.close()


def test_pause_resume_emit_stage_state_events(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        job_id = _create_job(store, tmp_path)
        _start_scan(store, job_id)
        store.request_pause(job_id)

        paused = store.acknowledge_pause(job_id)
        scan_run = next(run for run in paused.stage_runs if run.stage is Stage.SCAN)
        assert scan_run.state is StageRunState.PAUSED
        pause_events = [
            event
            for event in store.events_after(job_id, 0)
            if event.type is EventType.STAGE_CHANGED and event.data.get("stage") == Stage.SCAN.value
        ]
        assert pause_events[-1].data["state"] == StageRunState.PAUSED.value

        resumed = store.request_resume(job_id).snapshot
        scan_run = next(run for run in resumed.stage_runs if run.stage is Stage.SCAN)
        assert scan_run.state is StageRunState.RUNNING
        stage_events = [
            event
            for event in store.events_after(job_id, 0)
            if event.type is EventType.STAGE_CHANGED and event.data.get("stage") == Stage.SCAN.value
        ]
        assert [event.data["state"] for event in stage_events][-2:] == [
            StageRunState.PAUSED.value,
            StageRunState.RUNNING.value,
        ]
    finally:
        store.close()


def test_completed_scan_cannot_be_paused_without_a_worker(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        job_id = _create_job(store, tmp_path)
        _start_scan(store, job_id)
        store.finish_stage(job_id, Stage.SCAN, 1, StageRunState.COMPLETED, {"frames": 20})

        with pytest.raises(ConflictError, match="after its current stage has finished"):
            store.request_pause(job_id)

        snapshot = store.get_job(job_id)
        assert snapshot.state is JobState.SCANNING
        assert snapshot.requested_action is None
        assert next(run for run in snapshot.stage_runs if run.stage is Stage.SCAN).state is StageRunState.COMPLETED
    finally:
        store.close()


def test_completed_scan_cancellation_finishes_without_a_worker(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        job_id = _create_job(store, tmp_path)
        _start_scan(store, job_id)
        store.finish_stage(job_id, Stage.SCAN, 1, StageRunState.COMPLETED, {"frames": 20})

        result = store.request_cancel(job_id)

        assert result.changed is True
        assert result.snapshot.state is JobState.CANCELLED
        assert next(run for run in result.snapshot.stage_runs if run.stage is Stage.SCAN).state is StageRunState.COMPLETED
        assert any(event.type is EventType.JOB_CANCELLED for event in store.events_after(job_id, 0))
    finally:
        store.close()


def test_cancelling_paused_scan_closes_its_stage_run(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        job_id = _create_job(store, tmp_path)
        _start_scan(store, job_id)
        store.request_pause(job_id)
        paused = store.acknowledge_pause(job_id)
        assert paused.state is JobState.PAUSED

        cancelled = store.request_cancel(job_id).snapshot

        assert cancelled.state is JobState.CANCELLED
        scan_run = next(run for run in cancelled.stage_runs if run.stage is Stage.SCAN)
        assert scan_run.state is StageRunState.FAILED
        assert scan_run.error is not None
        assert scan_run.error["code"] == "stage_cancelled"
    finally:
        store.close()


def test_active_video_work_query_finds_old_job_beyond_history_page(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        old_job_id = _create_job(store, tmp_path)
        _start_scan(store, old_job_id)
        with store._tx() as (connection, _emitted):
            connection.execute(
                "UPDATE jobs SET created_at=? WHERE job_id=?",
                ("2000-01-01T00:00:00.000Z", old_job_id),
            )

        for _ in range(105):
            history_job_id = _create_job(store, tmp_path)
            store.transition_job(history_job_id, JobState.CANCELLED)

        assert old_job_id not in {job.job_id for job in store.list_jobs(limit=100)}
        assert store.has_active_video_work() is True

        store.finish_stage(old_job_id, Stage.SCAN, 1, StageRunState.COMPLETED, {"frames": 20})
        assert store.has_active_video_work() is False
    finally:
        store.close()


@pytest.mark.parametrize("terminal_action", ["pause", "cancel"])
def test_paused_and_cancelling_video_jobs_block_nemo(tmp_path: Path, terminal_action: str) -> None:
    store = JobStore(tmp_path / f"{terminal_action}.sqlite3")
    store.initialize()
    try:
        job_id = _create_job(store, tmp_path)
        _start_scan(store, job_id)
        if terminal_action == "pause":
            store.request_pause(job_id)
            store.acknowledge_pause(job_id)
            assert store.get_job(job_id).state is JobState.PAUSED
        else:
            result = store.request_cancel(job_id)
            assert result.snapshot.state is JobState.CANCELLING

        assert store.has_active_video_work() is True
    finally:
        store.close()


def test_recovery_emits_paused_stage_state_event(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        job_id = _create_job(store, tmp_path)
        _start_scan(store, job_id)

        assert store.recover_interrupted() == [job_id]
        recovered = store.get_job(job_id)
        scan_run = next(run for run in recovered.stage_runs if run.stage is Stage.SCAN)
        assert recovered.state is JobState.PAUSED
        assert scan_run.state is StageRunState.PAUSED
        stage_events = [
            event
            for event in store.events_after(job_id, 0)
            if event.type is EventType.STAGE_CHANGED and event.data.get("stage") == Stage.SCAN.value
        ]
        assert stage_events[-1].data["state"] == StageRunState.PAUSED.value
    finally:
        store.close()


def test_paused_job_cannot_jump_from_scan_to_assembling(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        job_id = _create_job(store, tmp_path)
        store.transition_job(job_id, JobState.PROBING)
        store.transition_job(job_id, JobState.SCANNING)
        store.transition_job(job_id, JobState.PAUSED)

        with pytest.raises(ConflictError, match="only resume to its saved stage"):
            store.transition_job(job_id, JobState.ASSEMBLING)
        assert store.get_job(job_id).state is JobState.PAUSED
    finally:
        store.close()


def test_valid_assembly_resume_rechecks_durable_prerequisites(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        job_id = _create_job(store, tmp_path)
        _start_scan(store, job_id)
        store.finish_stage(job_id, Stage.SCAN, 1, StageRunState.COMPLETED, {"frames": 20})
        store.transition_job(job_id, JobState.RESTORING)
        store.start_stage(job_id, Stage.RESTORE, 1)
        store.finish_stage(job_id, Stage.RESTORE, 1, StageRunState.COMPLETED, {"frames": 20})
        store.transition_job(job_id, JobState.VERIFYING)
        store.start_stage(job_id, Stage.VERIFY, 1)
        store.finish_stage(job_id, Stage.VERIFY, 1, StageRunState.COMPLETED, {"verified": True})
        store.transition_job(job_id, JobState.ASSEMBLING)
        store.start_stage(job_id, Stage.ASSEMBLE, 1)
        store.request_pause(job_id)
        store.acknowledge_pause(job_id)

        resumed = store.request_resume(job_id).snapshot
        assert resumed.state is JobState.ASSEMBLING
        assemble_run = next(run for run in resumed.stage_runs if run.stage is Stage.ASSEMBLE)
        assert assemble_run.state is StageRunState.RUNNING
    finally:
        store.close()


def test_resolved_media_exposes_total_frames(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        job_id = _create_job(store, tmp_path)
        media = ResolvedMedia(path=str(tmp_path / "source.mkv"), total_frames=10, start_frame=0, end_frame=9)

        snapshot = store.set_resolved_media(job_id, media)

        assert isinstance(snapshot.resolved_media, ResolvedMedia)
        assert snapshot.resolved_media.total_frames == 10
        with pytest.raises(ValidationError):
            ResolvedMedia(total_frames=True)
    finally:
        store.close()
