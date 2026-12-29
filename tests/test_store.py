import json
import sqlite3
from uuid import uuid4

import pytest

from nirmal.core import (
    ConflictError,
    JobCreateRequest,
    JobSettings,
    JobState,
    JobStore,
    RangeSelection,
    RevisionConflictError,
    SpanKind,
    SpanPatch,
    SpanRecord,
    Stage,
    StageRunState,
    ValidationFailure,
)


def make_request(tmp_path, *, output_name="restored.mkv", settings_overrides=None):
    source = tmp_path / "source.mkv"
    source.write_bytes(b"placeholder input used only for path validation")
    output_root = tmp_path / "output"
    weights_root = tmp_path / "weights"
    output_root.mkdir(exist_ok=True)
    weights_root.mkdir(exist_ok=True)
    settings = {"weights_root": str(weights_root), "output_root": str(output_root)}
    settings.update(settings_overrides or {})
    return JobCreateRequest(
        input=str(source),
        output=str(output_root / output_name),
        selection=RangeSelection(kind="range", start="00:00:01.000", end="00:00:02.000"),
        settings=JobSettings(**settings),
    )


@pytest.fixture
def store(tmp_path):
    instance = JobStore(tmp_path / "store.sqlite3")
    instance.initialize()
    try:
        yield instance
    finally:
        instance.close()


def test_store_initializes_wal_and_persists_queued_job(tmp_path):
    database = tmp_path / "state" / "nirmal.sqlite3"
    store = JobStore(database)
    store.initialize()
    snapshot = store.create_job(make_request(tmp_path))
    store.close()

    with sqlite3.connect(database) as connection:
        assert connection.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        row = connection.execute("SELECT state,request_json,event_seq FROM jobs WHERE job_id=?", (snapshot.job_id,)).fetchone()
    assert row[0] == "queued"
    assert json.loads(row[1])["settings"]["ltx_window_frames"] == 96
    assert row[2] == 0

    reopened = JobStore(database)
    with reopened:
        loaded = reopened.get_job(snapshot.job_id)
        assert loaded.state is JobState.QUEUED
        assert loaded.request["settings"]["output_root"] == str(tmp_path / "output")
        assert loaded.request["settings"]["temp_root"]


def test_queued_job_ids_excludes_jobs_already_started(store, tmp_path):
    queued = store.create_job(make_request(tmp_path, output_name="queued.mkv"))
    started = store.create_job(make_request(tmp_path, output_name="started.mkv"))
    store.transition_job(started.job_id, JobState.PROBING)

    assert store.queued_job_ids() == [queued.job_id]


def test_create_job_requires_local_input_and_both_roots(store, tmp_path):
    request = make_request(tmp_path)
    missing_root_settings = JobSettings()
    invalid = request.model_copy(update={"settings": missing_root_settings})
    with pytest.raises(ValidationFailure) as error:
        store.create_job(invalid)
    assert error.value.details["field"] == "settings.weights_root"
    assert store.list_jobs() == []


def test_stage_completion_needs_checkpoint_and_events_are_durable(store, tmp_path):
    received = []
    store.add_listener(received.append)
    snapshot = store.create_job(make_request(tmp_path))
    store.transition_job(snapshot.job_id, JobState.PROBING)
    store.transition_job(snapshot.job_id, JobState.SCANNING)
    stage = store.start_stage(snapshot.job_id, Stage.SCAN, 1)
    assert stage.state is StageRunState.RUNNING

    with pytest.raises(ConflictError, match="durable checkpoint"):
        store.finish_stage(snapshot.job_id, Stage.SCAN, 1, StageRunState.COMPLETED)
    assert store.get_job(snapshot.job_id).stage_runs[0].state is StageRunState.RUNNING

    checkpoint = {"decoded_frame": 50}
    store.checkpoint_stage(snapshot.job_id, Stage.SCAN, 1, checkpoint)
    completed = store.finish_stage(snapshot.job_id, Stage.SCAN, 1, StageRunState.COMPLETED)
    assert completed.checkpoint == checkpoint
    assert store.transition_job(snapshot.job_id, JobState.RESTORING).state is JobState.RESTORING
    persisted = store.events_after(snapshot.job_id, 0)
    assert [event.seq for event in persisted] == list(range(1, len(persisted) + 1))
    assert [event.seq for event in received] == [event.seq for event in persisted]


def test_interrupted_job_recovers_paused_with_checkpoint_and_resumes(tmp_path):
    database = tmp_path / "restart.sqlite3"
    first = JobStore(database)
    with first:
        snapshot = first.create_job(make_request(tmp_path))
        first.transition_job(snapshot.job_id, JobState.PROBING)
        first.transition_job(snapshot.job_id, JobState.SCANNING)
        first.start_stage(snapshot.job_id, Stage.SCAN, 1)
        first.checkpoint_stage(snapshot.job_id, Stage.SCAN, 1, {"decoded_frame": 50})

    second = JobStore(database)
    with second:
        assert second.recover_interrupted() == [snapshot.job_id]
        paused = second.get_job(snapshot.job_id)
        assert paused.state is JobState.PAUSED
        assert paused.stage_runs[0].state is StageRunState.PAUSED
        assert paused.stage_runs[0].checkpoint == {"decoded_frame": 50}
        resumed = second.request_resume(snapshot.job_id)
        assert resumed.changed is True
        assert resumed.snapshot.state is JobState.SCANNING
        assert second.get_job(snapshot.job_id).stage_runs[0].state is StageRunState.RUNNING


def test_span_revision_patch_is_atomic_and_rejects_stale_or_out_of_bounds_roi(store, tmp_path):
    snapshot = store.create_job(make_request(tmp_path))
    store.set_resolved_media(
        snapshot.job_id,
        {
            "sha256": "a" * 64,
            "width": 1920,
            "height": 1080,
            "fps_num": 30,
            "fps_den": 1,
            "time_base_num": 1,
            "time_base_den": 90000,
            "start_frame": 0,
            "end_frame": 99,
        },
    )
    span_id = str(uuid4())
    manifest = store.replace_spans(
        snapshot.job_id,
        [SpanRecord(span_id=span_id, start_frame=10, end_frame=40, kind=SpanKind.MOSAIC_LTX)],
    )
    roi = {
        "roi_id": str(uuid4()),
        "start_frame": 10,
        "end_frame": 20,
        "forced_kind": "mosaic_ltx",
        "shape": {"kind": "rect", "rect": (0, 0, 1920, 1080)},
    }
    updated = store.patch_span(
        snapshot.job_id,
        span_id,
        SpanPatch(expected_revision=manifest.revision, manual_rois=[roi]),
    )
    assert updated.revision == manifest.revision + 1
    assert updated.spans[0].manual_rois[0].end_frame == 20

    with pytest.raises(RevisionConflictError) as error:
        store.patch_span(snapshot.job_id, span_id, SpanPatch(expected_revision=manifest.revision, enabled=False))
    assert error.value.current_revision == updated.revision
    with pytest.raises(ValidationFailure, match="source pixel bounds"):
        bad_roi = {**roi, "roi_id": str(uuid4()), "shape": {"kind": "rect", "rect": (0, 0, 1921, 1080)}}
        store.patch_span(snapshot.job_id, span_id, SpanPatch(expected_revision=updated.revision, manual_rois=[bad_roi]))
    assert store.get_spans(snapshot.job_id).revision == updated.revision


def test_cancel_queued_job_is_terminal_and_idempotent(store, tmp_path):
    snapshot = store.create_job(make_request(tmp_path))
    first = store.request_cancel(snapshot.job_id)
    second = store.request_cancel(snapshot.job_id)
    assert first.changed is True
    assert first.snapshot.state is JobState.CANCELLED
    assert second.changed is False
    assert second.snapshot.event_cursor == first.snapshot.event_cursor
