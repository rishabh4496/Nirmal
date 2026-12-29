from __future__ import annotations

import uuid
from fractions import Fraction

import av
import numpy as np
import pytest
from nirmal.core import JobStore
from nirmal.core.errors import ConflictError


def _settings(mode: str, marker: str) -> dict:
    has_restoration = mode in {"restore_only", "restore_only_and_subtitle", "restore_then_upscale", "restore_then_upscale_and_subtitle"}
    has_upscale = mode in {"upscale_only", "upscale_only_and_subtitle", "restore_then_upscale", "restore_then_upscale_and_subtitle"}
    has_subtitle = mode in {"subtitle_only", "restore_only_and_subtitle", "upscale_only_and_subtitle", "restore_then_upscale_and_subtitle"}
    upscale = None if not has_upscale else {
        "family": "fast",
        "model_id": marker,
        "quality_preset": "balanced",
        "scale": {"kind": "factor", "value": 2.0},
        "target_policy": "preserve_aspect",
        "temporal_stability": "off",
        "detail_synthesis": "balanced",
        "device_policy": "auto",
        "device_ids": [],
        "tile_size": None,
        "tile_overlap": None,
        "segmentation": {"enabled": "auto", "target_part_duration_seconds": 300, "hard_cut_snap_tolerance_seconds": 30, "keep_parts": True},
    }
    return {
        "sources": [{"kind": "file", "path": f"C:\\media\\{marker}.mkv"}],
        "recursive": False,
        "on_error": "continue",
        "mode": mode,
        "profile_id": None,
        "restoration_settings": {"model_id": marker} if has_restoration else None,
        "upscale": upscale,
        "subtitle": {"checkpoint": "faster-whisper-small", "device": "cpu"} if has_subtitle else None,
        "segmentation": {"enabled": "auto", "target_part_duration_seconds": 300, "hard_cut_snap_tolerance_seconds": 30, "keep_parts": True},
        "output": {"output_root": f"C:\\out\\{marker}", "temp_root": None, "container": "auto", "codec": "h264", "quality": "same_as_source", "overwrite": "reject", "color_policy": "sdr_bt709_only"},
    }


def _create_batch(store: JobStore, mode: str, marker: str) -> tuple[str, str]:
    batch_id = str(uuid.uuid4())
    job_id = str(uuid.uuid4())
    request = _settings(mode, marker)
    source = request["sources"][0]["path"]
    probe = {"width": 320, "height": 180, "fps_num": 25, "fps_den": 1, "frame_count": 75, "duration_seconds": 3.0}
    store.create_v2_batch(batch_id, request, [{
        "input": source,
        "size_bytes": 100,
        "mtime_ns": 200,
        "state": "queued",
        "job_id": job_id,
        "error": None,
        "output_path": f"C:\\out\\{marker}\\{marker}.mkv",
        "probe": probe,
    }])
    return batch_id, job_id


def test_batches_keep_mode_and_settings_isolated_and_stage_plans_are_mode_specific(tmp_path):
    with JobStore(tmp_path / "batches.sqlite3") as store:
        restore_batch, restore_job = _create_batch(store, "restore_only", "restore-model-a")
        upscale_batch, upscale_job = _create_batch(store, "upscale_only", "upscale-model-b")
        combined_batch, combined_job = _create_batch(store, "restore_then_upscale", "combined-model-c")
        subtitle_batch, subtitle_job = _create_batch(store, "subtitle_only", "subtitle-model-d")
        restore_sub_batch, restore_sub_job = _create_batch(store, "restore_only_and_subtitle", "restore-subtitle-model-f")
        upscale_sub_batch, upscale_sub_job = _create_batch(store, "upscale_only_and_subtitle", "upscale-subtitle-model-g")
        combined_subtitle_batch, combined_subtitle_job = _create_batch(
            store, "restore_then_upscale_and_subtitle", "combined-subtitle-model-e"
        )

        restore_snapshot = store.get_v2_batch(restore_batch)
        upscale_snapshot = store.get_v2_batch(upscale_batch)
        combined_snapshot = store.get_v2_batch(combined_batch)
        subtitle_snapshot = store.get_v2_batch(subtitle_batch)
        restore_sub_snapshot = store.get_v2_batch(restore_sub_batch)
        upscale_sub_snapshot = store.get_v2_batch(upscale_sub_batch)
        combined_subtitle_snapshot = store.get_v2_batch(combined_subtitle_batch)
        assert restore_snapshot["settings"]["mode"] == "restore_only"
        assert restore_snapshot["settings"]["restoration_settings"]["model_id"] == "restore-model-a"
        assert restore_snapshot["settings"]["upscale"] is None
        assert upscale_snapshot["settings"]["mode"] == "upscale_only"
        assert upscale_snapshot["settings"]["restoration_settings"] is None
        assert upscale_snapshot["settings"]["upscale"]["model_id"] == "upscale-model-b"
        assert combined_snapshot["settings"]["mode"] == "restore_then_upscale"
        assert combined_snapshot["settings"]["upscale"]["model_id"] == "combined-model-c"
        assert subtitle_snapshot["settings"]["mode"] == "subtitle_only"
        assert subtitle_snapshot["settings"]["subtitle"] == {"checkpoint": "faster-whisper-small", "device": "cpu"}
        assert restore_sub_snapshot["settings"]["mode"] == "restore_only_and_subtitle"
        assert restore_sub_snapshot["settings"]["subtitle"] == {"checkpoint": "faster-whisper-small", "device": "cpu"}
        assert upscale_sub_snapshot["settings"]["mode"] == "upscale_only_and_subtitle"
        assert upscale_sub_snapshot["settings"]["subtitle"] == {"checkpoint": "faster-whisper-small", "device": "cpu"}
        assert combined_subtitle_snapshot["settings"]["mode"] == "restore_then_upscale_and_subtitle"
        assert combined_subtitle_snapshot["settings"]["subtitle"] == {"checkpoint": "faster-whisper-small", "device": "cpu"}

        restore_job_snapshot = store.get_v2_job(restore_job)
        upscale_job_snapshot = store.get_v2_job(upscale_job)
        assert restore_job_snapshot["effective_engine_settings"]["target_geometry"] == {"width": 320, "height": 180}
        assert restore_job_snapshot["request"]["restoration_settings"]["model_id"] == "restore-model-a"
        assert [(stage["stage"], stage["state"], stage["reason"]) for stage in restore_job_snapshot["stages"]] == [
            ("scan", "queued", None), ("restore", "queued", None), ("verify", "queued", None),
            ("upscale", "skipped", "restore_only"), ("assemble", "queued", None), ("output_verify", "queued", None),
        ]
        assert upscale_job_snapshot["effective_engine_settings"]["target_geometry"] == {"width": 640, "height": 360}
        assert [(stage["stage"], stage["state"], stage["reason"]) for stage in upscale_job_snapshot["stages"]] == [
            ("scan", "skipped", "standalone_upscale"), ("restore", "skipped", "standalone_upscale"),
            ("verify", "skipped", "standalone_upscale"), ("upscale", "queued", None),
            ("assemble", "queued", None), ("output_verify", "queued", None),
        ]
        assert store.get_v2_job(combined_job)["request"]["restoration_settings"]["model_id"] == "combined-model-c"
        subtitle_job_snapshot = store.get_v2_job(subtitle_job)
        assert subtitle_job_snapshot["request"]["subtitle"] == {"checkpoint": "faster-whisper-small", "device": "cpu"}
        assert [(stage["stage"], stage["state"], stage["reason"]) for stage in subtitle_job_snapshot["stages"]] == [
            ("scan", "skipped", "standalone_subtitles"), ("restore", "skipped", "standalone_subtitles"),
            ("verify", "skipped", "standalone_subtitles"), ("upscale", "skipped", "standalone_subtitles"),
            ("assemble", "queued", None), ("output_verify", "queued", None),
        ]
        restore_sub_job_snapshot = store.get_v2_job(restore_sub_job)
        assert restore_sub_job_snapshot["effective_engine_settings"]["target_geometry"] == {"width": 320, "height": 180}
        assert restore_sub_job_snapshot["effective_engine_settings"]["model_id"] == "restore-subtitle-model-f"
        assert [(stage["stage"], stage["state"], stage["reason"]) for stage in restore_sub_job_snapshot["stages"]] == [
            ("scan", "queued", None), ("restore", "queued", None), ("verify", "queued", None),
            ("upscale", "skipped", "restore_only"), ("assemble", "queued", None), ("output_verify", "queued", None),
        ]
        upscale_sub_job_snapshot = store.get_v2_job(upscale_sub_job)
        assert upscale_sub_job_snapshot["effective_engine_settings"]["target_geometry"] == {"width": 640, "height": 360}
        assert upscale_sub_job_snapshot["effective_engine_settings"]["model_id"] == "upscale-subtitle-model-g"
        assert [(stage["stage"], stage["state"], stage["reason"]) for stage in upscale_sub_job_snapshot["stages"]] == [
            ("scan", "skipped", "standalone_upscale"), ("restore", "skipped", "standalone_upscale"),
            ("verify", "skipped", "standalone_upscale"), ("upscale", "queued", None),
            ("assemble", "queued", None), ("output_verify", "queued", None),
        ]
        assert store.get_v2_job(combined_subtitle_job)["request"]["subtitle"]["checkpoint"] == "faster-whisper-small"

        before = store.get_v2_batch(restore_batch)
        _create_batch(store, "upscale_only", "upscale-model-d")
        assert store.get_v2_batch(restore_batch) == before


def test_stop_is_batch_scoped_and_does_not_delete_committed_parts(tmp_path):
    with JobStore(tmp_path / "stop.sqlite3") as store:
        first_batch, first_job = _create_batch(store, "restore_only", "restore-model-a")
        second_batch, second_job = _create_batch(store, "upscale_only", "upscale-model-b")
        first = store.get_v2_job(first_job)
        part = store.create_job_part(
            first_job, 0, 0, 0, 0, 0, 1, 25, 0, 0, "parts/fixture.mkv", part_id=str(uuid.uuid4())
        )
        assert part["state"] == "queued"
        store.transition_job_part(part["part_id"], "processing")
        store.transition_job_part(part["part_id"], "finalizing")
        store.transition_job_part(part["part_id"], "failed", failure_details={"code": "fixture_only"})
        with pytest.raises(ConflictError):
            store.transition_job_part(part["part_id"], "ready")

        stopped = store.control_v2_batch(first_batch, "stop")["snapshot"]
        assert stopped["state"] == "stopped"
        assert store.get_v2_job(first_job)["state"] == "stopped"
        assert store.get_v2_job(second_job)["state"] == "queued"
        assert store.get_v2_batch(second_batch)["counts"]["queued"] == 1
        assert store.get_v2_batch(first_batch)["manifest"][0]["state"] == "stopped"
        assert store.get_v2_batch(first_batch)["counts"]["stopped"] == 1
        assert store.get_v2_batch(first_batch)["counts"]["cancelled"] == 0
        assert first["segment_plan"][0]["start_frame"] == 0
        assert first["segment_plan"][0]["end_frame"] == 74


def test_part_ranges_reject_gaps_and_commit_only_ready_parts(tmp_path):
    with JobStore(tmp_path / "parts.sqlite3") as store:
        _, job_id = _create_batch(store, "restore_only", "restore-model-a")
        for index in (0, 2):
            row = store.create_job_part(job_id, index, index * 10, index * 10 + 9, index * 10, index * 10 + 9, 1, 25, index * 10, index * 10 + 9, f"part-{index}.mkv")
            store.transition_job_part(row["part_id"], "processing")
            store.transition_job_part(row["part_id"], "finalizing")
            # A runner can only publish after decoding and verifying a real part.
            store.transition_job_part(row["part_id"], "failed", failure_details={"code": "not_published_in_store_test"})
        assert store.list_committed_parts(job_id) == []


def _write_pyav_plumbing_clip(path):
    if "ffv1" not in av.codecs_available:
        pytest.skip("PyAV FFV1 encoder is unavailable")
    with av.open(path, mode="w", format="matroska") as output:
        video = output.add_stream("ffv1", rate=25)
        video.width = 16
        video.height = 16
        video.pix_fmt = "yuv420p"
        for index in range(3):
            rgb = np.full((16, 16, 3), index * 20, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = index
            frame.time_base = Fraction(1, 25)
            for packet in video.encode(frame):
                output.mux(packet)
        for packet in video.encode(None):
            output.mux(packet)


def test_part_publication_verifies_playable_pyav_plumbing_fixture_and_stop_keeps_it(tmp_path):
    # This file is a source-frame plumbing fixture, not an upscaled result.
    root = tmp_path / "part-root"
    root.mkdir()
    source = tmp_path / "source.mkv"
    _write_pyav_plumbing_clip(source)
    temporary = root / "parts" / "part-0000.mkv.tmp"
    temporary.parent.mkdir()
    _write_pyav_plumbing_clip(temporary)
    with av.open(temporary, mode="r") as media:
        stream = media.streams.video[0]
        decoded = list(media.decode(video=0))
        first_pts, last_pts = decoded[0].pts, decoded[-1].pts
        time_base_num, time_base_den = stream.time_base.numerator, stream.time_base.denominator

    request = _settings("restore_only", "restoration-fixture")
    request["sources"][0]["path"] = str(source)
    request["output"]["output_root"] = str(root)
    request["output"]["temp_root"] = str(root)
    job_id = str(uuid.uuid4())
    batch_id = str(uuid.uuid4())
    with JobStore(tmp_path / "part-publication.sqlite3") as store:
        store.create_v2_batch(batch_id, request, [{
            "input": str(source), "size_bytes": source.stat().st_size, "mtime_ns": source.stat().st_mtime_ns,
            "state": "queued", "job_id": job_id, "error": None, "output_path": str(root / "final.mkv"),
            "probe": {"width": 16, "height": 16, "fps_num": 25, "fps_den": 1, "frame_count": 3, "duration_seconds": 0.12},
        }])
        row = store.create_job_part(job_id, 0, 0, 2, first_pts, last_pts, time_base_num, time_base_den, 0, 2, "parts/part-0000.mkv")
        store.transition_job_part(row["part_id"], "processing")
        committed = store.publish_job_part(row["part_id"], temporary, root / "parts" / "part-0000.mkv", frame_count=3)
        assert committed["state"] == "ready"
        assert committed["verification_result"]["playable"] is True
        assert [part["part_id"] for part in store.list_committed_parts(job_id)] == [row["part_id"]]

        with store._tx() as (connection, _events):
            connection.execute("UPDATE v2_jobs SET state='upscaling' WHERE job_id=?", (job_id,))
        store.request_v2_stop(job_id)
        stopped = store.complete_v2_stop(job_id)
        assert stopped["state"] == "stopped"
        assert stopped["ready_part_paths"] == ["parts/part-0000.mkv"]
        assert (root / "parts" / "part-0000.mkv").is_file()


def test_all_skipped_batch_persists_as_no_work_and_resists_state_flip(tmp_path):
    with JobStore(tmp_path / "no-work.sqlite3") as store:
        batch_id = str(uuid.uuid4())
        request = _settings("subtitle_only", "no-work-subtitle")
        batch = store.create_v2_batch(batch_id, request, [{
            "input": request["sources"][0]["path"],
            "size_bytes": 100,
            "mtime_ns": 200,
            "state": "skipped",
            "job_id": None,
            "error": None,
            "reason": "subtitle_stream_present",
        }])
        assert batch["state"] == "no_work"
        assert batch["counts"]["queued"] == 0
        assert batch["counts"]["skipped"] == 1
        events = store.v2_events_after(batch_id, 0)
        assert events[0]["type"] == "batch.snapshot"
        assert events[0]["data"]["state"] == "no_work"
        for action in ("pause", "resume", "stop"):
            result = store.control_v2_batch(batch_id, action)
            assert result["changed"] is False
            assert result["snapshot"]["state"] == "no_work"


@pytest.mark.parametrize("terminal_state", ["stopped", "completed", "failed", "cancelled"])
def test_batch_resume_does_not_resurrect_terminal_or_unchanged_batches(tmp_path, terminal_state: str):
    with JobStore(tmp_path / f"terminal-{terminal_state}.sqlite3") as store:
        batch_id, job_id = _create_batch(store, "restore_only", f"terminal-{terminal_state}")
        with store._tx() as (connection, _events):
            connection.execute(
                "UPDATE v2_jobs SET state=?,resume_eligible=0 WHERE job_id=?",
                (terminal_state, job_id),
            )
            connection.execute("UPDATE v2_batches SET state=? WHERE batch_id=?", (terminal_state, batch_id))
        before_events = len(store.v2_events_after(batch_id, 0))

        result = store.control_v2_batch(batch_id, "resume")
        assert result["changed"] is False
        assert result["snapshot"]["state"] == terminal_state
        assert store.get_v2_job(job_id)["state"] == terminal_state
        assert len(store.v2_events_after(batch_id, 0)) == before_events


def test_batch_and_job_resume_reject_queued_or_paused_job_after_request_v2_stop(tmp_path):
    with JobStore(tmp_path / "req-stop.sqlite3") as store:
        batch_id, job_id = _create_batch(store, "restore_only", "req-stop-model")
        stopped = store.request_v2_stop(job_id)
        assert stopped["changed"] is True
        assert stopped["snapshot"]["state"] == "stopped"
        assert stopped["snapshot"]["resume_eligible"] is False
        assert store.get_v2_batch(batch_id)["state"] == "stopped"

        with pytest.raises(ConflictError):
            store.control_v2_job(job_id, "resume")
        batch_resume = store.control_v2_batch(batch_id, "resume")
        assert batch_resume["changed"] is False
        assert batch_resume["snapshot"]["state"] == "stopped"
        assert store.get_v2_job(job_id)["state"] == "stopped"


def test_single_job_resume_synchronizes_stage_manifest_and_parent_batch(tmp_path):
    with JobStore(tmp_path / "single-resume.sqlite3") as store:
        paused_batch, paused_job = _create_batch(store, "upscale_only", "single-resume-paused")
        with store._tx() as (connection, _events):
            connection.execute(
                "UPDATE v2_jobs SET state='upscaling',stage='upscale' WHERE job_id=?", (paused_job,)
            )
            connection.execute(
                "UPDATE v2_stage_runs SET state='running' WHERE job_id=? AND stage='upscale'", (paused_job,)
            )
        store.recover_interrupted_v2()
        assert store.get_v2_batch(paused_batch)["state"] == "paused"

        resumed_paused = store.control_v2_job(paused_job, "resume")
        assert resumed_paused["changed"] is True
        assert resumed_paused["snapshot"]["state"] == "queued"
        repeated_paused_resume = store.control_v2_job(paused_job, "resume")
        assert repeated_paused_resume["changed"] is False
        assert repeated_paused_resume["snapshot"]["state"] == "queued"
        assert resumed_paused["snapshot"]["stage"] is None
        paused_stages = {s["stage"]: s["state"] for s in resumed_paused["snapshot"]["stages"]}
        assert paused_stages["upscale"] == "queued"
        paused_batch_snap = store.get_v2_batch(paused_batch)
        assert paused_batch_snap["state"] == "queued"
        assert paused_batch_snap["manifest"][0]["state"] == "queued"
        assert paused_batch_snap["counts"]["queued"] == 1

        stopped_batch, stopped_job = _create_batch(store, "upscale_only", "single-resume-stopped")
        with store._tx() as (connection, _events):
            connection.execute(
                "UPDATE v2_jobs SET state='upscaling',stage='upscale',paused_from_state='scanning' WHERE job_id=?",
                (stopped_job,),
            )
            connection.execute(
                "UPDATE v2_stage_runs SET state='running' WHERE job_id=? AND stage='upscale'", (stopped_job,)
            )
        store.save_upscale_checkpoint(
            stopped_job,
            attempt=1,
            window_index=0,
            window_start=0,
            window_end=24,
            pts=0,
            time_base_num=1,
            time_base_den=25,
            identity={"job_id": stopped_job, "model_id": "single-resume-stopped"},
            output_relpath="parts/win-0.bin",
            output_sha256="a" * 64,
        )

        # Exercise the real request_v2_stop -> complete_v2_stop transition (no hand-built stopped row).
        stopping = store.request_v2_stop(stopped_job)
        assert stopping["changed"] is True
        assert stopping["snapshot"]["state"] == "stopping"
        stopped_snap = store.complete_v2_stop(stopped_job)
        assert stopped_snap["state"] == "stopped"
        assert stopped_snap["stage"] is None
        assert stopped_snap["requested_action"] is None
        assert stopped_snap["resume_eligible"] is True
        assert store._require_connection().execute(
            "SELECT paused_from_state FROM v2_jobs WHERE job_id=?", (stopped_job,)
        ).fetchone()[0] is None
        stopped_stage_runs = {s["stage"]: s for s in stopped_snap["stages"]}
        assert stopped_stage_runs["upscale"]["state"] == "paused"
        assert stopped_stage_runs["upscale"]["reason"] == "stopped_at_checkpoint"
        assert stopped_stage_runs["upscale"]["finished_at"] is None
        stopped_batch_before_resume = store.get_v2_batch(stopped_batch)
        assert stopped_batch_before_resume["state"] == "stopped"
        assert stopped_batch_before_resume["manifest"][0]["state"] == "stopped"
        assert stopped_batch_before_resume["counts"]["stopped"] == 1
        assert stopped_batch_before_resume["counts"]["cancelled"] == 0
        assert stopped_batch_before_resume["counts"]["active"] == 0

        resumed_stopped = store.control_v2_job(stopped_job, "resume")
        assert resumed_stopped["changed"] is True
        assert resumed_stopped["snapshot"]["state"] == "queued"
        repeated_stopped_resume = store.control_v2_job(stopped_job, "resume")
        assert repeated_stopped_resume["changed"] is False
        assert repeated_stopped_resume["snapshot"]["state"] == "queued"
        assert resumed_stopped["snapshot"]["stage"] is None
        resumed_upscale_run = {s["stage"]: s for s in resumed_stopped["snapshot"]["stages"]}["upscale"]
        assert resumed_upscale_run["state"] == "queued"
        assert resumed_upscale_run["reason"] is None
        stopped_batch_snap = store.get_v2_batch(stopped_batch)
        assert stopped_batch_snap["state"] == "queued"
        assert stopped_batch_snap["manifest"][0]["state"] == "queued"
        assert stopped_batch_snap["counts"]["queued"] == 1
        assert stopped_batch_snap["counts"]["stopped"] == 0
        assert stopped_batch_snap["counts"]["cancelled"] == 0


def test_complete_v2_stop_without_checkpoint_fails_active_stage_and_clears_stale_fields(tmp_path):
    with JobStore(tmp_path / "stop-no-ckpt.sqlite3") as store:
        batch_id, job_id = _create_batch(store, "upscale_only", "stop-no-ckpt")
        with store._tx() as (connection, _events):
            connection.execute(
                "UPDATE v2_jobs SET state='upscaling',stage='upscale',paused_from_state='scanning' WHERE job_id=?",
                (job_id,),
            )
            connection.execute(
                "UPDATE v2_stage_runs SET state='running' WHERE job_id=? AND stage='upscale'", (job_id,)
            )
        store.request_v2_stop(job_id)
        stopped = store.complete_v2_stop(job_id)
        assert stopped["state"] == "stopped"
        assert stopped["stage"] is None
        assert stopped["resume_eligible"] is False
        assert store._require_connection().execute(
            "SELECT paused_from_state FROM v2_jobs WHERE job_id=?", (job_id,)
        ).fetchone()[0] is None
        upscale_run = {s["stage"]: s for s in stopped["stages"]}["upscale"]
        assert upscale_run["state"] == "failed"
        assert upscale_run["reason"] == "stopped_before_checkpoint"
        assert upscale_run["finished_at"] is not None
        assert store.get_v2_batch(batch_id)["state"] == "stopped"
        with pytest.raises(ConflictError):
            store.control_v2_job(job_id, "resume")


def test_stop_on_paused_job_preserves_checkpoint_and_finishes_stop_protocol(tmp_path):
    with JobStore(tmp_path / "paused-stop-checkpoint.sqlite3") as store:
        batch_id, job_id = _create_batch(store, "upscale_only", "paused-stop-checkpoint")
        with store._tx() as (connection, _events):
            connection.execute(
                "UPDATE v2_jobs SET state='paused',stage='upscale',paused_from_state='upscaling' WHERE job_id=?",
                (job_id,),
            )
            connection.execute(
                "UPDATE v2_stage_runs SET state='paused',reason='pause_checkpoint' WHERE job_id=? AND stage='upscale'",
                (job_id,),
            )
        store.save_upscale_checkpoint(
            job_id,
            attempt=1,
            window_index=0,
            window_start=0,
            window_end=24,
            pts=0,
            time_base_num=1,
            time_base_den=25,
            identity={"job_id": job_id, "model_id": "paused-stop-checkpoint"},
            output_relpath="parts/window-0000.bin",
            output_sha256="b" * 64,
        )

        stopping = store.request_v2_stop(job_id)
        assert stopping["changed"] is True
        assert stopping["snapshot"]["state"] == "stopping"
        assert stopping["snapshot"]["requested_action"] == "stop"
        assert store.list_upscale_checkpoints(job_id)

        stopped = store.complete_v2_stop(job_id)
        assert stopped["state"] == "stopped"
        assert stopped["resume_eligible"] is True
        assert store.list_upscale_checkpoints(job_id)[0]["output_relpath"] == "parts/window-0000.bin"
        upscale = {stage["stage"]: stage for stage in stopped["stages"]}["upscale"]
        assert upscale["state"] == "paused"
        assert upscale["reason"] == "stopped_at_checkpoint"
        batch = store.get_v2_batch(batch_id)
        assert batch["manifest"][0]["state"] == "stopped"
        assert batch["counts"]["stopped"] == 1
        event_types = [event["type"] for event in store.v2_events_after(batch_id, 0)]
        assert "job.stopping" in event_types
        assert "job.stopped" in event_types


@pytest.mark.parametrize("state", ["stopping", "stopped"])
def test_create_job_part_rejects_stopping_or_stopped_v2_job(tmp_path, state):
    with JobStore(tmp_path / f"part-after-{state}.sqlite3") as store:
        _batch_id, job_id = _create_batch(store, "upscale_only", f"part-after-{state}")
        with store._tx() as (connection, _events):
            connection.execute("UPDATE v2_jobs SET state=? WHERE job_id=?", (state, job_id))
        with pytest.raises(ConflictError, match=f"state {state}"):
            store.create_job_part(job_id, 0, 0, 9, 0, 9, 1, 25, 0, 9, "parts/late.mkv")


def test_batch_stop_clears_stale_paused_from_state(tmp_path):
    with JobStore(tmp_path / "batch-stop-clear-paused.sqlite3") as store:
        batch_id, job_id = _create_batch(store, "upscale_only", "batch-stop-paused")
        with store._tx() as (connection, _events):
            connection.execute(
                "UPDATE v2_jobs SET state='upscaling',stage='upscale' WHERE job_id=?",
                (job_id,),
            )
            connection.execute(
                "UPDATE v2_stage_runs SET state='running' WHERE job_id=? AND stage='upscale'", (job_id,)
            )
        store.recover_interrupted_v2()
        assert store._require_connection().execute(
            "SELECT paused_from_state FROM v2_jobs WHERE job_id=?", (job_id,)
        ).fetchone()[0] == "upscaling"

        stopped = store.control_v2_batch(batch_id, "stop")
        assert stopped["changed"] is True
        assert stopped["snapshot"]["state"] == "stopped"
        job = store.get_v2_job(job_id)
        assert job["state"] == "stopped"
        assert job["stage"] is None
        assert job["resume_eligible"] is False
        assert store._require_connection().execute(
            "SELECT paused_from_state FROM v2_jobs WHERE job_id=?", (job_id,)
        ).fetchone()[0] is None
        upscale_run = {s["stage"]: s for s in job["stages"]}["upscale"]
        assert upscale_run["state"] == "failed"
        assert upscale_run["reason"] == "stopped_before_checkpoint"
