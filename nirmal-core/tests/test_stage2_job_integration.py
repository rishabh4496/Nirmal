from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from nirmal.core import (
    EventType,
    JobCreateRequest,
    JobSettings,
    JobState,
    JobStore,
    RangeSelection,
    Stage,
    StageRunState,
    StartDurationSelection,
    WholeSelection,
)
from nirmal.scanner import Box, Detection, run_scan_stage
from nirmal.scanner.stage import ScanStageCancelled, ScanStagePaused


def _write_video(path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("FFmpeg is required to generate the scan-stage integration fixture")
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=128x72:rate=24:duration=1.5",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
        capture_output=True,
        timeout=120,
    )


def _create_job(store: JobStore, source: Path, tmp_path: Path, selection) -> str:
    weights_root = tmp_path / "weights"
    output_root = tmp_path / "output"
    weights_root.mkdir(exist_ok=True)
    output_root.mkdir(exist_ok=True)
    job = store.create_job(JobCreateRequest(
        input=str(source),
        output=str(output_root / "restored.mkv"),
        selection=selection,
        settings=JobSettings(weights_root=str(weights_root), output_root=str(output_root)),
    ))
    return job.job_id


class _FixedDetector:
    artifact = None

    def __init__(self, frame_indexes: set[int] | None = None) -> None:
        self.frame_indexes = frame_indexes or set()
        self.called: list[int] = []

    def detect(self, frame_index, image, *, threshold, prior_demosaic_sensitivity):
        self.called.append(frame_index)
        if frame_index in self.frame_indexes:
            return (Detection(frame_index, "mosaic_ltx", 0.9, Box(16, 12, 52, 48)),)
        return ()


def test_scan_stage_checkpoints_job_store_and_resumes_from_scan_journal(tmp_path: Path) -> None:
    source = tmp_path / "source.mkv"
    _write_video(source)
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        job_id = _create_job(
            store,
            source,
            tmp_path,
            RangeSelection(kind="range", start="00:00:00.000", end="00:00:01.000"),
        )

        journal_path = tmp_path / "job.scan.sqlite3"
        result = run_scan_stage(
            store,
            job_id,
            _FixedDetector({3, 8}),  # type: ignore[arg-type]
            journal_path=journal_path,
            gap_bridge_frames=18,
        )

        stored_job = store.get_job(job_id)
        scan_run = next(item for item in stored_job.stage_runs if item.stage is Stage.SCAN)
        spans = store.get_spans(job_id).spans
        assert scan_run.state is StageRunState.COMPLETED
        assert scan_run.checkpoint is not None and scan_run.checkpoint["complete"] is True
        assert Path(scan_run.checkpoint["journal_path"]).is_file()
        assert Path(scan_run.checkpoint["manifest_path"]).is_file()
        assert any(span.kind.value == "mosaic_ltx" and span.start_frame == 3 for span in spans)
        assert any(span.kind.value == "clean_passthrough" and span.start_frame == 24 and span.end_frame == 35 for span in spans)
        original_ids = tuple(span.span_id for span in spans)
        progress_events = [event for event in store.events_after(job_id, 0) if event.type is EventType.SCAN_PROGRESS]
        assert progress_events
        assert all(event.data["last_processed_frame"] != -1 for event in progress_events)
        assert progress_events[0].data["last_processed_frame"] is None
        assert not [event for event in progress_events if event.data["phase"] == "fine"]
        assert all(event.data["progress_scope"] == "phase" for event in progress_events if event.data["phase"] in {"coarse", "fine"})
        assert any(event.data["samples_per_second"] is not None for event in progress_events if event.data["phase"] == "coarse")
        assert any(event.data["detector_fps"] is not None for event in progress_events if event.data["phase"] == "coarse")
        final_progress = progress_events[-1].data
        assert final_progress["phase"] == "complete"
        assert final_progress["progress_scope"] == "stage"
        assert final_progress["progress_percent"] == 100.0
        assert final_progress["samples_per_second"] is None
        assert final_progress["phase_eta_seconds"] == 0.0
        assert final_progress["last_processed_frame"] == 35
        assert final_progress["decoded_frame"] == 35
        assert final_progress["total_frames"] == 36
        assert final_progress["detector_fps"] is None
        assert final_progress["positive_count"] == 2
        assert final_progress["skipped_frame_count"] == sum(
            span.end_frame - span.start_frame + 1
            for span in spans
            if span.kind.value == "clean_passthrough"
        )
        assert progress_events[0].data["decoded_frame"] is None
        assert "journal_path" not in final_progress
        assert "source_sha256" not in final_progress
        assert "detector_identity" not in final_progress
        assert stored_job.progress == {"stage": "scan", **final_progress}
        assert not any(
            event.type is EventType.STAGE_CHANGED and event.data.get("checkpoint_updated") is True
            for event in store.events_after(job_id, 0)
        )
        assert scan_run.checkpoint["progress"]["phase"] == "complete"
        assert [event for event in store.events_after(job_id, 0) if event.type is EventType.PROBE_COMPLETED].__len__() == 1

        replayed = run_scan_stage(
            store,
            job_id,
            _FixedDetector(),  # type: ignore[arg-type]
            journal_path=journal_path,
            gap_bridge_frames=18,
        )
        assert replayed.manifest.source_sha256 == result.manifest.source_sha256
        assert store.get_job(job_id).state is JobState.SCANNING
        assert len([event for event in store.events_after(job_id, 0) if event.type is EventType.PROBE_COMPLETED]) == 1

        resumed = run_scan_stage(
            store,
            job_id,
            _FixedDetector(),  # type: ignore[arg-type]
            attempt=2,
            journal_path=journal_path,
            gap_bridge_frames=18,
        )

        assert resumed.manifest.source_sha256 == result.manifest.source_sha256
        assert tuple(span.span_id for span in store.get_spans(job_id).spans) == original_ids
        assert store.get_job(job_id).stage_runs[-1].state is StageRunState.COMPLETED
    finally:
        store.close()


@pytest.mark.parametrize(
    "selection,expected_bounds",
    [
        (WholeSelection(kind="whole"), (0, 35)),
        (RangeSelection(kind="range", start="00:00:00.500", end="00:00:01.000"), (12, 23)),
        (StartDurationSelection(kind="start_duration", start="00:00:00.500", duration="00:00:00.500"), (12, 23)),
    ],
)
def test_scan_stage_persists_only_selected_positive_frames(
    tmp_path: Path, selection, expected_bounds: tuple[int, int]
) -> None:
    source = tmp_path / "source.mkv"
    _write_video(source)
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        job_id = _create_job(store, source, tmp_path, selection)
        detector = _FixedDetector({3, 18, 29})
        run_scan_stage(
            store,
            job_id,
            detector,  # type: ignore[arg-type]
            journal_path=tmp_path / "job.scan.sqlite3",
            gap_bridge_frames=18,
            checkpoint_interval_frames=4,
        )
        spans = store.get_spans(job_id).spans
        selected_start, selected_end = expected_bounds
        positive = [span for span in spans if span.kind.value != "clean_passthrough"]
        assert positive
        assert all(selected_start <= span.start_frame <= span.end_frame <= selected_end for span in positive)
        assert bool(any(span.kind.value == "clean_passthrough" and span.start_frame == 0 and span.end_frame == selected_start - 1 for span in spans)) == (selected_start > 0)
        assert bool(any(span.kind.value == "clean_passthrough" and span.start_frame == selected_end + 1 and span.end_frame == 35 for span in spans)) == (selected_end < 35)
        assert all(selected_start <= frame <= selected_end for frame in detector.called)
    finally:
        store.close()


def test_scan_stage_pause_then_resume_reuses_same_attempt(tmp_path: Path) -> None:
    source = tmp_path / "source.mkv"
    _write_video(source)
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        job_id = _create_job(store, source, tmp_path, WholeSelection(kind="whole"))
        journal_path = tmp_path / "job.scan.sqlite3"

        class PauseOnceDetector:
            artifact = None

            def __init__(self) -> None:
                self.paused = False

            def detect(self, frame_index, image, *, threshold, prior_demosaic_sensitivity):
                if not self.paused:
                    self.paused = True
                    store.request_pause(job_id)
                return ()

        with pytest.raises(ScanStagePaused):
            run_scan_stage(
                store,
                job_id,
                PauseOnceDetector(),  # type: ignore[arg-type]
                journal_path=journal_path,
                checkpoint_interval_frames=32,
                control_interval_frames=1,
            )
        paused_job = store.get_job(job_id)
        assert paused_job.state is JobState.PAUSED
        assert next(item for item in paused_job.stage_runs if item.stage is Stage.SCAN).state is StageRunState.PAUSED

        run_scan_stage(
            store,
            job_id,
            _FixedDetector(),  # type: ignore[arg-type]
            journal_path=journal_path,
            checkpoint_interval_frames=4,
        )
        resumed_job = store.get_job(job_id)
        assert resumed_job.state is JobState.SCANNING
        assert next(item for item in resumed_job.stage_runs if item.stage is Stage.SCAN).state is StageRunState.COMPLETED
    finally:
        store.close()


def test_scan_stage_emits_phase_scoped_fine_progress_only_when_work_exists(tmp_path: Path) -> None:
    source = tmp_path / "source.mkv"
    _write_video(source)
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        empty_job_id = _create_job(store, source, tmp_path, WholeSelection(kind="whole"))
        run_scan_stage(
            store,
            empty_job_id,
            _FixedDetector(),  # type: ignore[arg-type]
            journal_path=tmp_path / "empty.scan.sqlite3",
            coarse_stride=4,
            checkpoint_interval_frames=2,
        )
        empty_events = [event.data for event in store.events_after(empty_job_id, 0) if event.type is EventType.SCAN_PROGRESS]
        assert [event for event in empty_events if event["phase"] == "fine"] == []
        assert empty_events[-1]["phase"] == "complete"
        assert empty_events[-1]["progress_scope"] == "stage"
        assert empty_events[-1]["samples_per_second"] is None
        assert empty_events[-1]["last_processed_frame"] == 35

        fine_job_id = _create_job(store, source, tmp_path, WholeSelection(kind="whole"))
        run_scan_stage(
            store,
            fine_job_id,
            _FixedDetector({4}),  # type: ignore[arg-type]
            journal_path=tmp_path / "fine.scan.sqlite3",
            coarse_stride=4,
            checkpoint_interval_frames=2,
        )
        fine_progress = [event.data for event in store.events_after(fine_job_id, 0) if event.type is EventType.SCAN_PROGRESS]
        fine_events = [event for event in fine_progress if event["phase"] == "fine"]
        assert fine_events
        assert all(event["progress_scope"] == "phase" for event in fine_events)
        assert all(event["total_samples"] and event["total_samples"] > 0 for event in fine_events)
        assert all(event["last_processed_frame"] != -1 for event in fine_events)
        assert fine_events[0]["last_processed_frame"] is None
        assert fine_events[-1]["progress_percent"] == 100.0
        assert fine_progress[-1]["phase"] == "complete"
        assert fine_progress[-1]["progress_scope"] == "stage"
        assert fine_progress[-1]["processed_samples"] == 36
        assert fine_progress[-1]["total_samples"] == 36
        assert fine_progress[-1]["samples_per_second"] is None
        assert fine_progress[-1]["detector_fps"] is None
        assert fine_progress[-1]["decoded_frame"] == 35
        assert fine_progress[-1]["total_frames"] == 36
        assert fine_progress[-1]["positive_count"] == 1
        fine_spans = store.get_spans(fine_job_id).spans
        assert fine_progress[-1]["skipped_frame_count"] == sum(
            span.end_frame - span.start_frame + 1
            for span in fine_spans
            if span.kind.value == "clean_passthrough"
        )
        assert store.get_job(fine_job_id).progress == {"stage": "scan", **fine_progress[-1]}
    finally:
        store.close()


def test_store_checkpoint_updates_job_snapshot_progress_without_internal_keys(tmp_path: Path) -> None:
    source = tmp_path / "source.mkv"
    _write_video(source)
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        job_id = _create_job(store, source, tmp_path, WholeSelection(kind="whole"))
        store.transition_job(job_id, JobState.PROBING)
        store.transition_job(job_id, JobState.SCANNING)
        store.start_stage(job_id, Stage.SCAN, 1)
        store.checkpoint_stage(
            job_id,
            Stage.SCAN,
            1,
            {
                "progress": {
                    "phase": "coarse",
                    "progress_scope": "phase",
                    "processed_samples": 4,
                    "total_samples": 12,
                    "progress_percent": 33.33,
                    "elapsed_seconds": 0.5,
                    "samples_per_second": 8.0,
                    "phase_eta_seconds": 1.0,
                    "last_processed_frame": 12,
                    "journal_path": str(tmp_path / "secret.sqlite3"),
                    "source_sha256": "0" * 64,
                    "detector_identity": "internal-id",
                }
            },
        )
        progress = store.get_job(job_id).progress
        assert progress == {
            "stage": "scan",
            "phase": "coarse",
            "progress_scope": "phase",
            "processed_samples": 4,
            "total_samples": 12,
            "progress_percent": 33.33,
            "elapsed_seconds": 0.5,
            "samples_per_second": 8.0,
            "phase_eta_seconds": 1.0,
            "last_processed_frame": 12,
        }
        # Metadata-only checkpoints must not erase previously persisted progress.
        store.checkpoint_stage(job_id, Stage.SCAN, 1, {"note": "metadata-only"})
        assert store.get_job(job_id).progress == progress
    finally:
        store.close()


def test_scan_stage_cancellation_and_error_race_do_not_mask_original_error(tmp_path: Path) -> None:
    source = tmp_path / "source.mkv"
    _write_video(source)
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        cancel_job_id = _create_job(store, source, tmp_path, WholeSelection(kind="whole"))

        class CancelOnceDetector:
            artifact = None

            def __init__(self) -> None:
                self.cancelled = False

            def detect(self, frame_index, image, *, threshold, prior_demosaic_sensitivity):
                if not self.cancelled:
                    self.cancelled = True
                    store.request_cancel(cancel_job_id)
                return ()

        with pytest.raises(ScanStageCancelled):
            run_scan_stage(
                store,
                cancel_job_id,
                CancelOnceDetector(),  # type: ignore[arg-type]
                journal_path=tmp_path / "cancel.scan.sqlite3",
                checkpoint_interval_frames=1,
            )
        cancelled_job = store.get_job(cancel_job_id)
        assert cancelled_job.state is JobState.CANCELLED
        cancelled_stage = next(item for item in cancelled_job.stage_runs if item.stage is Stage.SCAN)
        assert cancelled_stage.state is StageRunState.FAILED
        assert cancelled_stage.error is not None and cancelled_stage.error["code"] == "scan_cancelled"
        assert cancelled_job.progress["stage"] == "scan"
        assert cancelled_job.progress["phase"] == "coarse"

        race_job_id = _create_job(store, source, tmp_path, WholeSelection(kind="whole"))

        class CancelAndFailDetector:
            artifact = None

            def detect(self, frame_index, image, *, threshold, prior_demosaic_sensitivity):
                store.request_cancel(race_job_id)
                raise RuntimeError("detector boom")

        with pytest.raises(RuntimeError, match="detector boom"):
            run_scan_stage(
                store,
                race_job_id,
                CancelAndFailDetector(),  # type: ignore[arg-type]
                journal_path=tmp_path / "race.scan.sqlite3",
                checkpoint_interval_frames=1,
            )
        raced_job = store.get_job(race_job_id)
        assert raced_job.state is JobState.CANCELLED
        raced_stage = next(item for item in raced_job.stage_runs if item.stage is Stage.SCAN)
        assert raced_stage.state is StageRunState.FAILED
        assert raced_stage.error is not None and raced_stage.error["code"] == "scan_stage_failed"
    finally:
        store.close()
