"""Connect the Stage 1 scanner journal to durable job and span state."""

from __future__ import annotations

import bisect
import logging
import math
import uuid
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

from nirmal.core.models import (
    EventType,
    JobState,
    ResolvedMedia,
    SpanKind,
    SpanRecord,
    SpanROI,
    SpanState,
    Stage,
    StageRunState,
)
from nirmal.core.store import JobStore

from .detector import RfdetrDetector
from .grouping import _scene_bounds
from .manifest import save_manifest, sha256_file
from .probe import MediaProbeError, probe_media
from .scan import ScanResult, scan_video
from .types import MediaProbe, ScanSpan


class ScanStagePaused(RuntimeError):
    """The scan reached a durable checkpoint after a pause request."""


class ScanStageCancelled(RuntimeError):
    """The scan stopped at a durable checkpoint after a cancel request."""


class _SelectionBoundDetector:
    def __init__(self, detector: RfdetrDetector, start_frame: int, end_frame: int) -> None:
        self.detector = detector
        self.start_frame = start_frame
        self.end_frame = end_frame
        self.artifact = getattr(detector, "artifact", None)

    def detect(self, frame_index: int, image: object, *, threshold: float, prior_demosaic_sensitivity: str):
        if not self.start_frame <= frame_index <= self.end_frame:
            return ()
        return self.detector.detect(
            frame_index,
            image,
            threshold=threshold,
            prior_demosaic_sensitivity=prior_demosaic_sensitivity,
        )


logger = logging.getLogger(__name__)

_PROGRESS_EVENT_FIELDS = {
    "phase",
    "progress_scope",
    "processed_samples",
    "total_samples",
    "progress_percent",
    "elapsed_seconds",
    "samples_per_second",
    "phase_eta_seconds",
    "last_processed_frame",
    "decoded_frame",
    "total_frames",
    "detector_fps",
    "positive_count",
    "skipped_frame_count",
}


def _time_millis(value: object) -> int:
    if not isinstance(value, str):
        raise MediaProbeError("job selection contains an invalid timestamp")
    try:
        hours, minutes, seconds_and_millis = value.split(":")
        seconds, millis = seconds_and_millis.split(".")
        if len(millis) != 3 or not all(part.isdigit() for part in (hours, minutes, seconds, millis)):
            raise ValueError
        if int(minutes) > 59 or int(seconds) > 59:
            raise ValueError
        return (((int(hours) * 60) + int(minutes)) * 60 + int(seconds)) * 1000 + int(millis)
    except ValueError as exc:
        raise MediaProbeError("job selection contains an invalid timestamp") from exc


def _selection_bounds(selection: object, probe: MediaProbe) -> tuple[int, int]:
    """Resolve job selection timestamps to an inclusive source-frame range."""
    if not isinstance(selection, dict):
        raise MediaProbeError("job request has no valid selection")
    kind = selection.get("kind")
    if kind == "whole":
        return 0, probe.frame_count - 1
    if kind == "range":
        start_ms = _time_millis(selection.get("start"))
        end_ms = _time_millis(selection.get("end"))
    elif kind == "start_duration":
        start_ms = _time_millis(selection.get("start"))
        duration_ms = _time_millis(selection.get("duration"))
        if duration_ms <= 0:
            raise MediaProbeError("job selection duration must be positive")
        end_ms = start_ms + duration_ms
    else:
        raise MediaProbeError("job request has an unsupported selection kind")

    if end_ms <= start_ms:
        raise MediaProbeError("job selection end must follow its start")
    rate = probe.frame_rate
    raw_times = [stamp.display_time for stamp in probe.frame_stamps]
    if len(raw_times) != probe.frame_count or any(item is None for item in raw_times):
        if rate is None or rate <= 0:
            raise MediaProbeError("cannot resolve a time selection without frame timestamps or a frame rate")
        frame_times = [Fraction(index, 1) / rate for index in range(probe.frame_count)]
    else:
        valid_times = [item for item in raw_times if item is not None]
        origin = valid_times[0]
        frame_times = [item - origin for item in valid_times]
        if any(right <= left for left, right in zip(frame_times, frame_times[1:])):
            if rate is None or rate <= 0:
                raise MediaProbeError("cannot resolve a time selection on a non-monotonic source timeline")
            frame_times = [Fraction(index, 1) / rate for index in range(probe.frame_count)]

    start_target = Fraction(start_ms, 1000)
    end_target = Fraction(end_ms, 1000)
    start_frame = next((index for index, timestamp in enumerate(frame_times) if timestamp >= start_target), probe.frame_count)
    end_exclusive = next((index for index, timestamp in enumerate(frame_times) if timestamp >= end_target), probe.frame_count)
    if start_frame >= probe.frame_count or end_exclusive <= start_frame:
        raise MediaProbeError("job selection does not overlap the source video")
    return start_frame, max(start_frame, min(probe.frame_count - 1, end_exclusive - 1))


def _outside_clean_spans(
    label: str, start: int, end: int, boundaries: tuple[int, ...]
) -> list[ScanSpan]:
    """Return inclusive clean passthrough spans for ``[start, end]`` split at hard cuts.

    ``boundaries`` is the sorted shot-start/end sequence from ``_scene_bounds``. Each
    returned span lies inside one shot, carries that shot's ``shot_id``, and uses its
    own bounds as context, so context cannot cross a hard cut.
    """
    spans: list[ScanSpan] = []
    cursor = start
    while cursor <= end:
        shot = bisect.bisect_right(boundaries, cursor) - 1
        segment_end = min(end, boundaries[shot + 1] - 1)
        spans.append(ScanSpan(
            span_id=f"selection-clean-{label}-{cursor}-{segment_end}",
            start_frame=cursor,
            end_frame=segment_end,
            kind="clean_passthrough",
            state="detected",
            shot_id=shot,
            confidence=0.0,
            context_start_frame=cursor,
            context_end_frame=segment_end,
        ))
        cursor = segment_end + 1
    return spans


def _selected_result(result: ScanResult, start_frame: int, end_frame: int) -> ScanResult:
    """Limit persisted spans to the requested range, keeping outside frames clean."""
    source = result.manifest
    spans: list[ScanSpan] = []
    for item in source.spans:
        clipped_start = max(start_frame, item.start_frame)
        clipped_end = min(end_frame, item.end_frame)
        if clipped_start > clipped_end:
            continue
        rois = tuple((frame, box) for frame, box in item.rois if clipped_start <= frame <= clipped_end)
        context_start = max(start_frame, item.context_start_frame if item.context_start_frame is not None else item.start_frame)
        context_end = min(end_frame, item.context_end_frame if item.context_end_frame is not None else item.end_frame)
        spans.append(ScanSpan(
            span_id=item.span_id,
            start_frame=clipped_start,
            end_frame=clipped_end,
            kind=item.kind,
            state=item.state,
            shot_id=item.shot_id,
            confidence=item.confidence,
            rois=rois,
            context_start_frame=min(context_start, clipped_start),
            context_end_frame=max(context_end, clipped_end),
            retry_count=item.retry_count,
        ))
    # Outside-selection frames are clean passthrough. Split them at hard cuts, as
    # group_positive_spans does, so no synthetic span crosses a shot barrier and each
    # span carries the shot_id of the frames it covers.
    boundaries = _scene_bounds(source.frame_count, result.hard_cut_frames)
    if start_frame > 0:
        spans.extend(_outside_clean_spans("prefix", 0, start_frame - 1, boundaries))
    if end_frame < source.frame_count - 1:
        spans.extend(_outside_clean_spans("suffix", end_frame + 1, source.frame_count - 1, boundaries))
    selected_manifest = replace(source, spans=tuple(sorted(
        spans, key=lambda span: (span.start_frame, span.end_frame, span.kind, span.span_id)
    )))
    selected_checkpoint = replace(result.checkpoint, manifest=selected_manifest)
    return ScanResult(result.probe, selected_manifest, selected_checkpoint, result.hard_cut_frames)


def _resolved_media(probe: MediaProbe, source_sha256: str) -> ResolvedMedia:
    video = probe.video_stream
    data: dict[str, Any] = {
        "path": probe.path,
        "sha256": source_sha256,
        "width": video.width,
        "height": video.height,
        "start_frame": 0,
        "end_frame": probe.frame_count - 1,
    }
    if probe.frame_rate is not None and probe.frame_rate > 0:
        data["fps_num"] = probe.frame_rate.numerator
        data["fps_den"] = probe.frame_rate.denominator
    if video.time_base is not None and video.time_base > 0:
        data["time_base_num"] = video.time_base.numerator
        data["time_base_den"] = video.time_base.denominator
    return ResolvedMedia.model_validate(data)


def _span_roi(frame: int, box) -> SpanROI:
    x0 = max(0, math.floor(box.x0))
    y0 = max(0, math.floor(box.y0))
    x1 = max(x0 + 1, math.ceil(box.x1))
    y1 = max(y0 + 1, math.ceil(box.y1))
    return SpanROI(frame=frame, x0=x0, y0=y0, x1=x1, y1=y1)


def _job_spans(store: JobStore, job_id: str, result: ScanResult) -> list[SpanRecord]:
    previous = store.get_spans(job_id)
    prior_ids = {
        str(item.metrics["scanner_span_id"]): item.span_id
        for item in previous.spans
        if isinstance(item.metrics.get("scanner_span_id"), str)
    }
    spans: list[SpanRecord] = []
    for item in result.manifest.spans:
        scanner_span_id = item.span_id
        spans.append(SpanRecord(
            span_id=prior_ids.get(scanner_span_id, str(uuid.uuid4())),
            start_frame=item.start_frame,
            end_frame=item.end_frame,
            kind=SpanKind(item.kind),
            state=SpanState.DETECTED,
            shot_id=item.shot_id,
            confidence=item.confidence,
            rois=[_span_roi(frame, box) for frame, box in item.rois],
            context_start_frame=item.context_start_frame,
            context_end_frame=item.context_end_frame,
            retry_count=item.retry_count,
            metrics={"scanner_span_id": scanner_span_id},
        ))
    return spans


def run_scan_stage(
    store: JobStore,
    job_id: str,
    detector: RfdetrDetector,
    *,
    attempt: int = 1,
    journal_path: str | Path,
    checkpoint_interval_frames: int = 32,
    control_interval_frames: int = 8,
    **scan_options: Any,
) -> ScanResult:
    """Run or resume scan work and commit progress/result into ``JobStore``.

    Callers supply an already constructed verified detector. The per-frame journal
    is durable scratch, while this adapter mirrors its latest progress into the job
    stage row and commits the final manifest and spans before marking the stage done.
    """

    reserved = {
        "job_id",
        "journal_path",
        "probe",
        "progress_callback",
        "checkpoint_interval_frames",
        "control_callback",
        "control_interval_frames",
    }
    collision = reserved.intersection(scan_options)
    if collision:
        raise TypeError(f"scan options cannot override stage-owned arguments: {', '.join(sorted(collision))}")
    if not str(journal_path).strip():
        raise ValueError("journal_path must name durable scan state")

    snapshot = store.get_job(job_id)
    source_path = snapshot.request.get("input")
    if not isinstance(source_path, str) or not source_path:
        raise MediaProbeError("job request has no source input path")
    if snapshot.state is JobState.QUEUED:
        snapshot = store.transition_job(job_id, JobState.PROBING)
    elif snapshot.state is JobState.PAUSED:
        snapshot = store.request_resume(job_id).snapshot
    if snapshot.state not in {JobState.PROBING, JobState.SCANNING}:
        raise MediaProbeError(f"scan stage cannot start while job is {snapshot.state.value}")

    stage_started = False
    stage = None
    stage_checkpoint: dict[str, Any] | None = None
    last_progress: dict[str, Any] | None = None
    try:
        probe = probe_media(source_path)
        source_sha256 = sha256_file(probe.path)
        selection_bounds = _selection_bounds(snapshot.request.get("selection"), probe)
        selection_detector = _SelectionBoundDetector(detector, *selection_bounds)
        resolved_media = _resolved_media(probe, source_sha256)
        existing_media = (
            snapshot.resolved_media.model_dump(mode="json")
            if isinstance(snapshot.resolved_media, ResolvedMedia)
            else snapshot.resolved_media
        )
        if existing_media != resolved_media.model_dump(mode="json"):
            snapshot = store.set_resolved_media(job_id, resolved_media)
        if snapshot.state is JobState.PROBING:
            snapshot = store.transition_job(job_id, JobState.SCANNING)
        stage = store.start_stage(job_id, Stage.SCAN, attempt)
        if stage.state is StageRunState.COMPLETED:
            completed_checkpoint = stage.checkpoint or {}
            if (
                completed_checkpoint.get("complete") is not True
                or completed_checkpoint.get("source_sha256") != source_sha256
                or completed_checkpoint.get("journal_path") != str(Path(journal_path).absolute())
            ):
                raise MediaProbeError("completed scan attempt is immutable and does not match this journal/source")
            cached_result = scan_video(
                source_path,
                job_id=job_id,
                detector=selection_detector,  # type: ignore[arg-type]
                journal_path=journal_path,
                probe=probe,
                **scan_options,
            )
            return _selected_result(cached_result, *selection_bounds)
        if stage.state not in {StageRunState.RUNNING, StageRunState.PAUSED}:
            raise MediaProbeError(f"scan stage attempt is {stage.state.value}")
        stage_started = True
        previous_progress = (stage.checkpoint or {}).get("progress", {})
        elapsed_offset = previous_progress.get("elapsed_seconds", 0.0) if isinstance(previous_progress, dict) else 0.0
        if isinstance(elapsed_offset, bool) or not isinstance(elapsed_offset, (int, float)) or elapsed_offset < 0:
            elapsed_offset = 0.0

        def check_control() -> None:
            current = store.get_job(job_id)
            if current.state in {JobState.CANCELLING, JobState.CANCELLED} or current.requested_action == "cancel":
                raise ScanStageCancelled("scan cancelled at a durable checkpoint")
            if current.state is JobState.PAUSED or current.requested_action == "pause":
                if current.state is not JobState.PAUSED:
                    try:
                        store.acknowledge_pause(job_id)
                    except Exception:
                        latest = store.get_job(job_id)
                        if latest.state in {JobState.CANCELLING, JobState.CANCELLED} or latest.requested_action == "cancel":
                            raise ScanStageCancelled("scan cancelled at a durable checkpoint")
                        if latest.state is not JobState.PAUSED:
                            raise
                raise ScanStagePaused("scan paused at a durable checkpoint")

        def checkpoint_progress(progress: dict[str, object]) -> None:
            nonlocal stage_checkpoint, last_progress
            accumulated_progress = dict(progress)
            elapsed = accumulated_progress.get("elapsed_seconds")
            if isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool):
                accumulated_progress["elapsed_seconds"] = round(elapsed_offset + elapsed, 3)
            last_progress = accumulated_progress
            stage_checkpoint = {
                "checkpoint_version": 1,
                "journal_path": str(Path(journal_path).absolute()),
                "source_sha256": source_sha256,
                "progress": accumulated_progress,
            }
            store.checkpoint_stage(job_id, Stage.SCAN, attempt, stage_checkpoint, emit_event=False)
            safe_progress = {key: accumulated_progress[key] for key in _PROGRESS_EVENT_FIELDS if key in accumulated_progress}
            store.append_event(job_id, EventType.SCAN_PROGRESS, safe_progress)
            check_control()

        scanned_result = scan_video(
            source_path,
            job_id=job_id,
            detector=selection_detector,  # type: ignore[arg-type]
            journal_path=journal_path,
            probe=probe,
            progress_callback=checkpoint_progress,
            checkpoint_interval_frames=checkpoint_interval_frames,
            control_callback=check_control,
            control_interval_frames=control_interval_frames,
            **scan_options,
        )
        check_control()
        result = _selected_result(scanned_result, *selection_bounds)
        final_media = _resolved_media(result.probe, result.manifest.source_sha256)
        if final_media.model_dump(mode="json") != resolved_media.model_dump(mode="json"):
            store.set_resolved_media(job_id, final_media)
        store.replace_spans(job_id, _job_spans(store, job_id, result))
        manifest_path = Path(journal_path).absolute().with_suffix(".span_manifest.json")
        save_manifest(manifest_path, result.manifest)
        stage_checkpoint = {
            "checkpoint_version": 1,
            "complete": True,
            "source_sha256": result.manifest.source_sha256,
            "journal_path": str(Path(journal_path).absolute()),
            "manifest_path": str(manifest_path),
            "frame_count": result.manifest.frame_count,
            "span_count": len(result.manifest.spans),
            "coarse_stride": result.checkpoint.coarse_stride,
            "hard_cut_frames": list(result.hard_cut_frames),
            "selection_start_frame": selection_bounds[0],
            "selection_end_frame": selection_bounds[1],
            **({"progress": last_progress} if last_progress is not None else {}),
        }
        store.finish_stage(job_id, Stage.SCAN, attempt, StageRunState.COMPLETED, checkpoint=stage_checkpoint)
        return result
    except ScanStagePaused:
        raise
    except ScanStageCancelled as exc:
        error = {
            "code": "scan_cancelled",
            "message": str(exc),
            "retryable": False,
            "details": {},
        }
        try:
            if stage_started:
                store.finish_stage(
                    job_id,
                    Stage.SCAN,
                    attempt,
                    StageRunState.FAILED,
                    checkpoint=stage_checkpoint,
                    error=error,
                )
            if store.get_job(job_id).state is JobState.CANCELLING:
                store.finish_cancel(job_id)
        except Exception:
            logger.warning("Failed to persist scan cancellation state for job %s", job_id, exc_info=True)
        raise
    except Exception as exc:
        if stage is not None and stage.state is StageRunState.COMPLETED:
            # A replay of an immutable completed attempt must not poison the job.
            raise
        error = {
            "code": "scan_stage_failed",
            "message": str(exc)[:1000],
            "retryable": True,
            "details": {},
        }
        try:
            if stage_started:
                try:
                    store.finish_stage(
                        job_id,
                        Stage.SCAN,
                        attempt,
                        StageRunState.FAILED,
                        checkpoint=stage_checkpoint,
                        error=error,
                    )
                except Exception:
                    logger.warning("Failed to finalize failed scan stage for job %s", job_id, exc_info=True)
            latest_state = store.get_job(job_id).state
            if latest_state is JobState.CANCELLING:
                store.finish_cancel(job_id)
            elif latest_state in {JobState.PROBING, JobState.SCANNING}:
                store.fail_job(job_id, error)
        except Exception:
            logger.warning("Failed to persist scan failure state for job %s", job_id, exc_info=True)
        raise
