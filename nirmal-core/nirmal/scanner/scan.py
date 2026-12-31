"""Continuous coarse-to-fine scanner orchestration over decoded frame indices."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
import time

from .detector import RfdetrDetector
from .frequency import Sensitivity
from .grouping import coarse_sample_indices, fine_sample_indices, group_positive_spans
from .journal import ScanJournal
from .manifest import ScanCheckpoint, SpanManifest, sha256_file
from .probe import MediaProbeError, probe_media
from .types import Detection, ManualROI, MediaProbe


@dataclass(frozen=True, slots=True)
class ScanResult:
    probe: MediaProbe
    manifest: SpanManifest
    checkpoint: ScanCheckpoint
    hard_cut_frames: tuple[int, ...]


def iter_pyav_rgb_frames(
    path: str | Path,
    video_stream_index: int,
    *,
    require_cuda_decode: bool = False,
) -> Iterator[tuple[int, object]]:
    """Yield decoded RGB24 frames in presentation order with continuous indices.

    Turbo requests NVDEC explicitly and disables PyAV's software fallback. The
    decoded frame is copied to host RGB for the detector API, but the video
    codec work itself stays on the GPU.
    """

    try:
        import av
    except ImportError as exc:
        raise MediaProbeError("PyAV is required for continuous scanner frame decoding") from exc
    source = Path(path).resolve(strict=True)
    try:
        if require_cuda_decode:
            try:
                hwaccel = av.codec.hwaccel.HWAccel(
                    device_type="cuda",
                    allow_software_fallback=False,
                )
            except Exception as exc:
                raise MediaProbeError(
                    f"CUDA video decode setup failed ({type(exc).__name__}); software fallback is disabled"
                ) from exc
            try:
                opened = av.open(source, mode="r", hwaccel=hwaccel)
            except Exception as exc:
                raise MediaProbeError(
                    f"CUDA video decode failed for {source}; software fallback is disabled"
                ) from exc
        else:
            opened = av.open(source)
        with opened as container:
            stream = next((item for item in container.streams if item.index == video_stream_index), None)
            if stream is None or stream.type != "video":
                raise MediaProbeError(f"PyAV could not reopen video stream {video_stream_index}")
            for frame_index, frame in enumerate(container.decode(streams=stream.index)):
                yield frame_index, frame.to_ndarray(format="rgb24")
    except MediaProbeError:
        raise
    except Exception as exc:
        raise MediaProbeError(f"PyAV video frame decode failed ({type(exc).__name__})") from exc


def _compress_indices(indices: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
    if not indices:
        return ()
    ranges: list[tuple[int, int]] = []
    start = previous = indices[0]
    for frame_index in indices[1:]:
        if frame_index == previous + 1:
            previous = frame_index
        else:
            ranges.append((start, previous))
            start = previous = frame_index
    ranges.append((start, previous))
    return tuple(ranges)


def _thumbnail_rgb(image):
    height, width = image.shape[:2]
    return image[::max(1, height // 36), ::max(1, width // 64), :].astype("int16", copy=False)


def _large_global_change(previous, current, threshold: float) -> bool:
    import numpy as np

    if previous is None:
        return False
    if previous.shape != current.shape:
        return True
    difference = abs(current.astype("int16", copy=False) - previous).mean(dtype="float64") / 255.0
    return float(difference) >= threshold


def _detector_identity(detector: RfdetrDetector) -> str:
    artifact = getattr(detector, "artifact", None)
    digest = getattr(artifact, "weights_sha256", None)
    if isinstance(digest, str) and digest:
        return f"{type(detector).__module__}.{type(detector).__qualname__}:{digest}"
    return f"{type(detector).__module__}.{type(detector).__qualname__}"


def _manual_detections(
    manual_rois: tuple[ManualROI, ...], *, frame_count: int, width: int, height: int
) -> tuple[Detection, ...]:
    detections: list[Detection] = []
    for manual in manual_rois:
        if not manual.enabled:
            continue
        if manual.end_frame >= frame_count:
            raise ValueError("manual ROI extends beyond the source frame count")
        try:
            box = manual.box.clamped(width, height)
        except ValueError as exc:
            raise ValueError("manual ROI does not intersect the source frame") from exc
        detections.extend(
            Detection(frame, manual.forced_kind, 1.0, box)
            for frame in range(manual.start_frame, manual.end_frame + 1)
        )
    return tuple(detections)


def scan_video(
    path: str | Path,
    *,
    job_id: str,
    detector: RfdetrDetector,
    coarse_stride: int = 1,
    threshold: float = 0.35,
    prior_demosaic_sensitivity: Sensitivity = "normal",
    require_cuda_decode: bool = False,
    gap_bridge_frames: int = 18,
    context_padding_frames: int = 12,
    hard_cut_frames: tuple[int, ...] = (),
    detect_hard_cuts: bool = True,
    hard_cut_threshold: float = 0.55,
    respect_hard_cuts: bool = True,
    minimum_area_percent: float = 2.0,
    roi_ema_alpha: float = 0.55,
    manual_rois: tuple[ManualROI, ...] = (),
    revision: int = 1,
    journal_path: str | Path | None = None,
    probe: MediaProbe | None = None,
    progress_callback: Callable[[dict[str, object]], None] | None = None,
    checkpoint_interval_frames: int = 32,
    control_callback: Callable[[], None] | None = None,
    control_interval_frames: int = 8,
) -> ScanResult:
    """Decode continuously, refine local neighborhoods, and persist exact timeline.

    If `journal_path` is supplied, every detector frame commits its detections and
    completion marker together. A restart reuses only rows with matching source
    SHA-256, detector weight identity, and scanner settings.
    """

    if coarse_stride < 1 or not 0.0 <= threshold <= 1.0:
        raise ValueError("coarse_stride or detector threshold is invalid")
    if prior_demosaic_sensitivity not in {"normal", "high"}:
        raise ValueError("prior_demosaic_sensitivity must be normal or high")
    if checkpoint_interval_frames < 1:
        raise ValueError("checkpoint_interval_frames must be positive")
    if control_interval_frames < 1:
        raise ValueError("control_interval_frames must be positive")
    if not 0.0 < hard_cut_threshold <= 1.0:
        raise ValueError("hard_cut_threshold must be in (0, 1]")
    if not respect_hard_cuts:
        raise ValueError("Stage 2 requires hard-cut barriers; respect_hard_cuts=False is unsafe")
    if not detect_hard_cuts and not hard_cut_frames:
        raise ValueError("disable automatic hard-cut detection only when explicit hard_cut_frames are supplied")
    if probe is None:
        probe = probe_media(path)
    else:
        requested_path = Path(path).resolve(strict=True)
        if requested_path != Path(probe.path).resolve(strict=True):
            raise MediaProbeError("supplied media probe belongs to a different source path")
    if not probe.frame_count:
        raise MediaProbeError("scanner cannot process a zero-frame video")
    video = probe.video_stream
    if video.width is None or video.height is None:
        raise MediaProbeError("source width/height are required for ROI clipping")

    source_sha256 = sha256_file(probe.path)
    identity = {
        "source_path": probe.path,
        "detector": _detector_identity(detector),
        "coarse_stride": coarse_stride,
        "threshold": threshold,
        "prior_demosaic_sensitivity": prior_demosaic_sensitivity,
        "decode_backend": "cuda" if require_cuda_decode else "software",
        "gap_bridge_frames": gap_bridge_frames,
        "context_padding_frames": context_padding_frames,
        "hard_cut_frames": list(hard_cut_frames),
        "detect_hard_cuts": detect_hard_cuts,
        "respect_hard_cuts": respect_hard_cuts,
        "hard_cut_threshold": hard_cut_threshold,
        "minimum_area_percent": minimum_area_percent,
        "roi_ema_alpha": roi_ema_alpha,
        "manual_rois": [
            {
                "start_frame": item.start_frame,
                "end_frame": item.end_frame,
                "forced_kind": item.forced_kind,
                "box": [item.box.x0, item.box.y0, item.box.x1, item.box.y1],
                "enabled": item.enabled,
            }
            for item in manual_rois
        ],
        "revision": revision,
    }
    journal = (
        ScanJournal(journal_path, job_id=job_id, source_sha256=source_sha256, identity=identity)
        if journal_path is not None
        else None
    )
    scan_started_at = time.monotonic()
    phase_started_at: dict[str, float] = {}
    phase_start_processed: dict[str, int] = {}
    detector_seconds_by_phase: dict[str, float] = {"coarse": 0.0, "fine": 0.0}
    detector_calls_by_phase: dict[str, int] = {"coarse": 0, "fine": 0}

    def detect_sample(phase: str, frame_index: int, image) -> tuple[Detection, ...]:
        started_at = time.perf_counter()
        try:
            return tuple(detector.detect(
                frame_index,
                image,
                threshold=threshold,
                prior_demosaic_sensitivity=prior_demosaic_sensitivity,
            ))
        finally:
            detector_seconds_by_phase[phase] += max(0.0, time.perf_counter() - started_at)
            detector_calls_by_phase[phase] += 1

    def report_progress(
        phase: str,
        processed: int,
        total: int,
        last_frame: int | None,
        *,
        decoded_frame: int | None = None,
        positive_count: int | None = None,
        skipped_frame_count: int | None = None,
        force: bool = False,
    ) -> None:
        if progress_callback is None or (not force and processed % checkpoint_interval_frames != 0):
            return
        now = time.monotonic()
        phase_started_at.setdefault(phase, now)
        phase_start_processed.setdefault(phase, processed)
        phase_elapsed = max(0.0, now - phase_started_at[phase])
        elapsed = max(0.0, now - scan_started_at)
        if total <= 0:
            progress_callback({
                "phase": phase,
                "progress_scope": "stage" if phase == "complete" else "phase",
                "processed_samples": None,
                "total_samples": None,
                "progress_percent": None,
                "elapsed_seconds": round(elapsed, 3),
                "samples_per_second": None,
                "phase_eta_seconds": None,
                "last_processed_frame": None,
                "decoded_frame": decoded_frame,
                "total_frames": probe.frame_count,
                "detector_fps": None,
                "positive_count": positive_count,
                "skipped_frame_count": skipped_frame_count,
                "source_sha256": source_sha256,
                "detector_identity": identity["detector"],
                "journal_path": str(Path(journal_path).absolute()) if journal_path is not None else None,
            })
            return
        is_complete = phase == "complete"
        completed_this_run = max(0, processed - phase_start_processed[phase])
        remaining = max(0, total - processed)
        samples_per_second = (
            completed_this_run / phase_elapsed
            if not is_complete and completed_this_run > 0 and phase_elapsed > 0.0
            else None
        )
        rounded_rate = round(samples_per_second, 3) if samples_per_second is not None else None
        detector_seconds = detector_seconds_by_phase.get(phase, 0.0)
        detector_calls = detector_calls_by_phase.get(phase, 0)
        detector_fps = (
            round(detector_calls / detector_seconds, 3)
            if not is_complete and detector_calls > 0 and detector_seconds > 0.0
            else None
        )
        phase_eta_seconds = (
            0.0 if remaining == 0 else remaining / samples_per_second
            if samples_per_second is not None and samples_per_second > 0.0
            else None
        )
        progress_percent = round(min(100.0, max(0.0, processed * 100.0 / total)), 2)
        progress_callback({
            "phase": phase,
            "progress_scope": "stage" if is_complete else "phase",
            "processed_samples": processed,
            "total_samples": total,
            "progress_percent": progress_percent,
            "elapsed_seconds": round(elapsed, 3),
            "samples_per_second": rounded_rate,
            "phase_eta_seconds": round(phase_eta_seconds, 1) if phase_eta_seconds is not None else None,
            "last_processed_frame": last_frame,
            "decoded_frame": decoded_frame,
            "total_frames": probe.frame_count,
            "detector_fps": detector_fps,
            "positive_count": positive_count,
            "skipped_frame_count": skipped_frame_count,
            "source_sha256": source_sha256,
            "detector_identity": identity["detector"],
            "journal_path": str(Path(journal_path).absolute()) if journal_path is not None else None,
        })

    try:
        if journal is not None:
            cached = journal.completed_result()
            if cached is not None:
                manifest, checkpoint = cached
                cached_positives = {
                    *(item.frame_index for item in journal.detections("coarse")),
                    *(item.frame_index for item in journal.detections("fine")),
                }
                report_progress(
                    "complete",
                    probe.frame_count,
                    probe.frame_count,
                    probe.frame_count - 1,
                    decoded_frame=probe.frame_count - 1,
                    positive_count=len(cached_positives),
                    skipped_frame_count=sum(
                        item.end_frame - item.start_frame + 1
                        for item in manifest.spans
                        if item.kind == "clean_passthrough"
                    ),
                    force=True,
                )
                return ScanResult(probe, manifest, checkpoint, checkpoint.hard_cut_frames)

        coarse_indices = coarse_sample_indices(probe.frame_count, coarse_stride)
        coarse_set = set(coarse_indices)
        coarse_detections: list[Detection] = list(journal.detections("coarse")) if journal is not None else []
        coarse_positive_frames: set[int] = {item.frame_index for item in coarse_detections}
        coarse_done = journal.processed_frames("coarse") if journal is not None else frozenset()
        coarse_done_in_set = coarse_done.intersection(coarse_set)
        coarse_processed = len(coarse_done_in_set)
        last_coarse_frame: int | None = max(coarse_done_in_set) if coarse_done_in_set else None
        last_decoded_frame: int | None = None
        report_progress(
            "coarse",
            coarse_processed,
            len(coarse_indices),
            last_coarse_frame,
            decoded_frame=last_decoded_frame,
            positive_count=len(coarse_positive_frames),
            force=True,
        )
        detected_cuts = set(hard_cut_frames)
        previous_thumbnail = None
        seen_frames = 0
        for frame_index, image in iter_pyav_rgb_frames(
            probe.path,
            probe.video_stream_index,
            require_cuda_decode=require_cuda_decode,
        ):
            seen_frames = frame_index + 1
            last_decoded_frame = frame_index
            if control_callback is not None and frame_index % control_interval_frames == 0:
                control_callback()
            thumbnail = _thumbnail_rgb(image)
            if detect_hard_cuts and _large_global_change(
                previous_thumbnail, thumbnail, hard_cut_threshold
            ):
                detected_cuts.add(frame_index)
            previous_thumbnail = thumbnail
            if frame_index in coarse_set:
                if frame_index in coarse_done:
                    continue
                result = detect_sample("coarse", frame_index, image)
                coarse_detections.extend(result)
                if result:
                    coarse_positive_frames.add(frame_index)
                if journal is not None:
                    journal.save_frame("coarse", frame_index, result)
                coarse_processed += 1
                last_coarse_frame = frame_index
                report_progress(
                    "coarse",
                    coarse_processed,
                    len(coarse_indices),
                    last_coarse_frame,
                    decoded_frame=last_decoded_frame,
                    positive_count=len(coarse_positive_frames),
                )
        if seen_frames != probe.frame_count:
            raise MediaProbeError(f"decoded frame count changed between probe and scan: {probe.frame_count} -> {seen_frames}")
        if journal is not None:
            coarse_detections = list(journal.detections("coarse"))
            coarse_positive_frames = {item.frame_index for item in coarse_detections}
        report_progress(
            "coarse",
            len(coarse_indices),
            len(coarse_indices),
            last_coarse_frame,
            decoded_frame=last_decoded_frame,
            positive_count=len(coarse_positive_frames),
            force=True,
        )
        coarse_positive = tuple(sorted(coarse_positive_frames))

        fine_indices = fine_sample_indices(probe.frame_count, coarse_stride, coarse_positive)
        fine_set = set(fine_indices) - coarse_set
        fine_done = journal.processed_frames("fine") if journal is not None else frozenset()
        fine_done_in_set = fine_done.intersection(fine_set)
        fine_processed = len(fine_done_in_set)
        last_fine_frame: int | None = max(fine_done_in_set) if fine_done_in_set else None
        refined_detections: list[Detection] = list(journal.detections("fine")) if journal is not None else []
        positive_frames: set[int] = coarse_positive_frames | {item.frame_index for item in refined_detections}
        if fine_set:
            report_progress(
                "fine",
                fine_processed,
                len(fine_set),
                last_fine_frame,
                decoded_frame=last_decoded_frame,
                positive_count=len(positive_frames),
                force=True,
            )
            seen_frames = 0
            for frame_index, image in iter_pyav_rgb_frames(
                probe.path,
                probe.video_stream_index,
                require_cuda_decode=require_cuda_decode,
            ):
                seen_frames = frame_index + 1
                last_decoded_frame = frame_index
                if control_callback is not None and frame_index % control_interval_frames == 0:
                    control_callback()
                if frame_index in fine_set and frame_index not in fine_done:
                    result = detect_sample("fine", frame_index, image)
                    refined_detections.extend(result)
                    if result:
                        positive_frames.add(frame_index)
                    if journal is not None:
                        journal.save_frame("fine", frame_index, result)
                    fine_processed += 1
                    last_fine_frame = frame_index
                    report_progress(
                        "fine",
                        fine_processed,
                        len(fine_set),
                        last_fine_frame,
                        decoded_frame=last_decoded_frame,
                        positive_count=len(positive_frames),
                    )
            if seen_frames != probe.frame_count:
                raise MediaProbeError(f"decoded frame count changed between scan passes: {probe.frame_count} -> {seen_frames}")
            report_progress(
                "fine",
                len(fine_set),
                len(fine_set),
                last_fine_frame,
                decoded_frame=last_decoded_frame,
                positive_count=len(positive_frames),
                force=True,
            )
        if journal is not None:
            refined_detections = list(journal.detections("fine"))
            positive_frames = coarse_positive_frames | {item.frame_index for item in refined_detections}

        all_detections = (*coarse_detections, *refined_detections, *_manual_detections(
            manual_rois, frame_count=probe.frame_count, width=video.width, height=video.height
        ))
        spans = group_positive_spans(
            all_detections,
            frame_count=probe.frame_count,
            frame_width=video.width,
            frame_height=video.height,
            gap_bridge_frames=gap_bridge_frames,
            context_padding_frames=context_padding_frames,
            hard_cut_frames=tuple(sorted(detected_cuts)),
            minimum_area_percent=minimum_area_percent,
            roi_ema_alpha=roi_ema_alpha,
        )
        if sha256_file(probe.path) != source_sha256:
            raise MediaProbeError("source SHA-256 changed during scanning; refusing to commit this scan result")
        manifest = SpanManifest.from_probe(
            job_id=job_id,
            probe=probe,
            source_sha256=source_sha256,
            revision=revision,
            spans=spans,
        )
        checkpoint = ScanCheckpoint.create(
            manifest,
            coarse_stride=coarse_stride,
            coarse_completed_through=probe.frame_count - 1,
            positive_coarse_frames=coarse_positive,
            refined_ranges=_compress_indices(tuple(sorted(fine_set))),
            hard_cut_frames=tuple(sorted(detected_cuts)),
        )
        if journal is not None:
            journal.save_result(manifest, checkpoint)
        report_progress(
            "complete",
            probe.frame_count,
            probe.frame_count,
            probe.frame_count - 1,
            decoded_frame=last_decoded_frame,
            positive_count=len(positive_frames),
            skipped_frame_count=sum(
                item.end_frame - item.start_frame + 1
                for item in manifest.spans
                if item.kind == "clean_passthrough"
            ),
            force=True,
        )
        return ScanResult(probe, manifest, checkpoint, tuple(sorted(detected_cuts)))
    finally:
        if journal is not None:
            journal.close()
