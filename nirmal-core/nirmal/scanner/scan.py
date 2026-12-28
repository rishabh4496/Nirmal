"""Continuous coarse-to-fine scanner orchestration over decoded frame indices."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from .detector import RfdetrDetector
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


def iter_pyav_rgb_frames(path: str | Path, video_stream_index: int) -> Iterator[tuple[int, object]]:
    """Yield decoded RGB24 frames in presentation order with continuous indices."""

    try:
        import av
    except ImportError as exc:
        raise MediaProbeError("PyAV is required for continuous scanner frame decoding") from exc
    source = Path(path).resolve(strict=True)
    try:
        with av.open(source) as container:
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
    coarse_stride: int = 5,
    threshold: float = 0.35,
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
) -> ScanResult:
    """Decode continuously, refine local neighborhoods, and persist exact timeline.

    If `journal_path` is supplied, every detector frame commits its detections and
    completion marker together. A restart reuses only rows with matching source
    SHA-256, detector weight identity, and scanner settings.
    """

    if coarse_stride < 1 or not 0.0 <= threshold <= 1.0:
        raise ValueError("coarse_stride or detector threshold is invalid")
    if not 0.0 < hard_cut_threshold <= 1.0:
        raise ValueError("hard_cut_threshold must be in (0, 1]")
    if not respect_hard_cuts:
        raise ValueError("Stage 2 requires hard-cut barriers; respect_hard_cuts=False is unsafe")
    if not detect_hard_cuts and not hard_cut_frames:
        raise ValueError("disable automatic hard-cut detection only when explicit hard_cut_frames are supplied")
    probe = probe_media(path)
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
    try:
        if journal is not None:
            cached = journal.completed_result()
            if cached is not None:
                manifest, checkpoint = cached
                return ScanResult(probe, manifest, checkpoint, checkpoint.hard_cut_frames)

        coarse_indices = coarse_sample_indices(probe.frame_count, coarse_stride)
        coarse_set = set(coarse_indices)
        coarse_detections: list[Detection] = []
        coarse_done = journal.processed_frames("coarse") if journal is not None else frozenset()
        detected_cuts = set(hard_cut_frames)
        previous_thumbnail = None
        seen_frames = 0
        for frame_index, image in iter_pyav_rgb_frames(probe.path, probe.video_stream_index):
            seen_frames = frame_index + 1
            thumbnail = _thumbnail_rgb(image)
            if detect_hard_cuts and _large_global_change(
                previous_thumbnail, thumbnail, hard_cut_threshold
            ):
                detected_cuts.add(frame_index)
            previous_thumbnail = thumbnail
            if frame_index in coarse_set:
                if frame_index in coarse_done:
                    continue
                result = tuple(detector.detect(frame_index, image, threshold=threshold))
                coarse_detections.extend(result)
                if journal is not None:
                    journal.save_frame("coarse", frame_index, result)
        if seen_frames != probe.frame_count:
            raise MediaProbeError(f"decoded frame count changed between probe and scan: {probe.frame_count} -> {seen_frames}")
        if journal is not None:
            coarse_detections = list(journal.detections("coarse"))
        coarse_positive = tuple(sorted({item.frame_index for item in coarse_detections}))

        fine_indices = fine_sample_indices(probe.frame_count, coarse_stride, coarse_positive)
        fine_set = set(fine_indices) - coarse_set
        fine_done = journal.processed_frames("fine") if journal is not None else frozenset()
        refined_detections: list[Detection] = []
        if fine_set:
            seen_frames = 0
            for frame_index, image in iter_pyav_rgb_frames(probe.path, probe.video_stream_index):
                seen_frames = frame_index + 1
                if frame_index in fine_set and frame_index not in fine_done:
                    result = tuple(detector.detect(frame_index, image, threshold=threshold))
                    refined_detections.extend(result)
                    if journal is not None:
                        journal.save_frame("fine", frame_index, result)
            if seen_frames != probe.frame_count:
                raise MediaProbeError(f"decoded frame count changed between scan passes: {probe.frame_count} -> {seen_frames}")
        if journal is not None:
            refined_detections = list(journal.detections("fine"))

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
        return ScanResult(probe, manifest, checkpoint, tuple(sorted(detected_cuts)))
    finally:
        if journal is not None:
            journal.close()
