"""Continuous coarse-to-fine scanner orchestration over decoded frame indices."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
import time
from typing import Any

from .detector import RfdetrDetector
from .artifact_sampler import (
    allowed_span_kinds_for_artifacts,
    filter_detections_by_artifact_selection,
    selection_needs_exact_subtype_filtering,
)
from .frequency import Sensitivity, get_sensitivity_calibration, normalize_sensitivity
from .grouping import (
    CoverageMode,
    apply_span_toggles,
    build_full_frame_spans,
    coarse_sample_indices,
    fine_sample_indices,
    group_positive_spans,
    manual_brush_strokes_to_spans,
    validate_coverage_mode,
)
from .journal import ScanJournal
from .manifest import ScanCheckpoint, SpanManifest, sha256_file
from .probe import MediaProbeError, probe_media
from .types import Detection, ManualROI, MediaProbe, PositiveSpanKind


@dataclass(frozen=True, slots=True)
class ScanResult:
    probe: MediaProbe
    manifest: SpanManifest
    checkpoint: ScanCheckpoint
    hard_cut_frames: tuple[int, ...]
    filtered_detection_count: int = 0


def _frame_index_from_pts(frame: Any, stream: Any, rate: Fraction) -> int | None:
    pts = getattr(frame, "pts", None)
    time_base = getattr(stream, "time_base", None)
    start_pts = getattr(stream, "start_time", None)
    if pts is None or time_base is None or start_pts is None:
        return None
    position = Fraction(int(pts) - int(start_pts)) * Fraction(time_base) * rate
    frame_index = round(position)
    return frame_index if abs(position - frame_index) <= Fraction(1, 8) else None


def _iter_selected_pyav_rgb_frames(
    source: Path,
    video_stream_index: int,
    selected_indices: set[int] | frozenset[int],
    *,
    expected_frame_count: int | None,
    seek_gap_frames: int = 120,
) -> Iterator[tuple[int, object | None]]:
    """Convert only selected frames and seek over large CFR gaps when indexed."""
    import av

    try:
        with av.open(source) as container:
            stream = next((item for item in container.streams if item.index == video_stream_index), None)
            if stream is None or stream.type != "video":
                raise MediaProbeError(f"PyAV could not reopen video stream {video_stream_index}")
            targets = sorted(index for index in selected_indices if index >= 0)
            raw_rate = stream.average_rate or stream.guessed_rate
            raw_base_rate = getattr(stream, "base_rate", None)
            rate = (
                Fraction(int(raw_rate.numerator), int(raw_rate.denominator))
                if raw_rate is not None and raw_rate.numerator > 0 and raw_rate.denominator > 0
                else None
            )
            base_rate = (
                Fraction(int(raw_base_rate.numerator), int(raw_base_rate.denominator))
                if raw_base_rate is not None and raw_base_rate.numerator > 0 and raw_base_rate.denominator > 0
                else rate
            )
            can_seek_by_index = (
                expected_frame_count is not None
                and rate is not None
                and base_rate == rate
                and stream.start_time is not None
                and stream.time_base is not None
            )
            decoder = iter(container.decode(streams=stream.index))
            next_index = 0
            for target in targets:
                if can_seek_by_index and target - next_index >= seek_gap_frames:
                    offset = int(stream.start_time) + round(
                        Fraction(target, 1) / rate / Fraction(stream.time_base)
                    )
                    found: Any | None = None
                    seek_decoder: Any | None = None
                    last_index: int | None = None
                    seek_safe = True
                    try:
                        container.seek(offset, stream=stream, backward=True, any_frame=False)
                        seek_decoder = iter(container.decode(streams=stream.index))
                        while True:
                            candidate = next(seek_decoder)
                            candidate_index = _frame_index_from_pts(candidate, stream, rate)
                            if (
                                candidate_index is None
                                or (last_index is not None and candidate_index != last_index + 1)
                                or candidate_index > target
                            ):
                                seek_safe = False
                                break
                            last_index = candidate_index
                            if candidate_index == target:
                                found = candidate
                                break
                    except (StopIteration, av.error.FFmpegError, OSError, ValueError):
                        seek_safe = False
                    if seek_safe and found is not None and seek_decoder is not None:
                        for skipped_index in range(next_index, target):
                            yield skipped_index, None
                        yield target, found.to_ndarray(format="rgb24")
                        next_index = target + 1
                        decoder = seek_decoder
                        continue

                    # The seek was unindexed or overshot. Re-open from frame zero,
                    # discard already-accounted frames, and retain exact indices.
                    container.seek(0, stream=stream, backward=True, any_frame=False)
                    decoder = iter(container.decode(streams=stream.index))
                    for _ in range(next_index):
                        try:
                            next(decoder)
                        except StopIteration as exc:
                            raise MediaProbeError("PyAV ended during safe fine-pass seek fallback") from exc

                while next_index < target:
                    try:
                        next(decoder)
                    except StopIteration as exc:
                        raise MediaProbeError(f"PyAV ended before fine-pass sample frame {target}") from exc
                    yield next_index, None
                    next_index += 1
                try:
                    frame = next(decoder)
                except StopIteration as exc:
                    raise MediaProbeError(f"PyAV ended before fine-pass sample frame {target}") from exc
                yield target, frame.to_ndarray(format="rgb24")
                next_index = target + 1

            if expected_frame_count is not None:
                for skipped_index in range(next_index, expected_frame_count):
                    yield skipped_index, None
            else:
                for frame_index, _frame in enumerate(decoder, start=next_index):
                    yield frame_index, None
    except MediaProbeError:
        raise
    except Exception as exc:
        raise MediaProbeError(f"PyAV selected-frame decode failed ({type(exc).__name__})") from exc


def iter_pyav_rgb_frames(
    path: str | Path,
    video_stream_index: int,
    *,
    require_cuda_decode: bool = False,
    cuda_device_index: int | None = None,
    rgb_frame_indices: set[int] | frozenset[int] | None = None,
    expected_frame_count: int | None = None,
) -> Iterator[tuple[int, object | None]]:
    """Yield decoded RGB24 frames in presentation order with continuous indices.

    Turbo uses PyNvVideoCodec NVDEC surfaces and exposes them as zero-copy CUDA
    tensors. It never falls back to a host decoder or host RGB frames. The
    ordinary scanner keeps the PyAV RGB24 path for portability.
    """

    source = Path(path).resolve(strict=True)
    if require_cuda_decode:
        try:
            import PyNvVideoCodec as nvc
            import torch
        except ImportError as exc:
            raise MediaProbeError(
                "Turbo GPU decode requires PyNvVideoCodec and CUDA-enabled PyTorch"
            ) from exc
        if not torch.cuda.is_available():
            raise MediaProbeError("Turbo GPU decode was requested but CUDA is unavailable")
        selected_gpu = torch.cuda.current_device() if cuda_device_index is None else cuda_device_index
        if type(selected_gpu) is not int or not 0 <= selected_gpu < torch.cuda.device_count():
            raise MediaProbeError("Turbo GPU decode was given an unavailable CUDA device index")
        cuda_device = torch.device("cuda", selected_gpu)

        # PyNvVideoCodec's simple path selects the first video stream. Refuse a
        # different stream index instead of silently scanning the wrong video.
        try:
            import av

            with av.open(source) as container:
                video_indices = [item.index for item in container.streams if item.type == "video"]
        except Exception as exc:
            raise MediaProbeError(
                f"video stream selection check failed ({type(exc).__name__})"
            ) from exc
        if not video_indices or video_stream_index != video_indices[0]:
            raise MediaProbeError(
                "Turbo GPU decode currently requires the first video stream; refusing an ambiguous stream selection"
            )

        decoder = None
        try:
            stream = torch.cuda.current_stream(device=cuda_device)
            decoder = nvc.CreateSimpleDecoder(
                str(source),
                gpuid=selected_gpu,
                cudaContext=0,
                cudaStream=stream.cuda_stream,
                useDeviceMemory=True,
                needScannedStreamMetadata=True,
                outputColorType=nvc.OutputColorType.RGB,
            )
            frame_index = 0
            while batch := decoder.get_batch_frames(1):
                decoded = batch[0]
                if rgb_frame_indices is not None and frame_index not in rgb_frame_indices:
                    yield frame_index, None
                    frame_index += 1
                    continue
                device_views = decoded.cuda()
                if not device_views:
                    raise MediaProbeError("PyNvVideoCodec returned no CUDA RGB surface")
                view = device_views[0]
                image = torch.as_tensor(view, device=cuda_device)
                if (
                    image.device.type != "cuda"
                    or image.dtype != torch.uint8
                    or image.ndim != 3
                    or image.shape[-1] != 3
                ):
                    raise MediaProbeError("PyNvVideoCodec returned an unsupported CUDA RGB surface")
                interface = getattr(view, "__cuda_array_interface__", None)
                if interface is None or int(interface["data"][0]) != image.data_ptr():
                    raise MediaProbeError("PyNvVideoCodec CUDA RGB surface did not alias zero-copy into PyTorch")
                yield frame_index, image
                frame_index += 1
            stream.synchronize()
        except MediaProbeError:
            raise
        except Exception as exc:
            raise MediaProbeError(
                f"PyNvVideoCodec CUDA video decode failed for {source} ({type(exc).__name__})"
            ) from exc
        finally:
            if decoder is not None:
                del decoder
            torch.cuda.synchronize(device=cuda_device)
        return

    try:
        import av
    except ImportError as exc:
        raise MediaProbeError("PyAV is required for continuous scanner frame decoding") from exc
    if rgb_frame_indices is not None:
        yield from _iter_selected_pyav_rgb_frames(
            source,
            video_stream_index,
            rgb_frame_indices,
            expected_frame_count=expected_frame_count,
        )
        return
    try:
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
    if getattr(getattr(image, "device", None), "type", None) == "cuda":
        import torch

        return image[::max(1, height // 36), ::max(1, width // 64), :].to(dtype=torch.int16)
    return image[::max(1, height // 36), ::max(1, width // 64), :].astype("int16", copy=False)


def _large_global_change(previous, current, threshold: float, *, defer_cuda_sync: bool = False):
    if previous is None:
        return False
    if previous.shape != current.shape:
        if defer_cuda_sync and getattr(getattr(current, "device", None), "type", None) == "cuda":
            import torch

            return torch.ones((), dtype=torch.bool, device=current.device)
        return True
    if getattr(getattr(current, "device", None), "type", None) == "cuda":
        import torch

        difference = (current.to(torch.int16) - previous).abs().to(torch.float32).mean() / 255.0
        changed = difference >= threshold
        return changed if defer_cuda_sync else bool(changed.item())
    import numpy as np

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
    selected_artifact_types: Sequence[str] | None = None,
    require_cuda_decode: bool = False,
    cuda_device_index: int | None = None,
    gap_bridge_frames: int = 18,
    context_padding_frames: int = 12,
    hard_cut_frames: tuple[int, ...] = (),
    detect_hard_cuts: bool = True,
    hard_cut_threshold: float = 0.55,
    respect_hard_cuts: bool = True,
    minimum_area_percent: float = 2.0,
    roi_ema_alpha: float = 0.55,
    manual_rois: tuple[ManualROI, ...] = (),
    coverage_mode: CoverageMode = "auto_spans",
    manual_brush_strokes: Sequence[Mapping[str, Any]] = (),
    span_include_ids: Sequence[str] | None = None,
    span_exclude_ids: Sequence[str] | None = None,
    full_frame_start: int | None = None,
    full_frame_end: int | None = None,
    full_frame_kind: PositiveSpanKind = "mosaic_ltx",
    brush_frames: Mapping[int, Any] | Callable[[int], Any | None] | None = None,
    revision: int = 1,
    journal_path: str | Path | None = None,
    probe: MediaProbe | None = None,
    progress_callback: Callable[[dict[str, object]], None] | None = None,
    checkpoint_interval_frames: int = 32,
    control_callback: Callable[[], None] | None = None,
    control_interval_frames: int = 8,
) -> ScanResult:
    """Decode continuously, refine local neighborhoods, and persist exact timeline.

    Supports all three explicit coverage modes:
    - ``"auto_spans"``: Stage-1 detection + hysteresis smoothing + span toggles.
    - ``"manual_brush"``: converts ``ManualBrushStroke`` payloads with optional
      ``bbox_track`` or ``optical_flow`` propagation across frame ranges.
    - ``"full_frame"``: emits full-frame ``[0, 0, width, height]`` restoration
      spans across ``[full_frame_start, full_frame_end]`` bypassing ROI skip.
    """

    validated_mode = validate_coverage_mode(coverage_mode)
    canonical_sensitivity = normalize_sensitivity(prior_demosaic_sensitivity)
    sensitivity_cal = get_sensitivity_calibration(canonical_sensitivity)
    if coarse_stride < 1 or not 0.0 <= threshold <= 1.0:
        raise ValueError("coarse_stride or detector threshold is invalid")
    allowed_span_kinds = allowed_span_kinds_for_artifacts(selected_artifact_types)
    exact_subtype_filtering = selection_needs_exact_subtype_filtering(selected_artifact_types)
    normalized_artifact_selection = (
        None
        if selected_artifact_types is None
        else sorted(set(selected_artifact_types))
    )
    skip_prior_demosaic_check = (
        selected_artifact_types is not None
        and "prior_demosaic_smear" not in selected_artifact_types
    )
    detect_general_smudge_patches = (
        selected_artifact_types is not None
        and "prior_demosaic_smear" in selected_artifact_types
    )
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
    if validated_mode == "full_frame":
        resolved_start = 0 if full_frame_start is None else full_frame_start
        resolved_end = probe.frame_count - 1 if full_frame_end is None else full_frame_end
        spans = build_full_frame_spans(
            frame_count=probe.frame_count,
            frame_width=video.width,
            frame_height=video.height,
            start_frame=resolved_start,
            end_frame=resolved_end,
            kind=full_frame_kind,
            hard_cut_frames=tuple(sorted(set(hard_cut_frames))),
            context_padding_frames=context_padding_frames,
        )
        manifest = SpanManifest.from_probe(
            job_id=job_id,
            probe=probe,
            source_sha256=source_sha256,
            revision=revision,
            spans=spans,
        )
        checkpoint = ScanCheckpoint.create(
            manifest,
            coarse_stride=1,
            coarse_completed_through=probe.frame_count - 1,
            positive_coarse_frames=(),
            refined_ranges=(),
            hard_cut_frames=tuple(sorted(set(hard_cut_frames))),
        )
        if progress_callback is not None:
            progress_callback({
                "phase": "complete",
                "progress_scope": "stage",
                "processed_samples": probe.frame_count,
                "total_samples": probe.frame_count,
                "progress_percent": 100.0,
                "elapsed_seconds": 0.0,
                "samples_per_second": None,
                "phase_eta_seconds": 0.0,
                "last_processed_frame": probe.frame_count - 1,
                "decoded_frame": probe.frame_count - 1,
                "total_frames": probe.frame_count,
                "detector_fps": None,
                "positive_count": resolved_end - resolved_start + 1,
                "skipped_frame_count": sum(
                    item.end_frame - item.start_frame + 1
                    for item in spans
                    if item.kind == "clean_passthrough"
                ),
                "source_sha256": source_sha256,
                "detector_identity": "coverage:full_frame",
                "journal_path": None,
            })
        return ScanResult(
            probe,
            manifest,
            checkpoint,
            tuple(sorted(set(hard_cut_frames))),
            0,
        )

    if validated_mode == "manual_brush":
        needs_frames = any(
            str(stroke.get("propagate_mode", "none")) == "optical_flow"
            for stroke in manual_brush_strokes
        )
        resolved_brush_frames: Mapping[int, Any] | Callable[[int], Any | None] | None = brush_frames
        if needs_frames and resolved_brush_frames is None:
            needed_indices: set[int] = set()
            for stroke in manual_brush_strokes:
                if str(stroke.get("propagate_mode", "none")) != "optical_flow":
                    continue
                fi = int(stroke.get("frame_index", 0))
                sf = int(stroke.get("start_frame") if stroke.get("start_frame") is not None else fi)
                ef = int(stroke.get("end_frame") if stroke.get("end_frame") is not None else fi)
                needed_indices.update(range(max(0, sf), min(probe.frame_count, ef + 1)))
            if needed_indices:
                decoded_map: dict[int, Any] = {}
                for fi, frame_img in iter_pyav_rgb_frames(
                    probe.path,
                    probe.video_stream_index,
                    require_cuda_decode=require_cuda_decode,
                    cuda_device_index=cuda_device_index,
                ):
                    if fi in needed_indices:
                        decoded_map[fi] = (
                            frame_img.detach().cpu().numpy()
                            if getattr(getattr(frame_img, "device", None), "type", None) == "cuda"
                            else frame_img
                        )
                    if fi > max(needed_indices):
                        break
                    if control_callback is not None and fi % control_interval_frames == 0:
                        control_callback()
                resolved_brush_frames = decoded_map

        brush_spans = manual_brush_strokes_to_spans(
            manual_brush_strokes,
            frame_count=probe.frame_count,
            frame_width=video.width,
            frame_height=video.height,
            forced_kind=full_frame_kind,
            frames=resolved_brush_frames,
            hard_cut_frames=tuple(sorted(set(hard_cut_frames))),
            context_padding_frames=context_padding_frames,
        )
        if manual_rois:
            manual_det = _manual_detections(
                manual_rois, frame_count=probe.frame_count, width=video.width, height=video.height
            )
            brush_dets = [
                Detection(fi, span.kind, 1.0, box)
                for span in brush_spans
                if span.kind != "clean_passthrough"
                for fi, box in span.rois
            ]
            brush_spans = group_positive_spans(
                (*brush_dets, *manual_det),
                frame_count=probe.frame_count,
                frame_width=video.width,
                frame_height=video.height,
                gap_bridge_frames=0,
                context_padding_frames=context_padding_frames,
                hard_cut_frames=tuple(sorted(set(hard_cut_frames))),
                minimum_area_percent=0.0,
                roi_ema_alpha=1.0,
            )
        if span_include_ids is not None or span_exclude_ids is not None:
            brush_spans = apply_span_toggles(
                brush_spans,
                include_span_ids=span_include_ids,
                exclude_span_ids=span_exclude_ids,
            )
        manifest = SpanManifest.from_probe(
            job_id=job_id,
            probe=probe,
            source_sha256=source_sha256,
            revision=revision,
            spans=brush_spans,
        )
        checkpoint = ScanCheckpoint.create(
            manifest,
            coarse_stride=1,
            coarse_completed_through=probe.frame_count - 1,
            positive_coarse_frames=(),
            refined_ranges=(),
            hard_cut_frames=tuple(sorted(set(hard_cut_frames))),
        )
        if progress_callback is not None:
            progress_callback({
                "phase": "complete",
                "progress_scope": "stage",
                "processed_samples": probe.frame_count,
                "total_samples": probe.frame_count,
                "progress_percent": 100.0,
                "elapsed_seconds": 0.0,
                "samples_per_second": None,
                "phase_eta_seconds": 0.0,
                "last_processed_frame": probe.frame_count - 1,
                "decoded_frame": probe.frame_count - 1,
                "total_frames": probe.frame_count,
                "detector_fps": None,
                "positive_count": sum(
                    item.end_frame - item.start_frame + 1
                    for item in brush_spans
                    if item.kind != "clean_passthrough"
                ),
                "skipped_frame_count": sum(
                    item.end_frame - item.start_frame + 1
                    for item in brush_spans
                    if item.kind == "clean_passthrough"
                ),
                "source_sha256": source_sha256,
                "detector_identity": "coverage:manual_brush",
                "journal_path": None,
            })
        return ScanResult(
            probe,
            manifest,
            checkpoint,
            tuple(sorted(set(hard_cut_frames))),
            0,
        )

    identity = {
        "source_path": probe.path,
        "detector": _detector_identity(detector),
        "coarse_stride": coarse_stride,
        "threshold": threshold,
        "prior_demosaic_sensitivity": prior_demosaic_sensitivity,
        "canonical_sensitivity": canonical_sensitivity,
        "selected_artifact_types": normalized_artifact_selection,
        "decode_backend": "pynv_cuda_rgb" if require_cuda_decode else "pyav_software_rgb",
        "cuda_device_index": cuda_device_index if require_cuda_decode else None,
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
    journal_supported_kinds = frozenset({"mosaic_ltx", "prior_demosaic_rescue"})
    detector_kinds = getattr(detector, "class_to_kind", {})
    detector_kinds_known = callable(getattr(detector_kinds, "values", None))
    journal_can_represent_detections = detector_kinds_known and all(
        str(getattr(kind, "value", kind)) in journal_supported_kinds for kind in detector_kinds.values()
    )
    journal_can_represent_manual_rois = all(
        not item.enabled or item.forced_kind in journal_supported_kinds
        for item in manual_rois
    )
    if (
        exact_subtype_filtering
        and journal_path is not None
        and Path(journal_path).exists()
        and journal_can_represent_detections
        and journal_can_represent_manual_rois
    ):
        # Exact subtype scans must decode and classify the current frame, so
        # they cannot reuse cached detections. Still open an existing journal
        # once to reject a stale identity instead of silently reusing its path.
        validation_journal = ScanJournal(
            journal_path,
            job_id=job_id,
            source_sha256=source_sha256,
            identity=identity,
        )
        validation_journal.close()
    active_journal_path = (
        journal_path
        if (
            journal_path is not None
            and journal_can_represent_detections
            and journal_can_represent_manual_rois
            and not exact_subtype_filtering
        )
        else None
    )
    journal = (
        ScanJournal(active_journal_path, job_id=job_id, source_sha256=source_sha256, identity=identity)
        if active_journal_path is not None
        else None
    )
    scan_started_at = time.monotonic()
    phase_started_at: dict[str, float] = {}
    phase_start_processed: dict[str, int] = {}
    detector_seconds_by_phase: dict[str, float] = {"coarse": 0.0, "fine": 0.0}
    detector_calls_by_phase: dict[str, int] = {"coarse": 0, "fine": 0}
    subtype_filtered_detection_count = 0

    def detect_sample(phase: str, frame_index: int, image) -> tuple[Detection, ...]:
        nonlocal subtype_filtered_detection_count
        started_at = time.perf_counter()
        try:
            if skip_prior_demosaic_check and callable(getattr(detector, "predict_raw", None)):
                raw_predictions = detector.predict_raw(frame_index, image, threshold=threshold)
                class_to_kind = getattr(detector, "class_to_kind", {})
                untested: list[Detection] = []
                for prediction in raw_predictions:
                    class_name = str(getattr(prediction, "class_name", "")).casefold()
                    # A genital ROI is only a target proposal. The expensive
                    # scene-relative FFT/Laplacian test is skipped when its
                    # corresponding artifact type is disabled.
                    if class_name == "genital":
                        continue
                    kind = class_to_kind.get(class_name) if callable(getattr(class_to_kind, "get", None)) else None
                    if kind is not None:
                        untested.append(Detection(frame_index, kind, float(prediction.score), prediction.box))
                detections = tuple(untested)
            else:
                detections = tuple(detector.detect(
                    frame_index,
                    image,
                    threshold=threshold,
                    prior_demosaic_sensitivity=prior_demosaic_sensitivity,
                ))
            if detect_general_smudge_patches:
                from .frequency import assess_prior_demosaic
                from .multi_pattern import detect_localized_blur

                cpu_image = image.detach().cpu().numpy() if getattr(getattr(image, "device", None), "type", None) == "cuda" else image
                existing_boxes = tuple(item.box for item in detections)
                extra_smudges: list[Detection] = []
                for candidate in detect_localized_blur(
                    cpu_image,
                    exclude_boxes=existing_boxes,
                    min_area_percent=max(0.5, min(float(minimum_area_percent), 2.0)),
                    sensitivity=prior_demosaic_sensitivity,
                ):
                    evidence = assess_prior_demosaic(
                        cpu_image,
                        candidate.box,
                        sensitivity=prior_demosaic_sensitivity,
                    )
                    if evidence is not None and evidence.confidence > 0.0:
                        score = min(float(candidate.confidence), float(evidence.confidence))
                    elif float(candidate.confidence) >= sensitivity_cal.smudge_confidence_min:
                        score = float(candidate.confidence)
                    else:
                        continue
                    extra_smudges.append(
                        Detection(
                            frame_index,
                            "prior_demosaic_rescue",
                            score,
                            candidate.box,
                        )
                    )
                if extra_smudges:
                    detections = (*detections, *extra_smudges)
            if exact_subtype_filtering:
                detections, filtered_count = filter_detections_by_artifact_selection(
                    detections,
                    image,
                    selected_artifact_types,
                )
                subtype_filtered_detection_count += filtered_count
            return detections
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
                "journal_path": str(Path(active_journal_path).absolute()) if active_journal_path is not None else None,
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
            "journal_path": str(Path(active_journal_path).absolute()) if active_journal_path is not None else None,
        })

    try:
        if journal is not None:
            cached = journal.completed_result()
            if cached is not None:
                manifest, checkpoint = cached
                cached_detections = journal.detections()
                filtered_detection_count = sum(
                    1 for item in cached_detections
                    if allowed_span_kinds is not None and item.kind not in allowed_span_kinds
                )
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
                return ScanResult(
                    probe,
                    manifest,
                    checkpoint,
                    checkpoint.hard_cut_frames,
                    filtered_detection_count,
                )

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
        pending_cut_flags: list[tuple[int, object]] = []

        def flush_cut_flags() -> None:
            if not pending_cut_flags:
                return
            if getattr(getattr(pending_cut_flags[0][1], "device", None), "type", None) == "cuda":
                import torch

                flags = torch.stack([item[1] for item in pending_cut_flags]).detach().cpu().tolist()
                detected_cuts.update(
                    frame_index
                    for (frame_index, _), changed in zip(pending_cut_flags, flags, strict=True)
                    if changed
                )
            else:
                detected_cuts.update(
                    frame_index for frame_index, changed in pending_cut_flags if bool(changed)
                )
            pending_cut_flags.clear()

        seen_frames = 0
        for frame_index, image in iter_pyav_rgb_frames(
            probe.path,
            probe.video_stream_index,
            require_cuda_decode=require_cuda_decode,
            cuda_device_index=cuda_device_index,
        ):
            seen_frames = frame_index + 1
            last_decoded_frame = frame_index
            if control_callback is not None and frame_index % control_interval_frames == 0:
                control_callback()
            thumbnail = _thumbnail_rgb(image)
            if detect_hard_cuts:
                if previous_thumbnail is not None:
                    changed = _large_global_change(
                        previous_thumbnail,
                        thumbnail,
                        hard_cut_threshold,
                        defer_cuda_sync=True,
                    )
                    pending_cut_flags.append((frame_index, changed))
                    if len(pending_cut_flags) >= 32:
                        flush_cut_flags()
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
        flush_cut_flags()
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
                cuda_device_index=cuda_device_index,
                rgb_frame_indices=fine_set - set(fine_done),
                expected_frame_count=probe.frame_count,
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

        raw_detections = (*coarse_detections, *refined_detections)
        if exact_subtype_filtering:
            filtered_detection_count = subtype_filtered_detection_count
            selected_detections = raw_detections
        else:
            filtered_detection_count = sum(
                1 for item in raw_detections
                if allowed_span_kinds is not None and item.kind not in allowed_span_kinds
            )
            selected_detections = tuple(
                item for item in raw_detections
                if allowed_span_kinds is None or item.kind in allowed_span_kinds
            )
        # Manual ROIs are user-authored instructions and remain active for every
        # artifact selection.
        all_detections = (*selected_detections, *_manual_detections(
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
        if span_include_ids is not None or span_exclude_ids is not None:
            spans = apply_span_toggles(
                spans,
                include_span_ids=span_include_ids,
                exclude_span_ids=span_exclude_ids,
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
        return ScanResult(
            probe,
            manifest,
            checkpoint,
            tuple(sorted(detected_cuts)),
            filtered_detection_count,
        )
    finally:
        if journal is not None:
            journal.close()
