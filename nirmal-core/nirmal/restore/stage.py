"""Stage 2 span restoration runner over the isolated LTX worker boundary.

Strictly truthful:
- ``SpanKind.CLEAN_PASSTHROUGH`` and ``SpanState.DISABLED`` receive zero
  inference and zero decoding.
- Spans without usable ROI evidence return ``RestoreSpanStatus.MISSING_ROI``.
- When the LTX worker runtime or weights are unavailable, returns
  ``RestoreSpanStatus.UNAVAILABLE`` without substituting input frames.
- Only validated output bytes returned by ``LtxWorkerClient.restore`` are
  composited onto original RGB frames using a deterministic raised-cosine
  feathered mask.
"""

from __future__ import annotations

import hashlib
import inspect
import math
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nirmal.core.models import SpanKind, SpanManifest, SpanRecord, SpanState
from nirmal.engines.ltx_protocol import (
    ColorOrder,
    LtxBounds,
    LtxWorkerError,
    LtxWorkerErrorCode,
    LtxWorkerUnavailableError,
)
from nirmal.engines.ltx_worker import LtxRestorationResult, LtxWorkerClient
from nirmal.engines.prior_demosaic_rescue import (
    DEFAULT_GUIDED_REANCHOR_STRENGTH,
    DEFAULT_REANCHOR_BLOCK_SIZE,
    PriorDemosaicRescueConfig,
    PriorDemosaicRescueError,
    PriorDemosaicRescueMode,
    PriorDemosaicRescueUnavailableError,
    apply_guided_reanchor_grid,
    match_source_luminance_and_grain,
    normalize_rescue_mode,
    run_direct_diffusion_refine,
)

from .decode import DecodeRangeError, iter_frame_range, probe_video_stream
from .roi import (
    _require_numpy,
    build_feather_mask,
    composite_crop_into_frame,
    compute_window_crop_rect,
    effective_roi_for_frame,
    extract_crop_stack,
    resolve_span_rois,
)
from .types import (
    CropRect,
    ManifestRestoreResult,
    ManifestRestoreStatus,
    RestoreCancelledError,
    RestoreCheckpoint,
    RestoreConfig,
    RestoreContractError,
    RestoreSpanStatus,
    RestoreUnavailableError,
    SpanRestoreResult,
    WindowPlan,
)


def _is_cancelled(
    cancel_event: threading.Event | None,
    cancel_check: Callable[[], bool] | None,
) -> bool:
    if cancel_event is not None and cancel_event.is_set():
        return True
    if cancel_check is not None and bool(cancel_check()):
        return True
    return False


def _emit_checkpoint(
    callback: Callable[[RestoreCheckpoint], None] | None,
    checkpoint: RestoreCheckpoint,
) -> None:
    if callback is not None:
        callback(checkpoint)


def plan_temporal_windows(
    start_frame: int,
    end_frame: int,
    *,
    window_frames: int,
    seam_overlap_frames: int,
) -> tuple[WindowPlan, ...]:
    """Deterministically partition ``[start_frame, end_frame]`` into overlapping windows."""
    if start_frame < 0 or end_frame < start_frame:
        raise RestoreContractError("span frame range must be non-negative and inclusive")
    if window_frames < 1:
        raise RestoreContractError("window_frames must be at least 1")
    if seam_overlap_frames < 0 or seam_overlap_frames * 2 > window_frames:
        raise RestoreContractError("seam_overlap_frames must be in [0, window_frames // 2]")

    windows: list[WindowPlan] = []
    s = start_frame
    idx = 0
    while True:
        e = min(s + window_frames - 1, end_frame)
        has_child = e < end_frame
        windows.append(
            WindowPlan(
                window_index=idx,
                start_frame=s,
                end_frame=e,
                has_parent=idx > 0,
                has_child=has_child,
            )
        )
        if not has_child:
            return tuple(windows)
        s = e + 1 - seam_overlap_frames
        idx += 1


def _cosine_ramp(length: int) -> list[float]:
    return [0.5 - 0.5 * math.cos(math.pi * (j + 0.5) / float(length)) for j in range(length)]


def seam_blend_weights(window: WindowPlan, *, seam_overlap_frames: int) -> dict[int, float]:
    """Compute exact Kukkiri-compatible raised-cosine seam weights for ``window``."""
    weights = {fi: 1.0 for fi in range(window.start_frame, window.end_frame + 1)}
    if seam_overlap_frames <= 0:
        return weights
    ramp = _cosine_ramp(seam_overlap_frames)
    if window.has_parent:
        for j in range(seam_overlap_frames):
            fi = window.start_frame + j
            weights[fi] *= ramp[j]
    if window.has_child:
        tail_start = window.end_frame - seam_overlap_frames + 1
        for j in range(seam_overlap_frames):
            fi = tail_start + j
            weights[fi] *= 1.0 - ramp[j]
    return weights


def validate_worker_result(
    result: LtxRestorationResult,
    *,
    expected_shape: tuple[int, int, int, int],
    expected_color_order: ColorOrder = "RGB",
) -> Any:
    """Strictly validate ``LtxRestorationResult`` bytes, shape, dtype, color order, and SHA-256."""
    np = _require_numpy()
    if result is None:
        raise RestoreContractError("LTX worker returned None instead of LtxRestorationResult")
    if result.dtype != "uint8":
        raise RestoreContractError(
            f"LTX worker output dtype {result.dtype!r} != expected 'uint8'"
        )
    if result.color_order != expected_color_order:
        raise RestoreContractError(
            f"LTX worker output color_order {result.color_order!r} != expected {expected_color_order!r}"
        )
    if tuple(result.shape) != tuple(expected_shape):
        raise RestoreContractError(
            f"LTX worker output shape {tuple(result.shape)} != expected {tuple(expected_shape)}"
        )
    if not isinstance(result.data, (bytes, bytearray, memoryview)):
        raise RestoreContractError(
            f"LTX worker output data must be bytes-like, got {type(result.data).__name__}"
        )
    raw = bytes(result.data)
    n, h, w, c = expected_shape
    expected_bytes = n * h * w * c
    if len(raw) != expected_bytes:
        raise RestoreContractError(
            f"LTX worker output byte length {len(raw)} != expected {expected_bytes}"
        )
    observed_sha = hashlib.sha256(raw).hexdigest()
    expected_sha = str(result.sha256).lower()
    if observed_sha != expected_sha:
        raise RestoreContractError(
            f"LTX worker output sha256 mismatch ({observed_sha} != {expected_sha})"
        )
    return np.frombuffer(raw, dtype=np.uint8).reshape(expected_shape).copy()


def _validate_tensor_bounds(shape: tuple[int, int, int, int], bounds: LtxBounds, *, label: str) -> None:
    n, h, w, c = shape
    byte_length = n * h * w * c
    if c != 3:
        raise RestoreContractError(f"{label} channel count must be 3, got {c}")
    if n > bounds.max_frames or h > bounds.max_height or w > bounds.max_width:
        raise RestoreContractError(
            f"{label} shape {shape} exceeds worker bounds "
            f"({bounds.max_frames}, {bounds.max_height}, {bounds.max_width}, 3)"
        )
    if byte_length > bounds.max_tensor_bytes:
        raise RestoreContractError(
            f"{label} byte size {byte_length} exceeds max_tensor_bytes ({bounds.max_tensor_bytes})"
        )


def _union_crop_rects(rects: list[CropRect]) -> CropRect | None:
    if not rects:
        return None
    return CropRect(
        x0=min(r.x0 for r in rects),
        y0=min(r.y0 for r in rects),
        x1=max(r.x1 for r in rects),
        y1=max(r.y1 for r in rects),
    )


@dataclass(slots=True)
class _OverlapPart:
    weight: float
    crop_rect: CropRect
    restored_crop: Any  # uint8 (H_crop, W_crop, 3)


def _build_lead_stack(
    np: Any,
    lead_indices: list[int],
    prev_window_rect: CropRect,
    prev_restored_by_frame: dict[int, Any],
    orig_frames_by_idx: dict[int, Any],
    target_rect: CropRect,
    frame_rois: dict[int, tuple[tuple[CropRect, ...], tuple[Any, ...]]],
    frame_width: int,
    frame_height: int,
    feather_px: int,
) -> Any | None:
    if not lead_indices or any(fi not in prev_restored_by_frame for fi in lead_indices):
        return None
    lead_crops = []
    for fi in lead_indices:
        prev_crop = prev_restored_by_frame[fi]
        if prev_window_rect == target_rect:
            lead_crops.append(prev_crop)
        else:
            boxes, polys = frame_rois[fi]
            alpha = build_feather_mask(
                prev_window_rect,
                boxes,
                frame_width=frame_width,
                frame_height=frame_height,
                feather_px=feather_px,
                polygons=polys,
            )
            composited = composite_crop_into_frame(
                orig_frames_by_idx[fi], prev_crop, prev_window_rect, alpha
            )
            lead_crops.append(
                composited[target_rect.y0 : target_rect.y1, target_rect.x0 : target_rect.x1, :]
            )
    return np.ascontiguousarray(np.stack(lead_crops, axis=0), dtype=np.uint8)


def _finalize_frame(
    np: Any,
    orig_frame: Any,
    parts: list[_OverlapPart],
    boxes: tuple[CropRect, ...],
    polys: tuple[Any, ...],
    frame_width: int,
    frame_height: int,
    feather_px: int,
    *,
    precomposited: bool = False,
) -> Any:
    def alpha_for(part: _OverlapPart) -> Any:
        if precomposited:
            return np.ones((part.crop_rect.height, part.crop_rect.width, 1), dtype=np.float32)
        return build_feather_mask(
            part.crop_rect,
            boxes,
            frame_width=frame_width,
            frame_height=frame_height,
            feather_px=feather_px,
            polygons=polys,
        )

    if len(parts) == 1:
        part = parts[0]
        alpha = alpha_for(part)
        return composite_crop_into_frame(orig_frame, part.restored_crop, part.crop_rect, alpha)

    total_weight = sum(p.weight for p in parts)
    if total_weight <= 0.0:
        raise RestoreContractError("seam blend weights must sum to a positive value")

    union_rect = CropRect(
        x0=min(p.crop_rect.x0 for p in parts),
        y0=min(p.crop_rect.y0 for p in parts),
        x1=max(p.crop_rect.x1 for p in parts),
        y1=max(p.crop_rect.y1 for p in parts),
    )
    accum = np.zeros((union_rect.height, union_rect.width, 3), dtype=np.float32)
    any_nonzero = np.zeros((union_rect.height, union_rect.width), dtype=bool)
    for part in parts:
        alpha = alpha_for(part)
        composited = composite_crop_into_frame(orig_frame, part.restored_crop, part.crop_rect, alpha)
        patch = composited[union_rect.y0 : union_rect.y1, union_rect.x0 : union_rect.x1, :]
        accum += (part.weight / total_weight) * patch.astype(np.float32)
        sy0 = part.crop_rect.y0 - union_rect.y0
        sx0 = part.crop_rect.x0 - union_rect.x0
        sy1 = sy0 + part.crop_rect.height
        sx1 = sx0 + part.crop_rect.width
        any_nonzero[sy0:sy1, sx0:sx1] |= alpha[..., 0] > 0.0

    out = orig_frame.copy()
    orig_union = orig_frame[union_rect.y0 : union_rect.y1, union_rect.x0 : union_rect.x1, :]
    blended = np.rint(accum).clip(0.0, 255.0).astype(np.uint8)
    blended[~any_nonzero] = orig_union[~any_nonzero]
    out[union_rect.y0 : union_rect.y1, union_rect.x0 : union_rect.x1, :] = blended
    return out


DEFAULT_TAIL_REFLECT_PAD_FRAMES = 8


def _reflect_tail_indices(length: int, pad_frames: int) -> list[int]:
    """Deterministic C0-continuous bounce indices for reflecting ``pad_frames`` off the tail."""
    if pad_frames <= 0:
        return []
    if length <= 1:
        return [0] * pad_frames
    period = 2 * (length - 1)
    indices: list[int] = []
    for k in range(1, pad_frames + 1):
        pos = (length - 1 + k) % period
        indices.append(pos if pos < length else period - pos)
    return indices


def reflect_pad_crop_stack(crop_stack: Any, pad_frames: int) -> Any:
    """Append ``pad_frames`` reflected tail frames to an ``(N, H, W, 3)`` crop stack.

    Prevents end-of-span LTX temporal VAE/transformer quality drop on the final
    1-2 frames of a continuous span. Never mutates ``crop_stack``.
    """
    if isinstance(pad_frames, bool) or not isinstance(pad_frames, int) or pad_frames < 0:
        raise RestoreContractError("tail_reflect_pad_frames must be a non-negative integer")
    np = _require_numpy()
    if crop_stack.ndim != 4 or crop_stack.shape[3] != 3:
        raise RestoreContractError(f"crop_stack must have shape (N, H, W, 3), got {crop_stack.shape}")
    if pad_frames == 0 or crop_stack.shape[0] == 0:
        return crop_stack
    tail_indices = _reflect_tail_indices(int(crop_stack.shape[0]), pad_frames)
    tail = crop_stack[tail_indices]
    return np.ascontiguousarray(np.concatenate([crop_stack, tail], axis=0), dtype=np.uint8)


def trim_reflect_padded_stack(restored_stack: Any, original_frame_count: int) -> Any:
    """Trim reflected tail frames after restoration so output frame count matches the original window."""
    if isinstance(original_frame_count, bool) or not isinstance(original_frame_count, int) or original_frame_count < 1:
        raise RestoreContractError("original_frame_count must be a positive integer")
    np = _require_numpy()
    if restored_stack.ndim != 4 or restored_stack.shape[0] < original_frame_count:
        raise RestoreContractError(
            f"restored_stack frame count {getattr(restored_stack, 'shape', None)} is smaller than {original_frame_count}"
        )
    return np.ascontiguousarray(restored_stack[:original_frame_count], dtype=np.uint8)


def _max_tail_pad_for_bounds(
    frame_count: int,
    height: int,
    width: int,
    requested_pad: int,
    bounds: LtxBounds,
) -> int:
    if requested_pad <= 0:
        return 0
    frame_bytes = max(1, height * width * 3)
    max_by_frames = max(0, bounds.max_frames - frame_count)
    max_by_bytes = max(0, (bounds.max_tensor_bytes // frame_bytes) - frame_count)
    return min(requested_pad, max_by_frames, max_by_bytes)


def _window_roi_masks(
    np: Any,
    window_indices: list[int],
    crop_rect: CropRect,
    frame_rois: dict[int, tuple[tuple[CropRect, ...], tuple[Any, ...]]],
    *,
    frame_width: int,
    frame_height: int,
    feather_px: int,
) -> Any:
    masks = []
    for fi in window_indices:
        boxes, polys = frame_rois[fi]
        alpha = build_feather_mask(
            crop_rect,
            boxes,
            frame_width=frame_width,
            frame_height=frame_height,
            feather_px=feather_px,
            polygons=polys,
        )
        masks.append(alpha[..., 0])
    return np.ascontiguousarray(np.stack(masks, axis=0), dtype=np.float32)


def restore_span(
    *,
    job_id: str,
    span: SpanRecord,
    source_path: str | Path,
    worker: LtxWorkerClient,
    frame_width: int,
    frame_height: int,
    config: RestoreConfig = RestoreConfig(feather_px=16),
    video_stream_index: int | None = None,
    frame_sink: Callable[[int, Any], None] | None = None,
    cancel_event: threading.Event | None = None,
    cancel_check: Callable[[], bool] | None = None,
    checkpoint_callback: Callable[[RestoreCheckpoint], None] | None = None,
    tail_reflect_pad_frames: int | None = None,
    rescue_mode: str | PriorDemosaicRescueMode | None = None,
    rescue_strength: float = DEFAULT_GUIDED_REANCHOR_STRENGTH,
    rescue_block_size: int = DEFAULT_REANCHOR_BLOCK_SIZE,
    direct_refine_engine: Any = None,
    polisher_engine: Any = None,
    hardware_profile: Any = None,
    lora_strength: float | None = None,
    lora_modules: Sequence[tuple[str | Path, float]] = (),
) -> SpanRestoreResult:
    """Restore one ``SpanRecord`` via bounded decode, isolated LTX worker, and feathered compositing."""
    if span.kind is SpanKind.CLEAN_PASSTHROUGH:
        _emit_checkpoint(
            checkpoint_callback,
            RestoreCheckpoint(
                job_id=job_id,
                span_id=span.span_id,
                window_index=0,
                window_count=0,
                start_frame=span.start_frame,
                end_frame=span.end_frame,
                last_completed_frame=span.start_frame - 1,
                phase="span_skipped",
                status=RestoreSpanStatus.SKIPPED_CLEAN,
            ),
        )
        return SpanRestoreResult(
            span_id=span.span_id,
            kind=span.kind,
            status=RestoreSpanStatus.SKIPPED_CLEAN,
            start_frame=span.start_frame,
            end_frame=span.end_frame,
            inference_calls=0,
            frames_processed=0,
            windows_completed=0,
            window_count=0,
        )

    if span.state is SpanState.DISABLED:
        _emit_checkpoint(
            checkpoint_callback,
            RestoreCheckpoint(
                job_id=job_id,
                span_id=span.span_id,
                window_index=0,
                window_count=0,
                start_frame=span.start_frame,
                end_frame=span.end_frame,
                last_completed_frame=span.start_frame - 1,
                phase="span_skipped",
                status=RestoreSpanStatus.SKIPPED_DISABLED,
            ),
        )
        return SpanRestoreResult(
            span_id=span.span_id,
            kind=span.kind,
            status=RestoreSpanStatus.SKIPPED_DISABLED,
            start_frame=span.start_frame,
            end_frame=span.end_frame,
            inference_calls=0,
            frames_processed=0,
            windows_completed=0,
            window_count=0,
        )

    if _is_cancelled(cancel_event, cancel_check):
        _emit_checkpoint(
            checkpoint_callback,
            RestoreCheckpoint(
                job_id=job_id,
                span_id=span.span_id,
                window_index=0,
                window_count=0,
                start_frame=span.start_frame,
                end_frame=span.end_frame,
                last_completed_frame=span.start_frame - 1,
                phase="span_cancelled",
                status=RestoreSpanStatus.CANCELLED,
            ),
        )
        return SpanRestoreResult(
            span_id=span.span_id,
            kind=span.kind,
            status=RestoreSpanStatus.CANCELLED,
            start_frame=span.start_frame,
            end_frame=span.end_frame,
            inference_calls=0,
            frames_processed=0,
            windows_completed=0,
            window_count=0,
            error_code=LtxWorkerErrorCode.CANCELLED.value,
            error_message="Restoration cancelled before span started.",
        )

    try:
        resolved_rois = resolve_span_rois(span, frame_width, frame_height)
    except RestoreContractError as exc:
        _emit_checkpoint(
            checkpoint_callback,
            RestoreCheckpoint(
                job_id=job_id,
                span_id=span.span_id,
                window_index=0,
                window_count=0,
                start_frame=span.start_frame,
                end_frame=span.end_frame,
                last_completed_frame=span.start_frame - 1,
                phase="span_failed",
                status=RestoreSpanStatus.FAILED,
            ),
        )
        return SpanRestoreResult(
            span_id=span.span_id,
            kind=span.kind,
            status=RestoreSpanStatus.FAILED,
            start_frame=span.start_frame,
            end_frame=span.end_frame,
            inference_calls=0,
            frames_processed=0,
            windows_completed=0,
            window_count=0,
            error_code=exc.code,
            error_message=exc.message,
        )

    if resolved_rois is None:
        _emit_checkpoint(
            checkpoint_callback,
            RestoreCheckpoint(
                job_id=job_id,
                span_id=span.span_id,
                window_index=0,
                window_count=0,
                start_frame=span.start_frame,
                end_frame=span.end_frame,
                last_completed_frame=span.start_frame - 1,
                phase="span_failed",
                status=RestoreSpanStatus.MISSING_ROI,
            ),
        )
        return SpanRestoreResult(
            span_id=span.span_id,
            kind=span.kind,
            status=RestoreSpanStatus.MISSING_ROI,
            start_frame=span.start_frame,
            end_frame=span.end_frame,
            inference_calls=0,
            frames_processed=0,
            windows_completed=0,
            window_count=0,
            error_code="missing_roi",
            error_message="Span has no usable ROI evidence intersecting source frame bounds.",
        )

    effective_tail_pad = (
        getattr(config, "tail_reflect_pad_frames", DEFAULT_TAIL_REFLECT_PAD_FRAMES)
        if tail_reflect_pad_frames is None
        else tail_reflect_pad_frames
    )
    if isinstance(effective_tail_pad, bool) or not isinstance(effective_tail_pad, int) or effective_tail_pad < 0:
        return SpanRestoreResult(
            span_id=span.span_id,
            kind=span.kind,
            status=RestoreSpanStatus.FAILED,
            start_frame=span.start_frame,
            end_frame=span.end_frame,
            inference_calls=0,
            frames_processed=0,
            windows_completed=0,
            window_count=0,
            error_code="restore_contract_error",
            error_message="tail_reflect_pad_frames must be a non-negative integer.",
        )

    active_rescue_mode: PriorDemosaicRescueMode | None = None
    if span.kind is SpanKind.PRIOR_DEMOSAIC_RESCUE:
        try:
            active_rescue_mode = normalize_rescue_mode(
                rescue_mode if rescue_mode is not None else PriorDemosaicRescueMode.GUIDED_REANCHOR_LTX
            )
        except PriorDemosaicRescueError as exc:
            return SpanRestoreResult(
                span_id=span.span_id,
                kind=span.kind,
                status=RestoreSpanStatus.FAILED,
                start_frame=span.start_frame,
                end_frame=span.end_frame,
                inference_calls=0,
                frames_processed=0,
                windows_completed=0,
                window_count=0,
                error_code=exc.code,
                error_message=exc.message,
            )

    if active_rescue_mode is PriorDemosaicRescueMode.DIRECT_DIFFUSION_REFINE:
        if direct_refine_engine is None:
            _emit_checkpoint(
                checkpoint_callback,
                RestoreCheckpoint(
                    job_id=job_id,
                    span_id=span.span_id,
                    window_index=0,
                    window_count=0,
                    start_frame=span.start_frame,
                    end_frame=span.end_frame,
                    last_completed_frame=span.start_frame - 1,
                    phase="span_failed",
                    status=RestoreSpanStatus.UNAVAILABLE,
                ),
            )
            return SpanRestoreResult(
                span_id=span.span_id,
                kind=span.kind,
                status=RestoreSpanStatus.UNAVAILABLE,
                start_frame=span.start_frame,
                end_frame=span.end_frame,
                inference_calls=0,
                frames_processed=0,
                windows_completed=0,
                window_count=0,
                error_code="rescue_engine_unavailable",
                error_message="direct_diffusion_refine requires a SeedVR2-3B or LTX-2.5 IC-LoRA engine adapter.",
            )
        direct_avail = direct_refine_engine.check_availability(adapter_path=config.adapter_path)
        if not direct_avail.available:
            _emit_checkpoint(
                checkpoint_callback,
                RestoreCheckpoint(
                    job_id=job_id,
                    span_id=span.span_id,
                    window_index=0,
                    window_count=0,
                    start_frame=span.start_frame,
                    end_frame=span.end_frame,
                    last_completed_frame=span.start_frame - 1,
                    phase="span_failed",
                    status=RestoreSpanStatus.UNAVAILABLE,
                ),
            )
            return SpanRestoreResult(
                span_id=span.span_id,
                kind=span.kind,
                status=RestoreSpanStatus.UNAVAILABLE,
                start_frame=span.start_frame,
                end_frame=span.end_frame,
                inference_calls=0,
                frames_processed=0,
                windows_completed=0,
                window_count=0,
                error_code=direct_avail.code or "rescue_engine_unavailable",
                error_message=direct_avail.reason or "Direct diffusion rescue engine is unavailable.",
            )
    else:
        avail_kwargs: dict[str, Any] = {"adapter_path": config.adapter_path}
        try:
            sig = inspect.signature(worker.check_availability)
            if "lora_modules" in sig.parameters or any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                avail_kwargs["lora_modules"] = lora_modules
        except (TypeError, ValueError):
            pass
        availability = worker.check_availability(**avail_kwargs)
        if not availability.available:
            err_code = availability.code or LtxWorkerErrorCode.RUNTIME_UNAVAILABLE.value
            err_msg = availability.reason or "LTX restoration runtime or weights are unavailable."
            _emit_checkpoint(
                checkpoint_callback,
                RestoreCheckpoint(
                    job_id=job_id,
                    span_id=span.span_id,
                    window_index=0,
                    window_count=0,
                    start_frame=span.start_frame,
                    end_frame=span.end_frame,
                    last_completed_frame=span.start_frame - 1,
                    phase="span_failed",
                    status=RestoreSpanStatus.UNAVAILABLE,
                ),
            )
            return SpanRestoreResult(
                span_id=span.span_id,
                kind=span.kind,
                status=RestoreSpanStatus.UNAVAILABLE,
                start_frame=span.start_frame,
                end_frame=span.end_frame,
                inference_calls=0,
                frames_processed=0,
                windows_completed=0,
                window_count=0,
                error_code=err_code,
                error_message=err_msg,
                runtime={
                    "weights_dir": availability.weights_dir,
                    "missing_weights": list(availability.missing_weights),
                },
            )
        if active_rescue_mode is PriorDemosaicRescueMode.MAX_PHOTOREALISM_TWO_STAGE:
            if polisher_engine is None:
                return SpanRestoreResult(
                    span_id=span.span_id,
                    kind=span.kind,
                    status=RestoreSpanStatus.UNAVAILABLE,
                    start_frame=span.start_frame,
                    end_frame=span.end_frame,
                    inference_calls=0,
                    frames_processed=0,
                    windows_completed=0,
                    window_count=0,
                    error_code="rescue_engine_unavailable",
                    error_message="max_photorealism_two_stage requires a polisher engine adapter.",
                )
            polish_avail = polisher_engine.check_availability()
            if not polish_avail.available:
                return SpanRestoreResult(
                    span_id=span.span_id,
                    kind=span.kind,
                    status=RestoreSpanStatus.UNAVAILABLE,
                    start_frame=span.start_frame,
                    end_frame=span.end_frame,
                    inference_calls=0,
                    frames_processed=0,
                    windows_completed=0,
                    window_count=0,
                    error_code=polish_avail.code or "rescue_engine_unavailable",
                    error_message=polish_avail.reason or "Stage B polisher engine is unavailable.",
                )

    windows = plan_temporal_windows(
        span.start_frame,
        span.end_frame,
        window_frames=config.window_frames,
        seam_overlap_frames=config.seam_overlap_frames,
    )
    bounds = config.bounds if config.bounds is not None else worker.config.bounds

    inference_calls = 0
    frames_processed = 0
    windows_completed = 0
    last_completed_frame = span.start_frame - 1
    window_rects: list[CropRect] = []
    request_ids: list[str] = []
    output_sha256s: list[str] = []
    last_runtime: dict[str, Any] = {}

    def _fail(
        status: RestoreSpanStatus,
        code: str,
        message: str,
        window_index: int = 0,
    ) -> SpanRestoreResult:
        phase = "span_cancelled" if status is RestoreSpanStatus.CANCELLED else "span_failed"
        _emit_checkpoint(
            checkpoint_callback,
            RestoreCheckpoint(
                job_id=job_id,
                span_id=span.span_id,
                window_index=window_index,
                window_count=len(windows),
                start_frame=span.start_frame,
                end_frame=span.end_frame,
                last_completed_frame=last_completed_frame,
                phase=phase,  # type: ignore[arg-type]
                status=status,
                crop_rect=_union_crop_rects(window_rects),
            ),
        )
        return SpanRestoreResult(
            span_id=span.span_id,
            kind=span.kind,
            status=status,
            start_frame=span.start_frame,
            end_frame=span.end_frame,
            inference_calls=inference_calls,
            frames_processed=frames_processed,
            windows_completed=windows_completed,
            window_count=len(windows),
            crop_rect=_union_crop_rects(window_rects),
            error_code=code,
            error_message=message,
            worker_request_ids=tuple(request_ids),
            output_sha256s=tuple(output_sha256s),
            runtime=dict(last_runtime),
        )

    try:
        np = _require_numpy()
        frame_iter = iter_frame_range(
            source_path,
            span.start_frame,
            span.end_frame,
            video_stream_index=video_stream_index,
            expected_width=frame_width,
            expected_height=frame_height,
            cancel_check=lambda: _is_cancelled(cancel_event, cancel_check),
            seek_preroll=True,
        )
        orig_buffer: dict[int, Any] = {}
        overlap_parts: dict[int, list[_OverlapPart]] = {}
        prev_window_rect: CropRect | None = None
        prev_restored_by_frame: dict[int, Any] = {}
        effective_lead = min(config.lead_frames, config.seam_overlap_frames)

        try:
            for window in windows:
                if _is_cancelled(cancel_event, cancel_check):
                    return _fail(
                        RestoreSpanStatus.CANCELLED,
                        LtxWorkerErrorCode.CANCELLED.value,
                        "Restoration cancelled at window boundary.",
                        window.window_index,
                    )

                # Pull only the frames needed through window.end_frame into the sliding buffer.
                for frame_index in range(window.start_frame, window.end_frame + 1):
                    if frame_index in orig_buffer:
                        continue
                    try:
                        decoded_idx, arr = next(frame_iter)
                    except StopIteration as exc:
                        raise DecodeRangeError(
                            f"Source ended before expected frame {frame_index} in span {span.span_id}"
                        ) from exc
                    if decoded_idx != frame_index:
                        raise DecodeRangeError(
                            f"Decoded frame index mismatch: expected {frame_index}, got {decoded_idx}"
                        )
                    orig_buffer[frame_index] = arr

                window_indices = list(range(window.start_frame, window.end_frame + 1))
                frame_rois = {
                    fi: effective_roi_for_frame(resolved_rois, fi, frame_width, frame_height)
                    for fi in window_indices
                }
                crop_rect = compute_window_crop_rect(
                    [frame_rois[fi] for fi in window_indices],
                    frame_width,
                    frame_height,
                    margin_px=config.crop_margin_px,
                    align_multiple=config.crop_align_multiple,
                )
                crop_stack = extract_crop_stack([orig_buffer[fi] for fi in window_indices], crop_rect)
                expected_shape = (len(window_indices), crop_rect.height, crop_rect.width, 3)
                _validate_tensor_bounds(expected_shape, bounds, label="crops")

                lead_stack = None
                if window.has_parent and effective_lead > 0 and prev_window_rect is not None:
                    lead_len = min(effective_lead, len(window_indices))
                    lead_indices = window_indices[:lead_len]
                    lead_stack = _build_lead_stack(
                        np,
                        lead_indices,
                        prev_window_rect,
                        prev_restored_by_frame,
                        orig_buffer,
                        crop_rect,
                        frame_rois,
                        frame_width,
                        frame_height,
                        config.feather_px,
                    )
                    if lead_stack is not None:
                        _validate_tensor_bounds(tuple(lead_stack.shape), bounds, label="lead")

                if _is_cancelled(cancel_event, cancel_check):
                    return _fail(
                        RestoreSpanStatus.CANCELLED,
                        LtxWorkerErrorCode.CANCELLED.value,
                        "Restoration cancelled before LTX worker call.",
                        window.window_index,
                    )

                inference_calls += 1
                if active_rescue_mode is PriorDemosaicRescueMode.DIRECT_DIFFUSION_REFINE:
                    roi_masks = _window_roi_masks(
                        np,
                        window_indices,
                        crop_rect,
                        frame_rois,
                        frame_width=frame_width,
                        frame_height=frame_height,
                        feather_px=config.feather_px,
                    )
                    rescue_res = run_direct_diffusion_refine(
                        crop_stack,
                        roi_masks,
                        engine=direct_refine_engine,
                        strength=config.strength,
                        lead=lead_stack,
                        adapter_path=config.adapter_path,
                        hardware_profile=hardware_profile,
                        cancel_event=cancel_event,
                    )
                    restored_stack = rescue_res.crops
                    req_id = rescue_res.request_ids[-1] if rescue_res.request_ids else f"direct-{window.window_index}"
                    out_sha = rescue_res.sha256s[-1] if rescue_res.sha256s else hashlib.sha256(restored_stack.tobytes()).hexdigest()
                    window_rects.append(crop_rect)
                    request_ids.append(req_id)
                    output_sha256s.append(out_sha)
                    last_runtime = {
                        "rescue_mode": active_rescue_mode.value,
                        "engine_id": rescue_res.engine_id,
                        "tail_reflect_pad_frames": 0,
                        **rescue_res.diagnostics,
                    }
                else:
                    worker_input_stack = crop_stack
                    call_strength = config.strength
                    roi_masks_for_rescue = None

                    if active_rescue_mode in {
                        PriorDemosaicRescueMode.GUIDED_REANCHOR_LTX,
                        PriorDemosaicRescueMode.MAX_PHOTOREALISM_TWO_STAGE,
                    }:
                        roi_masks_for_rescue = _window_roi_masks(
                            np,
                            window_indices,
                            crop_rect,
                            frame_rois,
                            frame_width=frame_width,
                            frame_height=frame_height,
                            feather_px=config.feather_px,
                        )
                        from nirmal.engines.kiyo_v4_engine import KiyoV4WorkerClient

                        if not isinstance(worker, KiyoV4WorkerClient):
                            elevated_strength = min(1.40, max(float(config.strength), float(rescue_strength)))
                            reanchor = apply_guided_reanchor_grid(
                                crop_stack,
                                roi_masks_for_rescue,
                                block_size=rescue_block_size,
                                strength=elevated_strength,
                            )
                            worker_input_stack = reanchor.anchored_crops
                            call_strength = reanchor.effective_strength

                    applied_tail_pad = 0
                    if not window.has_child and effective_tail_pad > 0:
                        applied_tail_pad = _max_tail_pad_for_bounds(
                            len(window_indices),
                            crop_rect.height,
                            crop_rect.width,
                            effective_tail_pad,
                            bounds,
                        )
                        if applied_tail_pad > 0:
                            worker_input_stack = reflect_pad_crop_stack(worker_input_stack, applied_tail_pad)

                    padded_shape = tuple(int(d) for d in worker_input_stack.shape)
                    _validate_tensor_bounds(padded_shape, bounds, label="crops")

                    worker_result = worker.restore(
                        worker_input_stack,
                        crops_shape=padded_shape,
                        crops_dtype="uint8",
                        input_color_order="RGB",
                        lead=lead_stack,
                        lead_shape=tuple(lead_stack.shape) if lead_stack is not None else None,
                        lead_dtype="uint8" if lead_stack is not None else None,
                        lead_color_order="RGB" if lead_stack is not None else None,
                        output_color_order="RGB",
                        strength=call_strength,
                        adapter_path=config.adapter_path,
                        lora_strength=lora_strength,
                        lora_modules=lora_modules,
                        resident_blocks=config.resident_blocks,
                        map_blocks=config.map_blocks,
                        low_memory=config.low_memory,
                        timeout_seconds=config.timeout_seconds,
                        cancel_event=cancel_event,
                    )

                    restored_padded = validate_worker_result(
                        worker_result,
                        expected_shape=padded_shape,
                        expected_color_order="RGB",
                    )
                    restored_stack = (
                        trim_reflect_padded_stack(restored_padded, len(window_indices))
                        if applied_tail_pad > 0
                        else restored_padded
                    )

                    req_id = worker_result.request_id
                    out_sha = worker_result.sha256.lower()
                    extra_runtime: dict[str, Any] = {
                        **dict(worker_result.runtime),
                        "tail_reflect_pad_frames": applied_tail_pad,
                    }
                    if active_rescue_mode is not None:
                        extra_runtime["rescue_mode"] = active_rescue_mode.value
                        extra_runtime["rescue_strength"] = call_strength

                    if (
                        active_rescue_mode is PriorDemosaicRescueMode.MAX_PHOTOREALISM_TWO_STAGE
                        and polisher_engine is not None
                        and roi_masks_for_rescue is not None
                    ):
                        from nirmal.engines.multi_model import EngineExecutionRequest, release_gpu_memory
                        from nirmal.engines.prior_demosaic_rescue import _resize_stack_to_hw

                        release_gpu_memory()
                        polish_res = polisher_engine.restore(
                            EngineExecutionRequest(
                                crops=restored_stack,
                                strength=1.0,
                                hardware_profile=hardware_profile,
                                cancel_event=cancel_event,
                            )
                        )
                        polished = polish_res.frames
                        if polished.shape[1:3] != (crop_rect.height, crop_rect.width):
                            polished = _resize_stack_to_hw(np, polished, crop_rect.height, crop_rect.width)
                        restored_stack = match_source_luminance_and_grain(
                            crop_stack,
                            polished,
                            roi_masks_for_rescue,
                        )
                        out_sha = hashlib.sha256(restored_stack.tobytes()).hexdigest()
                        extra_runtime["polisher_engine_id"] = polish_res.model_id

                    window_rects.append(crop_rect)
                    request_ids.append(req_id)
                    output_sha256s.append(out_sha)
                    last_runtime = extra_runtime

                weights = seam_blend_weights(window, seam_overlap_frames=config.seam_overlap_frames)
                next_window_start = (
                    window.end_frame + 1 - config.seam_overlap_frames if window.has_child else window.end_frame + 1
                )
                next_prev_restored: dict[int, Any] = {}

                for k, fi in enumerate(window_indices):
                    restored_crop = restored_stack[k]
                    overlap_parts.setdefault(fi, []).append(
                        _OverlapPart(weight=weights[fi], crop_rect=crop_rect, restored_crop=restored_crop)
                    )
                    if fi >= next_window_start:
                        next_prev_restored[fi] = restored_crop

                windows_completed += 1
                _emit_checkpoint(
                    checkpoint_callback,
                    RestoreCheckpoint(
                        job_id=job_id,
                        span_id=span.span_id,
                        window_index=window.window_index,
                        window_count=len(windows),
                        start_frame=window.start_frame,
                        end_frame=window.end_frame,
                        last_completed_frame=last_completed_frame,
                        phase="window_completed",
                        status=None,
                        worker_request_id=req_id,
                        worker_output_sha256=out_sha,
                        crop_rect=crop_rect,
                    ),
                )

                # Finalize and release all frames strictly before next_window_start.
                for fi in range(window.start_frame, next_window_start):
                    if fi not in overlap_parts:
                        continue
                    if _is_cancelled(cancel_event, cancel_check):
                        return _fail(
                            RestoreSpanStatus.CANCELLED,
                            LtxWorkerErrorCode.CANCELLED.value,
                            "Restoration cancelled during frame compositing.",
                            window.window_index,
                        )
                    boxes, polys = frame_rois[fi]
                    composited = _finalize_frame(
                        np,
                        orig_buffer.pop(fi),
                        overlap_parts.pop(fi),
                        boxes,
                        polys,
                        frame_width,
                        frame_height,
                        config.feather_px,
                        precomposited=(
                            active_rescue_mode is PriorDemosaicRescueMode.DIRECT_DIFFUSION_REFINE
                            or (
                                active_rescue_mode is PriorDemosaicRescueMode.MAX_PHOTOREALISM_TWO_STAGE
                                and polisher_engine is not None
                            )
                        ),
                    )
                    if frame_sink is not None:
                        frame_sink(fi, composited)
                    frames_processed += 1
                    last_completed_frame = fi
                    _emit_checkpoint(
                        checkpoint_callback,
                        RestoreCheckpoint(
                            job_id=job_id,
                            span_id=span.span_id,
                            window_index=window.window_index,
                            window_count=len(windows),
                            start_frame=window.start_frame,
                            end_frame=window.end_frame,
                            last_completed_frame=fi,
                            phase="frame_composited",
                            worker_request_id=req_id,
                            worker_output_sha256=out_sha,
                            crop_rect=crop_rect,
                        ),
                    )

                prev_window_rect = crop_rect
                prev_restored_by_frame = next_prev_restored
        finally:
            frame_iter.close()

        span_crop_rect = _union_crop_rects(window_rects)
        _emit_checkpoint(
            checkpoint_callback,
            RestoreCheckpoint(
                job_id=job_id,
                span_id=span.span_id,
                window_index=len(windows) - 1,
                window_count=len(windows),
                start_frame=span.start_frame,
                end_frame=span.end_frame,
                last_completed_frame=last_completed_frame,
                phase="span_completed",
                status=RestoreSpanStatus.RESTORED,
                worker_request_id=request_ids[-1] if request_ids else None,
                worker_output_sha256=output_sha256s[-1] if output_sha256s else None,
                crop_rect=span_crop_rect,
            ),
        )
        return SpanRestoreResult(
            span_id=span.span_id,
            kind=span.kind,
            status=RestoreSpanStatus.RESTORED,
            start_frame=span.start_frame,
            end_frame=span.end_frame,
            inference_calls=inference_calls,
            frames_processed=frames_processed,
            windows_completed=windows_completed,
            window_count=len(windows),
            crop_rect=span_crop_rect,
            worker_request_ids=tuple(request_ids),
            output_sha256s=tuple(output_sha256s),
            runtime=dict(last_runtime),
        )
    except RestoreCancelledError as exc:
        return _fail(RestoreSpanStatus.CANCELLED, exc.code, exc.message)
    except (LtxWorkerUnavailableError, RestoreUnavailableError, PriorDemosaicRescueUnavailableError) as exc:
        return _fail(RestoreSpanStatus.UNAVAILABLE, exc.code, exc.message)
    except LtxWorkerError as exc:
        if exc.code == LtxWorkerErrorCode.CANCELLED.value:
            return _fail(RestoreSpanStatus.CANCELLED, exc.code, exc.message)
        return _fail(RestoreSpanStatus.FAILED, exc.code, exc.message)
    except (DecodeRangeError, RestoreContractError, PriorDemosaicRescueError) as exc:
        return _fail(RestoreSpanStatus.FAILED, exc.code, exc.message)


def restore_manifest(
    *,
    manifest: SpanManifest,
    source_path: str | Path,
    worker: LtxWorkerClient,
    frame_width: int | None = None,
    frame_height: int | None = None,
    config: RestoreConfig = RestoreConfig(feather_px=16),
    video_stream_index: int | None = None,
    frame_sink: Callable[[int, Any], None] | None = None,
    cancel_event: threading.Event | None = None,
    cancel_check: Callable[[], bool] | None = None,
    checkpoint_callback: Callable[[RestoreCheckpoint], None] | None = None,
    tail_reflect_pad_frames: int | None = None,
    rescue_mode: str | PriorDemosaicRescueMode | None = None,
    rescue_strength: float = DEFAULT_GUIDED_REANCHOR_STRENGTH,
    rescue_block_size: int = DEFAULT_REANCHOR_BLOCK_SIZE,
    direct_refine_engine: Any = None,
    polisher_engine: Any = None,
    hardware_profile: Any = None,
    lora_strength: float | None = None,
    lora_modules: Sequence[tuple[str | Path, float]] = (),
) -> ManifestRestoreResult:
    """Restore every span in a ``SpanManifest`` in deterministic frame order."""
    ordered_spans = sorted(
        manifest.spans,
        key=lambda span: (span.start_frame, span.end_frame, span.span_id),
    )
    resolved_width = frame_width if frame_width is not None else (
        manifest.source.width if manifest.source is not None else None
    )
    resolved_height = frame_height if frame_height is not None else (
        manifest.source.height if manifest.source is not None else None
    )

    needs_dimensions = any(
        span.kind is not SpanKind.CLEAN_PASSTHROUGH and span.state is not SpanState.DISABLED
        for span in ordered_spans
    )
    if needs_dimensions and (resolved_width is None or resolved_height is None):
        try:
            info = probe_video_stream(source_path, video_stream_index=video_stream_index)
            resolved_width = info.width
            resolved_height = info.height
        except RestoreUnavailableError as exc:
            return ManifestRestoreResult(
                job_id=manifest.job_id,
                status="unavailable",
                span_results=(),
                total_inference_calls=0,
                error_code=exc.code,
                error_message=exc.message,
            )
        except DecodeRangeError as exc:
            return ManifestRestoreResult(
                job_id=manifest.job_id,
                status="failed",
                span_results=(),
                total_inference_calls=0,
                error_code=exc.code,
                error_message=exc.message,
            )

    results: list[SpanRestoreResult] = []
    total_inference_calls = 0

    for span in ordered_spans:
        res = restore_span(
            job_id=manifest.job_id,
            span=span,
            source_path=source_path,
            worker=worker,
            frame_width=resolved_width or 1,
            frame_height=resolved_height or 1,
            config=config,
            video_stream_index=video_stream_index,
            frame_sink=frame_sink,
            cancel_event=cancel_event,
            cancel_check=cancel_check,
            checkpoint_callback=checkpoint_callback,
            tail_reflect_pad_frames=tail_reflect_pad_frames,
            rescue_mode=rescue_mode,
            rescue_strength=rescue_strength,
            rescue_block_size=rescue_block_size,
            direct_refine_engine=direct_refine_engine,
            polisher_engine=polisher_engine,
            hardware_profile=hardware_profile,
            lora_strength=lora_strength,
            lora_modules=lora_modules,
        )
        results.append(res)
        total_inference_calls += res.inference_calls
        if res.status is RestoreSpanStatus.CANCELLED:
            break

    statuses = {r.status for r in results}
    restored_count = sum(1 for r in results if r.status is RestoreSpanStatus.RESTORED)
    error_code: str | None = None
    error_message: str | None = None

    if RestoreSpanStatus.CANCELLED in statuses:
        overall: ManifestRestoreStatus = "cancelled"
        first = next(r for r in results if r.status is RestoreSpanStatus.CANCELLED)
        error_code, error_message = first.error_code, first.error_message
    elif all(r.ok for r in results):
        overall = "completed"
    else:
        bad = [r for r in results if not r.ok]
        error_code, error_message = bad[0].error_code, bad[0].error_message
        if restored_count > 0:
            overall = "partial"
        elif bad and all(r.status is RestoreSpanStatus.UNAVAILABLE for r in bad):
            overall = "unavailable"
        else:
            overall = "failed"

    return ManifestRestoreResult(
        job_id=manifest.job_id,
        status=overall,
        span_results=tuple(results),
        total_inference_calls=total_inference_calls,
        error_code=error_code,
        error_message=error_message,
    )
