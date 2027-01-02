"""Deterministic ROI resolution, same-shape temporal cropping, and feathered compositing."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from nirmal.core.models import PolygonShape, RectShape, SpanRecord

from .types import CropRect, RestoreContractError, RestoreUnavailableError

FeatherMode = Literal["raised_cosine", "gaussian"]
VALID_FEATHER_MODES: frozenset[str] = frozenset({"raised_cosine", "gaussian"})
DEFAULT_ROI_PAD_PX = 48
DEFAULT_MODEL_STRIDE = 16


def _is_torch_tensor(value: Any) -> bool:
    """Detect PyTorch tensors without importing torch at module import time."""

    cls = type(value)
    return cls.__module__.startswith("torch") and hasattr(value, "ndim") and hasattr(value, "device")


def _require_numpy() -> Any:
    try:
        import numpy as np
    except ImportError as exc:
        raise RestoreUnavailableError(
            "numpy is required for ROI crop construction and compositing",
            code="runtime_unavailable",
        ) from exc
    return np


@dataclass(frozen=True, slots=True)
class ResolvedSpanROIs:
    """Usable clamped ROI evidence extracted from a ``SpanRecord``."""

    boxes_by_frame: dict[int, tuple[CropRect, ...]]
    polygons_by_frame: dict[int, tuple[PolygonShape, ...]]
    anchor_frames: tuple[int, ...]


def _polygon_bounds(shape: PolygonShape, frame_width: int, frame_height: int) -> CropRect | None:
    xs = [pt[0] for pt in shape.points]
    ys = [pt[1] for pt in shape.points]
    # Half-open pixel bounds covering all polygon vertex pixels.
    rect = CropRect(min(xs), min(ys), max(xs) + 1, max(ys) + 1)
    return rect.clamped_to(frame_width, frame_height)


def resolve_span_rois(
    span: SpanRecord,
    frame_width: int,
    frame_height: int,
) -> ResolvedSpanROIs | None:
    """Extract and clamp usable ROI boxes/polygons from ``SpanRecord``.

    Returns ``None`` when the span has no usable ROI evidence intersecting the
    source frame bounds (never synthesizes a full-frame ROI).
    """
    if frame_width <= 0 or frame_height <= 0:
        raise RestoreContractError("frame dimensions must be positive")

    raw_boxes: dict[int, list[CropRect]] = {}
    raw_polygons: dict[int, list[PolygonShape]] = {}

    for roi in span.rois:
        if not (span.start_frame <= roi.frame <= span.end_frame):
            continue
        clamped = CropRect(roi.x0, roi.y0, roi.x1, roi.y1).clamped_to(frame_width, frame_height)
        if clamped is not None:
            raw_boxes.setdefault(roi.frame, []).append(clamped)

    for manual in span.manual_rois:
        if not manual.enabled:
            continue
        start = max(span.start_frame, manual.start_frame)
        end = min(span.end_frame, manual.end_frame)
        if start > end:
            continue
        shape = manual.shape
        if isinstance(shape, RectShape):
            x0, y0, x1, y1 = shape.rect
            clamped = CropRect(x0, y0, x1, y1).clamped_to(frame_width, frame_height)
            if clamped is None:
                continue
            for frame_index in range(start, end + 1):
                raw_boxes.setdefault(frame_index, []).append(clamped)
        elif isinstance(shape, PolygonShape):
            clamped = _polygon_bounds(shape, frame_width, frame_height)
            if clamped is None:
                continue
            for frame_index in range(start, end + 1):
                raw_polygons.setdefault(frame_index, []).append(shape)

    all_frames = sorted(set(raw_boxes) | set(raw_polygons))
    if not all_frames:
        return None

    boxes_by_frame = {
        frame_index: tuple(sorted(boxes, key=lambda b: b.as_tuple()))
        for frame_index, boxes in raw_boxes.items()
    }
    polygons_by_frame = {
        frame_index: tuple(polygons)
        for frame_index, polygons in raw_polygons.items()
    }
    return ResolvedSpanROIs(
        boxes_by_frame=boxes_by_frame,
        polygons_by_frame=polygons_by_frame,
        anchor_frames=tuple(all_frames),
    )


def _union_rects(rects: Sequence[CropRect]) -> CropRect:
    return CropRect(
        x0=min(r.x0 for r in rects),
        y0=min(r.y0 for r in rects),
        x1=max(r.x1 for r in rects),
        y1=max(r.y1 for r in rects),
    )


def _frame_union_rect(resolved: ResolvedSpanROIs, frame_index: int, frame_width: int, frame_height: int) -> CropRect:
    rects: list[CropRect] = list(resolved.boxes_by_frame.get(frame_index, ()))
    for poly in resolved.polygons_by_frame.get(frame_index, ()):
        bounds = _polygon_bounds(poly, frame_width, frame_height)
        if bounds is not None:
            rects.append(bounds)
    return _union_rects(rects)


def effective_roi_for_frame(
    resolved: ResolvedSpanROIs,
    frame_index: int,
    frame_width: int,
    frame_height: int,
) -> tuple[tuple[CropRect, ...], tuple[PolygonShape, ...]]:
    """Return exact ROI shapes for ``frame_index``, interpolating linearly across gaps.

    When a frame has direct ``SpanROI`` or enabled ``ManualRoi`` entries, those
    exact shapes are returned. Intermediate frames inside the span without direct
    entries deterministically interpolate between the nearest bounding anchor
    frames (or carry the nearest boundary anchor when before/after all anchors).
    """
    direct_boxes = resolved.boxes_by_frame.get(frame_index, ())
    direct_polys = resolved.polygons_by_frame.get(frame_index, ())
    if direct_boxes or direct_polys:
        return direct_boxes, direct_polys

    anchors = resolved.anchor_frames
    if not anchors:
        raise RestoreContractError("resolved ROI set is unexpectedly empty")

    prev_anchor: int | None = None
    next_anchor: int | None = None
    for anchor in anchors:
        if anchor < frame_index:
            prev_anchor = anchor
        elif anchor > frame_index:
            next_anchor = anchor
            break

    if prev_anchor is not None and next_anchor is not None:
        a = _frame_union_rect(resolved, prev_anchor, frame_width, frame_height)
        b = _frame_union_rect(resolved, next_anchor, frame_width, frame_height)
        t = (frame_index - prev_anchor) / float(next_anchor - prev_anchor)
        x0 = int(round(a.x0 + (b.x0 - a.x0) * t))
        y0 = int(round(a.y0 + (b.y0 - a.y0) * t))
        x1 = int(round(a.x1 + (b.x1 - a.x1) * t))
        y1 = int(round(a.y1 + (b.y1 - a.y1) * t))
        if x1 <= x0:
            x1 = x0 + 1
        if y1 <= y0:
            y1 = y0 + 1
        clamped = CropRect(max(0, x0), max(0, y0), max(1, x1), max(1, y1)).clamped_to(
            frame_width, frame_height
        )
        if clamped is None:
            raise RestoreContractError(f"interpolated ROI for frame {frame_index} is outside frame bounds")
        return (clamped,), ()

    nearest = prev_anchor if prev_anchor is not None else next_anchor
    assert nearest is not None
    return (
        resolved.boxes_by_frame.get(nearest, ()),
        resolved.polygons_by_frame.get(nearest, ()),
    )


def _align_span_1d(lo: int, hi: int, limit: int, multiple: int) -> tuple[int, int]:
    """Expand ``[lo, hi)`` symmetrically outward to a multiple of ``multiple``, clamped to ``[0, limit)``."""
    size = hi - lo
    if multiple <= 1 or size >= limit:
        return (0, limit) if size >= limit else (lo, hi)
    target = ((size + multiple - 1) // multiple) * multiple
    if target >= limit:
        return (0, limit)
    pad = target - size
    left_pad = pad // 2
    right_pad = pad - left_pad
    nlo = lo - left_pad
    nhi = hi + right_pad
    if nlo < 0:
        nhi = min(limit, nhi - nlo)
        nlo = 0
    if nhi > limit:
        nlo = max(0, nlo - (nhi - limit))
        nhi = limit
    return nlo, nhi


def _resolve_mosaic_pitch(mosaic_pitch: int | tuple[int, int] | None) -> tuple[int, int]:
    if mosaic_pitch is None:
        return (1, 1)
    if isinstance(mosaic_pitch, tuple):
        if len(mosaic_pitch) != 2:
            raise RestoreContractError("mosaic_pitch tuple must contain (pitch_x, pitch_y)")
        px, py = mosaic_pitch
    else:
        px = py = mosaic_pitch
    for name, val in (("pitch_x", px), ("pitch_y", py)):
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            raise RestoreContractError(f"mosaic_pitch {name} must be a positive integer")
    return (px, py)


def _axis_snap_unit(stride: int, pitch: int, limit: int) -> int:
    if stride <= 1 and pitch <= 1:
        return 1
    combined = math.lcm(max(1, stride), max(1, pitch))
    if combined <= limit:
        return combined
    if stride <= limit:
        return max(1, stride)
    return 1


def _pad_and_snap_1d(lo: int, hi: int, limit: int, pad_px: int, snap: int) -> tuple[int, int]:
    """Pad ``[lo, hi)`` by ``pad_px``, snap origin & size to ``snap``, and clamp to ``[0, limit]``."""

    plo = max(0, lo - pad_px)
    phi = min(limit, hi + pad_px)
    if snap <= 1:
        return plo, phi
    if (phi - plo) >= limit:
        return 0, limit

    # Snap outward so both coordinates and span size are multiples of ``snap``.
    slo = (plo // snap) * snap
    shi = ((phi + snap - 1) // snap) * snap
    if shi > limit:
        shift = shi - limit
        shi = limit
        slo = max(0, ((slo - shift) // snap) * snap)
    if shi - slo > limit:
        return 0, limit
    # Guarantee width/height divisible by ``snap`` when ``snap <= limit``.
    size = shi - slo
    rem = size % snap
    if rem != 0:
        grow = snap - rem
        if shi + grow <= limit:
            shi += grow
        elif slo - grow >= 0:
            slo -= grow
        else:
            # The frame edge can make a snap-sized crop impossible. Preserve the
            # original ROI bounds even when the final crop extent is unaligned.
            slo = min(slo, lo)
            shi = max(shi, hi)
    if slo < 0:
        slo = 0
    if shi > limit:
        shi = limit
    return slo, shi


def pad_and_snap_crop_rect(
    rect: CropRect | tuple[int, int, int, int] | Any,
    frame_width: int,
    frame_height: int,
    *,
    pad_px: int = DEFAULT_ROI_PAD_PX,
    stride: int = DEFAULT_MODEL_STRIDE,
    mosaic_pitch: int | tuple[int, int] | None = None,
) -> CropRect:
    """Pad an ROI by ``pad_px`` (default 48px), snap to model stride & mosaic pitch, and clamp.

    Accepts a ``CropRect``, ``(x0, y0, x1, y1)`` sequence, or box-like object
    with ``x0, y0, x1, y1`` attributes.
    """

    if frame_width <= 0 or frame_height <= 0:
        raise RestoreContractError("frame dimensions must be positive")
    if isinstance(pad_px, bool) or not isinstance(pad_px, int) or pad_px < 0:
        raise RestoreContractError("pad_px must be a non-negative integer")
    if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
        raise RestoreContractError("stride must be a positive integer")

    if isinstance(rect, CropRect):
        x0, y0, x1, y1 = rect.x0, rect.y0, rect.x1, rect.y1
    elif hasattr(rect, "x0") and hasattr(rect, "y0") and hasattr(rect, "x1") and hasattr(rect, "y1"):
        x0 = int(math.floor(float(rect.x0)))
        y0 = int(math.floor(float(rect.y0)))
        x1 = int(math.ceil(float(rect.x1)))
        y1 = int(math.ceil(float(rect.y1)))
    else:
        rx0, ry0, rx1, ry1 = rect
        x0 = int(math.floor(float(rx0)))
        y0 = int(math.floor(float(ry0)))
        x1 = int(math.ceil(float(rx1)))
        y1 = int(math.ceil(float(ry1)))

    if x1 <= x0 or y1 <= y0:
        raise RestoreContractError("ROI rectangle must have positive area")

    pitch_x, pitch_y = _resolve_mosaic_pitch(mosaic_pitch)
    snap_x = _axis_snap_unit(stride, pitch_x, frame_width)
    snap_y = _axis_snap_unit(stride, pitch_y, frame_height)
    sx0, sx1 = _pad_and_snap_1d(x0, x1, frame_width, pad_px, snap_x)
    sy0, sy1 = _pad_and_snap_1d(y0, y1, frame_height, pad_px, snap_y)
    return CropRect(sx0, sy0, sx1, sy1)


def compute_window_crop_rect(
    per_frame_boxes: Sequence[tuple[Sequence[CropRect], Sequence[PolygonShape]]],
    frame_width: int,
    frame_height: int,
    *,
    margin_px: int = 16,
    align_multiple: int = 1,
    mosaic_pitch: int | tuple[int, int] | None = None,
) -> CropRect:
    """Compute one fixed same-shape crop rectangle covering every ROI in a window."""
    if frame_width <= 0 or frame_height <= 0:
        raise RestoreContractError("frame dimensions must be positive")
    if margin_px < 0:
        raise RestoreContractError("margin_px must be non-negative")
    if align_multiple < 1:
        raise RestoreContractError("align_multiple must be at least 1")

    rects: list[CropRect] = []
    for boxes, polygons in per_frame_boxes:
        rects.extend(boxes)
        for poly in polygons:
            bounds = _polygon_bounds(poly, frame_width, frame_height)
            if bounds is not None:
                rects.append(bounds)
    if not rects:
        raise RestoreContractError("window contains no usable ROI rectangles")

    union = _union_rects(rects)
    x0 = max(0, union.x0 - margin_px)
    y0 = max(0, union.y0 - margin_px)
    x1 = min(frame_width, union.x1 + margin_px)
    y1 = min(frame_height, union.y1 + margin_px)

    pitch_x, pitch_y = _resolve_mosaic_pitch(mosaic_pitch)
    align_x = _axis_snap_unit(align_multiple, pitch_x, frame_width) if mosaic_pitch is not None else align_multiple
    align_y = _axis_snap_unit(align_multiple, pitch_y, frame_height) if mosaic_pitch is not None else align_multiple

    x0, x1 = _align_span_1d(x0, x1, frame_width, align_x)
    y0, y1 = _align_span_1d(y0, y1, frame_height, align_y)
    return CropRect(x0, y0, x1, y1)


def validate_rgb_frame(
    frame: Any,
    *,
    expected_hw: tuple[int, int] | None = None,
    label: str = "frame",
) -> Any:
    """Validate that ``frame`` is a 3D uint8 RGB array ``(H, W, 3)``."""
    np = _require_numpy()
    if not isinstance(frame, np.ndarray):
        raise RestoreContractError(f"{label} must be a numpy.ndarray, got {type(frame).__name__}")
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise RestoreContractError(f"{label} must have shape (H, W, 3), got {frame.shape}")
    if frame.dtype != np.uint8:
        raise RestoreContractError(f"{label} must have dtype uint8, got {frame.dtype}")
    if frame.shape[0] <= 0 or frame.shape[1] <= 0:
        raise RestoreContractError(f"{label} dimensions must be positive, got {frame.shape}")
    if expected_hw is not None and (frame.shape[0], frame.shape[1]) != expected_hw:
        raise RestoreContractError(
            f"{label} spatial shape {frame.shape[:2]} does not match expected {expected_hw}"
        )
    return frame


def extract_crop_stack(frames: Sequence[Any], crop_rect: CropRect) -> Any:
    """Extract a contiguous ``(N, H_crop, W_crop, 3)`` uint8 RGB crop stack."""
    np = _require_numpy()
    if not frames:
        raise RestoreContractError("cannot build crop stack from an empty frame list")

    first = validate_rgb_frame(frames[0], label="frame[0]")
    frame_h, frame_w = int(first.shape[0]), int(first.shape[1])
    if crop_rect.x1 > frame_w or crop_rect.y1 > frame_h:
        raise RestoreContractError(
            f"crop_rect {crop_rect.as_tuple()} exceeds frame bounds ({frame_w}, {frame_h})"
        )

    crops = []
    for idx, frame in enumerate(frames):
        arr = validate_rgb_frame(frame, expected_hw=(frame_h, frame_w), label=f"frame[{idx}]")
        crop = arr[crop_rect.y0 : crop_rect.y1, crop_rect.x0 : crop_rect.x1, :]
        crops.append(crop)

    stack = np.stack(crops, axis=0)
    return np.ascontiguousarray(stack, dtype=np.uint8)


def _rasterize_polygon_mask(np: Any, shape: PolygonShape, crop_rect: CropRect) -> Any:
    """Deterministic even-odd ray-casting rasterization in crop coordinates."""
    h, w = crop_rect.height, crop_rect.width
    pts = [(float(x) - crop_rect.x0, float(y) - crop_rect.y0) for x, y in shape.points]
    ys = (np.arange(h, dtype=np.float64) + 0.5)[:, None]
    xs = (np.arange(w, dtype=np.float64) + 0.5)[None, :]
    inside = np.zeros((h, w), dtype=bool)
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        cond_y = (y1 > ys) != (y2 > ys)
        if not np.any(cond_y):
            continue
        dy = y2 - y1
        if dy == 0.0:
            continue
        x_int = (x2 - x1) * (ys - y1) / dy + x1
        inside ^= cond_y & (xs < x_int)
    return inside


def _polygon_feather_alpha(
    np: Any,
    inside: Any,
    feather_px: int,
    *,
    mode: FeatherMode = "raised_cosine",
    sigma_px: float | None = None,
) -> Any:
    """Compute raised-cosine or Gaussian outward feather for a boolean mask without scipy/cv2."""
    h, w = inside.shape
    if feather_px <= 0:
        return inside.astype(np.float32)
    alpha = inside.astype(np.float32)
    ys, xs = np.nonzero(inside)
    if ys.size == 0:
        return alpha
    # Fast exact bounded Euclidean distance for small masks; separable Chebyshev fallback for huge ones.
    dist_sq = np.full((h, w), float(feather_px * feather_px + 1), dtype=np.float32)
    dist_sq[inside] = 0.0
    # Compute only on the feather band around the mask via shifted windows.
    min_y = max(0, int(ys.min()) - feather_px)
    max_y = min(h, int(ys.max()) + feather_px + 1)
    min_x = max(0, int(xs.min()) - feather_px)
    max_x = min(w, int(xs.max()) + feather_px + 1)
    sub_in = inside[min_y:max_y, min_x:max_x]
    sub_d2 = dist_sq[min_y:max_y, min_x:max_x]
    sh, sw = sub_in.shape
    for dy in range(-feather_px, feather_px + 1):
        max_dx = int(math.isqrt(feather_px * feather_px - dy * dy))
        src_y0 = max(0, -dy)
        src_y1 = min(sh, sh - dy)
        dst_y0 = max(0, dy)
        dst_y1 = min(sh, sh + dy)
        if src_y1 <= src_y0:
            continue
        for dx in range(-max_dx, max_dx + 1):
            if dx == 0 and dy == 0:
                continue
            d2 = float(dx * dx + dy * dy)
            src_x0 = max(0, -dx)
            src_x1 = min(sw, sw - dx)
            dst_x0 = max(0, dx)
            dst_x1 = min(sw, sw + dx)
            if src_x1 <= src_x0:
                continue
            hit = sub_in[src_y0:src_y1, src_x0:src_x1]
            view = sub_d2[dst_y0:dst_y1, dst_x0:dst_x1]
            np.minimum(view, np.where(hit, d2, view), out=view)
    dist = np.sqrt(dist_sq)
    return _distance_to_alpha_np(np, dist, feather_px, mode=mode, sigma_px=sigma_px)


def _apply_interior_border_taper(
    np: Any,
    alpha: Any,
    crop_rect: CropRect,
    frame_width: int,
    frame_height: int,
    feather_px: int,
) -> Any:
    """Guarantee zero hard seam along crop edges that lie strictly inside the frame."""
    if feather_px <= 0:
        return alpha
    h, w = alpha.shape
    out = alpha
    if crop_rect.x0 > 0:
        width = min(feather_px, w)
        ramp = (0.5 - 0.5 * np.cos(np.pi * np.arange(width, dtype=np.float32) / float(width)))[None, :]
        out[:, :width] *= ramp
    if crop_rect.x1 < frame_width:
        width = min(feather_px, w)
        ramp = (0.5 - 0.5 * np.cos(np.pi * np.arange(width - 1, -1, -1, dtype=np.float32) / float(width)))[None, :]
        out[:, w - width :] *= ramp
    if crop_rect.y0 > 0:
        height = min(feather_px, h)
        ramp = (0.5 - 0.5 * np.cos(np.pi * np.arange(height, dtype=np.float32) / float(height)))[:, None]
        out[:height, :] *= ramp
    if crop_rect.y1 < frame_height:
        height = min(feather_px, h)
        ramp = (0.5 - 0.5 * np.cos(np.pi * np.arange(height - 1, -1, -1, dtype=np.float32) / float(height)))[:, None]
        out[h - height :, :] *= ramp
    return out


def _distance_to_alpha_np(
    np: Any,
    dist: Any,
    feather_px: int,
    *,
    mode: FeatherMode = "raised_cosine",
    sigma_px: float | None = None,
) -> Any:
    if mode not in VALID_FEATHER_MODES:
        raise RestoreContractError(f"feather mode must be one of {sorted(VALID_FEATHER_MODES)}; got {mode!r}")
    if feather_px <= 0:
        return (dist <= 0.0).astype(np.float32)
    f = float(feather_px)
    if mode == "raised_cosine":
        t = np.clip(1.0 - dist / f, 0.0, 1.0)
        return (0.5 - 0.5 * np.cos(np.pi * t)).astype(np.float32)
    # Truncated, renormalized Gaussian ramp: strictly 1.0 inside, strictly 0.0 at dist >= feather_px.
    sigma = f / 2.5 if sigma_px is None else float(sigma_px)
    if not math.isfinite(sigma) or sigma <= 0.0:
        raise RestoreContractError("sigma_px must be a positive finite number")
    g_edge = math.exp(-0.5 * (f / sigma) ** 2)
    denom = max(1e-7, 1.0 - g_edge)
    g = np.exp(-0.5 * np.square(np.minimum(dist, f) / sigma))
    alpha = np.where(dist <= 0.0, 1.0, np.where(dist >= f, 0.0, (g - g_edge) / denom))
    return np.clip(alpha, 0.0, 1.0).astype(np.float32)


def _ramp_1d_np(np: Any, length: int, border_px: int, mode: FeatherMode, sigma_px: float | None) -> Any:
    if border_px <= 0:
        return np.ones(length, dtype=np.float32)
    if length == 1:
        return np.ones(1, dtype=np.float32)
    if length == 2:
        return np.full(2, 0.5, dtype=np.float32)
    eff = min(border_px, max(1, length // 2))
    coords = np.arange(length, dtype=np.float32)
    edge_dist = np.minimum(coords, (length - 1) - coords)
    if eff <= 1:
        ramp = np.where(edge_dist <= 0.0, 0.0, 1.0).astype(np.float32)
        return ramp
    d = np.clip(float(eff) - edge_dist, 0.0, float(eff))
    return _distance_to_alpha_np(np, d, eff, mode=mode, sigma_px=sigma_px)


def build_2d_raised_cosine_window(
    height: int,
    width: int,
    *,
    border_px: int | None = None,
    mode: FeatherMode = "raised_cosine",
    sigma_px: float | None = None,
) -> Any:
    """Build a separable 2D raised-cosine (Hann-like) or Gaussian border window ``(H, W, 1)``.

    Guarantees smooth C1 tapering to ``0.0`` at all four outer borders with
    plateau ``1.0`` in the interior beyond ``border_px``.
    """

    np = _require_numpy()
    if height <= 0 or width <= 0:
        raise RestoreContractError("window dimensions must be positive")
    if mode not in VALID_FEATHER_MODES:
        raise RestoreContractError(f"feather mode must be one of {sorted(VALID_FEATHER_MODES)}; got {mode!r}")
    if border_px is None:
        resolved_border = max(1, min(DEFAULT_ROI_PAD_PX, min(height, width) // 4))
    else:
        if isinstance(border_px, bool) or not isinstance(border_px, int) or border_px < 0:
            raise RestoreContractError("border_px must be a non-negative integer")
        resolved_border = border_px
    wy = _ramp_1d_np(np, height, resolved_border, mode, sigma_px)
    wx = _ramp_1d_np(np, width, resolved_border, mode, sigma_px)
    window = (wy[:, None] * wx[None, :]).astype(np.float32)
    return np.clip(window, 0.0, 1.0)[..., None]


def build_feather_mask(
    crop_rect: CropRect,
    boxes: Sequence[CropRect],
    *,
    frame_width: int,
    frame_height: int,
    feather_px: int = 16,
    polygons: Sequence[PolygonShape] = (),
    mode: FeatherMode = "raised_cosine",
    sigma_px: float | None = None,
) -> Any:
    """Build a deterministic float32 feather mask of shape ``(H_crop, W_crop, 1)``.

    Supports ``mode="raised_cosine"`` (default C1 Hann-like transition) and
    ``mode="gaussian"`` (truncated normalized Gaussian transition).
    Every pixel inside an active ROI receives ``1.0`` (unless attenuated by an
    interior crop edge when ``margin_px < feather_px``), and every pixel at
    Euclidean distance ``>= feather_px`` outside receives exact ``0.0``.
    """
    np = _require_numpy()
    if feather_px < 0:
        raise RestoreContractError("feather_px must be non-negative")
    if mode not in VALID_FEATHER_MODES:
        raise RestoreContractError(f"feather mode must be one of {sorted(VALID_FEATHER_MODES)}; got {mode!r}")
    h, w = crop_rect.height, crop_rect.width
    alpha = np.zeros((h, w), dtype=np.float32)

    ys = np.arange(h, dtype=np.float32)[:, None]
    xs = np.arange(w, dtype=np.float32)[None, :]

    for box in boxes:
        lx0 = max(0, box.x0 - crop_rect.x0)
        ly0 = max(0, box.y0 - crop_rect.y0)
        lx1 = min(w, box.x1 - crop_rect.x0)
        ly1 = min(h, box.y1 - crop_rect.y0)
        if lx1 <= lx0 or ly1 <= ly0:
            continue
        if feather_px == 0:
            alpha[ly0:ly1, lx0:lx1] = 1.0
            continue
        dx = np.maximum(np.maximum(float(lx0) - xs, xs - float(lx1 - 1)), 0.0)
        dy = np.maximum(np.maximum(float(ly0) - ys, ys - float(ly1 - 1)), 0.0)
        dist = np.hypot(dx, dy)
        rect_alpha = _distance_to_alpha_np(np, dist, feather_px, mode=mode, sigma_px=sigma_px)
        np.maximum(alpha, rect_alpha, out=alpha)

    for poly in polygons:
        inside = _rasterize_polygon_mask(np, poly, crop_rect)
        if np.any(inside):
            poly_alpha = _polygon_feather_alpha(np, inside, feather_px, mode=mode, sigma_px=sigma_px)
            np.maximum(alpha, poly_alpha, out=alpha)

    alpha = _apply_interior_border_taper(np, alpha, crop_rect, frame_width, frame_height, feather_px)
    np.clip(alpha, 0.0, 1.0, out=alpha)
    return alpha[..., None]


def _distance_to_alpha_torch(
    torch: Any,
    dist: Any,
    feather_px: int,
    *,
    mode: FeatherMode = "raised_cosine",
    sigma_px: float | None = None,
) -> Any:
    if mode not in VALID_FEATHER_MODES:
        raise RestoreContractError(f"feather mode must be one of {sorted(VALID_FEATHER_MODES)}; got {mode!r}")
    if feather_px <= 0:
        return (dist <= 0.0).to(dtype=dist.dtype)
    f = float(feather_px)
    if mode == "raised_cosine":
        t = torch.clamp(1.0 - dist / f, 0.0, 1.0)
        return 0.5 - 0.5 * torch.cos(math.pi * t)
    sigma = f / 2.5 if sigma_px is None else float(sigma_px)
    if not math.isfinite(sigma) or sigma <= 0.0:
        raise RestoreContractError("sigma_px must be a positive finite number")
    g_edge = math.exp(-0.5 * (f / sigma) ** 2)
    denom = max(1e-7, 1.0 - g_edge)
    g = torch.exp(-0.5 * torch.square(torch.clamp_max(dist, f) / sigma))
    raw = (g - g_edge) / denom
    zeros = torch.zeros_like(dist)
    ones = torch.ones_like(dist)
    return torch.clamp(torch.where(dist <= 0.0, ones, torch.where(dist >= f, zeros, raw)), 0.0, 1.0)


def _ramp_1d_torch(torch: Any, length: int, border_px: int, mode: FeatherMode, sigma_px: float | None, device: Any, dtype: Any) -> Any:
    if border_px <= 0:
        return torch.ones(length, device=device, dtype=dtype)
    if length == 1:
        return torch.ones(1, device=device, dtype=dtype)
    if length == 2:
        return torch.full((2,), 0.5, device=device, dtype=dtype)
    eff = min(border_px, max(1, length // 2))
    coords = torch.arange(length, device=device, dtype=dtype)
    edge_dist = torch.minimum(coords, (length - 1) - coords)
    if eff <= 1:
        return torch.where(edge_dist <= 0.0, torch.zeros_like(edge_dist), torch.ones_like(edge_dist))
    d = torch.clamp(float(eff) - edge_dist, 0.0, float(eff))
    return _distance_to_alpha_torch(torch, d, eff, mode=mode, sigma_px=sigma_px)


def build_2d_raised_cosine_window_torch(
    height: int,
    width: int,
    *,
    border_px: int | None = None,
    mode: FeatherMode = "raised_cosine",
    sigma_px: float | None = None,
    device: Any = None,
    dtype: Any = None,
) -> Any:
    """Build a zero-copy PyTorch 2D feather window of shape ``(1, 1, H, W)``."""

    import torch

    if height <= 0 or width <= 0:
        raise RestoreContractError("window dimensions must be positive")
    if mode not in VALID_FEATHER_MODES:
        raise RestoreContractError(f"feather mode must be one of {sorted(VALID_FEATHER_MODES)}; got {mode!r}")
    resolved_dtype = torch.float32 if dtype is None else dtype
    if border_px is None:
        resolved_border = max(1, min(DEFAULT_ROI_PAD_PX, min(height, width) // 4))
    else:
        if isinstance(border_px, bool) or not isinstance(border_px, int) or border_px < 0:
            raise RestoreContractError("border_px must be a non-negative integer")
        resolved_border = border_px
    wy = _ramp_1d_torch(torch, height, resolved_border, mode, sigma_px, device, resolved_dtype)
    wx = _ramp_1d_torch(torch, width, resolved_border, mode, sigma_px, device, resolved_dtype)
    return torch.clamp(wy[:, None] * wx[None, :], 0.0, 1.0).unsqueeze(0).unsqueeze(0)


def build_feather_mask_torch(
    crop_rect: CropRect,
    boxes: Sequence[CropRect],
    *,
    frame_width: int,
    frame_height: int,
    feather_px: int = 16,
    mode: FeatherMode = "raised_cosine",
    sigma_px: float | None = None,
    device: Any = None,
    dtype: Any = None,
) -> Any:
    """Build an on-device PyTorch feather mask of shape ``(1, 1, H_crop, W_crop)``."""

    import torch

    if feather_px < 0:
        raise RestoreContractError("feather_px must be non-negative")
    if mode not in VALID_FEATHER_MODES:
        raise RestoreContractError(f"feather mode must be one of {sorted(VALID_FEATHER_MODES)}; got {mode!r}")
    resolved_dtype = torch.float32 if dtype is None else dtype
    h, w = crop_rect.height, crop_rect.width
    alpha = torch.zeros((h, w), device=device, dtype=resolved_dtype)
    ys = torch.arange(h, device=device, dtype=resolved_dtype)[:, None]
    xs = torch.arange(w, device=device, dtype=resolved_dtype)[None, :]
    zeros = torch.zeros((1,), device=device, dtype=resolved_dtype)

    for box in boxes:
        lx0 = max(0, box.x0 - crop_rect.x0)
        ly0 = max(0, box.y0 - crop_rect.y0)
        lx1 = min(w, box.x1 - crop_rect.x0)
        ly1 = min(h, box.y1 - crop_rect.y0)
        if lx1 <= lx0 or ly1 <= ly0:
            continue
        if feather_px == 0:
            alpha[ly0:ly1, lx0:lx1] = 1.0
            continue
        dx = torch.maximum(torch.maximum(float(lx0) - xs, xs - float(lx1 - 1)), zeros)
        dy = torch.maximum(torch.maximum(float(ly0) - ys, ys - float(ly1 - 1)), zeros)
        dist = torch.hypot(dx, dy)
        rect_alpha = _distance_to_alpha_torch(torch, dist, feather_px, mode=mode, sigma_px=sigma_px)
        alpha = torch.maximum(alpha, rect_alpha)

    if feather_px > 0:
        if crop_rect.x0 > 0:
            rw = min(feather_px, w)
            t = torch.arange(rw, device=device, dtype=resolved_dtype) / float(rw)
            ramp = (0.5 - 0.5 * torch.cos(math.pi * t))[None, :]
            alpha[:, :rw] = alpha[:, :rw] * ramp
        if crop_rect.x1 < frame_width:
            rw = min(feather_px, w)
            t = torch.arange(rw - 1, -1, -1, device=device, dtype=resolved_dtype) / float(rw)
            ramp = (0.5 - 0.5 * torch.cos(math.pi * t))[None, :]
            alpha[:, w - rw :] = alpha[:, w - rw :] * ramp
        if crop_rect.y0 > 0:
            rh = min(feather_px, h)
            t = torch.arange(rh, device=device, dtype=resolved_dtype) / float(rh)
            ramp = (0.5 - 0.5 * torch.cos(math.pi * t))[:, None]
            alpha[:rh, :] = alpha[:rh, :] * ramp
        if crop_rect.y1 < frame_height:
            rh = min(feather_px, h)
            t = torch.arange(rh - 1, -1, -1, device=device, dtype=resolved_dtype) / float(rh)
            ramp = (0.5 - 0.5 * torch.cos(math.pi * t))[:, None]
            alpha[h - rh :, :] = alpha[h - rh :, :] * ramp

    return torch.clamp(alpha, 0.0, 1.0).unsqueeze(0).unsqueeze(0)


def composite_crop_into_frame_torch(
    original_frame: Any,
    restored_crop: Any,
    crop_rect: CropRect,
    alpha_mask: Any | None = None,
    *,
    feather_px: int = 16,
    mode: FeatherMode = "raised_cosine",
    sigma_px: float | None = None,
    validate_mask: bool = False,
) -> Any:
    """Composite a PyTorch ROI crop ``[B, 3, H_c, W_c]`` or ``[3, H_c, W_c]`` with zero CPU copy.

    Preserves device, dtype, and tensor rank; never mutates ``original_frame``.
    If ``alpha_mask`` is omitted, builds a smooth 2D interior-border feather
    mask on ``original_frame.device`` automatically.
    """

    import torch

    if original_frame.ndim == 3:
        if original_frame.shape[0] != 3:
            raise RestoreContractError(f"original_frame tensor must be [3, H, W] or [B, 3, H, W], got {tuple(original_frame.shape)}")
        orig_4d = original_frame.unsqueeze(0)
        squeeze_out = True
    elif original_frame.ndim == 4 and original_frame.shape[1] == 3:
        orig_4d = original_frame
        squeeze_out = False
    else:
        raise RestoreContractError(f"original_frame tensor must be [3, H, W] or [B, 3, H, W], got {tuple(original_frame.shape)}")

    if restored_crop.ndim == 3:
        if restored_crop.shape[0] != 3:
            raise RestoreContractError(f"restored_crop tensor must be [3, H_c, W_c] or [B, 3, H_c, W_c], got {tuple(restored_crop.shape)}")
        rest_4d = restored_crop.unsqueeze(0)
    elif restored_crop.ndim == 4 and restored_crop.shape[1] == 3:
        rest_4d = restored_crop
    else:
        raise RestoreContractError(f"restored_crop tensor must be [3, H_c, W_c] or [B, 3, H_c, W_c], got {tuple(restored_crop.shape)}")

    if rest_4d.device != orig_4d.device:
        raise RestoreContractError(f"device mismatch: original={orig_4d.device}, restored={rest_4d.device}")
    b, _, frame_h, frame_w = orig_4d.shape
    if rest_4d.shape[0] != b:
        raise RestoreContractError(f"batch mismatch: original={b}, restored={rest_4d.shape[0]}")
    if crop_rect.x1 > frame_w or crop_rect.y1 > frame_h:
        raise RestoreContractError(
            f"crop_rect {crop_rect.as_tuple()} exceeds frame bounds ({frame_w}, {frame_h})"
        )
    if rest_4d.shape[2] != crop_rect.height or rest_4d.shape[3] != crop_rect.width:
        raise RestoreContractError(
            f"restored_crop shape {tuple(rest_4d.shape[2:])} does not match crop {(crop_rect.height, crop_rect.width)}"
        )

    blend_dtype = orig_4d.dtype if orig_4d.is_floating_point() else torch.float32
    if alpha_mask is None:
        mask_4d = build_feather_mask_torch(
            crop_rect,
            [crop_rect],
            frame_width=frame_w,
            frame_height=frame_h,
            feather_px=feather_px,
            mode=mode,
            sigma_px=sigma_px,
            device=orig_4d.device,
            dtype=blend_dtype,
        )
    else:
        if alpha_mask.device != orig_4d.device:
            raise RestoreContractError(f"alpha_mask device {alpha_mask.device} != frame device {orig_4d.device}")
        if alpha_mask.ndim == 2:
            mask_4d = alpha_mask.unsqueeze(0).unsqueeze(0)
        elif alpha_mask.ndim == 3:
            if alpha_mask.shape[0] == 1:
                mask_4d = alpha_mask.unsqueeze(0)
            elif alpha_mask.shape[0] == b:
                mask_4d = alpha_mask.unsqueeze(1)
            else:
                raise RestoreContractError(f"alpha_mask shape {tuple(alpha_mask.shape)} incompatible with batch {b}")
        elif alpha_mask.ndim == 4 and alpha_mask.shape[1] == 1 and alpha_mask.shape[0] in (1, b):
            mask_4d = alpha_mask
        else:
            raise RestoreContractError(f"alpha_mask shape {tuple(alpha_mask.shape)} is invalid")
        if tuple(mask_4d.shape[2:]) != (crop_rect.height, crop_rect.width):
            raise RestoreContractError(
                f"alpha_mask spatial shape {tuple(mask_4d.shape[2:])} != crop {(crop_rect.height, crop_rect.width)}"
            )
        mask_4d = mask_4d.to(dtype=blend_dtype)
        if validate_mask:
            if not bool(torch.isfinite(mask_4d).all().item()):
                raise RestoreContractError("alpha_mask contains non-finite values")
            if float(mask_4d.min().item()) < 0.0 or float(mask_4d.max().item()) > 1.0:
                raise RestoreContractError("alpha_mask values must lie within [0.0, 1.0]")

    out = orig_4d.clone()
    orig_patch = orig_4d[:, :, crop_rect.y0 : crop_rect.y1, crop_rect.x0 : crop_rect.x1]
    if orig_4d.is_floating_point():
        rest_f = rest_4d.to(dtype=blend_dtype)
        blended = orig_patch * (1.0 - mask_4d) + rest_f * mask_4d
        blended = torch.where(mask_4d == 0.0, orig_patch, torch.where(mask_4d == 1.0, rest_f, blended))
        out[:, :, crop_rect.y0 : crop_rect.y1, crop_rect.x0 : crop_rect.x1] = blended
    else:
        orig_f = orig_patch.to(dtype=torch.float32)
        rest_f = rest_4d.to(dtype=torch.float32)
        blended = torch.round(orig_f * (1.0 - mask_4d) + rest_f * mask_4d).clamp(0.0, 255.0).to(dtype=orig_4d.dtype)
        blended = torch.where(mask_4d == 0.0, orig_patch, torch.where(mask_4d == 1.0, rest_4d.to(dtype=orig_4d.dtype), blended))
        out[:, :, crop_rect.y0 : crop_rect.y1, crop_rect.x0 : crop_rect.x1] = blended
    return out.squeeze(0) if squeeze_out else out


def composite_crop_into_frame(
    original_frame: Any,
    restored_crop: Any,
    crop_rect: CropRect,
    alpha_mask: Any,
) -> Any:
    """Composite a validated restored RGB crop back onto a copy of ``original_frame``.

    Supports both legacy NumPy ``uint8 (H, W, 3)`` arrays and zero-copy PyTorch
    ``[B, 3, H, W]`` / ``[3, H, W]`` tensors on CPU or CUDA.
    Never mutates ``original_frame``. Pixels outside ``crop_rect`` and pixels
    where ``alpha_mask == 0.0`` remain bit-for-bit identical to ``original_frame``.
    """
    if _is_torch_tensor(original_frame):
        return composite_crop_into_frame_torch(original_frame, restored_crop, crop_rect, alpha_mask)
    np = _require_numpy()
    orig = validate_rgb_frame(original_frame, label="original_frame")
    frame_h, frame_w = int(orig.shape[0]), int(orig.shape[1])
    if crop_rect.x1 > frame_w or crop_rect.y1 > frame_h:
        raise RestoreContractError(
            f"crop_rect {crop_rect.as_tuple()} exceeds frame bounds ({frame_w}, {frame_h})"
        )
    rest = validate_rgb_frame(
        restored_crop,
        expected_hw=(crop_rect.height, crop_rect.width),
        label="restored_crop",
    )

    if not isinstance(alpha_mask, np.ndarray):
        raise RestoreContractError(f"alpha_mask must be a numpy.ndarray, got {type(alpha_mask).__name__}")
    if alpha_mask.ndim == 2:
        mask = alpha_mask[..., None]
    elif alpha_mask.ndim == 3 and alpha_mask.shape[2] == 1:
        mask = alpha_mask
    else:
        raise RestoreContractError(f"alpha_mask must have shape (H, W, 1) or (H, W), got {alpha_mask.shape}")
    if mask.shape[:2] != (crop_rect.height, crop_rect.width):
        raise RestoreContractError(
            f"alpha_mask shape {mask.shape[:2]} does not match crop shape {(crop_rect.height, crop_rect.width)}"
        )
    mask_f = mask.astype(np.float32, copy=False)
    if not bool(np.all(np.isfinite(mask_f))):
        raise RestoreContractError("alpha_mask contains non-finite values")
    if float(mask_f.min()) < 0.0 or float(mask_f.max()) > 1.0:
        raise RestoreContractError("alpha_mask values must lie within [0.0, 1.0]")

    out = orig.copy()
    orig_patch = orig[crop_rect.y0 : crop_rect.y1, crop_rect.x0 : crop_rect.x1, :]
    blended = orig_patch.astype(np.float32) * (1.0 - mask_f) + rest.astype(np.float32) * mask_f
    rounded = np.rint(blended).clip(0.0, 255.0).astype(np.uint8)
    # Guarantee bit-for-bit preservation wherever mask is strictly 0.0 or 1.0.
    zero = mask_f[..., 0] == 0.0
    one = mask_f[..., 0] == 1.0
    rounded[zero] = orig_patch[zero]
    rounded[one] = rest[one]
    out[crop_rect.y0 : crop_rect.y1, crop_rect.x0 : crop_rect.x1, :] = rounded
    return out
