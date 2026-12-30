"""Deterministic ROI resolution, same-shape temporal cropping, and feathered compositing."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from nirmal.core.models import PolygonShape, RectShape, SpanRecord

from .types import CropRect, RestoreContractError, RestoreUnavailableError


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


def compute_window_crop_rect(
    per_frame_boxes: Sequence[tuple[Sequence[CropRect], Sequence[PolygonShape]]],
    frame_width: int,
    frame_height: int,
    *,
    margin_px: int = 16,
    align_multiple: int = 1,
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

    x0, x1 = _align_span_1d(x0, x1, frame_width, align_multiple)
    y0, y1 = _align_span_1d(y0, y1, frame_height, align_multiple)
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


def _polygon_feather_alpha(np: Any, inside: Any, feather_px: int) -> Any:
    """Compute raised-cosine outward feather for a boolean mask without scipy/cv2."""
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
    t = np.clip(1.0 - dist / float(feather_px), 0.0, 1.0)
    return (0.5 - 0.5 * np.cos(np.pi * t)).astype(np.float32)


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


def build_feather_mask(
    crop_rect: CropRect,
    boxes: Sequence[CropRect],
    *,
    frame_width: int,
    frame_height: int,
    feather_px: int = 16,
    polygons: Sequence[PolygonShape] = (),
) -> Any:
    """Build a deterministic float32 raised-cosine feather mask of shape ``(H_crop, W_crop, 1)``.

    Every pixel inside an active ROI rectangle or polygon receives weight
    ``1.0`` (unless attenuated by an interior crop edge when ``margin_px < feather_px``),
    every pixel at Euclidean distance ``>= feather_px`` outside the active ROIs
    receives exact ``0.0``, and intermediate pixels follow a smooth C1
    raised-cosine transition.
    """
    np = _require_numpy()
    if feather_px < 0:
        raise RestoreContractError("feather_px must be non-negative")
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
        t = np.clip(1.0 - dist / float(feather_px), 0.0, 1.0)
        rect_alpha = (0.5 - 0.5 * np.cos(np.pi * t)).astype(np.float32)
        np.maximum(alpha, rect_alpha, out=alpha)

    for poly in polygons:
        inside = _rasterize_polygon_mask(np, poly, crop_rect)
        if np.any(inside):
            poly_alpha = _polygon_feather_alpha(np, inside, feather_px)
            np.maximum(alpha, poly_alpha, out=alpha)

    alpha = _apply_interior_border_taper(np, alpha, crop_rect, frame_width, frame_height, feather_px)
    np.clip(alpha, 0.0, 1.0, out=alpha)
    return alpha[..., None]


def composite_crop_into_frame(
    original_frame: Any,
    restored_crop: Any,
    crop_rect: CropRect,
    alpha_mask: Any,
) -> Any:
    """Composite a validated restored RGB crop back onto a copy of ``original_frame``.

    Never mutates ``original_frame``. Pixels outside ``crop_rect`` and pixels
    where ``alpha_mask == 0.0`` remain bit-for-bit identical to ``original_frame``.
    """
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
