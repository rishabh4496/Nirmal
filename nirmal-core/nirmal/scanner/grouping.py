"""Deterministic positive-span grouping, shot barriers, and ROI smoothing."""

from __future__ import annotations

import bisect
import math
import uuid
from collections import defaultdict
from collections.abc import Callable, Mapping
from typing import Any, Iterable, Literal, Sequence

from .types import Box, Detection, POSITIVE_SPAN_KINDS, PositiveSpanKind, ScanSpan

CoverageMode = Literal["auto_spans", "manual_brush", "full_frame"]
COVERAGE_MODES: frozenset[str] = frozenset({"auto_spans", "manual_brush", "full_frame"})
PROPAGATE_MODES: frozenset[str] = frozenset({"none", "bbox_track", "optical_flow"})


def validate_coverage_mode(mode: str) -> CoverageMode:
    """Validate and return one of ``auto_spans``, ``manual_brush``, or ``full_frame``."""

    if not isinstance(mode, str) or mode not in COVERAGE_MODES:
        raise ValueError(
            f"coverage_mode must be one of {sorted(COVERAGE_MODES)}; got {mode!r}"
        )
    return mode  # type: ignore[return-value]


def apply_span_toggles(
    spans: Sequence[ScanSpan],
    *,
    include_span_ids: Iterable[str] | None = None,
    exclude_span_ids: Iterable[str] | None = None,
) -> tuple[ScanSpan, ...]:
    """Apply user include/exclude toggles to auto-detected spans.

    ``exclude_span_ids`` always takes precedence over ``include_span_ids``.
    Clean passthrough spans remain untouched so frame partitioning stays valid.
    """

    include_set = frozenset(include_span_ids) if include_span_ids is not None else None
    exclude_set = frozenset(exclude_span_ids) if exclude_span_ids is not None else frozenset()
    output: list[ScanSpan] = []
    for span in spans:
        if span.kind == "clean_passthrough":
            output.append(span)
            continue
        if span.span_id in exclude_set:
            state = "disabled"
        elif include_set is not None:
            state = "enabled" if span.span_id in include_set else "disabled"
        else:
            state = span.state
        if state == span.state:
            output.append(span)
        else:
            output.append(ScanSpan(
                span_id=span.span_id,
                start_frame=span.start_frame,
                end_frame=span.end_frame,
                kind=span.kind,
                state=state,
                shot_id=span.shot_id,
                confidence=span.confidence,
                rois=span.rois,
                context_start_frame=span.context_start_frame,
                context_end_frame=span.context_end_frame,
                retry_count=span.retry_count,
            ))
    return tuple(output)


def _normalize_stroke(
    stroke: Mapping[str, Any],
    *,
    frame_count: int | None = None,
) -> dict[str, Any]:
    points_raw = stroke.get("points")
    if not isinstance(points_raw, Sequence) or isinstance(points_raw, (str, bytes)) or not points_raw:
        raise ValueError("manual brush stroke requires a non-empty points sequence")
    points: list[tuple[float, float]] = []
    for pt in points_raw:
        if not isinstance(pt, Sequence) or isinstance(pt, (str, bytes)) or len(pt) != 2:
            raise ValueError("each brush stroke point must be a (x, y) normalized pair")
        nx, ny = float(pt[0]), float(pt[1])
        if not (math.isfinite(nx) and math.isfinite(ny)) or not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
            raise ValueError("brush stroke point coordinates must be finite and within [0, 1]")
        points.append((nx, ny))

    radius_px = float(stroke.get("radius_px", 0.0))
    if isinstance(stroke.get("radius_px"), bool) or not math.isfinite(radius_px) or radius_px <= 0.0:
        raise ValueError("manual brush stroke radius_px must be positive and finite")

    frame_index = stroke.get("frame_index", 0)
    if type(frame_index) is not int or frame_index < 0:
        raise ValueError("manual brush stroke frame_index must be a non-negative integer")
    if frame_count is not None and frame_index >= frame_count:
        raise ValueError("manual brush stroke frame_index is outside the source frame count")

    start_raw = stroke.get("start_frame")
    end_raw = stroke.get("end_frame")
    start_frame = frame_index if start_raw is None else start_raw
    end_frame = frame_index if end_raw is None else end_raw
    if type(start_frame) is not int or type(end_frame) is not int or start_frame < 0 or end_frame < start_frame:
        raise ValueError("manual brush stroke start_frame/end_frame must form a valid inclusive range")
    if frame_count is not None:
        start_frame = min(start_frame, frame_count - 1)
        end_frame = min(end_frame, frame_count - 1)
        if end_frame < start_frame:
            start_frame = end_frame = frame_index

    propagate_mode = stroke.get("propagate_mode", "none")
    if not isinstance(propagate_mode, str) or propagate_mode not in PROPAGATE_MODES:
        raise ValueError(f"propagate_mode must be one of {sorted(PROPAGATE_MODES)}; got {propagate_mode!r}")

    stroke_id = str(stroke.get("stroke_id") or "")
    erase = bool(stroke.get("erase", False))
    return {
        "stroke_id": stroke_id,
        "frame_index": frame_index,
        "start_frame": start_frame,
        "end_frame": end_frame,
        "propagate_mode": propagate_mode,
        "points": tuple(points),
        "radius_px": radius_px,
        "erase": erase,
    }


def brush_stroke_to_box(
    stroke: Mapping[str, Any],
    frame_width: int,
    frame_height: int,
) -> Box | None:
    """Convert a normalized ``ManualBrushStroke`` into a clamped pixel ``Box``."""

    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("frame dimensions must be positive")
    parsed = _normalize_stroke(stroke)
    xs = [pt[0] * frame_width for pt in parsed["points"]]
    ys = [pt[1] * frame_height for pt in parsed["points"]]
    r = parsed["radius_px"]
    raw_box = Box(min(xs) - r, min(ys) - r, max(xs) + r, max(ys) + r)
    try:
        return raw_box.clamped(frame_width, frame_height)
    except ValueError:
        return None


def _stroke_distance_mask(
    xs: Any,
    ys: Any,
    points: Sequence[tuple[float, float]],
    frame_width: int,
    frame_height: int,
    radius_px: float,
) -> Any:
    import numpy as np

    r2 = radius_px * radius_px
    mask = np.zeros((frame_height, frame_width), dtype=bool)
    px_pts = [(pt[0] * frame_width, pt[1] * frame_height) for pt in points]
    if len(px_pts) == 1:
        cx, cy = px_pts[0]
        return ((xs - cx) ** 2 + (ys - cy) ** 2) <= r2
    for (x1, y1), (x2, y2) in zip(px_pts[:-1], px_pts[1:]):
        vx, vy = x2 - x1, y2 - y1
        seg_len2 = vx * vx + vy * vy
        if seg_len2 <= 1e-12:
            d2 = (xs - x1) ** 2 + (ys - y1) ** 2
        else:
            t = np.clip(((xs - x1) * vx + (ys - y1) * vy) / seg_len2, 0.0, 1.0)
            proj_x = x1 + t * vx
            proj_y = y1 + t * vy
            d2 = (xs - proj_x) ** 2 + (ys - proj_y) ** 2
        mask |= d2 <= r2
    return mask


def rasterize_brush_strokes_mask(
    strokes: Sequence[Mapping[str, Any]],
    frame_width: int,
    frame_height: int,
    *,
    frame_index: int | None = None,
) -> Any:
    """Rasterize ordered ``ManualBrushStroke`` payloads into an ``(H, W)`` bool mask.

    Additive strokes set pixels to ``True`` and ``erase=True`` strokes clear them
    in stroke order. When ``frame_index`` is supplied, only strokes covering
    that frame are applied.
    """

    import numpy as np

    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("frame dimensions must be positive")
    mask = np.zeros((frame_height, frame_width), dtype=bool)
    if not strokes:
        return mask
    ys = (np.arange(frame_height, dtype=np.float32) + 0.5)[:, None]
    xs = (np.arange(frame_width, dtype=np.float32) + 0.5)[None, :]
    for raw in strokes:
        parsed = _normalize_stroke(raw)
        if frame_index is not None and not (parsed["start_frame"] <= frame_index <= parsed["end_frame"]):
            continue
        stroke_mask = _stroke_distance_mask(
            xs, ys, parsed["points"], frame_width, frame_height, parsed["radius_px"]
        )
        if parsed["erase"]:
            mask &= ~stroke_mask
        else:
            mask |= stroke_mask
    return mask


def _mask_to_box(mask: Any) -> Box | None:
    import numpy as np

    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    return Box(float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))


def propagate_brush_bbox(
    anchor_box: Box,
    start_frame: int,
    end_frame: int,
    anchor_frame: int,
    *,
    target_box: Box | None = None,
    target_frame: int | None = None,
    frame_width: int,
    frame_height: int,
) -> dict[int, Box]:
    """Deterministically propagate/interpolate a brush bounding box across frames."""

    if start_frame < 0 or end_frame < start_frame:
        raise ValueError("invalid inclusive frame range")
    clamped_anchor = anchor_box.clamped(frame_width, frame_height)
    out: dict[int, Box] = {}
    if target_box is None or target_frame is None or target_frame == anchor_frame:
        for fi in range(start_frame, end_frame + 1):
            out[fi] = clamped_anchor
        return out

    clamped_target = target_box.clamped(frame_width, frame_height)
    lo_f, lo_b = (anchor_frame, clamped_anchor) if anchor_frame < target_frame else (target_frame, clamped_target)
    hi_f, hi_b = (target_frame, clamped_target) if anchor_frame < target_frame else (anchor_frame, clamped_anchor)
    span = float(hi_f - lo_f)
    for fi in range(start_frame, end_frame + 1):
        if fi <= lo_f:
            out[fi] = lo_b
        elif fi >= hi_f:
            out[fi] = hi_b
        else:
            t = (fi - lo_f) / span
            out[fi] = Box(
                lo_b.x0 + (hi_b.x0 - lo_b.x0) * t,
                lo_b.y0 + (hi_b.y0 - lo_b.y0) * t,
                lo_b.x1 + (hi_b.x1 - lo_b.x1) * t,
                lo_b.y1 + (hi_b.y1 - lo_b.y1) * t,
            ).clamped(frame_width, frame_height)
    return out


def _to_gray_f32(frame: Any) -> Any:
    import numpy as np

    arr = np.asarray(frame, dtype=np.float32)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return arr[..., 0] * 0.299 + arr[..., 1] * 0.587 + arr[..., 2] * 0.114
    raise ValueError("frames for optical_flow propagation must be HxW or HxWx3 arrays")


def _track_patch_sad(
    prev_gray: Any,
    next_gray: Any,
    box: Box,
    *,
    search_radius: int = 16,
) -> tuple[float, float]:
    """Estimate integer ``(dx, dy)`` motion of ``box`` using SAD block matching."""

    import numpy as np

    h, w = prev_gray.shape[:2]
    x0 = max(0, int(round(box.x0)))
    y0 = max(0, int(round(box.y0)))
    x1 = min(w, int(round(box.x1)))
    y1 = min(h, int(round(box.y1)))
    pw, ph = x1 - x0, y1 - y0
    if pw < 4 or ph < 4:
        return 0.0, 0.0

    # Downsample stride keeps large brush ROIs fast while preserving coarse-to-fine accuracy.
    step = max(1, min(pw, ph) // 32)
    template = prev_gray[y0:y1:step, x0:x1:step]
    th, tw = template.shape[:2]
    if float(np.std(template)) < 1e-3:
        return 0.0, 0.0

    best_dx = 0
    best_dy = 0
    best_err = float("inf")
    coarse_step = max(1, step)
    candidates: list[tuple[int, int]] = []
    for dy in range(-search_radius, search_radius + 1, coarse_step):
        ny0 = y0 + dy
        ny1 = ny0 + th * step
        if ny0 < 0 or ny0 + (th - 1) * step >= h:
            continue
        for dx in range(-search_radius, search_radius + 1, coarse_step):
            nx0 = x0 + dx
            nx1 = nx0 + tw * step
            if nx0 < 0 or nx0 + (tw - 1) * step >= w:
                continue
            cand = next_gray[ny0:ny1:step, nx0:nx1:step]
            if cand.shape != template.shape:
                continue
            err = float(np.mean(np.abs(cand - template)))
            if err < best_err - 1e-6:
                best_err = err
                best_dx = dx
                best_dy = dy
                candidates = [(dx, dy)]
            elif abs(err - best_err) <= 1e-6:
                candidates.append((dx, dy))
    if candidates:
        best_dx, best_dy = min(candidates, key=lambda d: d[0] * d[0] + d[1] * d[1])

    # Local 1-pixel refinement when coarse step > 1.
    if coarse_step > 1:
        base_dx, base_dy = best_dx, best_dy
        full_tpl = prev_gray[y0:y1, x0:x1]
        best_fine_err = float("inf")
        for dy in range(base_dy - coarse_step, base_dy + coarse_step + 1):
            ny0, ny1 = y0 + dy, y1 + dy
            if ny0 < 0 or ny1 > h:
                continue
            for dx in range(base_dx - coarse_step, base_dx + coarse_step + 1):
                nx0, nx1 = x0 + dx, x1 + dx
                if nx0 < 0 or nx1 > w:
                    continue
                cand = next_gray[ny0:ny1, nx0:nx1]
                err = float(np.mean(np.abs(cand - full_tpl)))
                if err < best_fine_err - 1e-6:
                    best_fine_err = err
                    best_dx, best_dy = dx, dy
    return float(best_dx), float(best_dy)


def _shift_box(box: Box, dx: float, dy: float, width: int, height: int) -> Box:
    bw = box.x1 - box.x0
    bh = box.y1 - box.y0
    nx0 = min(max(box.x0 + dx, 0.0), max(0.0, width - bw))
    ny0 = min(max(box.y0 + dy, 0.0), max(0.0, height - bh))
    return Box(nx0, ny0, nx0 + bw, ny0 + bh).clamped(width, height)


def propagate_brush_optical_flow(
    anchor_box: Box,
    anchor_frame: int,
    start_frame: int,
    end_frame: int,
    *,
    frames: Mapping[int, Any] | Callable[[int], Any | None] | None = None,
    frame_width: int,
    frame_height: int,
    search_radius: int = 16,
) -> dict[int, Box]:
    """Track a brush ROI box across ``[start_frame, end_frame]`` via SAD block matching.

    Falls back deterministically to holding the last known box whenever a frame
    is unavailable or no frame source is provided.
    """

    if start_frame < 0 or end_frame < start_frame:
        raise ValueError("invalid inclusive frame range")
    if search_radius < 1:
        raise ValueError("search_radius must be positive")
    anchor = anchor_box.clamped(frame_width, frame_height)
    result: dict[int, Box] = {anchor_frame: anchor}

    def _get_gray(fi: int):
        if frames is None:
            return None
        raw = frames(fi) if callable(frames) else frames.get(fi)
        if raw is None:
            return None
        return _to_gray_f32(raw)

    anchor_gray = _get_gray(anchor_frame)
    # Forward pass.
    curr_box = anchor
    prev_gray = anchor_gray
    for fi in range(anchor_frame + 1, end_frame + 1):
        curr_gray = _get_gray(fi)
        if prev_gray is not None and curr_gray is not None:
            dx, dy = _track_patch_sad(prev_gray, curr_gray, curr_box, search_radius=search_radius)
            curr_box = _shift_box(curr_box, dx, dy, frame_width, frame_height)
            prev_gray = curr_gray
        result[fi] = curr_box

    # Backward pass.
    curr_box = anchor
    prev_gray = anchor_gray
    for fi in range(anchor_frame - 1, start_frame - 1, -1):
        curr_gray = _get_gray(fi)
        if prev_gray is not None and curr_gray is not None:
            dx, dy = _track_patch_sad(prev_gray, curr_gray, curr_box, search_radius=search_radius)
            curr_box = _shift_box(curr_box, dx, dy, frame_width, frame_height)
            prev_gray = curr_gray
        result[fi] = curr_box

    return {fi: result[fi] for fi in range(start_frame, end_frame + 1)}


def _subtract_erase_box(box: Box, erase_box: Box, frame_width: int, frame_height: int) -> Box | None:
    """Subtract an axis-aligned erase box conservatively via raster mask bounds."""

    import numpy as np

    ix0 = max(box.x0, erase_box.x0)
    iy0 = max(box.y0, erase_box.y0)
    ix1 = min(box.x1, erase_box.x1)
    iy1 = min(box.y1, erase_box.y1)
    if ix1 <= ix0 or iy1 <= iy0:
        return box
    # Full cover -> erase completely.
    if ix0 <= box.x0 and iy0 <= box.y0 and ix1 >= box.x1 and iy1 >= box.y1:
        return None
    bx0, by0 = max(0, int(math.floor(box.x0))), max(0, int(math.floor(box.y0)))
    bx1, by1 = min(frame_width, int(math.ceil(box.x1))), min(frame_height, int(math.ceil(box.y1)))
    local = np.ones((by1 - by0, bx1 - bx0), dtype=bool)
    ex0 = max(0, int(math.floor(ix0)) - bx0)
    ey0 = max(0, int(math.floor(iy0)) - by0)
    ex1 = min(bx1 - bx0, int(math.ceil(ix1)) - bx0)
    ey1 = min(by1 - by0, int(math.ceil(iy1)) - by0)
    local[ey0:ey1, ex0:ex1] = False
    rem = _mask_to_box(local)
    if rem is None:
        return None
    return Box(rem.x0 + bx0, rem.y0 + by0, rem.x1 + bx0, rem.y1 + by0).clamped(frame_width, frame_height)


def manual_brush_strokes_to_spans(
    strokes: Sequence[Mapping[str, Any]],
    *,
    frame_count: int,
    frame_width: int,
    frame_height: int,
    forced_kind: PositiveSpanKind = "mosaic_ltx",
    frames: Mapping[int, Any] | Callable[[int], Any | None] | None = None,
    hard_cut_frames: Iterable[int] = (),
    context_padding_frames: int = 12,
    include_clean_spans: bool = True,
    search_radius: int = 16,
) -> tuple[ScanSpan, ...]:
    """Convert ``ManualBrushStroke`` payloads into canonical per-frame ``ScanSpan`` objects.

    Supports ``propagate_mode`` values ``none``, ``bbox_track`` (interpolates
    matching ``stroke_id`` anchors or holds across ``[start_frame, end_frame]``),
    and ``optical_flow`` (deterministic block-matching tracking when ``frames``
    are supplied). Erase strokes subtract coverage in stroke order.
    """

    if frame_count < 0 or frame_width <= 0 or frame_height <= 0:
        raise ValueError("frame_count must be non-negative and dimensions must be positive")
    if forced_kind not in POSITIVE_SPAN_KINDS:
        raise ValueError("forced_kind must be a supported positive span kind")
    if frame_count == 0:
        return ()

    parsed_strokes = [_normalize_stroke(raw, frame_count=frame_count) for raw in strokes]

    bbox_groups: dict[str, list[tuple[int, Mapping[str, Any], Box]]] = defaultdict(list)
    for order, item in enumerate(parsed_strokes):
        if not item["erase"] and item["propagate_mode"] == "bbox_track" and item["stroke_id"]:
            box = brush_stroke_to_box(item, frame_width, frame_height)
            if box is not None:
                bbox_groups[item["stroke_id"]].append((order, item, box))

    # Expand each logical bbox stroke once, interpolating through all of its anchors.
    operations: list[tuple[int, bool, dict[int, Box]]] = []
    grouped_orders: set[int] = set()
    for anchors in bbox_groups.values():
        anchors.sort(key=lambda entry: (entry[1]["frame_index"], entry[0]))
        grouped_orders.update(entry[0] for entry in anchors)
        first_item = min(entry[0] for entry in anchors)
        start = max(0, min(item[1]["start_frame"] for item in anchors))
        end = min(frame_count - 1, max(item[1]["end_frame"] for item in anchors))
        anchor_frames: list[tuple[int, Box]] = []
        for _order, item, box in anchors:
            frame = item["frame_index"]
            if anchor_frames and anchor_frames[-1][0] == frame:
                anchor_frames[-1] = (frame, box)
            else:
                anchor_frames.append((frame, box))
        tracked: dict[int, Box] = {}
        for fi in range(start, end + 1):
            left = next((pair for pair in reversed(anchor_frames) if pair[0] <= fi), None)
            right = next((pair for pair in anchor_frames if pair[0] >= fi), None)
            if left is None:
                tracked[fi] = right[1]
            elif right is None or left[0] == right[0]:
                tracked[fi] = left[1]
            else:
                t = (fi - left[0]) / float(right[0] - left[0])
                a, b = left[1], right[1]
                tracked[fi] = Box(
                    a.x0 + (b.x0 - a.x0) * t,
                    a.y0 + (b.y0 - a.y0) * t,
                    a.x1 + (b.x1 - a.x1) * t,
                    a.y1 + (b.y1 - a.y1) * t,
                ).clamped(frame_width, frame_height)
        operations.append((first_item, False, tracked))

    for order, item in enumerate(parsed_strokes):
        if order in grouped_orders:
            continue
        anchor_box = brush_stroke_to_box(item, frame_width, frame_height)
        if anchor_box is None:
            continue
        fi_anchor = item["frame_index"]
        if item["propagate_mode"] == "none":
            tracked = {fi_anchor: anchor_box}
        elif item["propagate_mode"] == "bbox_track":
            tracked = propagate_brush_bbox(
                anchor_box,
                item["start_frame"],
                item["end_frame"],
                fi_anchor,
                frame_width=frame_width,
                frame_height=frame_height,
            )
        else:
            tracked = propagate_brush_optical_flow(
                anchor_box,
                fi_anchor,
                item["start_frame"],
                item["end_frame"],
                frames=frames,
                frame_width=frame_width,
                frame_height=frame_height,
                search_radius=search_radius,
            )
        operations.append((order, item["erase"], tracked))

    per_frame_boxes: dict[int, list[Box]] = defaultdict(list)
    for _order, erase, tracked in sorted(operations, key=lambda entry: entry[0]):
        for fi, box in tracked.items():
            if not 0 <= fi < frame_count:
                continue
            if erase:
                per_frame_boxes[fi] = [
                    remainder
                    for existing in per_frame_boxes[fi]
                    if (remainder := _subtract_erase_box(existing, box, frame_width, frame_height)) is not None
                ]
            else:
                per_frame_boxes[fi].append(box)

    detections = [
        Detection(fi, forced_kind, 1.0, box)
        for fi in sorted(per_frame_boxes)
        for box in per_frame_boxes[fi]
    ]

    return group_positive_spans(
        detections,
        frame_count=frame_count,
        frame_width=frame_width,
        frame_height=frame_height,
        gap_bridge_frames=0,
        context_padding_frames=context_padding_frames,
        hard_cut_frames=hard_cut_frames,
        minimum_area_percent=0.0,
        roi_ema_alpha=1.0,
        include_clean_spans=include_clean_spans,
    )


def build_full_frame_spans(
    *,
    frame_count: int,
    frame_width: int,
    frame_height: int,
    start_frame: int = 0,
    end_frame: int | None = None,
    kind: PositiveSpanKind = "mosaic_ltx",
    hard_cut_frames: Iterable[int] = (),
    context_padding_frames: int = 0,
) -> tuple[ScanSpan, ...]:
    """Emit full-frame ``[0, 0, width, height]`` restoration spans bypassing ROI skip.

    Splits spans strictly at ``hard_cut_frames``. Frames outside
    ``[start_frame, end_frame]`` (only when a sub-range is requested) are emitted
    as ``clean_passthrough`` so the manifest still partitions the entire video.
    """

    if frame_count < 0 or frame_width <= 0 or frame_height <= 0:
        raise ValueError("frame_count must be non-negative and dimensions must be positive")
    if kind not in POSITIVE_SPAN_KINDS:
        raise ValueError("kind must be a supported positive span kind")
    if context_padding_frames < 0:
        raise ValueError("context_padding_frames must be non-negative")
    if frame_count == 0:
        return ()

    resolved_end = frame_count - 1 if end_frame is None else end_frame
    if start_frame < 0 or resolved_end < start_frame or resolved_end >= frame_count:
        raise ValueError("full_frame range must be within [0, frame_count - 1]")

    boundaries = _scene_bounds(frame_count, hard_cut_frames)
    full_box = Box(0.0, 0.0, float(frame_width), float(frame_height))
    spans: list[ScanSpan] = []
    for shot_index, shot_start in enumerate(boundaries[:-1]):
        shot_end = boundaries[shot_index + 1] - 1
        # Prefix outside requested range.
        if start_frame > shot_start:
            clean_end = min(shot_end, start_frame - 1)
            if clean_end >= shot_start:
                spans.append(ScanSpan(
                    span_id=_span_id("clean_passthrough", shot_index, shot_start, clean_end),
                    start_frame=shot_start,
                    end_frame=clean_end,
                    kind="clean_passthrough",
                    state="detected",
                    shot_id=shot_index,
                    confidence=0.0,
                    context_start_frame=shot_start,
                    context_end_frame=clean_end,
                ))
        # Active full-frame restoration segment.
        pos_start = max(shot_start, start_frame)
        pos_end = min(shot_end, resolved_end)
        if pos_start <= pos_end:
            spans.append(ScanSpan(
                span_id=_span_id(f"full_frame:{kind}", shot_index, pos_start, pos_end),
                start_frame=pos_start,
                end_frame=pos_end,
                kind=kind,
                state="enabled",
                shot_id=shot_index,
                confidence=1.0,
                rois=tuple((fi, full_box) for fi in range(pos_start, pos_end + 1)),
                context_start_frame=max(shot_start, pos_start - context_padding_frames),
                context_end_frame=min(shot_end, pos_end + context_padding_frames),
            ))
        # Suffix outside requested range.
        if resolved_end < shot_end:
            clean_start = max(shot_start, resolved_end + 1)
            if clean_start <= shot_end:
                spans.append(ScanSpan(
                    span_id=_span_id("clean_passthrough", shot_index, clean_start, shot_end),
                    start_frame=clean_start,
                    end_frame=shot_end,
                    kind="clean_passthrough",
                    state="detected",
                    shot_id=shot_index,
                    confidence=0.0,
                    context_start_frame=clean_start,
                    context_end_frame=shot_end,
                ))
    return tuple(sorted(spans, key=lambda span: (span.start_frame, span.end_frame, span.kind, span.span_id)))


_SPAN_NAMESPACE = uuid.UUID("8c51de2f-83f3-4b37-8e9c-246c4bdbd46c")
_POSITIVE_KINDS: tuple[PositiveSpanKind, ...] = (
    "mosaic_ltx",
    "prior_demosaic_rescue",
    "face_mosaic",
    "localized_blur",
)
assert frozenset(_POSITIVE_KINDS) == POSITIVE_SPAN_KINDS


def _span_id(kind: str, shot_id: int, start: int, end: int) -> str:
    return str(uuid.uuid5(_SPAN_NAMESPACE, f"{kind}:{shot_id}:{start}:{end}"))


def coarse_sample_indices(frame_count: int, stride: int) -> tuple[int, ...]:
    """Return a stable grid that always includes the final decoded frame."""

    if frame_count < 0 or stride < 1:
        raise ValueError("frame_count must be non-negative and stride must be positive")
    if frame_count == 0:
        return ()
    values = list(range(0, frame_count, stride))
    if values[-1] != frame_count - 1:
        values.append(frame_count - 1)
    return tuple(values)


def fine_sample_indices(frame_count: int, coarse_stride: int, positive_coarse_indices: Iterable[int]) -> tuple[int, ...]:
    """Exhaustively refine the local coarse neighborhoods around positive samples."""

    if frame_count < 0 or coarse_stride < 1:
        raise ValueError("frame_count must be non-negative and coarse_stride must be positive")
    selected: set[int] = set()
    for frame_index in positive_coarse_indices:
        if not 0 <= frame_index < frame_count:
            raise ValueError("coarse positive frame is outside the source")
        selected.update(range(max(0, frame_index - coarse_stride), min(frame_count, frame_index + coarse_stride + 1)))
    return tuple(sorted(selected))


def _iou(left: Box, right: Box) -> float:
    x0, y0 = max(left.x0, right.x0), max(left.y0, right.y0)
    x1, y1 = min(left.x1, right.x1), min(left.y1, right.y1)
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = left.area + right.area - intersection
    return intersection / union if union > 0 else 0.0


def _ema(values: list[float], alpha: float) -> list[float]:
    """Zero-phase forward/backward EMA with stable endpoint behavior."""

    if len(values) < 2:
        return list(values)
    forward = [values[0]]
    for value in values[1:]:
        forward.append(alpha * value + (1.0 - alpha) * forward[-1])
    backward = [0.0] * len(values)
    backward[-1] = values[-1]
    for index in range(len(values) - 2, -1, -1):
        backward[index] = alpha * values[index] + (1.0 - alpha) * backward[index + 1]
    return [(left + right) / 2.0 for left, right in zip(forward, backward)]


def smooth_roi_trajectories(
    detections: Sequence[Detection],
    *,
    start_frame: int,
    end_frame: int,
    frame_width: int,
    frame_height: int,
    max_gap_frames: int = 18,
    ema_alpha: float = 0.55,
    max_center_distance: float = 0.30,
) -> tuple[tuple[int, int, Box], ...]:
    """Track same-class boxes, smooth coordinates with a two-sided EMA, and fill gaps."""

    if start_frame < 0 or end_frame < start_frame:
        raise ValueError("invalid inclusive frame range")
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("frame dimensions must be positive")
    if max_gap_frames < 0 or not 0.0 < ema_alpha <= 1.0:
        raise ValueError("max_gap_frames or ema_alpha is invalid")
    if not math.isfinite(max_center_distance) or not 0.0 <= max_center_distance <= 1.0:
        raise ValueError("max_center_distance must be in [0, 1]")

    by_frame: dict[int, list[Box]] = defaultdict(list)
    for item in detections:
        if start_frame <= item.frame_index <= end_frame:
            try:
                by_frame[item.frame_index].append(item.box.clamped(frame_width, frame_height))
            except ValueError:
                continue
    for boxes in by_frame.values():
        boxes.sort(key=lambda box: (box.x0, box.y0, box.x1, box.y1))

    tracks: list[list[tuple[int, Box]]] = []
    diagonal = math.hypot(frame_width, frame_height)
    for frame_index in sorted(by_frame):
        boxes = by_frame[frame_index]
        candidates: list[tuple[float, int, int]] = []
        for track_index, track in enumerate(tracks):
            prior_frame, prior_box = track[-1]
            if frame_index - prior_frame > max_gap_frames + 1:
                continue
            prior_cx, prior_cy = (prior_box.x0 + prior_box.x1) / 2, (prior_box.y0 + prior_box.y1) / 2
            for box_index, box in enumerate(boxes):
                cx, cy = (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2
                distance = math.hypot(cx - prior_cx, cy - prior_cy) / diagonal
                overlap = _iou(prior_box, box)
                if distance <= max_center_distance or overlap > 0.0:
                    candidates.append((distance + (1.0 - overlap) * 0.10, track_index, box_index))
        candidates.sort()
        matched_tracks: set[int] = set()
        matched_boxes: set[int] = set()
        for _, track_index, box_index in candidates:
            if track_index in matched_tracks or box_index in matched_boxes:
                continue
            tracks[track_index].append((frame_index, boxes[box_index]))
            matched_tracks.add(track_index)
            matched_boxes.add(box_index)
        for box_index, box in enumerate(boxes):
            if box_index not in matched_boxes:
                tracks.append([(frame_index, box)])

    smoothed: list[tuple[int, int, Box]] = []
    for track_id, track in enumerate(tracks):
        coordinates = tuple(
            _ema([getattr(box, field) for _, box in track], ema_alpha)
            for field in ("x0", "y0", "x1", "y1")
        )
        samples = [
            (frame, Box(*[coordinates[axis][index] for axis in range(4)]).clamped(frame_width, frame_height))
            for index, (frame, _) in enumerate(track)
        ]
        sample_frames = [frame for frame, _ in samples]
        for frame_index in range(samples[0][0], samples[-1][0] + 1):
            right = bisect.bisect_left(sample_frames, frame_index)
            if right == 0:
                box = samples[0][1]
            elif right == len(samples):
                box = samples[-1][1]
            elif sample_frames[right] == frame_index:
                box = samples[right][1]
            else:
                left_frame, left_box = samples[right - 1]
                right_frame, right_box = samples[right]
                weight = (frame_index - left_frame) / (right_frame - left_frame)
                values = [
                    getattr(left_box, field) + (getattr(right_box, field) - getattr(left_box, field)) * weight
                    for field in ("x0", "y0", "x1", "y1")
                ]
                box = Box(*values).clamped(frame_width, frame_height)
            smoothed.append((track_id, frame_index, box))
    return tuple(sorted(smoothed, key=lambda item: (item[0], item[1])))


def _scene_bounds(frame_count: int, hard_cut_frames: Iterable[int]) -> tuple[int, ...]:
    if frame_count <= 0:
        return (0,)
    cuts = {0, frame_count}
    for cut in hard_cut_frames:
        if type(cut) is not int or not 0 <= cut < frame_count:
            raise ValueError("hard-cut frame is outside the source")
        cuts.add(cut)
    return tuple(sorted(cuts))


def group_positive_spans(
    detections: Sequence[Detection],
    *,
    frame_count: int,
    frame_width: int,
    frame_height: int,
    gap_bridge_frames: int = 18,
    context_padding_frames: int = 12,
    hard_cut_frames: Iterable[int] = (),
    minimum_area_percent: float = 0.0,
    roi_ema_alpha: float = 0.55,
    include_clean_spans: bool = True,
) -> tuple[ScanSpan, ...]:
    """Group every detected class independently and subtract their union for clean spans.

    Hard cuts are unconditional barriers: positive ranges never bridge a cut and
    context never crosses one. Distinct positive kinds may overlap so that a lower
    scoring class or a disjoint box on the same frame is retained in the manifest.
    """

    if frame_count < 0 or frame_width <= 0 or frame_height <= 0:
        raise ValueError("frame_count must be non-negative and dimensions must be positive")
    if gap_bridge_frames < 0 or context_padding_frames < 0:
        raise ValueError("gap bridging and context padding must be non-negative")
    if not math.isfinite(minimum_area_percent) or not 0.0 <= minimum_area_percent <= 100.0:
        raise ValueError("minimum_area_percent must be in [0, 100]")
    if frame_count == 0:
        return ()

    boundaries = _scene_bounds(frame_count, hard_cut_frames)
    minimum_area = frame_width * frame_height * minimum_area_percent / 100.0
    by_kind_frame: dict[PositiveSpanKind, dict[int, list[Detection]]] = {
        kind: defaultdict(list) for kind in _POSITIVE_KINDS
    }
    for detection in detections:
        if detection.frame_index >= frame_count:
            raise ValueError("detection frame is outside the source")
        try:
            box = detection.box.clamped(frame_width, frame_height)
        except ValueError:
            continue
        if box.area >= minimum_area:
            by_kind_frame[detection.kind][detection.frame_index].append(
                Detection(detection.frame_index, detection.kind, detection.score, box)
            )

    # Identical same-frame boxes are duplicate detector evidence, not distinct
    # mask trajectories. Retain the strongest score so input ordering cannot
    # create duplicate ROIs or change span confidence.
    for frame_map in by_kind_frame.values():
        for frame_index, frame_detections in tuple(frame_map.items()):
            unique_by_box: dict[Box, Detection] = {}
            for item in frame_detections:
                prior = unique_by_box.get(item.box)
                if prior is None or item.score > prior.score:
                    unique_by_box[item.box] = item
            frame_map[frame_index] = sorted(
                unique_by_box.values(),
                key=lambda item: (-item.score, item.box.x0, item.box.y0, item.box.x1, item.box.y1),
            )

    positive_spans: list[ScanSpan] = []
    for kind in _POSITIVE_KINDS:
        frame_map = by_kind_frame[kind]
        active_start: int | None = None
        active_end: int | None = None
        active_shot: int | None = None
        active_detections: list[Detection] = []

        def emit() -> None:
            nonlocal active_start, active_end, active_shot, active_detections
            if active_start is None or active_end is None or active_shot is None:
                return
            shot_start, shot_end = boundaries[active_shot], boundaries[active_shot + 1] - 1
            trajectories = smooth_roi_trajectories(
                active_detections,
                start_frame=active_start,
                end_frame=active_end,
                frame_width=frame_width,
                frame_height=frame_height,
                max_gap_frames=gap_bridge_frames,
                ema_alpha=roi_ema_alpha,
            )
            # A frame contributes one confidence vote, even when the detector
            # returns several boxes for that frame. Otherwise crowded frames or
            # duplicate boxes can shift a span's confidence without changing its
            # temporal evidence.
            confidence_by_frame: dict[int, float] = {}
            for item in active_detections:
                confidence_by_frame[item.frame_index] = max(
                    confidence_by_frame.get(item.frame_index, 0.0), item.score
                )
            confidence = math.fsum(
                confidence_by_frame[frame_index] for frame_index in sorted(confidence_by_frame)
            ) / len(confidence_by_frame)
            positive_spans.append(ScanSpan(
                span_id=_span_id(kind, active_shot, active_start, active_end),
                start_frame=active_start,
                end_frame=active_end,
                kind=kind,
                state="detected",
                shot_id=active_shot,
                confidence=confidence,
                rois=tuple((frame, box) for _, frame, box in trajectories),
                context_start_frame=max(shot_start, active_start - context_padding_frames),
                context_end_frame=min(shot_end, active_end + context_padding_frames),
            ))
            active_start = active_end = active_shot = None
            active_detections = []

        for frame_index in sorted(frame_map):
            shot_index = bisect.bisect_right(boundaries, frame_index) - 1
            frame_detections = sorted(
                frame_map[frame_index],
                key=lambda item: (-item.score, item.box.x0, item.box.y0, item.box.x1, item.box.y1),
            )
            if (
                active_start is not None
                and active_end is not None
                and shot_index == active_shot
                and frame_index - active_end - 1 <= gap_bridge_frames
            ):
                active_end = frame_index
                active_detections.extend(frame_detections)
            else:
                emit()
                active_start = active_end = frame_index
                active_shot = shot_index
                active_detections = list(frame_detections)
        emit()

    if not include_clean_spans:
        return tuple(sorted(positive_spans, key=lambda span: (span.start_frame, span.end_frame, span.kind)))

    all_spans = list(positive_spans)
    for shot_index, shot_start in enumerate(boundaries[:-1]):
        shot_end = boundaries[shot_index + 1] - 1
        intervals = sorted(
            (max(shot_start, span.start_frame), min(shot_end, span.end_frame))
            for span in positive_spans
            if span.shot_id == shot_index
        )
        merged: list[tuple[int, int]] = []
        for start, end in intervals:
            if merged and start <= merged[-1][1] + 1:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        cursor = shot_start
        clean_ranges: list[tuple[int, int]] = []
        for positive_start, positive_end in merged:
            if cursor < positive_start:
                clean_ranges.append((cursor, positive_start - 1))
            cursor = max(cursor, positive_end + 1)
        if cursor <= shot_end:
            clean_ranges.append((cursor, shot_end))
        for clean_start, clean_end in clean_ranges:
            all_spans.append(ScanSpan(
                span_id=_span_id("clean_passthrough", shot_index, clean_start, clean_end),
                start_frame=clean_start,
                end_frame=clean_end,
                kind="clean_passthrough",
                state="detected",
                shot_id=shot_index,
                confidence=0.0,
                context_start_frame=max(shot_start, clean_start - context_padding_frames),
                context_end_frame=min(shot_end, clean_end + context_padding_frames),
            ))
    return tuple(sorted(all_spans, key=lambda span: (span.start_frame, span.end_frame, span.kind, span.span_id)))
