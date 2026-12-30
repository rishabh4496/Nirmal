"""Deterministic positive-span grouping, shot barriers, and ROI smoothing."""

from __future__ import annotations

import bisect
import math
import uuid
from collections import defaultdict
from typing import Iterable, Sequence

from .types import Box, Detection, POSITIVE_SPAN_KINDS, PositiveSpanKind, ScanSpan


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
