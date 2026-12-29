"""Permanent Phase 2 Stage 1 scanner regressions.

These tests drive the real grouping and selection-clipping code with explicit
detections and hard-cut frames. They never load RF-DETR weights or claim model
inference results.
"""

from __future__ import annotations

import uuid
from fractions import Fraction

from nirmal.scanner.grouping import group_positive_spans
from nirmal.scanner.manifest import ScanCheckpoint, SpanManifest
from nirmal.scanner.scan import ScanResult
from nirmal.scanner.stage import _selected_result
from nirmal.scanner.types import Box, Detection, FrameStamp


def _shot_index(frame: int, hard_cuts: tuple[int, ...]) -> int:
    return sum(1 for cut in hard_cuts if cut <= frame)


def _shot_bounds(shot: int, frame_count: int, hard_cuts: tuple[int, ...]) -> tuple[int, int]:
    starts = (0, *hard_cuts)
    ends = (*hard_cuts, frame_count)
    return starts[shot], ends[shot] - 1


def _scan_result(frame_count: int, detections: tuple[Detection, ...], hard_cuts: tuple[int, ...]) -> ScanResult:
    """Build a ScanResult exactly as scan_video would, from explicit detections."""

    spans = group_positive_spans(
        detections,
        frame_count=frame_count,
        frame_width=128,
        frame_height=72,
        hard_cut_frames=hard_cuts,
        minimum_area_percent=0.0,
    )
    manifest = SpanManifest(
        job_id=str(uuid.uuid4()),
        source_path="synthetic-scan-regression.mp4",
        source_sha256="0" * 64,
        width=128,
        height=72,
        frame_count=frame_count,
        fps=Fraction(30, 1),
        time_base=Fraction(1, 30),
        revision=1,
        spans=spans,
        frame_stamps=tuple(FrameStamp(index, index, Fraction(1, 30)) for index in range(frame_count)),
    )
    checkpoint = ScanCheckpoint.create(
        manifest,
        coarse_stride=1,
        coarse_completed_through=frame_count - 1,
        hard_cut_frames=hard_cuts,
    )
    return ScanResult(None, manifest, checkpoint, hard_cuts)  # type: ignore[arg-type]


def test_selection_clipping_keeps_synthetic_clean_spans_inside_hard_cut_shots() -> None:
    """A selection outside a shot must not produce a clean span across a hard cut.

    Grouping already splits clean passthrough at cuts and clamps context to the
    shot. _selected_result replaces out-of-selection frames with synthetic prefix
    and suffix spans, which previously spanned the cut at frame 40, hard-coded
    shot_id=0 for the suffix in shot 1, and left context unclamped.
    """

    frame_count = 100
    hard_cuts = (40,)
    box = Box(10, 10, 40, 40)
    result = _scan_result(
        frame_count,
        (
            Detection(30, "mosaic_ltx", 0.9, box),
            Detection(35, "mosaic_ltx", 0.9, box),
            Detection(45, "mosaic_ltx", 0.9, box),
            Detection(50, "mosaic_ltx", 0.9, box),
        ),
        hard_cuts,
    )

    selected = _selected_result(result, 60, 80).manifest

    covered = [False] * frame_count
    for span in selected.spans:
        shot = _shot_index(span.start_frame, hard_cuts)
        assert _shot_index(span.end_frame, hard_cuts) == shot, (
            f"span {span.span_id} [{span.start_frame},{span.end_frame}] crosses a hard cut"
        )
        assert span.shot_id == shot, f"span {span.span_id} has shot_id {span.shot_id}, expected {shot}"
        shot_start, shot_end = _shot_bounds(shot, frame_count, hard_cuts)
        assert span.context_start_frame is not None and span.context_end_frame is not None
        assert shot_start <= span.context_start_frame and span.context_end_frame <= shot_end, (
            f"span {span.span_id} context [{span.context_start_frame},{span.context_end_frame}] "
            f"crosses shot [{shot_start},{shot_end}]"
        )
        for frame in range(span.start_frame, span.end_frame + 1):
            covered[frame] = True

    assert all(covered), "selected manifest must still partition every source frame"


def test_selection_clipping_without_cuts_keeps_single_outside_clean_spans() -> None:
    """Without hard cuts, outside-selection passthrough keeps its prior single-span form."""

    frame_count = 100
    box = Box(10, 10, 40, 40)
    result = _scan_result(frame_count, (Detection(30, "mosaic_ltx", 0.9, box),), ())

    selected = _selected_result(result, 60, 80).manifest

    by_id = {span.span_id: span for span in selected.spans}
    prefix = by_id["selection-clean-prefix-0-59"]
    suffix = by_id["selection-clean-suffix-81-99"]
    assert (prefix.start_frame, prefix.end_frame, prefix.shot_id) == (0, 59, 0)
    assert (prefix.context_start_frame, prefix.context_end_frame) == (0, 59)
    assert (suffix.start_frame, suffix.end_frame, suffix.shot_id) == (81, 99, 0)
    assert (suffix.context_start_frame, suffix.context_end_frame) == (81, 99)
    assert [(span.start_frame, span.end_frame) for span in selected.spans] == [(0, 59), (60, 80), (81, 99)]
