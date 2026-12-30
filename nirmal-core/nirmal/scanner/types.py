"""Shared immutable scanner data structures.

Frame ranges are inclusive, while ROI rectangles are half-open pixel bounds, in
line with the Nirmal RFC.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal


SpanKind = Literal[
    "clean_passthrough",
    "mosaic_ltx",
    "prior_demosaic_rescue",
    "face_mosaic",
    "localized_blur",
]
PositiveSpanKind = Literal[
    "mosaic_ltx",
    "prior_demosaic_rescue",
    "face_mosaic",
    "localized_blur",
]
POSITIVE_SPAN_KINDS = frozenset({
    "mosaic_ltx",
    "prior_demosaic_rescue",
    "face_mosaic",
    "localized_blur",
})


@dataclass(frozen=True, slots=True)
class Box:
    x0: float
    y0: float
    x1: float
    y1: float

    def __post_init__(self) -> None:
        values = (self.x0, self.y0, self.x1, self.y1)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("ROI coordinates must be finite")
        if self.x1 <= self.x0 or self.y1 <= self.y0:
            raise ValueError("ROI rectangles must have positive area")

    @property
    def area(self) -> float:
        return (self.x1 - self.x0) * (self.y1 - self.y0)

    def clamped(self, width: int, height: int) -> "Box":
        x0 = min(max(self.x0, 0.0), float(width))
        y0 = min(max(self.y0, 0.0), float(height))
        x1 = min(max(self.x1, 0.0), float(width))
        y1 = min(max(self.y1, 0.0), float(height))
        if x1 <= x0 or y1 <= y0:
            raise ValueError("ROI is outside the frame")
        return Box(x0, y0, x1, y1)


@dataclass(frozen=True, slots=True)
class Detection:
    frame_index: int
    kind: PositiveSpanKind
    score: float
    box: Box

    def __post_init__(self) -> None:
        if type(self.frame_index) is not int or self.frame_index < 0:
            raise ValueError("frame_index must be a non-negative integer")
        if self.kind not in POSITIVE_SPAN_KINDS:
            raise ValueError("kind must be a supported positive span kind")
        if isinstance(self.score, bool) or not math.isfinite(self.score) or not 0.0 <= self.score <= 1.0:
            raise ValueError("score must be finite and in [0, 1]")


@dataclass(frozen=True, slots=True)
class ManualROI:
    """User-authored rectangular ROI applied over an inclusive frame interval."""

    start_frame: int
    end_frame: int
    forced_kind: PositiveSpanKind
    box: Box
    enabled: bool = True

    def __post_init__(self) -> None:
        if self.start_frame < 0 or self.end_frame < self.start_frame:
            raise ValueError("manual ROI frame range must be non-negative and inclusive")
        if self.forced_kind not in POSITIVE_SPAN_KINDS:
            raise ValueError("manual ROI must force a positive span kind")


@dataclass(frozen=True, slots=True)
class FrameStamp:
    frame_index: int
    pts: int | None
    time_base: Fraction | None
    duration: int | None = None
    key_frame: bool = False

    @property
    def display_time(self) -> Fraction | None:
        if self.pts is None or self.time_base is None:
            return None
        return self.pts * self.time_base


@dataclass(frozen=True, slots=True)
class MediaStream:
    index: int
    codec_type: str
    codec_name: str | None
    time_base: Fraction | None
    width: int | None = None
    height: int | None = None
    pixel_format: str | None = None
    profile: str | None = None
    level: int | None = None
    codec_tag: str | None = None
    average_frame_rate: Fraction | None = None
    nominal_frame_rate: Fraction | None = None
    sample_rate: int | None = None
    channels: int | None = None
    start_pts: int | None = None
    duration_pts: int | None = None
    frame_count: int | None = None
    codec_signature_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class MediaProbe:
    path: str
    format_name: str | None
    duration: Fraction | None
    streams: tuple[MediaStream, ...]
    video_stream_index: int
    frame_rate: Fraction | None
    frame_count: int
    frame_stamps: tuple[FrameStamp, ...]
    timeline_source: Literal["ffprobe", "pyav"]
    variable_frame_rate: bool
    timestamp_discontinuity: bool
    fallback_reasons: tuple[str, ...]

    @property
    def video_stream(self) -> MediaStream:
        return next(stream for stream in self.streams if stream.index == self.video_stream_index)

    @property
    def time_base(self) -> Fraction | None:
        return self.video_stream.time_base


@dataclass(frozen=True, slots=True)
class ScanSpan:
    span_id: str
    start_frame: int
    end_frame: int
    kind: SpanKind
    state: str
    shot_id: int
    confidence: float
    rois: tuple[tuple[int, Box], ...] = ()
    context_start_frame: int | None = None
    context_end_frame: int | None = None
    retry_count: int = 0

    def __post_init__(self) -> None:
        if self.start_frame < 0 or self.end_frame < self.start_frame:
            raise ValueError("span frame range must be non-negative and inclusive")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("span confidence must be in [0, 1]")
        if self.context_start_frame is not None and self.context_start_frame > self.start_frame:
            raise ValueError("context_start_frame cannot follow span start")
        if self.context_end_frame is not None and self.context_end_frame < self.end_frame:
            raise ValueError("context_end_frame cannot precede span end")
