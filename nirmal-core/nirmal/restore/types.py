"""Strict immutable contracts for Stage 2 span restoration.

Pure standard library + Pydantic model imports: never imports ``numpy``, ``av``,
``torch``, ``kukkiri``, or ``ltx_core`` at import time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from nirmal.core.errors import NirmalError, PrerequisiteUnavailableError
from nirmal.core.models import SpanKind
from nirmal.engines.ltx_protocol import LtxBounds


class RestoreSpanStatus(str, Enum):
    """Truthful per-span outcome emitted by the Stage 2 restoration stage."""

    RESTORED = "restored"
    SKIPPED_CLEAN = "skipped_clean"
    SKIPPED_DISABLED = "skipped_disabled"
    MISSING_ROI = "missing_roi"
    UNAVAILABLE = "unavailable"
    FAILED = "failed"
    CANCELLED = "cancelled"


class RestoreError(NirmalError):
    """Base error for Stage 2 span restoration failures."""

    code = "restore_failed"


class RestoreUnavailableError(PrerequisiteUnavailableError):
    """Raised when required local runtime, media decoder, or weights are missing."""

    code = "restore_unavailable"


class RestoreContractError(RestoreError):
    """Raised when decoded frames, ROIs, or worker outputs violate strict contracts."""

    code = "restore_contract_error"


class RestoreCancelledError(RestoreError):
    """Raised when cancellation is observed at a safe frame or window boundary."""

    code = "restore_cancelled"


@dataclass(frozen=True, slots=True)
class CropRect:
    """Half-open integer pixel rectangle ``[x0, x1) x [y0, y1)``."""

    x0: int
    y0: int
    x1: int
    y1: int

    def __post_init__(self) -> None:
        for name in ("x0", "y0", "x1", "y1"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
        if self.x0 < 0 or self.y0 < 0:
            raise ValueError("crop coordinates must be non-negative")
        if self.x1 <= self.x0 or self.y1 <= self.y0:
            raise ValueError("crop rectangle must have positive width and height")

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    def clamped_to(self, frame_width: int, frame_height: int) -> "CropRect | None":
        """Clamp to ``[0, frame_width) x [0, frame_height)``; return ``None`` if empty."""
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("frame dimensions must be positive")
        nx0 = min(max(self.x0, 0), frame_width)
        ny0 = min(max(self.y0, 0), frame_height)
        nx1 = min(max(self.x1, 0), frame_width)
        ny1 = min(max(self.y1, 0), frame_height)
        if nx1 <= nx0 or ny1 <= ny0:
            return None
        return CropRect(nx0, ny0, nx1, ny1)

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.x0, self.y0, self.x1, self.y1)


@dataclass(frozen=True, slots=True)
class WindowPlan:
    """Inclusive frame range for one temporal restoration window."""

    window_index: int
    start_frame: int
    end_frame: int
    has_parent: bool
    has_child: bool

    def __post_init__(self) -> None:
        if self.window_index < 0:
            raise ValueError("window_index must be non-negative")
        if self.start_frame < 0 or self.end_frame < self.start_frame:
            raise ValueError("window frame range must be non-negative and inclusive")

    @property
    def frame_count(self) -> int:
        return self.end_frame - self.start_frame + 1


@dataclass(frozen=True, slots=True)
class RestoreConfig:
    """Deterministic configuration for Stage 2 ROI crop, LTX call, and compositing."""

    window_frames: int = 96
    seam_overlap_frames: int = 12
    lead_frames: int = 9
    crop_margin_px: int = 16
    crop_align_multiple: int = 1
    feather_px: int = 8
    strength: float = 1.05
    adapter_path: str | Path | None = None
    resident_blocks: int | None = None
    map_blocks: bool = False
    low_memory: bool = False
    timeout_seconds: float | None = None
    bounds: LtxBounds | None = None

    def __post_init__(self) -> None:
        for name in (
            "window_frames",
            "seam_overlap_frames",
            "lead_frames",
            "crop_margin_px",
            "crop_align_multiple",
            "feather_px",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
        if self.window_frames < 1:
            raise ValueError("window_frames must be at least 1")
        if self.seam_overlap_frames < 0:
            raise ValueError("seam_overlap_frames must be non-negative")
        if self.seam_overlap_frames * 2 > self.window_frames:
            raise ValueError("seam_overlap_frames must not exceed half of window_frames")
        if self.lead_frames < 0:
            raise ValueError("lead_frames must be non-negative")
        if self.crop_margin_px < 0:
            raise ValueError("crop_margin_px must be non-negative")
        if self.crop_align_multiple < 1:
            raise ValueError("crop_align_multiple must be at least 1")
        if self.feather_px < 0:
            raise ValueError("feather_px must be non-negative")
        if isinstance(self.strength, bool) or not isinstance(self.strength, (int, float)):
            raise ValueError("strength must be a finite number in [0.50, 1.40]")
        if not math.isfinite(self.strength) or not 0.50 <= float(self.strength) <= 1.40:
            raise ValueError("strength must be a finite number in [0.50, 1.40]")
        if self.timeout_seconds is not None:
            if (
                isinstance(self.timeout_seconds, bool)
                or not isinstance(self.timeout_seconds, (int, float))
                or not math.isfinite(self.timeout_seconds)
                or self.timeout_seconds <= 0
            ):
                raise ValueError("timeout_seconds must be a positive finite number")
        if self.resident_blocks is not None and (
            isinstance(self.resident_blocks, bool)
            or not isinstance(self.resident_blocks, int)
            or self.resident_blocks < 0
        ):
            raise ValueError("resident_blocks must be a non-negative integer")


CheckpointPhase = Literal[
    "window_completed",
    "frame_composited",
    "span_completed",
    "span_skipped",
    "span_failed",
    "span_cancelled",
]


@dataclass(frozen=True, slots=True)
class RestoreCheckpoint:
    """Progress snapshot emitted at safe frame and window boundaries."""

    job_id: str
    span_id: str
    window_index: int
    window_count: int
    start_frame: int
    end_frame: int
    last_completed_frame: int
    phase: CheckpointPhase
    status: RestoreSpanStatus | None = None
    worker_request_id: str | None = None
    worker_output_sha256: str | None = None
    crop_rect: CropRect | None = None


@dataclass(frozen=True, slots=True)
class SpanRestoreResult:
    """Truthful per-span restoration outcome."""

    span_id: str
    kind: SpanKind
    status: RestoreSpanStatus
    start_frame: int
    end_frame: int
    inference_calls: int
    frames_processed: int
    windows_completed: int
    window_count: int
    crop_rect: CropRect | None = None
    error_code: str | None = None
    error_message: str | None = None
    worker_request_ids: tuple[str, ...] = ()
    output_sha256s: tuple[str, ...] = ()
    runtime: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status in {
            RestoreSpanStatus.RESTORED,
            RestoreSpanStatus.SKIPPED_CLEAN,
            RestoreSpanStatus.SKIPPED_DISABLED,
        }


ManifestRestoreStatus = Literal["completed", "partial", "unavailable", "failed", "cancelled"]


@dataclass(frozen=True, slots=True)
class ManifestRestoreResult:
    """Aggregated outcome across all spans in a ``SpanManifest``."""

    job_id: str
    status: ManifestRestoreStatus
    span_results: tuple[SpanRestoreResult, ...]
    total_inference_calls: int
    error_code: str | None = None
    error_message: str | None = None
