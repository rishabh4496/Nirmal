"""RF-DETR adapter implementing Stage 3's ``ResidualBlockDetector`` protocol.

This adapter delegates inference to an already-verified :class:`RfdetrDetector`
(or a compatible backend object injected by tests). It never constructs a
default, pretrained, or untrained model and fails closed on gate, runtime, or
payload-validation errors.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from nirmal.core.models import SpanROI
from nirmal.scanner.detector import DetectorArtifact, RfdetrDetector
from nirmal.scanner.frequency import VALID_SENSITIVITIES, Sensitivity, normalize_sensitivity
from nirmal.scanner.types import Box, Detection, PositiveSpanKind, SpanKind

_SUPPORTED_POSITIVE_KINDS: frozenset[PositiveSpanKind] = frozenset(
    ("mosaic_ltx", "prior_demosaic_rescue")
)
_SUPPORTED_SENSITIVITIES: frozenset[str] = VALID_SENSITIVITIES
_MISSING = object()
_Rect = tuple[float, float, float, float]


def detect_mosaic_regions_fast(
    frame_rgb: Any,
    *,
    weights_roots: Any,
    threshold: float = 0.35,
    worker_daemon: Any = None,
) -> dict[str, Any]:
    """Expose the scanner's verified ONNX/Torch/worker mosaic fast path."""
    from nirmal.scanner.detector import detect_mosaic_regions_fast as detect_fast

    return detect_fast(
        frame_rgb,
        weights_roots=weights_roots,
        threshold=threshold,
        worker_daemon=worker_daemon,
    )


class DetectionBackend(Protocol):
    """Minimal frame-detection interface satisfied by :class:`RfdetrDetector`."""

    def detect(
        self,
        frame_index: int,
        image_rgb: Any,
        *,
        threshold: float = 0.35,
        prior_demosaic_sensitivity: Sensitivity = "normal",
    ) -> Sequence[Detection]: ...


def _validate_threshold(threshold: float) -> float:
    if isinstance(threshold, bool) or not isinstance(threshold, numbers.Real):
        raise ValueError("threshold must be a real number in [0, 1]")
    value = float(threshold)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("threshold must be finite and in [0, 1]")
    return value


def _validate_sensitivity(sensitivity: Sensitivity) -> Sensitivity:
    if not isinstance(sensitivity, str) or sensitivity not in _SUPPORTED_SENSITIVITIES:
        raise ValueError(
            "prior_demosaic_sensitivity must be one of 'low', 'normal', 'balanced', 'high', or 'aggressive'"
        )
    normalize_sensitivity(sensitivity)
    return sensitivity


def _validate_include_kinds(
    include_kinds: Iterable[PositiveSpanKind],
) -> frozenset[PositiveSpanKind]:
    if isinstance(include_kinds, (str, bytes, Mapping)):
        raise ValueError("include_kinds must be a non-empty iterable of positive span kinds")
    kinds: set[PositiveSpanKind] = set()
    for item in include_kinds:
        if not isinstance(item, str) or item not in _SUPPORTED_POSITIVE_KINDS:
            raise ValueError(
                f"include_kinds contains unsupported span kind: {item!r}"
            )
        kinds.add(item)  # type: ignore[arg-type]
    if not kinds:
        raise ValueError("include_kinds must contain at least one positive span kind")
    return frozenset(kinds)


def _validate_frame_index(frame_index: int, label: str = "frame_index") -> int:
    if isinstance(frame_index, bool) or not isinstance(frame_index, numbers.Integral):
        raise ValueError(f"{label} must be a non-negative integer")
    value = int(frame_index)
    if value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _validate_rgb_frame(frame_rgb: Any):
    import numpy as np

    arr = np.asarray(frame_rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("frame_rgb must have HxWx3 RGB shape")
    if arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError("frame_rgb must have positive height and width")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError("frame_rgb samples must use an integer dtype")
    if int(arr.min()) < 0 or int(arr.max()) > 255:
        raise ValueError("frame_rgb samples must be in [0, 255]")
    return arr


def _is_real_non_bool(value: Any, np: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return False
    return isinstance(value, numbers.Real)


def _validate_box(raw_box: Any, *, width: int, height: int, np: Any) -> _Rect:
    if raw_box is _MISSING or raw_box is None:
        raise ValueError("detector returned a detection without a box")
    coords: list[float] = []
    for name in ("x0", "y0", "x1", "y1"):
        value = getattr(raw_box, name, _MISSING)
        if value is _MISSING or not _is_real_non_bool(value, np):
            raise ValueError(f"detector box coordinate {name!r} must be a finite real number")
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(f"detector box coordinate {name!r} must be finite")
        coords.append(fval)
    box = Box(coords[0], coords[1], coords[2], coords[3]).clamped(width, height)
    return (box.x0, box.y0, box.x1, box.y1)


def _validate_detection_score(raw_score: Any, *, np: Any) -> float:
    if raw_score is _MISSING or not _is_real_non_bool(raw_score, np):
        raise ValueError("detector returned a non-numeric or boolean score")
    score = float(raw_score)
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError("detector score must be finite and in [0, 1]")
    return score


def _validate_rois(
    rois: Sequence[SpanROI],
    *,
    frame_index: int,
    width: int,
    height: int,
) -> tuple[_Rect, ...]:
    if isinstance(rois, (str, bytes, Mapping)):
        raise TypeError("rois must be a sequence of SpanROI values")
    regions: list[_Rect] = []
    for roi in rois:
        if not isinstance(roi, SpanROI):
            raise TypeError("rois must contain SpanROI values")
        if roi.frame != frame_index:
            raise ValueError(
                f"SpanROI frame {roi.frame} does not match requested frame_index {frame_index}"
            )
        if roi.x1 > width or roi.y1 > height:
            raise ValueError(f"SpanROI for frame {frame_index} exceeds the RGB frame bounds")
        regions.append((float(roi.x0), float(roi.y0), float(roi.x1), float(roi.y1)))
    if not regions:
        return ((0.0, 0.0, float(width), float(height)),)
    return tuple(regions)


def _intersect_rects(left: _Rect, right: _Rect) -> _Rect | None:
    x0 = max(left[0], right[0])
    y0 = max(left[1], right[1])
    x1 = min(left[2], right[2])
    y1 = min(left[3], right[3])
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def _union_area(rects: Sequence[_Rect]) -> float:
    """Compute exact area of the union of axis-aligned rectangles.

    Deterministic and invariant to rectangle ordering; allocates memory only in
    proportion to the number of rectangles, never frame pixel dimensions.
    """

    if not rects:
        return 0.0
    xs = sorted({coord for rect in rects for coord in (rect[0], rect[2])})
    total = 0.0
    for x_left, x_right in zip(xs, xs[1:]):
        dx = x_right - x_left
        if dx <= 0.0:
            continue
        y_intervals = sorted(
            (rect[1], rect[3])
            for rect in rects
            if rect[0] <= x_left and rect[2] >= x_right
        )
        if not y_intervals:
            continue
        covered_y = 0.0
        cur_y0, cur_y1 = y_intervals[0]
        for y0, y1 in y_intervals[1:]:
            if y0 <= cur_y1:
                if y1 > cur_y1:
                    cur_y1 = y1
            else:
                covered_y += cur_y1 - cur_y0
                cur_y0, cur_y1 = y0, y1
        covered_y += cur_y1 - cur_y0
        total += dx * covered_y
    return total


class RfdetrResidualBlockDetector:
    """Stage 3 residual-mosaic detector backed by a verified RF-DETR detector.

    Returns the exact union-of-boxes area fraction of matching detections
    intersected with the union of supplied ``SpanROI`` regions (or the full
    frame when ``rois`` is empty).
    """

    def __init__(
        self,
        detector: DetectionBackend,
        *,
        threshold: float = 0.35,
        prior_demosaic_sensitivity: Sensitivity = "normal",
        include_kinds: Iterable[PositiveSpanKind] = ("mosaic_ltx",),
    ) -> None:
        if detector is None or not callable(getattr(detector, "detect", None)):
            raise TypeError("detector must provide a callable detect(...) method")
        self._detector = detector
        self.threshold = _validate_threshold(threshold)
        self.prior_demosaic_sensitivity = _validate_sensitivity(prior_demosaic_sensitivity)
        self.include_kinds = _validate_include_kinds(include_kinds)

    @property
    def detector(self) -> DetectionBackend:
        return self._detector

    @property
    def artifact(self) -> DetectorArtifact | None:
        artifact = getattr(self._detector, "artifact", None)
        return artifact if isinstance(artifact, DetectorArtifact) else None

    @classmethod
    def load_verified(
        cls,
        weights_root: str | Path,
        *,
        device: str = "cuda",
        temp_dir: str | Path | None = None,
        class_to_kind: Mapping[str, SpanKind] | None = None,
        threshold: float = 0.35,
        prior_demosaic_sensitivity: Sensitivity = "normal",
        include_kinds: Iterable[PositiveSpanKind] = ("mosaic_ltx",),
    ) -> "RfdetrResidualBlockDetector":
        """Load the verified fine-tuned RF-DETR detector with all gate checks."""

        validated_threshold = _validate_threshold(threshold)
        validated_sensitivity = _validate_sensitivity(prior_demosaic_sensitivity)
        validated_kinds = _validate_include_kinds(include_kinds)
        detector = RfdetrDetector.load_verified(
            weights_root,
            device=device,
            temp_dir=temp_dir,
            class_to_kind=class_to_kind,
        )
        return cls(
            detector,
            threshold=validated_threshold,
            prior_demosaic_sensitivity=validated_sensitivity,
            include_kinds=validated_kinds,
        )

    def residual_fraction(
        self,
        frame_rgb: Any,
        *,
        frame_index: int,
        rois: tuple[SpanROI, ...] = (),
    ) -> float:
        import numpy as np

        validated_frame_index = _validate_frame_index(frame_index)
        arr = _validate_rgb_frame(frame_rgb)
        height, width = int(arr.shape[0]), int(arr.shape[1])
        regions = _validate_rois(
            rois,
            frame_index=validated_frame_index,
            width=width,
            height=height,
        )

        raw_detections = self._detector.detect(
            validated_frame_index,
            arr,
            threshold=self.threshold,
            prior_demosaic_sensitivity=self.prior_demosaic_sensitivity,
        )
        if raw_detections is None or isinstance(raw_detections, (str, bytes, Mapping)):
            raise ValueError("detector.detect must return an iterable of Detection values")

        accepted_boxes: list[_Rect] = []
        for detection in raw_detections:
            det_frame = getattr(detection, "frame_index", _MISSING)
            if (
                det_frame is _MISSING
                or isinstance(det_frame, (bool, np.bool_))
                or not isinstance(det_frame, numbers.Integral)
            ):
                raise ValueError("detector returned an invalid detection frame_index")
            if int(det_frame) != validated_frame_index:
                raise ValueError(
                    f"detector returned frame_index {int(det_frame)} for requested frame {validated_frame_index}"
                )

            det_kind = getattr(detection, "kind", _MISSING)
            if not isinstance(det_kind, str) or det_kind not in _SUPPORTED_POSITIVE_KINDS:
                raise ValueError(f"detector returned unsupported detection kind: {det_kind!r}")

            det_score = _validate_detection_score(getattr(detection, "score", _MISSING), np=np)
            clamped_box = _validate_box(
                getattr(detection, "box", _MISSING),
                width=width,
                height=height,
                np=np,
            )

            if det_kind not in self.include_kinds:
                continue
            if det_score < self.threshold:
                continue
            accepted_boxes.append(clamped_box)

        if not accepted_boxes:
            return 0.0

        roi_area = _union_area(regions)
        clipped: list[_Rect] = []
        for box in accepted_boxes:
            for region in regions:
                intersection = _intersect_rects(box, region)
                if intersection is not None:
                    clipped.append(intersection)
        if not clipped:
            return 0.0
        covered_area = _union_area(clipped)
        ratio = covered_area / roi_area
        if not math.isfinite(ratio) or ratio < 0.0:
            raise ValueError("computed residual fraction is invalid")
        if ratio > 1.0:
            if ratio > 1.0 + 1e-12:
                raise ValueError("computed residual fraction exceeded 1.0")
            return 1.0
        return ratio
