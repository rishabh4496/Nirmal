"""Bounded-memory, fail-closed verification of paired RGB frames.

This module computes descriptive quality metrics and accepts an explicitly
provided residual-mosaic detector. It does not ship an inference model. The
thresholds below are uncalibrated starting points and are not production gates.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import isfinite
import re
from typing import Any, Iterable, Protocol, Sequence

from nirmal.core.models import SpanROI, VerificationSettings


# Provisional values only. Measure representative clips before using these to
# gate production. Keeping these values local avoids changing persisted schema.
UNCALIBRATED_MAX_TEMPORAL_EXCESS = 0.05
UNCALIBRATED_MAX_SEAM_EDGE_EXCESS = 0.05
_BORDERLINE_FACTOR = 1.25
_SHARPNESS_BORDERLINE_FACTOR = 0.75


class VerificationStatus(str, Enum):
    PASS = "pass"
    BORDERLINE = "borderline"
    FAIL = "fail"
    UNAVAILABLE = "unavailable"


class CheckStatus(str, Enum):
    PASS = "pass"
    BORDERLINE = "borderline"
    FAIL = "fail"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class MetricCheck:
    """One metric value and its provisional classification."""

    status: CheckStatus
    value: float | None
    threshold: float | None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class RetryRecommendation:
    """Whether a confirmed verification failure has retry budget remaining."""

    recommended: bool
    retries_used: int
    max_retries: int
    reason: str


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """Structured Stage 3 result; ``pass`` requires every check to be present."""

    status: VerificationStatus
    metrics: dict[str, MetricCheck]
    frame_count: int
    retry: RetryRecommendation
    thresholds_calibrated: bool = False
    start_frame: int = 0
    source_sha256: str | None = None

    @property
    def end_frame(self) -> int:
        return self.start_frame + self.frame_count - 1


class ResidualBlockDetector(Protocol):
    """Caller-supplied detector for residual mosaic coverage.

    Implementations must use an actual, appropriately trained detector and
    return the fraction of pixels in the supplied ROI set that it considers
    residual mosaic. If no ROIs are supplied, the fraction is for the full
    frame. Values are in [0, 1]. This protocol deliberately has no default
    implementation; absence or failure makes verification unavailable.
    Frame indices use the inclusive absolute numbering used by ``SpanROI``.
    """

    def residual_fraction(
        self,
        frame_rgb: Any,
        *,
        frame_index: int,
        rois: tuple[SpanROI, ...],
    ) -> float: ...


def verify_frame_pairs(
    source_frames: Iterable[Any],
    restored_frames: Iterable[Any],
    *,
    detector: ResidualBlockDetector | None = None,
    rois: Sequence[SpanROI] = (),
    start_frame: int = 0,
    source_sha256: str | None = None,
    retries_used: int = 0,
    settings: VerificationSettings | None = None,
) -> VerificationResult:
    """Verify aligned HxWx3 RGB frame iterables without retaining a clip.

    Frames must contain integer RGB samples in [0, 255]. Only the current pair,
    one prior temporal residual, and scalar accumulators are retained. Source
    and restored iterables must have equal, non-zero lengths and stable sizes.

    Sharpness uses the variance of a 4-neighbor luma Laplacian. Temporal excess
    is the mean absolute change in the restoration residual between adjacent
    frames. Seam excess is the maximum increase in mean luma jump across an ROI
    edge relative to that edge in the source. Residual fraction is the maximum
    detector-reported fraction over frames. All metric thresholds are
    uncalibrated; do not use them as production gates until measured.
    """

    if isinstance(start_frame, bool) or not isinstance(start_frame, int) or start_frame < 0:
        raise ValueError("start_frame must be a non-negative integer")
    if isinstance(retries_used, bool) or not isinstance(retries_used, int) or retries_used < 0:
        raise ValueError("retries_used must be a non-negative integer")
    if source_sha256 is not None:
        if not isinstance(source_sha256, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", source_sha256):
            raise ValueError("source_sha256 must be a 64-character hexadecimal digest")
        source_sha256 = source_sha256.lower()
    settings = settings or VerificationSettings()
    if not isinstance(settings, VerificationSettings):
        raise TypeError("settings must be VerificationSettings")

    rois_by_frame: dict[int, list[SpanROI]] = {}
    for roi in rois:
        if not isinstance(roi, SpanROI):
            raise TypeError("rois must contain SpanROI values")
        rois_by_frame.setdefault(roi.frame, []).append(roi)

    np = _numpy()
    source_iter = iter(source_frames)
    restored_iter = iter(restored_frames)
    frame_count = 0
    source_sharpness_sum = 0.0
    restored_sharpness_sum = 0.0
    sharpness_samples = 0
    temporal_excess_sum = 0.0
    temporal_pairs = 0
    seam_edge_excess_max: float | None = None
    residual_fraction_max: float | None = None
    prior_residual = None
    expected_shape: tuple[int, int, int] | None = None
    detector_error: str | None = None
    seam_missing_frame: int | None = None
    seam_unmeasurable = False
    sharpness_unmeasurable = False

    sentinel = object()
    while True:
        source = next(source_iter, sentinel)
        restored = next(restored_iter, sentinel)
        if source is sentinel and restored is sentinel:
            break
        if source is sentinel or restored is sentinel:
            raise ValueError("source_frames and restored_frames must have equal lengths")

        source_rgb = _validate_rgb_frame(np, source, "source")
        restored_rgb = _validate_rgb_frame(np, restored, "restored")
        if source_rgb.shape != restored_rgb.shape:
            raise ValueError("paired source and restored frames must have identical shapes")
        if expected_shape is None:
            expected_shape = tuple(int(v) for v in source_rgb.shape)
        elif tuple(source_rgb.shape) != expected_shape:
            raise ValueError("all source and restored frames must have one stable shape")

        frame_index = start_frame + frame_count
        frame_rois = tuple(rois_by_frame.get(frame_index, ()))
        height, width = expected_shape[:2]
        for roi in frame_rois:
            if roi.x1 > width or roi.y1 > height:
                raise ValueError(f"ROI for frame {frame_index} exceeds the RGB frame bounds")

        source_luma = _luma(np, source_rgb)
        restored_luma = _luma(np, restored_rgb)
        measure_rois: tuple[SpanROI, ...] = frame_rois
        if not measure_rois:
            source_sharpness_sum += _laplacian_variance(np, source_luma)
            restored_sharpness_sum += _laplacian_variance(np, restored_luma)
            sharpness_samples += 1
        else:
            per_frame_source_sharpness = 0.0
            per_frame_restored_sharpness = 0.0
            per_frame_sharpness_samples = 0
            for roi in measure_rois:
                source_value = _laplacian_variance(
                    np, source_luma[roi.y0 : roi.y1, roi.x0 : roi.x1]
                )
                restored_value = _laplacian_variance(
                    np, restored_luma[roi.y0 : roi.y1, roi.x0 : roi.x1]
                )
                if source_value is None or restored_value is None:
                    sharpness_unmeasurable = True
                    continue
                per_frame_source_sharpness += source_value
                per_frame_restored_sharpness += restored_value
                per_frame_sharpness_samples += 1
            if per_frame_sharpness_samples:
                source_sharpness_sum += per_frame_source_sharpness / per_frame_sharpness_samples
                restored_sharpness_sum += per_frame_restored_sharpness / per_frame_sharpness_samples
                sharpness_samples += 1

        if frame_rois:
            edge_excesses = [
                _seam_edge_excess(np, source_luma, restored_luma, roi)
                for roi in frame_rois
            ]
            measurable = [value for value in edge_excesses if value is not None]
            if measurable:
                frame_edge_excess = max(measurable)
                seam_edge_excess_max = (
                    frame_edge_excess
                    if seam_edge_excess_max is None
                    else max(seam_edge_excess_max, frame_edge_excess)
                )
            else:
                seam_unmeasurable = True
        else:
            seam_missing_frame = frame_index

        residual = restored_luma - source_luma
        if prior_residual is not None:
            temporal_excess_sum += float(np.mean(np.abs(residual - prior_residual)))
            temporal_pairs += 1
        prior_residual = residual

        if detector is not None and detector_error is None:
            try:
                detected_fraction = detector.residual_fraction(
                    restored_rgb,
                    frame_index=frame_index,
                    rois=frame_rois,
                )
                if isinstance(detected_fraction, bool):
                    raise ValueError("detector returned a boolean instead of a fraction")
                detected_fraction = float(detected_fraction)
                if not isfinite(detected_fraction) or not 0.0 <= detected_fraction <= 1.0:
                    raise ValueError("detector fraction must be finite and in [0, 1]")
                residual_fraction_max = (
                    detected_fraction
                    if residual_fraction_max is None
                    else max(residual_fraction_max, detected_fraction)
                )
            except Exception as exc:
                # A model/protocol error cannot be interpreted as a clean frame.
                detector_error = f"residual detector failed: {type(exc).__name__}: {exc}"

        frame_count += 1

    if frame_count == 0:
        raise ValueError("at least one paired source/restored frame is required")

    if sharpness_samples and not sharpness_unmeasurable:
        source_sharpness = source_sharpness_sum / sharpness_samples
        restored_sharpness = restored_sharpness_sum / sharpness_samples
        sharpness_gain = (restored_sharpness - source_sharpness) / max(source_sharpness, 1e-8)
    else:
        sharpness_gain = None

    metrics: dict[str, MetricCheck] = {
        "residual_mosaic_fraction": _upper_check(
            residual_fraction_max if detector_error is None else None,
            settings.residual_block_threshold,
            "no residual detector supplied" if detector is None else detector_error or "detector returned no frame results",
        ),
        "sharpness_gain": _lower_check(
            sharpness_gain,
            settings.minimum_sharpness_gain,
            "sharpness could not be measured in any frame ROI" if sharpness_gain is None else None,
        ),
        "temporal_excess": _upper_check(
            temporal_excess_sum / temporal_pairs if temporal_pairs else None,
            UNCALIBRATED_MAX_TEMPORAL_EXCESS,
            "at least two paired frames are required" if not temporal_pairs else None,
        ),
        "seam_edge_excess": _upper_check(
            seam_edge_excess_max,
            UNCALIBRATED_MAX_SEAM_EDGE_EXCESS,
            _seam_unavailable_reason(seam_missing_frame, seam_unmeasurable),
        ),
    }
    status = _overall_status(metrics)
    retry = _retry_recommendation(
        status,
        metrics["residual_mosaic_fraction"].status,
        retries_used,
        settings.max_retries,
    )
    return VerificationResult(
        status=status,
        metrics=metrics,
        frame_count=frame_count,
        retry=retry,
        thresholds_calibrated=False,
        start_frame=start_frame,
        source_sha256=source_sha256,
    )


def _numpy():
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - exercised only in base installs without video extras
        raise RuntimeError("numpy is required to process RGB frame arrays") from exc
    return np


def _validate_rgb_frame(np: Any, frame: Any, label: str):
    try:
        arr = np.asarray(frame)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} frame must be a numeric RGB array") from exc
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] < 3 or arr.shape[1] < 3:
        raise ValueError(f"{label} frame must have shape (height>=3, width>=3, 3)")
    if arr.dtype.kind not in "ui":
        raise ValueError(f"{label} frame RGB samples must use an integer dtype")
    if int(arr.min()) < 0 or int(arr.max()) > 255:
        raise ValueError(f"{label} frame RGB samples must be in [0, 255]")
    return arr


def _luma(np: Any, rgb: Any):
    # The decoder/scanner contract is RGB uint8-like HWC; keep the verifier's
    # public channel order explicit and avoid changing caller-owned arrays.
    rgb_f = rgb.astype(np.float32, copy=False)
    return (
        rgb_f[..., 0] * np.float32(0.2126)
        + rgb_f[..., 1] * np.float32(0.7152)
        + rgb_f[..., 2] * np.float32(0.0722)
    ) / np.float32(255.0)


def _laplacian_variance(np: Any, luma: Any) -> float | None:
    if luma.shape[0] < 3 or luma.shape[1] < 3:
        return None
    center = luma[1:-1, 1:-1]
    laplacian = (
        luma[:-2, 1:-1]
        + luma[2:, 1:-1]
        + luma[1:-1, :-2]
        + luma[1:-1, 2:]
        - np.float32(4.0) * center
    )
    return float(np.var(laplacian, dtype=np.float64))


def _seam_edge_excess(np: Any, source_luma: Any, restored_luma: Any, roi: SpanROI) -> float | None:
    x0, y0, x1, y1 = roi.x0, roi.y0, roi.x1, roi.y1
    candidates: list[tuple[Any, Any, Any, Any]] = []
    if y0 > 0:
        candidates.append((source_luma[y0 - 1, x0:x1], source_luma[y0, x0:x1], restored_luma[y0 - 1, x0:x1], restored_luma[y0, x0:x1]))
    if y1 < source_luma.shape[0]:
        candidates.append((source_luma[y1 - 1, x0:x1], source_luma[y1, x0:x1], restored_luma[y1 - 1, x0:x1], restored_luma[y1, x0:x1]))
    if x0 > 0:
        candidates.append((source_luma[y0:y1, x0 - 1], source_luma[y0:y1, x0], restored_luma[y0:y1, x0 - 1], restored_luma[y0:y1, x0]))
    if x1 < source_luma.shape[1]:
        candidates.append((source_luma[y0:y1, x1 - 1], source_luma[y0:y1, x1], restored_luma[y0:y1, x1 - 1], restored_luma[y0:y1, x1]))
    if not candidates:
        return None
    excesses = []
    for source_outside, source_inside, restored_outside, restored_inside in candidates:
        source_jump = float(np.mean(np.abs(source_inside - source_outside)))
        restored_jump = float(np.mean(np.abs(restored_inside - restored_outside)))
        excesses.append(max(0.0, restored_jump - source_jump))
    return max(excesses)


def _upper_check(value: float | None, threshold: float, unavailable_reason: str | None) -> MetricCheck:
    if value is None:
        return MetricCheck(CheckStatus.UNAVAILABLE, None, threshold, unavailable_reason or "metric unavailable")
    if value <= threshold:
        return MetricCheck(CheckStatus.PASS, value, threshold)
    if value <= threshold * _BORDERLINE_FACTOR:
        return MetricCheck(CheckStatus.BORDERLINE, value, threshold, "within the provisional borderline band")
    return MetricCheck(CheckStatus.FAIL, value, threshold, "exceeds the provisional threshold")


def _lower_check(value: float | None, threshold: float, unavailable_reason: str | None) -> MetricCheck:
    if value is None:
        return MetricCheck(CheckStatus.UNAVAILABLE, None, threshold, unavailable_reason or "metric unavailable")
    if value >= threshold:
        return MetricCheck(CheckStatus.PASS, value, threshold)
    if value >= threshold * _SHARPNESS_BORDERLINE_FACTOR:
        return MetricCheck(CheckStatus.BORDERLINE, value, threshold, "within the provisional borderline band")
    return MetricCheck(CheckStatus.FAIL, value, threshold, "below the provisional threshold")


def _seam_unavailable_reason(missing_frame: int | None, unmeasurable: bool) -> str | None:
    if missing_frame is not None:
        return f"no SpanROI supplied for frame {missing_frame}"
    if unmeasurable:
        return "ROI boundaries had no measurable neighboring pixels"
    return None


def _overall_status(metrics: dict[str, MetricCheck]) -> VerificationStatus:
    statuses = {metric.status for metric in metrics.values()}
    if CheckStatus.UNAVAILABLE in statuses:
        return VerificationStatus.UNAVAILABLE
    if CheckStatus.FAIL in statuses:
        return VerificationStatus.FAIL
    if CheckStatus.BORDERLINE in statuses:
        return VerificationStatus.BORDERLINE
    return VerificationStatus.PASS


def _retry_recommendation(
    status: VerificationStatus,
    residual_check: CheckStatus,
    retries_used: int,
    max_retries: int,
) -> RetryRecommendation:
    if status is not VerificationStatus.FAIL:
        reason = "retry only follows a confirmed verification failure"
        recommended = False
    elif residual_check is CheckStatus.UNAVAILABLE:
        reason = "residual detector did not complete; retry is not safe to recommend"
        recommended = False
    elif retries_used < max_retries:
        reason = "confirmed failure and retry budget remains"
        recommended = True
    else:
        reason = "confirmed failure but retry budget is exhausted"
        recommended = False
    return RetryRecommendation(recommended, retries_used, max_retries, reason)
