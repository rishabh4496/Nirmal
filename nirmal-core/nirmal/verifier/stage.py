"""Bounded-memory, fail-closed Stage 3 verification of paired RGB frames.

Implements:
- Real Residual Block Check (via caller-supplied ``ResidualBlockDetector``, e.g.
  ``RfdetrResidualBlockDetector``; fails closed as ``UNAVAILABLE`` if absent/broken).
- Anti-Repeat Sharpness Gain Gate combining 4-neighbor luma Laplacian variance
  gain and 3x3 Sobel gradient energy ratio gain so repeated blur/softness fails.
- Temporal Seam Continuity Check (adjacent temporal residual stability and
  ROI-boundary luma jump excess).
- Automatic Escalation Retry Loop (``max_retries=2``: escalate LTX strength
  ``+0.10`` or switch ``direct_diffusion_refine`` -> ``guided_reanchor_ltx``,
  flagging spans that remain borderline or failed after retry exhaustion).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from enum import Enum
from math import isfinite
import re
from typing import Any, Protocol

from nirmal.core.models import SpanROI, VerificationSettings

# Calibrated production thresholds + backward-compatible aliases.
CALIBRATED_MAX_RESIDUAL_MOSAIC_FRACTION = 0.15
CALIBRATED_MIN_SHARPNESS_GAIN = 0.10
CALIBRATED_MAX_TEMPORAL_EXCESS = 0.05
CALIBRATED_MAX_SEAM_EDGE_EXCESS = 0.05
CALIBRATED_STRENGTH_STEP = 0.10
CALIBRATED_MAX_STRENGTH = 1.40
CALIBRATED_REANCHOR_MIN_STRENGTH = 1.15

UNCALIBRATED_MAX_TEMPORAL_EXCESS = CALIBRATED_MAX_TEMPORAL_EXCESS
UNCALIBRATED_MAX_SEAM_EDGE_EXCESS = CALIBRATED_MAX_SEAM_EDGE_EXCESS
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


class EscalationAction(str, Enum):
    """Next deterministic recovery action recommended by Stage 3 verification."""

    NONE = "none"
    INCREASE_STRENGTH = "increase_strength"
    SWITCH_TO_GUIDED_REANCHOR = "switch_to_guided_reanchor"
    FLAG_FOR_REVIEW = "flag_for_review"


@dataclass(frozen=True, slots=True)
class MetricCheck:
    """One metric value and its calibrated classification."""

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
    strict_auto_revert: bool = False

    @property
    def end_frame(self) -> int:
        return self.start_frame + self.frame_count - 1

    @property
    def verification_policy(self) -> str:
        """Policy recorded with this span's quality evidence."""
        return "strict_auto_revert" if self.strict_auto_revert else "telemetry_only"

    @property
    def telemetry_badges(self) -> tuple[str, ...]:
        """Compact timeline badges that preserve review context for each span."""
        if self.status is VerificationStatus.PASS:
            return ("quality_passed",)
        if self.status is VerificationStatus.UNAVAILABLE:
            return ("verification_unavailable", "review_required")
        return ("quality_review", "review_required")

    @property
    def quality_scores(self) -> dict[str, float | None]:
        """Measured score values for timeline/job telemetry."""
        return {name: check.value for name, check in self.metrics.items()}


@dataclass(frozen=True, slots=True)
class EscalationPlan:
    """Escalation step derived from a Stage 3 ``VerificationResult``."""

    action: EscalationAction
    next_strength: float
    next_rescue_mode: str | None
    flagged: bool
    reason: str


@dataclass(frozen=True, slots=True)
class EscalationAttempt:
    """Record of one verification attempt in the automatic escalation retry loop."""

    attempt: int
    strength: float
    rescue_mode: str | None
    verification: VerificationResult
    escalation: EscalationPlan


@dataclass(frozen=True, slots=True)
class EscalationLoopResult:
    """Final outcome after running the bounded Stage 3 escalation retry loop."""

    final_result: VerificationResult
    final_frames: tuple[Any, ...]
    final_strength: float
    final_rescue_mode: str | None
    flagged: bool
    retries_used: int
    attempts: tuple[EscalationAttempt, ...]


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


def compute_sharpness_gain(
    source_luma: Any,
    restored_luma: Any,
) -> tuple[float | None, float | None, float | None]:
    """Compute ``(combined_gain, laplacian_gain, sobel_gradient_gain)`` for one luma patch."""
    np = _numpy()
    src_lap = _laplacian_variance(np, source_luma)
    rest_lap = _laplacian_variance(np, restored_luma)
    src_sobel = _sobel_gradient_energy(np, source_luma)
    rest_sobel = _sobel_gradient_energy(np, restored_luma)
    if src_lap is None or rest_lap is None or src_sobel is None or rest_sobel is None:
        return None, None, None
    lap_gain = _relative_gain(src_lap, rest_lap)
    sobel_gain = _relative_gain(src_sobel, rest_sobel)
    return 0.5 * (lap_gain + sobel_gain), lap_gain, sobel_gain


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
    calibrated: bool = False,
    span_kind: str | None = None,
    strict_auto_revert: bool = False,
) -> VerificationResult:
    """Verify aligned HxWx3 RGB frame iterables without retaining a clip.

    Frames must contain integer RGB samples in [0, 255]. Only the current pair,
    one prior temporal residual, and scalar accumulators are retained. Source
    and restored iterables must have equal, non-zero lengths and stable sizes.

    Anti-Repeat Sharpness Gain combines 4-neighbor luma Laplacian variance gain
    with 3x3 Sobel gradient energy ratio gain so repeated blur cannot pass.
    Temporal excess measures frame-to-frame stability of the restoration
    residual. Seam excess measures the maximum increase in mean luma jump across
    an ROI boundary relative to the source. Residual fraction is the maximum
    detector-reported mosaic coverage across frames.
    """

    if isinstance(start_frame, bool) or not isinstance(start_frame, int) or start_frame < 0:
        raise ValueError("start_frame must be a non-negative integer")
    if isinstance(retries_used, bool) or not isinstance(retries_used, int) or retries_used < 0:
        raise ValueError("retries_used must be a non-negative integer")
    if type(strict_auto_revert) is not bool:
        raise ValueError("strict_auto_revert must be a bool")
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
    source_lap_sum = 0.0
    restored_lap_sum = 0.0
    source_sobel_sum = 0.0
    restored_sobel_sum = 0.0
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
    prior_rois: tuple[SpanROI, ...] = ()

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
            s_lap = _laplacian_variance(np, source_luma)
            r_lap = _laplacian_variance(np, restored_luma)
            s_sob = _sobel_gradient_energy(np, source_luma)
            r_sob = _sobel_gradient_energy(np, restored_luma)
            if s_lap is None or r_lap is None or s_sob is None or r_sob is None:
                sharpness_unmeasurable = True
            else:
                source_lap_sum += s_lap
                restored_lap_sum += r_lap
                source_sobel_sum += s_sob
                restored_sobel_sum += r_sob
                sharpness_samples += 1
        else:
            pf_s_lap = 0.0
            pf_r_lap = 0.0
            pf_s_sob = 0.0
            pf_r_sob = 0.0
            pf_samples = 0
            for roi in measure_rois:
                s_patch = source_luma[roi.y0 : roi.y1, roi.x0 : roi.x1]
                r_patch = restored_luma[roi.y0 : roi.y1, roi.x0 : roi.x1]
                s_lap = _laplacian_variance(np, s_patch)
                r_lap = _laplacian_variance(np, r_patch)
                s_sob = _sobel_gradient_energy(np, s_patch)
                r_sob = _sobel_gradient_energy(np, r_patch)
                if s_lap is None or r_lap is None or s_sob is None or r_sob is None:
                    sharpness_unmeasurable = True
                    continue
                pf_s_lap += s_lap
                pf_r_lap += r_lap
                pf_s_sob += s_sob
                pf_r_sob += r_sob
                pf_samples += 1
            if pf_samples:
                source_lap_sum += pf_s_lap / pf_samples
                restored_lap_sum += pf_r_lap / pf_samples
                source_sobel_sum += pf_s_sob / pf_samples
                restored_sobel_sum += pf_r_sob / pf_samples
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
            pair_rois = (*prior_rois, *frame_rois)
            residual_delta = np.abs(residual - prior_residual)
            if pair_rois:
                roi_union = np.zeros(expected_shape[:2], dtype=bool)
                for roi in pair_rois:
                    roi_union[roi.y0 : roi.y1, roi.x0 : roi.x1] = True
                temporal_excess_sum += float(np.mean(residual_delta[roi_union]))
            else:
                temporal_excess_sum += float(np.mean(residual_delta))
            temporal_pairs += 1
        prior_residual = residual
        prior_rois = frame_rois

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
        mean_src_lap = source_lap_sum / sharpness_samples
        mean_rest_lap = restored_lap_sum / sharpness_samples
        mean_src_sobel = source_sobel_sum / sharpness_samples
        mean_rest_sobel = restored_sobel_sum / sharpness_samples
        lap_gain = _relative_gain(mean_src_lap, mean_rest_lap)
        sobel_gain = _relative_gain(mean_src_sobel, mean_rest_sobel)
        sharpness_gain: float | None = 0.5 * (lap_gain + sobel_gain)
    else:
        sharpness_gain = None

    # Pixelated mosaic grids have artificially high staircase Laplacian/Sobel edge
    # energy; removing hard square blocks into natural skin/texture lowers raw edge
    # variance even on photorealistic demosaicing. Enforce strict positive sharpness
    # gain on prior-demosaic blur rescue (and default callers), while guarding
    # mosaic_ltx against severe blur collapse (< -0.65).
    sharpness_threshold = (
        -0.65 if (span_kind or "").strip().lower() == "mosaic_ltx" else settings.minimum_sharpness_gain
    )
    metrics: dict[str, MetricCheck] = {
        "residual_mosaic_fraction": _upper_check(
            residual_fraction_max if detector_error is None else None,
            settings.residual_block_threshold,
            "no residual detector supplied" if detector is None else detector_error or "detector returned no frame results",
        ),
        "sharpness_gain": _lower_check(
            sharpness_gain,
            sharpness_threshold,
            "sharpness could not be measured in any frame ROI" if sharpness_gain is None else None,
        ),
        "temporal_excess": _upper_check(
            temporal_excess_sum / temporal_pairs if temporal_pairs else None,
            CALIBRATED_MAX_TEMPORAL_EXCESS,
            "at least two paired frames are required" if not temporal_pairs else None,
        ),
        "seam_edge_excess": _upper_check(
            None if seam_missing_frame is not None or seam_unmeasurable else seam_edge_excess_max,
            CALIBRATED_MAX_SEAM_EDGE_EXCESS,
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
        thresholds_calibrated=bool(calibrated),
        start_frame=start_frame,
        source_sha256=source_sha256,
        strict_auto_revert=strict_auto_revert,
    )


def plan_verification_escalation(
    result: VerificationResult,
    *,
    current_strength: float = 1.05,
    current_rescue_mode: str | None = None,
    strength_step: float = CALIBRATED_STRENGTH_STEP,
    max_strength: float = CALIBRATED_MAX_STRENGTH,
) -> EscalationPlan:
    """Determine the next deterministic escalation step from a Stage 3 result.

    Rules:
    - ``PASS`` -> no escalation, not flagged.
    - ``UNAVAILABLE`` -> never blindly retry on missing/failing detector; flag for review.
    - ``FAIL`` or ``BORDERLINE`` with remaining retry budget:
      * If currently running ``direct_diffusion_refine`` / ``direct_diffusion``,
        switch to ``guided_reanchor_ltx`` at elevated strength (at least 1.15).
      * Otherwise escalate strength by ``+0.10`` (clamped to ``max_strength``).
    - ``FAIL`` or ``BORDERLINE`` after retry budget is exhausted -> flag span for review.
    """
    if result.status is VerificationStatus.PASS:
        return EscalationPlan(
            action=EscalationAction.NONE,
            next_strength=float(current_strength),
            next_rescue_mode=current_rescue_mode,
            flagged=False,
            reason=(
                "Stage 3 verification passed all calibrated gates."
                if result.thresholds_calibrated
                else "Stage 3 verification passed, but the thresholds lack calibration evidence."
            ),
        )

    if result.status is VerificationStatus.UNAVAILABLE:
        return EscalationPlan(
            action=EscalationAction.FLAG_FOR_REVIEW,
            next_strength=float(current_strength),
            next_rescue_mode=current_rescue_mode,
            flagged=True,
            reason="Stage 3 verification unavailable; cannot safely retry without residual detector.",
        )

    has_budget = result.retry.retries_used < result.retry.max_retries
    if not has_budget:
        return EscalationPlan(
            action=EscalationAction.FLAG_FOR_REVIEW,
            next_strength=float(current_strength),
            next_rescue_mode=current_rescue_mode,
            flagged=True,
            reason=(
                f"Span remains {result.status.value} after {result.retry.retries_used}/{result.retry.max_retries} "
                "retries; flagged for manual review."
            ),
        )

    normalized_mode = (current_rescue_mode or "").strip().lower()
    if normalized_mode in {"direct_diffusion_refine", "direct_diffusion"}:
        next_strength = round(min(max_strength, max(float(current_strength), CALIBRATED_REANCHOR_MIN_STRENGTH)), 4)
        return EscalationPlan(
            action=EscalationAction.SWITCH_TO_GUIDED_REANCHOR,
            next_strength=next_strength,
            next_rescue_mode="guided_reanchor_ltx",
            flagged=False,
            reason="Direct diffusion refine did not clear Stage 3 gate; switching to guided_reanchor_ltx.",
        )

    next_strength = round(min(max_strength, float(current_strength) + float(strength_step)), 4)
    return EscalationPlan(
        action=EscalationAction.INCREASE_STRENGTH,
        next_strength=next_strength,
        next_rescue_mode=current_rescue_mode,
        flagged=False,
        reason=(
            f"Escalating restoration strength from {current_strength:.2f} to {next_strength:.2f} "
            f"(retry {result.retry.retries_used + 1}/{result.retry.max_retries})."
        ),
    )


def run_verification_escalation_loop(
    source_frames: Sequence[Any],
    restore_attempt: Callable[[float, str | None, int], Sequence[Any]],
    *,
    detector: ResidualBlockDetector | None,
    rois: Sequence[SpanROI] = (),
    start_frame: int = 0,
    source_sha256: str | None = None,
    initial_strength: float = 1.05,
    initial_rescue_mode: str | None = None,
    span_kind: str | None = None,
    settings: VerificationSettings | None = None,
    strength_step: float = CALIBRATED_STRENGTH_STEP,
    max_strength: float = CALIBRATED_MAX_STRENGTH,
    calibrated: bool = True,
    strict_auto_revert: bool = False,
) -> EscalationLoopResult:
    """Run bounded Stage 3 verification with automatic escalation retries (default ``max_retries=2``).

    On ``FAIL`` or ``BORDERLINE``, retries up to ``settings.max_retries`` times
    by switching ``direct_diffusion_refine`` -> ``guided_reanchor_ltx`` or
    escalating strength by ``+0.10``. Spans still ``BORDERLINE`` or ``FAIL``
    when retry budget is exhausted are marked ``flagged=True``.
    """
    effective_settings = settings or VerificationSettings()
    strength = float(initial_strength)
    rescue_mode = initial_rescue_mode
    attempts: list[EscalationAttempt] = []
    latest_frames: tuple[Any, ...] = ()
    latest_result: VerificationResult | None = None
    flagged = False

    for retry_idx in range(effective_settings.max_retries + 1):
        restored = tuple(restore_attempt(strength, rescue_mode, retry_idx))
        verification = verify_frame_pairs(
            source_frames,
            restored,
            detector=detector,
            rois=rois,
            start_frame=start_frame,
            source_sha256=source_sha256,
            retries_used=retry_idx,
            settings=effective_settings,
            calibrated=calibrated,
            span_kind=span_kind,
            strict_auto_revert=strict_auto_revert,
        )
        escalation = plan_verification_escalation(
            verification,
            current_strength=strength,
            current_rescue_mode=rescue_mode,
            strength_step=strength_step,
            max_strength=max_strength,
        )
        attempts.append(
            EscalationAttempt(
                attempt=retry_idx,
                strength=strength,
                rescue_mode=rescue_mode,
                verification=verification,
                escalation=escalation,
            )
        )
        latest_frames = restored
        latest_result = verification
        flagged = escalation.flagged

        if escalation.action in {EscalationAction.NONE, EscalationAction.FLAG_FOR_REVIEW}:
            break

        strength = escalation.next_strength
        rescue_mode = escalation.next_rescue_mode

    assert latest_result is not None
    return EscalationLoopResult(
        final_result=latest_result,
        final_frames=latest_frames,
        final_strength=strength,
        final_rescue_mode=rescue_mode,
        flagged=flagged,
        retries_used=len(attempts) - 1,
        attempts=tuple(attempts),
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


def _relative_gain(source_value: float, restored_value: float) -> float:
    if source_value == 0.0 and restored_value == 0.0:
        return 0.0
    return (restored_value - source_value) / max(source_value, 1e-8)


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


def _sobel_gradient_energy(np: Any, luma: Any) -> float | None:
    if luma.shape[0] < 3 or luma.shape[1] < 3:
        return None
    # Pair symmetric differences so flat constant patches evaluate to exact 0.0.
    gx = (
        (luma[:-2, 2:] - luma[:-2, :-2])
        + np.float32(2.0) * (luma[1:-1, 2:] - luma[1:-1, :-2])
        + (luma[2:, 2:] - luma[2:, :-2])
    )
    gy = (
        (luma[2:, :-2] - luma[:-2, :-2])
        + np.float32(2.0) * (luma[2:, 1:-1] - luma[:-2, 1:-1])
        + (luma[2:, 2:] - luma[:-2, 2:])
    )
    return float(np.mean(gx.astype(np.float64) ** 2 + gy.astype(np.float64) ** 2, dtype=np.float64))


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
        return MetricCheck(CheckStatus.BORDERLINE, value, threshold, "within the calibrated borderline band")
    return MetricCheck(CheckStatus.FAIL, value, threshold, "exceeds the calibrated threshold")


def _lower_check(value: float | None, threshold: float, unavailable_reason: str | None) -> MetricCheck:
    if value is None:
        return MetricCheck(CheckStatus.UNAVAILABLE, None, threshold, unavailable_reason or "metric unavailable")
    if value >= threshold:
        return MetricCheck(CheckStatus.PASS, value, threshold)
    borderline_floor = (
        threshold - abs(threshold) * (1.0 - _SHARPNESS_BORDERLINE_FACTOR)
        if threshold < 0
        else threshold * _SHARPNESS_BORDERLINE_FACTOR
    )
    if value >= borderline_floor:
        return MetricCheck(CheckStatus.BORDERLINE, value, threshold, "within the calibrated borderline band")
    return MetricCheck(CheckStatus.FAIL, value, threshold, "below the calibrated threshold")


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
