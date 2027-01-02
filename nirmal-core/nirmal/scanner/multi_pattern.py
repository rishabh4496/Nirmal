"""CPU-friendly mosaic, localized-blur, and face-aware detection primitives.

No OpenCV APIs are used here. NumPy is the only required image dependency;
SciPy accelerates the morphology and connected-component operations when it is
installed, and ONNX Runtime is optional for YuNet face proposals.
"""

from __future__ import annotations

import math
import os
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from nirmal.model_paths import default_models_root

from .frequency import (
    Sensitivity,
    SensitivityPreset,
    classify_blur_artifact,
    get_sensitivity_calibration,
    normalize_sensitivity,
)
from .types import Box, Detection

logger = logging.getLogger(__name__)

try:  # pragma: no cover - availability is environment-specific
    from scipy import ndimage as _ndi
except ImportError:  # pragma: no cover - exercised only in minimal installs
    _ndi = None


@dataclass(frozen=True, slots=True)
class MosaicCandidate:
    box: Box
    block_w: int
    block_h: int
    confidence: float
    artifact_type: str = "mosaic_coarse"

    def __post_init__(self) -> None:
        if self.block_w < 1 or self.block_h < 1:
            raise ValueError("mosaic block dimensions must be positive")
        if not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("mosaic confidence must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class BlurCandidate:
    box: Box
    confidence: float
    artifact_type: str = "defocus_blur"
    directional_coherence: float = 0.0
    motion_angle_deg: float | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("blur confidence must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class YuNetDetection:
    """YuNet face proposal with its five decoded facial landmarks."""

    box: Box
    score: float
    landmarks: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        if not math.isfinite(self.score) or not 0.0 <= self.score <= 1.0:
            raise ValueError("score must be finite and in [0, 1]")
        if len(self.landmarks) != 5 or any(
            len(point) != 2 or not all(math.isfinite(value) for value in point)
            for point in self.landmarks
        ):
            raise ValueError("landmarks must contain five finite x/y points")


def _rgb_array(image_rgb: Any) -> np.ndarray:
    image = np.asarray(image_rgb)
    if image.ndim != 3 or image.shape[2] != 3 or image.shape[0] < 3 or image.shape[1] < 3:
        raise ValueError("image_rgb must be an H x W x 3 RGB array")
    if not np.issubdtype(image.dtype, np.number) or not np.isfinite(image).all():
        raise ValueError("image_rgb must contain finite numeric values")
    return np.asarray(np.clip(image, 0, 255), dtype=np.float32)


def _gray(image: np.ndarray) -> np.ndarray:
    return image[..., 0] * 0.299 + image[..., 1] * 0.587 + image[..., 2] * 0.114


def _period_ratio_x(gradient: np.ndarray, period: int) -> tuple[np.ndarray, np.ndarray]:
    width = gradient.shape[1]
    usable = width - period
    if usable <= 0:
        return np.empty((gradient.shape[0], 0), dtype=np.float32), np.empty((gradient.shape[0], 0), dtype=np.float32)
    prefix = np.pad(np.cumsum(gradient, axis=1, dtype=np.float64), ((0, 0), (1, 0)))
    starts = np.arange(usable)
    interior = (prefix[:, starts + period] - prefix[:, starts + 1]) / max(1, period - 1)
    repeated_edge = np.minimum(gradient[:, :usable], gradient[:, period:period + usable])
    ratio = repeated_edge / (interior + 2.0)
    return ratio.astype(np.float32), repeated_edge.astype(np.float32)


def _period_ratio_y(gradient: np.ndarray, period: int) -> tuple[np.ndarray, np.ndarray]:
    height = gradient.shape[0]
    usable = height - period
    if usable <= 0:
        shape = (0, gradient.shape[1])
        return np.empty(shape, dtype=np.float32), np.empty(shape, dtype=np.float32)
    prefix = np.pad(np.cumsum(gradient, axis=0, dtype=np.float64), ((1, 0), (0, 0)))
    starts = np.arange(usable)
    interior = (prefix[starts + period, :] - prefix[starts + 1, :]) / max(1, period - 1)
    repeated_edge = np.minimum(gradient[:usable, :], gradient[period:period + usable, :])
    ratio = repeated_edge / (interior + 2.0)
    return ratio.astype(np.float32), repeated_edge.astype(np.float32)


def _period_support(
    ratio: np.ndarray,
    edge: np.ndarray,
    *,
    ratio_threshold: float = 3.2,
    edge_threshold: float = 8.0,
) -> float:
    if ratio.size == 0:
        return 0.0
    supported = (ratio >= ratio_threshold) & (edge >= edge_threshold)
    if not supported.any():
        return 0.0
    # The square root keeps a very small, strongly pixelated face competitive
    # with larger, lower-contrast regions when choosing candidate periods.
    return float(np.sqrt(np.count_nonzero(supported)) * np.mean(np.minimum(ratio[supported], 12.0)))


def _binary_closing_3x3(mask: np.ndarray) -> np.ndarray:
    """Fast 3x3 binary closing with pure-NumPy fallback when SciPy is absent."""

    if _ndi is not None:
        return _ndi.binary_closing(mask, structure=np.ones((3, 3), dtype=bool))
    dil = _dilate_axis(_dilate_axis(mask.astype(np.uint8), 3, axis=1), 3, axis=0) > 0
    er = ~(_dilate_axis(_dilate_axis((~dil).astype(np.uint8), 3, axis=1), 3, axis=0) > 0)
    return er


def _binary_opening_3x3(mask: np.ndarray) -> np.ndarray:
    if _ndi is not None:
        return _ndi.binary_opening(mask, structure=np.ones((3, 3), dtype=bool))
    er = ~(_dilate_axis(_dilate_axis((~mask).astype(np.uint8), 3, axis=1), 3, axis=0) > 0)
    return _dilate_axis(_dilate_axis(er.astype(np.uint8), 3, axis=1), 3, axis=0) > 0


def _binary_closing_k(mask: np.ndarray, size: int) -> np.ndarray:
    if _ndi is not None:
        return _ndi.binary_closing(mask, structure=np.ones((size, size), dtype=bool))
    dil = _dilate_axis(_dilate_axis(mask.astype(np.uint8), size, axis=1), size, axis=0) > 0
    return ~(_dilate_axis(_dilate_axis((~dil).astype(np.uint8), size, axis=1), size, axis=0) > 0)


def _dilate_axis(values: np.ndarray, size: int, axis: int) -> np.ndarray:
    if values.size == 0:
        return values
    if _ndi is not None:
        return _ndi.maximum_filter1d(values, size=max(1, size), axis=axis, mode="nearest")
    radius = max(0, size // 2)
    output = np.zeros_like(values)
    for offset in range(-radius, radius + 1):
        shifted = np.roll(values, offset, axis=axis)
        if offset < 0:
            slices = [slice(None)] * values.ndim
            slices[axis] = slice(offset, None)
            shifted[tuple(slices)] = 0
        elif offset > 0:
            slices = [slice(None)] * values.ndim
            slices[axis] = slice(None, offset)
            shifted[tuple(slices)] = 0
        output = np.maximum(output, shifted)
    return output


def _component_boxes(mask: np.ndarray) -> list[tuple[int, int, int, int, float]]:
    """Return half-open (x0, y0, x1, y1, fill) component bounds."""

    if _ndi is not None:
        labels, _ = _ndi.label(mask)
        objects = _ndi.find_objects(labels)
        output: list[tuple[int, int, int, int, float]] = []
        for label_id, region in enumerate(objects, start=1):
            if region is None:
                continue
            ys, xs = region
            area = int(np.count_nonzero(labels[region] == label_id))
            box_area = (xs.stop - xs.start) * (ys.stop - ys.start)
            output.append((xs.start, ys.start, xs.stop, ys.stop, area / max(1, box_area)))
        return output

    # Small pure-NumPy fallback. A four-connected flood fill is sufficient for
    # these masks because one period of morphology has already joined blocks.
    seen = np.zeros(mask.shape, dtype=bool)
    output = []
    height, width = mask.shape
    for y, x in np.argwhere(mask):
        if seen[y, x]:
            continue
        stack = [(int(y), int(x))]
        seen[y, x] = True
        xs, ys = [int(x)], [int(y)]
        while stack:
            cy, cx = stack.pop()
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
                    xs.append(nx)
                    ys.append(ny)
        x0, x1, y0, y1 = min(xs), max(xs) + 1, min(ys), max(ys) + 1
        output.append((x0, y0, x1, y1, len(xs) / max(1, (x1 - x0) * (y1 - y0))))
    return output


def _box_iou(left: Box, right: Box) -> float:
    x0, y0 = max(left.x0, right.x0), max(left.y0, right.y0)
    x1, y1 = min(left.x1, right.x1), min(left.y1, right.y1)
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = left.area + right.area - inter
    return inter / union if union > 0 else 0.0


def _fundamental_pitch(gradient_1d: np.ndarray, period: int, *, min_block: int = 4) -> int:
    """Reduce a harmonic period (e.g. 12/16/24) to its fundamental block pitch when supported."""

    if period < min_block * 2 or gradient_1d.size < min_block * 2:
        return period

    def _phase_stats(p: int) -> tuple[float, float, float]:
        best = (0.0, 0.0, 999.0)
        for phase in range(p):
            peaks = gradient_1d[phase::p]
            if peaks.size == 0 or (peaks.size < 2 and gradient_1d.size >= p * 2):
                continue
            mask = np.ones(gradient_1d.size, dtype=bool)
            mask[phase::p] = False
            interior = gradient_1d[mask]
            if interior.size == 0:
                continue
            if peaks.size == 1:
                int_med = float(np.median(interior))
                peak_val = float(peaks[0])
                if int_med <= 0.5 and peak_val >= 4.0:
                    contrast = peak_val / (int_med + 1.0)
                    if contrast > best[0]:
                        best = (contrast, peak_val, int_med)
                continue
            # Lower quartile rejects half-period false divisors where every other
            # boundary line is flat (0.0) even when peaks.size is even.
            peak_q25 = float(np.percentile(peaks, 25))
            if peak_q25 < 2.0:
                continue
            peak_med = float(np.median(peaks))
            int_med = float(np.median(interior))
            contrast = peak_med / (int_med + 1.0)
            if contrast > best[0]:
                best = (contrast, peak_q25, int_med)
        return best

    base_score, _, _ = _phase_stats(period)
    best_p = period
    for divisor in range(min_block, period // 2 + 1):
        if period % divisor != 0:
            continue
        score, peak_q25, int_med = _phase_stats(divisor)
        if (int_med <= 0.5 and peak_q25 >= 2.5) or score >= max(2.2, base_score * 0.65):
            best_p = divisor
            break
    return best_p


def _dedupe_mosaics(candidates: Iterable[MosaicCandidate]) -> list[MosaicCandidate]:
    result: list[MosaicCandidate] = []
    for item in sorted(candidates, key=lambda candidate: (-candidate.confidence, candidate.box.area)):
        if any(_box_iou(item.box, prior.box) >= 0.48 for prior in result):
            continue
        result.append(item)
    return result


def _periodic_boundary_support(signal: np.ndarray, period: int) -> tuple[float, float] | None:
    """Score repeated active boundaries in a local coarse-grid projection."""
    values = np.asarray(signal, dtype=np.float64)
    phase_index = np.arange(values.size) % period
    counts = np.bincount(phase_index, minlength=period)
    edge_sums = np.bincount(phase_index, weights=values, minlength=period)
    edge_means = edge_sums / np.maximum(counts, 1)
    interior_counts = values.size - counts
    interior_means = (float(np.sum(values)) - edge_sums) / np.maximum(interior_counts, 1)
    contrasts = edge_means / (interior_means + 0.25)
    best: tuple[float, float] | None = None
    for phase, edge_mean in enumerate(edge_means):
        edges = values[phase::period]
        if edges.size < 4 or interior_counts[phase] == 0:
            continue
        # A flat censor bar has a few strong outer edges and long zero runs.
        # A mosaic has active boundaries throughout most of the local lattice.
        active = np.count_nonzero(edges >= max(1.0, float(edge_mean) * 0.25)) / edges.size
        contrast = float(contrasts[phase])
        if active < 0.60:
            continue
        if best is None or contrast > best[0]:
            best = (contrast, float(edge_mean))
    return best


def _coarse_grid_window_candidates(
    gray: np.ndarray,
    *,
    min_block: int,
    max_block: int,
    candidate_periods: Sequence[int],
    minimum_area: float,
) -> list[MosaicCandidate]:
    """Recover low-contrast coarse grids from local edge projections after compression."""
    height, width = gray.shape
    window_h, window_w = min(height, 64), min(width, 96)
    if window_h < 48 or window_w < 72 or window_h * window_w < minimum_area:
        return []
    periods = sorted(
        {
            neighbor
            for pitch in candidate_periods
            for neighbor in (pitch - 1, pitch, pitch + 1)
            if max(9, min_block) <= neighbor <= min(24, max_block, window_h // 4, window_w // 4)
        }
    )
    if not periods:
        return []

    candidates: list[MosaicCandidate] = []
    y_starts = sorted(
        set(range(0, max(1, height - window_h + 1), 32))
        | set(range(16, max(17, height - window_h + 1), 32))
    )
    x_starts = sorted(
        set(range(0, max(1, width - window_w + 1), 32))
        | set(range(16, max(17, width - window_w + 1), 32))
    )
    if not y_starts or y_starts[-1] != height - window_h:
        y_starts.append(height - window_h)
    if not x_starts or x_starts[-1] != width - window_w:
        x_starts.append(width - window_w)
    for y0 in y_starts:
        for x0 in x_starts:
            patch = gray[y0 : y0 + window_h, x0 : x0 + window_w]
            gx = np.mean(np.abs(np.diff(patch, axis=1)), axis=0)
            gy = np.mean(np.abs(np.diff(patch, axis=0)), axis=1)
            x_scores = {
                period: score
                for period in periods
                if (score := _periodic_boundary_support(gx, period)) is not None
            }
            y_scores = {
                period: score
                for period in periods
                if (score := _periodic_boundary_support(gy, period)) is not None
            }
            if not x_scores or not y_scores:
                continue
            # The smallest supported period is the fundamental; larger multiples
            # repeat the same boundaries and should not turn fine grids coarse.
            supported_x = [period for period, score in x_scores.items() if score[0] >= 1.50]
            supported_y = [period for period, score in y_scores.items() if score[0] >= 1.50]
            if not supported_x or not supported_y:
                continue
            block_w = min(supported_x)
            block_h = min(supported_y)
            if min(x_scores[block_w][1], y_scores[block_h][1]) < 6.0:
                continue
            if any(
                (x_score := _periodic_boundary_support(gx, pitch)) is not None
                and (y_score := _periodic_boundary_support(gy, pitch)) is not None
                and x_score[0] >= 1.50
                and y_score[0] >= 1.50
                for pitch in range(min_block, min(8, max_block) + 1)
            ):
                continue
            confidence = float(np.clip((min(x_scores[block_w][0], y_scores[block_h][0]) - 1.35) / 1.6, 0.16, 0.85))
            candidates.append(
                MosaicCandidate(
                    Box(float(x0), float(y0), float(x0 + window_w), float(y0 + window_h)),
                    block_w,
                    block_h,
                    confidence,
                    "mosaic_coarse",
                )
            )
    return _dedupe_mosaics(candidates)


def detect_mosaic_blocks(
    image_rgb: Any,
    *,
    min_block: int = 4,
    max_block: int = 64,
    min_area_percent: float | None = None,
    sensitivity: Sensitivity | SensitivityPreset | str = "balanced",
) -> list[MosaicCandidate]:
    """Find locally repeated horizontal/vertical step lattices.

    Supports ``"low"``, ``"balanced"`` (alias ``"normal"``), and ``"aggressive"``
    (alias ``"high"``) sensitivity presets. Periods are estimated independently
    on each axis down to 4px blocks, classifying each candidate as
    ``"mosaic_fine"`` (max block <= 8px) or ``"mosaic_coarse"``.
    """

    if type(min_block) is not int or type(max_block) is not int or min_block < 2 or max_block < min_block:
        raise ValueError("block range must contain positive integer periods")
    cal = get_sensitivity_calibration(sensitivity)
    resolved_min_area = cal.mosaic_min_area_percent if min_area_percent is None else min_area_percent
    if not math.isfinite(resolved_min_area) or not 0.0 <= resolved_min_area <= 100.0:
        raise ValueError("min_area_percent must be in [0, 100]")
    ratio_thresh = cal.mosaic_ratio_threshold
    edge_thresh = cal.mosaic_edge_threshold
    grid_score_min = cal.mosaic_grid_score_min
    conf_min = cal.mosaic_confidence_min

    image = _rgb_array(image_rgb)
    gray = _gray(image)
    height, width = gray.shape
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))

    x_periods: list[tuple[float, int]] = []
    y_periods: list[tuple[float, int]] = []
    # Period ranking only needs a representative set of scan lines. Full-size
    # maps are built below for the selected periods and final box extraction.
    rank_gx = gx[::2, :]
    rank_gy = gy[:, ::2]
    for period in range(min_block, min(max_block, width - 2) + 1):
        ratio, edge = _period_ratio_x(rank_gx, period)
        support = _period_support(ratio, edge, ratio_threshold=ratio_thresh, edge_threshold=edge_thresh)
        if support:
            x_periods.append((support, period))
    for period in range(min_block, min(max_block, height - 2) + 1):
        ratio, edge = _period_ratio_y(rank_gy, period)
        support = _period_support(ratio, edge, ratio_threshold=ratio_thresh, edge_threshold=edge_thresh)
        if support:
            y_periods.append((support, period))
    if not x_periods or not y_periods:
        return []

    # Keep the strongest distinct lattice periods. Aliased divisors are useful
    # in some content, but nearby values add cost without adding localization.
    x_periods.sort(reverse=True)
    y_periods.sort(reverse=True)
    x_selected: list[int] = []
    y_selected: list[int] = []
    for _, period in x_periods:
        if all(abs(period - prior) > 1 for prior in x_selected):
            x_selected.append(period)
        if len(x_selected) >= 9:
            break
    for _, period in y_periods:
        if all(abs(period - prior) > 1 for prior in y_selected):
            y_selected.append(period)
        if len(y_selected) >= 9:
            break

    minimum_area = width * height * resolved_min_area / 100.0
    candidates: list[MosaicCandidate] = []
    x_maps: dict[int, np.ndarray] = {}
    y_maps: dict[int, np.ndarray] = {}
    for block_w in x_selected:
        x_ratio, x_edge = _period_ratio_x(gx, block_w)
        x_support = np.where((x_ratio >= ratio_thresh) & (x_edge >= edge_thresh), np.minimum(x_ratio / 5.0, 2.2), 0.0)
        x_support = np.pad(x_support, ((0, 0), (0, block_w + 1)))[:, :width]
        x_maps[block_w] = _dilate_axis(x_support, block_w, axis=1)
    for block_h in y_selected:
        y_ratio, y_edge = _period_ratio_y(gy, block_h)
        y_support = np.where((y_ratio >= ratio_thresh) & (y_edge >= edge_thresh), np.minimum(y_ratio / 5.0, 2.2), 0.0)
        y_support = np.pad(y_support, ((0, block_h + 1), (0, 0)))[:height, :]
        y_maps[block_h] = _dilate_axis(y_support, block_h, axis=0)
    for block_w, x_support in x_maps.items():
        for block_h, y_support in y_maps.items():
            # Vertical and horizontal lattice evidence is usually strongest on
            # different pixels of the same grid. Their dilated union retains a
            # tiny face mosaic with only one or two internal edges per axis.
            grid_score = np.maximum(x_support, y_support)
            mask = grid_score >= grid_score_min
            if not mask.any():
                continue
            mask = _binary_closing_3x3(mask)
            # Require two-axis lattice agreement so isolated 1D natural stripes
            # do not trip aggressive presets, while allowing sparse fine grids (<= 8px).
            is_fine_pair = max(block_w, block_h) <= 8
            if is_fine_pair:
                two_axis_ratio = 0.01 if cal.preset == "aggressive" else 0.02
            else:
                two_axis_ratio = 0.015 if cal.preset == "aggressive" else 0.025
            for x0, y0, x1, y1, fill in _component_boxes(mask):
                area = (x1 - x0) * (y1 - y0)
                if area < minimum_area or fill < 0.22:
                    continue
                both_axes = (x_support[y0:y1, x0:x1] >= grid_score_min) & (y_support[y0:y1, x0:x1] >= grid_score_min)
                if float(np.count_nonzero(both_axes)) < max(1.0, area * two_axis_ratio):
                    continue
                region_score = float(np.mean(grid_score[y0:y1, x0:x1]))
                confidence = float(np.clip((region_score - (grid_score_min - 0.26)) / 1.35, 0.0, 1.0))
                if confidence < conf_min:
                    continue
                pad_x, pad_y = block_w // 2, block_h // 2
                bx0, by0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
                bx1, by1 = min(width, x1 + pad_x), min(height, y1 + pad_y)
                # Estimate the true fundamental pitch strictly inside the unpadded
                # component core (trimming up to one half-period of dilated border halo)
                # so surrounding natural texture cannot hide fine divisors.
                core = gray[y0:y1, x0:x1]
                ty = min(block_h // 2, core.shape[0] // 5) if core.shape[0] >= 20 else 0
                tx = min(block_w // 2, core.shape[1] // 5) if core.shape[1] >= 20 else 0
                core_inner = core[ty : core.shape[0] - ty, tx : core.shape[1] - tx]
                eff_w = (
                    _fundamental_pitch(np.median(np.abs(np.diff(core_inner, axis=1)), axis=0), block_w, min_block=min_block)
                    if core_inner.shape[1] >= 8
                    else block_w
                )
                eff_h = (
                    _fundamental_pitch(np.median(np.abs(np.diff(core_inner, axis=0)), axis=1), block_h, min_block=min_block)
                    if core_inner.shape[0] >= 8
                    else block_h
                )
                box = Box(float(bx0), float(by0), float(bx1), float(by1))
                artifact_type = "mosaic_fine" if max(eff_w, eff_h) <= 8 else "mosaic_coarse"
                candidates.append(MosaicCandidate(box, eff_w, eff_h, confidence, artifact_type))
    candidates = _dedupe_mosaics(candidates)
    if not any(candidate.block_w > 8 and candidate.block_h > 8 for candidate in candidates):
        candidates.extend(
            _coarse_grid_window_candidates(
                gray,
                min_block=min_block,
                max_block=max_block,
                candidate_periods=[
                    period
                    for _, period in sorted(
                        (item for item in (*x_periods, *y_periods) if 9 <= item[1] <= 24),
                        reverse=True,
                    )[:6]
                ],
                minimum_area=minimum_area,
            )
        )
    return _dedupe_mosaics(candidates)[:32]


def _expand_box_to_local_mosaic_edges(
    image_rgb: Any,
    box: Box,
    *,
    margin: int = 96,
    use_gpu: bool = False,
    require_gpu: bool = False,
    sensitivity: Sensitivity | SensitivityPreset | str = "balanced",
) -> Box:
    """Tighten a tracked box to nearby repeated mosaic block boundaries.

    Only the local crop is analyzed. A candidate must overlap the tracked box,
    which prevents a separate lattice in the surrounding background from
    pulling the box outward.
    """
    if type(margin) is not int or margin < 0:
        raise ValueError("margin must be a non-negative integer")
    image = _rgb_array(image_rgb)
    height, width = image.shape[:2]
    tracked = box.clamped(width, height)
    x0 = max(0, int(math.floor(tracked.x0)) - margin)
    y0 = max(0, int(math.floor(tracked.y0)) - margin)
    x1 = min(width, int(math.ceil(tracked.x1)) + margin)
    y1 = min(height, int(math.ceil(tracked.y1)) + margin)
    crop = image[y0:y1, x0:x1]
    if crop.shape[0] < 48 or crop.shape[1] < 48:
        return tracked

    if use_gpu:
        try:
            from .gpu_kernels import detect_mosaic_blocks_gpu

            candidates = detect_mosaic_blocks_gpu(
                crop,
                min_block=8,
                max_block=42,
                min_area_percent=0.15,
                sensitivity=sensitivity,
            )
        except Exception:
            if require_gpu:
                raise RuntimeError(
                    "Turbo CUDA local mosaic refinement failed; CPU fallback is disabled"
                ) from None
            candidates = detect_mosaic_blocks(
                crop,
                min_block=8,
                max_block=42,
                min_area_percent=0.15,
            )
    else:
        candidates = detect_mosaic_blocks(
            crop,
            min_block=8,
            max_block=42,
            min_area_percent=0.15,
        )
    overlapping: list[tuple[float, float, MosaicCandidate, Box]] = []
    for candidate in candidates:
        candidate_box = Box(
            candidate.box.x0 + x0,
            candidate.box.y0 + y0,
            candidate.box.x1 + x0,
            candidate.box.y1 + y0,
        )
        overlap = _overlap_fraction(tracked, candidate_box)
        if overlap <= 0.04:
            continue
        center_distance = math.hypot(
            0.5 * (tracked.x0 + tracked.x1 - candidate_box.x0 - candidate_box.x1),
            0.5 * (tracked.y0 + tracked.y1 - candidate_box.y0 - candidate_box.y1),
        )
        overlapping.append((overlap, -center_distance, candidate, candidate_box))
    if not overlapping:
        return tracked

    fine_periods = []
    for item in overlapping:
        candidate, candidate_box = item[2], item[3]
        if min(candidate.block_w, candidate.block_h) > 8 or candidate.confidence < 0.50:
            continue
        if candidate.block_w >= candidate.block_h:
            expansion = max(
                max(0.0, tracked.x0 - candidate_box.x0),
                max(0.0, candidate_box.x1 - tracked.x1),
            )
            required_expansion = max(2.0, candidate.block_w * 0.25)
        else:
            expansion = max(
                max(0.0, tracked.y0 - candidate_box.y0),
                max(0.0, candidate_box.y1 - tracked.y1),
            )
            required_expansion = max(2.0, candidate.block_h * 0.25)
        if expansion >= required_expansion:
            fine_periods.append(item)
    coarse_periods = [
        item
        for item in overlapping
        if min(item[2].block_w, item[2].block_h) > 8
    ]
    selection_pool = fine_periods or coarse_periods or overlapping
    _, _, _, selected_box = max(
        selection_pool,
        key=lambda item: (item[0], item[1], item[2].confidence),
    )
    expanded = Box(
        min(tracked.x0, selected_box.x0),
        min(tracked.y0, selected_box.y0),
        max(tracked.x1, selected_box.x1),
        max(tracked.y1, selected_box.y1),
    )
    return expanded.clamped(width, height)


def _matches_tight_high_confidence_mosaic(box: Box, candidates: Sequence[MosaicCandidate]) -> bool:
    return any(
        candidate.confidence >= 0.78
        and _box_iou(box, candidate.box) >= 0.85
        and _overlap_fraction(box, candidate.box) >= 0.90
        for candidate in candidates
    )


def _uniform(array: np.ndarray, size: int) -> np.ndarray:
    if _ndi is not None:
        return _ndi.uniform_filter(array, size=size, mode="reflect")
    radius = max(1, size // 2)
    padded = np.pad(array, radius, mode="reflect")
    summed = np.pad(padded, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    span = radius * 2 + 1
    return (summed[span:, span:] - summed[:-span, span:] - summed[span:, :-span] + summed[:-span, :-span]) / (span * span)


def _overlap_fraction(inner: Box, outer: Box) -> float:
    x0, y0 = max(inner.x0, outer.x0), max(inner.y0, outer.y0)
    x1, y1 = min(inner.x1, outer.x1), min(inner.y1, outer.y1)
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    return intersection / min(inner.area, outer.area) if min(inner.area, outer.area) > 0 else 0.0


def detect_localized_blur(
    image_rgb: Any,
    *,
    exclude_boxes: Sequence[Box] = (),
    min_area_percent: float | None = None,
    sensitivity: Sensitivity | SensitivityPreset | str = "balanced",
) -> list[BlurCandidate]:
    """Detect abrupt, spatially bounded reductions in high-frequency detail or directional motion blur.

    Supports ``"low"``, ``"balanced"`` (alias ``"normal"``), and ``"aggressive"``
    (alias ``"high"``) sensitivity presets and classifies each candidate as
    ``"motion_blur"`` or ``"defocus_blur"`` using the 2D gradient structure tensor.
    """

    cal = get_sensitivity_calibration(sensitivity)
    resolved_min_area = cal.blur_min_area_percent if min_area_percent is None else min_area_percent
    if not math.isfinite(resolved_min_area) or not 0.0 <= resolved_min_area <= 100.0:
        raise ValueError("min_area_percent must be in [0, 100]")
    image = _rgb_array(image_rgb)
    gray = _gray(image)
    height, width = gray.shape
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    gradient = np.hypot(gx, gy)
    laplacian = np.abs(
        4.0 * gray
        - np.roll(gray, 1, axis=0)
        - np.roll(gray, -1, axis=0)
        - np.roll(gray, 1, axis=1)
        - np.roll(gray, -1, axis=1)
    )
    laplacian[0, :] = laplacian[-1, :] = 0.0
    laplacian[:, 0] = laplacian[:, -1] = 0.0

    gradient_scales = [_uniform(gradient, size) for size in (7, 15, 31)]
    lap_scales = [np.sqrt(np.maximum(0.0, _uniform(laplacian * laplacian, size))) for size in (7, 15, 31)]
    gradient_reference = max(float(np.median(value)) for value in gradient_scales)
    lap_reference = max(float(np.median(value)) for value in lap_scales)
    if gradient_reference < 1.0 or lap_reference < 1.0:
        return []

    # A candidate must be weak at more than one support scale. This keeps single
    # smooth gradients and isolated texture holes from becoming blur boxes.
    grad_norm = np.median(np.stack([value / gradient_reference for value in gradient_scales]), axis=0)
    lap_norm = np.median(np.stack([value / lap_reference for value in lap_scales]), axis=0)
    detail = np.sqrt(np.maximum(0.0, grad_norm * lap_norm))
    frame_median = float(np.median(detail))
    local_context = _uniform(detail, max(31, (min(height, width) // 10) | 1))
    g_fac = cal.blur_global_factor
    l_fac = cal.blur_local_factor
    global_low = (detail < max(0.035, frame_median * g_fac)) & (
        detail < np.maximum(frame_median * (g_fac + 0.10), local_context * (l_fac + 0.03))
    )
    local_low = (
        (detail < local_context * l_fac)
        & (local_context >= max(0.15, frame_median * 0.85))
        & (detail < max(0.65, frame_median * (l_fac + 0.18)))
    )

    # Directional motion-blur channel: catches subtle 1D blur where one gradient
    # axis collapses while the orthogonal axis remains nearly sharp.
    gx_ref = max(float(np.median(_uniform(gx, 15))), 1e-3)
    gy_ref = max(float(np.median(_uniform(gy, 15))), 1e-3)
    gx_norm = _uniform(gx, 15) / gx_ref
    gy_norm = _uniform(gy, 15) / gy_ref
    dir_min = np.minimum(gx_norm, gy_norm)
    dir_max = np.maximum(gx_norm, gy_norm)
    dir_ratio = dir_min / (dir_max + 1e-4)
    dir_low = (dir_min < cal.blur_dir_norm_limit) & (dir_ratio < cal.blur_dir_anisotropy_limit)

    low_detail = global_low | local_low | dir_low

    excluded = np.zeros((height, width), dtype=bool)
    for box in exclude_boxes:
        try:
            clipped = box.clamped(width, height)
        except ValueError:
            continue
        x0, y0, x1, y1 = map(int, (clipped.x0, clipped.y0, clipped.x1, clipped.y1))
        excluded[y0:y1, x0:x1] = True
    low_detail[excluded] = False
    low_detail = _binary_opening_3x3(low_detail)
    low_detail = _binary_closing_k(low_detail, 9)
    minimum_area = width * height * resolved_min_area / 100.0
    candidates: list[BlurCandidate] = []
    for x0, y0, x1, y1, fill in _component_boxes(low_detail):
        box_area = (x1 - x0) * (y1 - y0)
        if box_area < minimum_area or fill < 0.48:
            continue
        pad = max(8, int(min(28, min(x1 - x0, y1 - y0) * 0.10)))
        ox0, oy0 = max(0, x0 - pad), max(0, y0 - pad)
        ox1, oy1 = min(width, x1 + pad), min(height, y1 + pad)
        outer_values = detail[oy0:oy1, ox0:ox1]
        ring_mask = np.ones(outer_values.shape, dtype=bool)
        ring_mask[y0 - oy0:y1 - oy0, x0 - ox0:x1 - ox0] = False
        if excluded[oy0:oy1, ox0:ox1].any():
            ring_mask &= ~excluded[oy0:oy1, ox0:ox1]
        inside = detail[y0:y1, x0:x1]
        if ring_mask.any():
            outside_energy = float(np.median(outer_values[ring_mask]))
            outside_dir_min = float(np.median(dir_min[oy0:oy1, ox0:ox1][ring_mask]))
        else:
            outside_energy = 0.0
            outside_dir_min = 0.0
        inside_energy = float(np.median(inside))
        inside_dir_min = float(np.median(dir_min[y0:y1, x0:x1]))

        iso_ok = outside_energy >= max(frame_median * 0.55, inside_energy * cal.blur_outside_ratio_min)
        dir_ok = (
            outside_dir_min >= max(0.50, inside_dir_min * cal.blur_outside_ratio_min)
            and float(np.median(dir_ratio[y0:y1, x0:x1])) < cal.blur_dir_anisotropy_limit + 0.08
        )
        if not (iso_ok or dir_ok):
            continue

        # A censor blur usually has at least two sides where sharp context meets
        # a uniformly soft interior. Natural bokeh tends to have a curved or
        # gradual boundary and fails this side-wise contrast check.
        strip = max(2, min(8, pad))
        metric_map = detail if iso_ok else dir_min
        inside_ref = inside_energy if iso_ok else inside_dir_min
        metric_median = frame_median if iso_ok else 0.70
        side_contrasts = []
        for side in (
            metric_map[max(0, y0 - strip):min(height, y0 + strip), x0:x1],
            metric_map[max(0, y1 - strip):min(height, y1 + strip), x0:x1],
            metric_map[y0:y1, max(0, x0 - strip):min(width, x0 + strip)],
            metric_map[y0:y1, max(0, x1 - strip):min(width, x1 + strip)],
        ):
            if side.size:
                side_contrasts.append(float(np.median(side)))
        strong_sides = sum(
            value >= max(inside_ref * cal.blur_side_contrast_factor, metric_median * 0.30)
            for value in side_contrasts
        )
        if strong_sides < 2:
            continue

        iso_conf = float(np.clip((outside_energy / max(inside_energy, 0.015) - (cal.blur_outside_ratio_min - 0.25)) / 3.0, 0.0, 1.0))
        dir_conf = float(np.clip((outside_dir_min / max(inside_dir_min, 0.025) - (cal.blur_outside_ratio_min - 0.20)) / 3.0, 0.0, 1.0))
        confidence = max(iso_conf, dir_conf) if dir_ok else iso_conf
        artifact_type, coherence, motion_angle = classify_blur_artifact(
            gray[y0:y1, x0:x1],
            motion_coherence_min=cal.motion_coherence_min,
        )
        if dir_ok and not iso_ok:
            artifact_type = "motion_blur"
        candidates.append(
            BlurCandidate(
                Box(float(x0), float(y0), float(x1), float(y1)),
                confidence,
                artifact_type=artifact_type,
                directional_coherence=coherence,
                motion_angle_deg=motion_angle,
            )
        )

    # Overlapping components can result from the several analysis scales.
    result: list[BlurCandidate] = []
    for item in sorted(candidates, key=lambda candidate: (-candidate.confidence, -candidate.box.area)):
        if any(_box_iou(item.box, prior.box) >= 0.50 for prior in result):
            continue
        result.append(item)
    return result


def _sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _nms(boxes: list[Box], scores: list[float], threshold: float = 0.35) -> list[int]:
    order = sorted(range(len(boxes)), key=lambda index: (-scores[index], boxes[index].x0, boxes[index].y0))
    keep: list[int] = []
    while order:
        current = order.pop(0)
        keep.append(current)
        order = [index for index in order if _box_iou(boxes[current], boxes[index]) <= threshold]
    return keep


class YuNetFaceRouter:
    """YuNet face proposals with provider fallback and a small-box geometry fallback."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        score_threshold: float = 0.25,
        providers: Sequence[str] | None = None,
        require_cuda: bool = False,
    ) -> None:
        if not math.isfinite(score_threshold) or not 0.0 <= score_threshold <= 1.0:
            raise ValueError("score_threshold must be in [0, 1]")
        self.score_threshold = score_threshold
        self.model_path = Path(model_path) if model_path is not None else self._default_model_path()
        self._session: Any | None = None
        self._input_name: str | None = None
        self._input_shape: tuple[Any, ...] = ()
        self._load_error: str | None = None
        self.providers = tuple(providers) if providers is not None else ()
        if type(require_cuda) is not bool:
            raise TypeError("require_cuda must be bool")
        self.require_cuda = require_cuda
        try:
            if self.model_path.is_file():
                import onnxruntime as ort

                if providers is None:
                    available = ort.get_available_providers()
                    if require_cuda:
                        if "CUDAExecutionProvider" not in available:
                            raise RuntimeError("ONNX Runtime CUDAExecutionProvider is unavailable")
                        requested = ["CUDAExecutionProvider"]
                    else:
                        requested = (
                            ["CUDAExecutionProvider", "CPUExecutionProvider"]
                            if "CUDAExecutionProvider" in available
                            else ["CPUExecutionProvider"]
                        )
                else:
                    requested = list(providers)
                    if not requested or any(not isinstance(item, str) or not item for item in requested):
                        raise ValueError("providers must contain one or more provider names")
                    if require_cuda and "CUDAExecutionProvider" not in requested:
                        raise ValueError("require_cuda needs CUDAExecutionProvider")
                    if require_cuda:
                        requested = [item for item in requested if item != "CPUExecutionProvider"]
                    elif "CPUExecutionProvider" not in requested:
                        requested.append("CPUExecutionProvider")
                if "CUDAExecutionProvider" in requested:
                    try:
                        import torch  # noqa: F401 -- loads CUDA DLLs before ONNX Runtime provider creation

                        preload_dlls = getattr(ort, "preload_dlls", None)
                        if callable(preload_dlls):
                            preload_dlls()
                    except Exception:
                        pass
                try:
                    session_options = None
                    if require_cuda:
                        session_options = ort.SessionOptions()
                        session_options.add_session_config_entry(
                            "session.disable_cpu_ep_fallback", "1"
                        )
                    session_kwargs = {"providers": requested}
                    if session_options is not None:
                        session_kwargs["sess_options"] = session_options
                    self._session = ort.InferenceSession(
                        os.fspath(self.model_path), **session_kwargs
                    )
                    active = tuple(self._session.get_providers())
                    if "CUDAExecutionProvider" in requested and "CUDAExecutionProvider" not in active:
                        if require_cuda:
                            raise RuntimeError("ONNX Runtime did not activate CUDAExecutionProvider")
                        self._session = ort.InferenceSession(
                            os.fspath(self.model_path), providers=["CPUExecutionProvider"]
                        )
                except Exception:
                    if require_cuda:
                        raise
                    if "CUDAExecutionProvider" not in requested:
                        raise
                    self._session = ort.InferenceSession(
                        os.fspath(self.model_path), providers=["CPUExecutionProvider"]
                    )
                self.providers = tuple(self._session.get_providers())
                input_meta = self._session.get_inputs()[0]
                self._input_name = input_meta.name
                self._input_shape = tuple(input_meta.shape)
        except Exception as exc:  # corrupted/missing optional model fails closed
            if require_cuda:
                raise RuntimeError(
                    f"CUDA YuNet initialization failed: {type(exc).__name__}"
                ) from exc
            self._load_error = type(exc).__name__
            self._session = None
        if require_cuda and self._session is None:
            raise RuntimeError(f"CUDA YuNet model is unavailable: {self.model_path}")

    def require_cuda_provider(self) -> None:
        """Reconfigure the existing session to CUDA only, or fail closed."""
        try:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
            session = ort.InferenceSession(
                os.fspath(self.model_path),
                sess_options=options,
                providers=["CUDAExecutionProvider"],
            )
        except Exception as exc:
            raise RuntimeError(
                f"YuNet could not load with CUDA-only execution: {type(exc).__name__}"
            ) from exc
        active = tuple(session.get_providers())
        if "CUDAExecutionProvider" not in active:
            raise RuntimeError(f"YuNet CUDA provider is not active: {active}")
        self._session = session
        input_meta = self._session.get_inputs()[0]
        self._input_name = input_meta.name
        self._input_shape = tuple(input_meta.shape)
        self.providers = active
        self.require_cuda = True

    @staticmethod
    def _default_model_path() -> Path:
        filename = "face_detection_yunet_2023mar.onnx"
        configured = os.environ.get("NIRMAL_YUNET_MODEL")
        if configured:
            return Path(configured)
        models_root = default_models_root() / "restoration"
        for candidate in (
            models_root / "specialists" / filename,
            models_root / filename,
        ):
            if candidate.is_file():
                return candidate
        return models_root / "specialists" / filename

    @property
    def available(self) -> bool:
        return self._session is not None

    def _input_tensor(self, image: np.ndarray) -> tuple[np.ndarray, float, float]:
        shape = self._input_shape
        layout_nchw = len(shape) == 4 and shape[1] in (1, 3, "1", "3")
        if layout_nchw:
            target_h = shape[2] if isinstance(shape[2], int) else 640
            target_w = shape[3] if isinstance(shape[3], int) else 640
        else:
            target_h = shape[1] if len(shape) == 4 and isinstance(shape[1], int) else 640
            target_w = shape[2] if len(shape) == 4 and isinstance(shape[2], int) else 640
        target_h, target_w = max(32, int(target_h)), max(32, int(target_w))
        source_h, source_w = image.shape[:2]
        ys = np.minimum((np.arange(target_h) * source_h / target_h).astype(int), source_h - 1)
        xs = np.minimum((np.arange(target_w) * source_w / target_w).astype(int), source_w - 1)
        resized = image[ys[:, None], xs[None, :], :][:, :, ::-1]  # YuNet's training input is BGR.
        # FaceDetectorYN feeds the model raw BGR intensities through
        # blobFromImage's default scale=1 and mean=(0, 0, 0).
        tensor = resized
        if layout_nchw:
            tensor = np.transpose(tensor, (2, 0, 1))
        tensor = tensor[None, ...].astype(np.float32, copy=False)
        return tensor, source_w / target_w, source_h / target_h

    @staticmethod
    def _as_nhwc(output: np.ndarray, channels: int) -> np.ndarray:
        value = np.asarray(output)
        if value.ndim == 4 and value.shape[1] == channels:
            value = np.transpose(value, (0, 2, 3, 1))
        if value.ndim == 4:
            value = value[0]
        if value.ndim == 3 and value.shape[-1] == channels:
            return value
        return np.empty((0, 0, channels), dtype=np.float32)

    @staticmethod
    def _flat_channels(output: np.ndarray, channels: int) -> np.ndarray:
        """Normalize YuNet's NCHW, NHWC, and flattened [1, N, C] heads."""
        value = np.asarray(output)
        if value.ndim == 4:
            if value.shape[1] == channels:
                value = np.transpose(value, (0, 2, 3, 1))
            if value.shape[0] == 1:
                value = value[0]
        elif value.ndim == 3 and value.shape[0] == channels and value.shape[-1] != channels:
            value = np.transpose(value, (1, 2, 0))
        elif value.ndim == 3 and value.shape[0] == 1 and value.shape[-1] == channels:
            value = value[0]
        if channels == 1 and value.ndim == 2:
            return value.reshape(-1, 1)
        if channels == 1 and value.ndim == 1:
            return value.reshape(-1, 1)
        if value.ndim >= 2 and value.shape[-1] == channels:
            return value.reshape(-1, channels)
        return np.empty((0, channels), dtype=np.float32)

    def _decode_outputs_with_landmarks(
        self,
        outputs: Sequence[np.ndarray],
        names: Sequence[str],
        scale_x: float,
        scale_y: float,
        width: int,
        height: int,
        *,
        score_threshold: float,
    ) -> list[YuNetDetection]:
        name_values = {name.casefold(): np.asarray(value) for name, value in zip(names, outputs)}
        proposals: list[YuNetDetection] = []
        for stride in (8, 16, 32):
            cls_value = name_values.get(f"cls_{stride}")
            obj_value = name_values.get(f"obj_{stride}")
            bbox_value = name_values.get(f"bbox_{stride}")
            kps_value = name_values.get(f"kps_{stride}")
            if any(value is None for value in (cls_value, obj_value, bbox_value, kps_value)):
                continue

            cls_map = self._flat_channels(cls_value, 1)[:, 0]
            obj_map = self._flat_channels(obj_value, 1)[:, 0]
            bbox_map = self._flat_channels(bbox_value, 4)
            kps_map = self._flat_channels(kps_value, 10)
            target_h = max(1, int(round(height / scale_y)))
            target_w = max(1, int(round(width / scale_x)))
            cols = target_w // stride
            expected_count = (target_h // stride) * cols
            if any(value.shape[0] != expected_count for value in (cls_map, obj_map, bbox_map, kps_map)):
                continue

            scores = np.sqrt(
                np.clip(cls_map, 0.0, 1.0) * np.clip(obj_map, 0.0, 1.0)
            )
            for flat_index in np.flatnonzero(np.isfinite(scores) & (scores >= score_threshold)):
                dx, dy, dw, dh = (float(value) for value in bbox_map[flat_index])
                keypoint_values = kps_map[flat_index]
                if not all(math.isfinite(value) for value in (dx, dy, dw, dh, *keypoint_values)):
                    continue
                row, col = divmod(int(flat_index), cols)
                cx = (col + dx) * stride
                cy = (row + dy) * stride
                box_w = math.exp(float(np.clip(dw, -80.0, 80.0))) * stride
                box_h = math.exp(float(np.clip(dh, -80.0, 80.0))) * stride
                x0 = max(0.0, (cx - box_w / 2.0) * scale_x)
                y0 = max(0.0, (cy - box_h / 2.0) * scale_y)
                x1 = min(float(width), (cx + box_w / 2.0) * scale_x)
                y1 = min(float(height), (cy + box_h / 2.0) * scale_y)
                if x1 <= x0 or y1 <= y0:
                    continue
                landmarks = tuple(
                    (
                        (col + float(keypoint_values[index * 2])) * stride * scale_x,
                        (row + float(keypoint_values[index * 2 + 1])) * stride * scale_y,
                    )
                    for index in range(5)
                )
                proposals.append(
                    YuNetDetection(Box(x0, y0, x1, y1), float(scores[flat_index]), landmarks)
                )

        # OpenCV Zoo wrappers may expose the already-postprocessed Nx15 matrix.
        if not proposals and len(outputs) == 1:
            raw = np.asarray(outputs[0])
            if raw.ndim == 3 and raw.shape[0] == 1:
                raw = raw[0]
            if raw.ndim == 2 and raw.shape[1] >= 15:
                for row in raw:
                    score = float(row[14])
                    raw_x0, raw_y0, raw_w, raw_h = (float(value) for value in row[:4])
                    if not math.isfinite(score) or score < score_threshold or raw_w <= 0 or raw_h <= 0:
                        continue
                    x0, y0 = max(0.0, raw_x0 * scale_x), max(0.0, raw_y0 * scale_y)
                    x1 = min(float(width), (raw_x0 + raw_w) * scale_x)
                    y1 = min(float(height), (raw_y0 + raw_h) * scale_y)
                    points = tuple(
                        (float(row[4 + index * 2]) * scale_x, float(row[5 + index * 2]) * scale_y)
                        for index in range(5)
                    )
                    if x1 > x0 and y1 > y0 and all(math.isfinite(v) for point in points for v in point):
                        proposals.append(YuNetDetection(Box(x0, y0, x1, y1), score, points))

        if not proposals:
            return []
        keep = _nms([item.box for item in proposals], [item.score for item in proposals], threshold=0.30)
        return [proposals[index] for index in keep]

    def _decode_outputs(self, outputs: Sequence[np.ndarray], names: Sequence[str], scale_x: float, scale_y: float, width: int, height: int) -> list[tuple[Box, float]]:
        decoded = self._decode_outputs_with_landmarks(
            outputs,
            names,
            scale_x,
            scale_y,
            width,
            height,
            score_threshold=self.score_threshold,
        )
        if decoded:
            return [(item.box, item.score) for item in decoded]

        proposals: list[tuple[Box, float]] = []
        if len(outputs) == 1:
            raw = np.asarray(outputs[0])
            if raw.ndim == 3 and raw.shape[-1] >= 5:
                for row in raw.reshape(-1, raw.shape[-1]):
                    score = float(row[-1])
                    if score < self.score_threshold:
                        continue
                    raw_x0, raw_y0, box_w, box_h = (float(value) for value in row[:4])
                    if box_w <= 0 or box_h <= 0:
                        continue
                    # OpenCV zoo's postprocessed YuNet matrix is x/y/width/height.
                    x0, y0 = raw_x0 * scale_x, raw_y0 * scale_y
                    x1, y1 = (raw_x0 + box_w) * scale_x, (raw_y0 + box_h) * scale_y
                    x0, y0, x1, y1 = max(0.0, x0), max(0.0, y0), min(float(width), x1), min(float(height), y1)
                    if x1 > x0 and y1 > y0:
                        proposals.append((Box(x0, y0, x1, y1), score))
        if not proposals:
            return []
        boxes = [item[0] for item in proposals]
        scores = [item[1] for item in proposals]
        return [(boxes[index], scores[index]) for index in _nms(boxes, scores)]

    @staticmethod
    def _skin_fraction(image: np.ndarray, box: Box) -> float:
        height, width = image.shape[:2]
        clipped = box.clamped(width, height)
        x0, y0, x1, y1 = map(int, (clipped.x0, clipped.y0, clipped.x1, clipped.y1))
        rgb = image[y0:y1, x0:x1]
        red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        skin = (red > 92) & (green > 38) & (blue > 18) & (red > green * 1.04) & (red - green > 8) & (np.maximum.reduce((red, green, blue)) - np.minimum.reduce((red, green, blue)) > 15)
        return float(np.mean(skin)) if skin.size else 0.0

    def _head_geometry(self, image: np.ndarray, candidates: Sequence[Box]) -> list[Box]:
        height, width = image.shape[:2]
        result: list[Box] = []
        for box in candidates:
            clipped = box.clamped(width, height)
            box_w, box_h = clipped.x1 - clipped.x0, clipped.y1 - clipped.y0
            area_ratio = clipped.area / (width * height)
            aspect = box_w / max(1.0, box_h)
            center_x = (clipped.x0 + clipped.x1) / (2.0 * width)
            center_y = (clipped.y0 + clipped.y1) / (2.0 * height)
            if not 0.58 <= aspect <= 1.62 or not 0.0012 <= area_ratio <= 0.045:
                continue
            skin_fraction = self._skin_fraction(image, clipped)
            portrait_position = center_y <= 0.43 and abs(center_x - 0.5) <= 0.40
            upper_body_position = center_y <= 0.61 and skin_fraction >= 0.12
            if portrait_position or upper_body_position:
                result.append(clipped)
        return result

    def detect_faces_with_landmarks(
        self,
        image_rgb: Any,
        *,
        score_threshold: float = 0.60,
    ) -> tuple[YuNetDetection, ...]:
        """Return YuNet boxes and five landmarks using OpenCV's 2023mar decode."""
        if not math.isfinite(score_threshold) or not 0.0 <= score_threshold <= 1.0:
            raise ValueError("score_threshold must be in [0, 1]")
        image = _rgb_array(image_rgb)
        height, width = image.shape[:2]
        if self._session is None or self._input_name is None:
            return ()
        try:
            tensor, scale_x, scale_y = self._input_tensor(image)
            outputs = self._session.run(None, {self._input_name: tensor})
            names = [value.name for value in self._session.get_outputs()]
            return tuple(
                self._decode_outputs_with_landmarks(
                    outputs,
                    names,
                    scale_x,
                    scale_y,
                    width,
                    height,
                    score_threshold=score_threshold,
                )
            )
        except Exception:
            if self.require_cuda:
                raise RuntimeError(
                    "Turbo CUDA YuNet inference failed; CPU geometry fallback is disabled"
                ) from None
            # Optional face proposals fail closed, matching detect_faces().
            return ()

    def detect_faces(self, image_rgb: Any, *, candidate_boxes: Sequence[Box] = ()) -> tuple[Box, ...]:
        image = _rgb_array(image_rgb)
        height, width = image.shape[:2]
        proposals: list[Box] = []
        if self._session is not None and self._input_name is not None:
            try:
                tensor, scale_x, scale_y = self._input_tensor(image)
                outputs = self._session.run(None, {self._input_name: tensor})
                names = [value.name for value in self._session.get_outputs()]
                proposals.extend(box for box, _ in self._decode_outputs(outputs, names, scale_x, scale_y, width, height))
            except Exception:
                if self.require_cuda:
                    raise RuntimeError(
                        "Turbo CUDA YuNet inference failed; CPU geometry fallback is disabled"
                    ) from None
                # Inference errors are fail-closed; use only the explicit
                # geometry fallback below and never fabricate a full-frame face.
                proposals.clear()
        for box in self._head_geometry(image, candidate_boxes):
            if not any(_overlap_fraction(box, prior) > 0.55 for prior in proposals):
                proposals.append(box)
        return tuple(proposals)


def detect_subject_torso_blur(
    image_rgb: Any,
    face_boxes: Sequence[Box],
    *,
    exclude_boxes: Sequence[Box] = (),
    min_area_percent: float = 0.40,
) -> list[BlurCandidate]:
    """Detect localized soft blur in the anatomical torso zone below a detected face.

    In shallow-depth-of-field / bokeh scenes, global contrast thresholds miss
    torso censor blur because the background is also soft. Checking the torso
    band directly below a detected face against its sharp collar, shoulder,
    hair, and arm edges recovers torso blur while ignoring outer bokeh.
    """
    if not face_boxes:
        return []
    image = _rgb_array(image_rgb)
    gray = _gray(image)
    height, width = gray.shape
    lap = np.abs(
        4.0 * gray
        - np.roll(gray, 1, axis=0)
        - np.roll(gray, -1, axis=0)
        - np.roll(gray, 1, axis=1)
        - np.roll(gray, -1, axis=1)
    )
    lap[0, :] = lap[-1, :] = 0.0
    lap[:, 0] = lap[:, -1] = 0.0
    lap_rms = np.sqrt(np.maximum(0.0, _uniform(lap * lap, 15)))

    excluded = np.zeros((height, width), dtype=bool)
    for box in (*face_boxes, *exclude_boxes):
        try:
            clipped = box.clamped(width, height)
        except ValueError:
            continue
        x0, y0, x1, y1 = map(int, (clipped.x0, clipped.y0, clipped.x1, clipped.y1))
        excluded[y0:y1, x0:x1] = True

    min_area = width * height * min_area_percent / 100.0
    results: list[BlurCandidate] = []
    for face in face_boxes:
        try:
            f = face.clamped(width, height)
        except ValueError:
            continue
        fw = f.x1 - f.x0
        fh = f.y1 - f.y0
        if fw < 24 or fh < 24:
            continue
        cx = 0.5 * (f.x0 + f.x1)
        partial_top_face = f.y0 < height * 0.28 or fh < height * 0.24
        sy0 = min(height - 1, int(round(f.y1 + fh * 0.05)))
        sy1 = min(height, int(round(f.y1 + fh * 2.85)))
        if partial_top_face:
            sy1 = height
            half_width = max(fw * 1.15, width * 0.14)
        else:
            half_width = fw * 1.15
        sx0 = max(0, int(round(cx - half_width)))
        sx1 = min(width, int(round(cx + half_width)))
        if sy1 - sy0 < 32 or sx1 - sx0 < 32:
            continue

        # Reference sharpness from sharp collar/hair/shoulders/arms surrounding the torso
        ref_x0 = max(0, int(round(cx - fw * 1.65)))
        ref_x1 = min(width, int(round(cx + fw * 1.65)))
        ref_y0 = max(0, int(round(f.y0)))
        ref_y1 = sy1
        ref_patch = lap_rms[ref_y0:ref_y1, ref_x0:ref_x1]
        ref_valid = ~excluded[ref_y0:ref_y1, ref_x0:ref_x1]
        if not np.any(ref_valid):
            continue
        sharp_ref = float(np.percentile(ref_patch[ref_valid], 82))
        if sharp_ref < 3.0:
            continue

        sub_lap = lap_rms[sy0:sy1, sx0:sx1]
        sub_excl = excluded[sy0:sy1, sx0:sx1]
        low = (sub_lap < sharp_ref * 0.48) & (~sub_excl)
        if _ndi is not None:
            low = _ndi.binary_opening(low, structure=np.ones((5, 5), dtype=bool))
            low = _ndi.binary_closing(low, structure=np.ones((15, 15), dtype=bool))
        for bx0, by0, bx1, by1, fill in _component_boxes(low):
            area = (bx1 - bx0) * (by1 - by0)
            if area < min_area or fill < 0.42:
                continue
            gx0, gy0, gx1, gy1 = sx0 + bx0, sy0 + by0, sx0 + bx1, sy0 + by1
            inside_med = float(np.median(lap_rms[gy0:gy1, gx0:gx1]))
            # Verify the candidate is centered under the face (not an unrelated corner)
            bcx = 0.5 * (gx0 + gx1)
            center_tolerance = max(fw * 0.95, width * 0.14) if partial_top_face else fw * 0.90
            if abs(bcx - cx) > center_tolerance:
                continue
            ratio = sharp_ref / max(inside_med, 0.25)
            if ratio < 1.95:
                continue
            conf = float(np.clip((ratio - 1.65) / 3.5, 0.25, 1.0))
            results.append(BlurCandidate(Box(float(gx0), float(gy0), float(gx1), float(gy1)), conf))
    deduped: list[BlurCandidate] = []
    for item in sorted(results, key=lambda c: (-c.confidence, -c.box.area)):
        if any(_box_iou(item.box, prior.box) >= 0.45 for prior in deduped):
            continue
        deduped.append(item)
    return deduped


@dataclass(frozen=True, slots=True)
class MultiPatternScanResult:
    """Video-level scan output compatible with MultiSpecialistOrchestrator."""

    frame_count: int
    width: int
    height: int
    regions: dict[int, tuple[Detection, ...]]
    hard_cut_frames: tuple[int, ...] = ()


@dataclass(slots=True)
class _Track:
    kind: str
    box: Box
    score: float
    last_frame: int


def _smoothed_box(previous: Box, current: Box, alpha: float = 0.38) -> Box:
    values = tuple((1.0 - alpha) * left + alpha * right for left, right in zip(
        (previous.x0, previous.y0, previous.x1, previous.y1),
        (current.x0, current.y0, current.x1, current.y1),
    ))
    if values[2] <= values[0] or values[3] <= values[1]:
        return current
    return Box(*values)


_MOSAIC_INTERP_KINDS = frozenset({"face_mosaic", "mosaic_ltx", "mosaic_kiyo"})


def _interpolate_detections(
    left_detections: Sequence[Detection],
    right_detections: Sequence[Detection],
    frame_index: int,
    amount: float,
) -> tuple[Detection, ...]:
    """Match detections across sampled anchors and interpolate boxes smoothly.

    Matches exact-kind detections first, then bridges semantic label flips
    within the mosaic family (e.g. ``face_mosaic`` <-> ``mosaic_ltx``) so a
    single-sample face-router miss never drops the face mosaic mask between
    sampled frames.
    """
    sorted_left = sorted(left_detections, key=lambda item: (item.kind, item.box.x0, item.box.y0))
    unmatched_left = set(range(len(sorted_left)))
    unmatched_right = set(range(len(right_detections)))
    output: list[Detection] = []

    def _pair_cost(left: Detection, right: Detection, *, max_dist: float | None = None) -> float | None:
        left_cx = 0.5 * (left.box.x0 + left.box.x1)
        left_cy = 0.5 * (left.box.y0 + left.box.y1)
        right_cx = 0.5 * (right.box.x0 + right.box.x1)
        right_cy = 0.5 * (right.box.y0 + right.box.y1)
        norm = max(
            1.0,
            (left.box.x1 - left.box.x0 + right.box.x1 - right.box.x0) * 0.5,
            (left.box.y1 - left.box.y0 + right.box.y1 - right.box.y0) * 0.5,
        )
        dist = math.hypot(left_cx - right_cx, left_cy - right_cy) / norm
        iou = _box_iou(left.box, right.box)
        if max_dist is not None and dist > max_dist and iou < 0.10:
            return None
        return dist - 0.5 * iou

    def _emit_pair(left: Detection, right: Detection) -> None:
        kind = "face_mosaic" if ("face_mosaic" in (left.kind, right.kind)) else left.kind
        x0 = left.box.x0 * (1.0 - amount) + right.box.x0 * amount
        y0 = left.box.y0 * (1.0 - amount) + right.box.y0 * amount
        x1 = left.box.x1 * (1.0 - amount) + right.box.x1 * amount
        y1 = left.box.y1 * (1.0 - amount) + right.box.y1 * amount
        if x1 <= x0 + 1.0 or y1 <= y0 + 1.0 or x0 < 0.0 or y0 < 0.0:
            box = right.box
        else:
            box = Box(x0, y0, x1, y1)
        score = float(np.clip(left.score * (1.0 - amount) + right.score * amount, 0.0, 1.0))
        output.append(Detection(frame_index, kind, score, box))

    # Pass 1: assign exact-kind candidates in global cost order. A competing
    # candidate set gets a distance gate so a stray box cannot claim a distant
    # anchor; a one-to-one pair keeps the wider legacy motion allowance.
    left_kind_counts: dict[str, int] = {}
    right_kind_counts: dict[str, int] = {}
    for index in unmatched_left:
        kind = sorted_left[index].kind
        left_kind_counts[kind] = left_kind_counts.get(kind, 0) + 1
    for index in unmatched_right:
        kind = right_detections[index].kind
        right_kind_counts[kind] = right_kind_counts.get(kind, 0) + 1
    exact_pairs: list[tuple[float, int, int]] = []
    for left_index in unmatched_left:
        left = sorted_left[left_index]
        for right_index in unmatched_right:
            right = right_detections[right_index]
            if right.kind != left.kind:
                continue
            is_one_to_one = left_kind_counts[left.kind] == 1 and right_kind_counts[right.kind] == 1
            cost = _pair_cost(left, right, max_dist=None if is_one_to_one else 1.8)
            if cost is not None:
                exact_pairs.append((cost, left_index, right_index))
    for _, left_index, right_index in sorted(exact_pairs):
        if left_index not in unmatched_left or right_index not in unmatched_right:
            continue
        unmatched_left.remove(left_index)
        unmatched_right.remove(right_index)
        _emit_pair(sorted_left[left_index], right_detections[right_index])

    # Pass 2: globally assign remaining mosaic-family candidates across labels.
    family_pairs: list[tuple[float, int, int]] = []
    for left_index in unmatched_left:
        left = sorted_left[left_index]
        if left.kind not in _MOSAIC_INTERP_KINDS:
            continue
        for right_index in unmatched_right:
            right = right_detections[right_index]
            if right.kind not in _MOSAIC_INTERP_KINDS:
                continue
            cost = _pair_cost(left, right, max_dist=1.5)
            if cost is not None:
                family_pairs.append((cost, left_index, right_index))
    for _, left_index, right_index in sorted(family_pairs):
        if left_index not in unmatched_left or right_index not in unmatched_right:
            continue
        unmatched_left.remove(left_index)
        unmatched_right.remove(right_index)
        _emit_pair(sorted_left[left_index], right_detections[right_index])

    # Pass 3: carry unmatched strong detections across the nearer half of an interior span
    # so transient single-anchor dropouts never leave an uncovered mosaic gap.
    if 0.0 < amount < 1.0:
        if amount <= 0.5:
            for left_index in sorted(unmatched_left):
                left = sorted_left[left_index]
                if left.score >= 0.25:
                    output.append(Detection(frame_index, left.kind, left.score * (1.0 - 0.25 * amount), left.box))
        else:
            for right_index in sorted(unmatched_right):
                right = right_detections[right_index]
                if right.score >= 0.25:
                    output.append(Detection(frame_index, right.kind, right.score * (0.75 + 0.25 * amount), right.box))

    return tuple(sorted(output, key=lambda item: (item.kind, item.box.x0, item.box.y0, -item.score)))


class MultiPatternScanner:
    """Combine RF-DETR, image-space patterns, and face-aware temporal routing."""

    def __init__(
        self,
        rfdetr_detector: Any | None = None,
        *,
        face_router: YuNetFaceRouter | None = None,
        mosaic_min_area_percent: float | None = None,
        blur_min_area_percent: float | None = None,
        hysteresis_frames: int = 2,
        match_iou: float = 0.12,
        use_gpu: bool | None = None,
        require_gpu: bool = False,
        sensitivity: Sensitivity | SensitivityPreset | str = "balanced",
    ) -> None:
        if hysteresis_frames < 0:
            raise ValueError("hysteresis_frames must be non-negative")
        if not 0.0 <= match_iou <= 1.0:
            raise ValueError("match_iou must be in [0, 1]")
        if type(require_gpu) is not bool:
            raise TypeError("require_gpu must be bool")
        self.sensitivity = normalize_sensitivity(sensitivity)
        cal = get_sensitivity_calibration(self.sensitivity)
        self.rfdetr_detector = rfdetr_detector
        self.mosaic_min_area_percent = (
            cal.mosaic_min_area_percent if mosaic_min_area_percent is None else mosaic_min_area_percent
        )
        self.blur_min_area_percent = (
            cal.blur_min_area_percent if blur_min_area_percent is None else blur_min_area_percent
        )
        self.hysteresis_frames = hysteresis_frames
        self.match_iou = match_iou
        from .gpu_kernels import gpu_scanner_available

        gpu_available = gpu_scanner_available()
        self.require_gpu = require_gpu
        if require_gpu and not gpu_available:
            raise RuntimeError("Turbo GPU scanning was required, but CUDA is unavailable")
        self.use_gpu = gpu_available if use_gpu is None else bool(use_gpu and gpu_available)
        if require_gpu and not self.use_gpu:
            raise RuntimeError("Turbo GPU scanning was required, but GPU kernels are disabled")
        self.face_router = face_router or YuNetFaceRouter(require_cuda=require_gpu)
        if require_gpu:
            require_cuda_provider = getattr(self.face_router, "require_cuda_provider", None)
            if callable(require_cuda_provider):
                require_cuda_provider()
        self._tracks: list[_Track] = []
        self._last_frame: int | None = None
        self._last_mosaic_candidates: tuple[MosaicCandidate, ...] = ()
        self._last_detection_frame: int | None = None

    def require_gpu_paths(self) -> None:
        """Require CUDA kernels, CUDA YuNet, and NVDEC without software fallback."""
        from .gpu_kernels import gpu_scanner_available

        if not gpu_scanner_available():
            raise RuntimeError("Turbo GPU scanning was required, but CUDA is unavailable")
        require_cuda_provider = getattr(self.face_router, "require_cuda_provider", None)
        if callable(require_cuda_provider):
            require_cuda_provider()
        self.use_gpu = True
        self.require_gpu = True

    def _temporal_smooth(self, detections: Sequence[Detection], frame_index: int, width: int, height: int) -> tuple[Detection, ...]:
        if self._last_frame is not None and frame_index <= self._last_frame:
            self._tracks.clear()
        active_tracks = [track for track in self._tracks if frame_index - track.last_frame <= self.hysteresis_frames + 1]
        unmatched_tracks = set(range(len(active_tracks)))
        output: list[Detection] = []
        current = sorted(detections, key=lambda item: (-item.score, item.kind, item.box.x0, item.box.y0))
        updated: list[_Track] = []
        for detection in current:
            options = [
                (_box_iou(detection.box, active_tracks[index].box), index)
                for index in unmatched_tracks
                if active_tracks[index].kind == detection.kind
            ]
            overlap, track_index = max(options, default=(0.0, -1))
            if track_index >= 0 and overlap >= self.match_iou:
                prior = active_tracks[track_index]
                unmatched_tracks.remove(track_index)
                box = _smoothed_box(prior.box, detection.box)
                if detection.kind == "localized_blur":
                    # Smooth contracting edges, but never lag behind a detector
                    # that has found newly exposed blur on an outward edge.
                    box = Box(
                        detection.box.x0 if detection.box.x0 < prior.box.x0 else box.x0,
                        detection.box.y0 if detection.box.y0 < prior.box.y0 else box.y0,
                        detection.box.x1 if detection.box.x1 > prior.box.x1 else box.x1,
                        detection.box.y1 if detection.box.y1 > prior.box.y1 else box.y1,
                    )
                score = max(detection.score, prior.score * 0.86)
            else:
                box, score = detection.box, detection.score
            box = box.clamped(width, height)
            output.append(Detection(frame_index, detection.kind, float(np.clip(score, 0.0, 1.0)), box))
            updated.append(_Track(detection.kind, box, score, frame_index))
        for track_index in sorted(unmatched_tracks):
            prior = active_tracks[track_index]
            age = frame_index - prior.last_frame
            if age <= self.hysteresis_frames:
                score = prior.score * (0.72 ** age)
                box = prior.box.clamped(width, height)
                output.append(Detection(frame_index, prior.kind, float(np.clip(score, 0.0, 1.0)), box))
                # Keep the last observed frame so a bridge cannot renew itself
                # forever when the detector stays silent.
                updated.append(_Track(prior.kind, box, prior.score, prior.last_frame))
        self._tracks = updated
        self._last_frame = frame_index
        return tuple(sorted(output, key=lambda item: (item.kind, item.box.x0, item.box.y0, -item.score)))

    def detect(self, frame_index: int, image_rgb: Any, *, threshold: float = 0.35) -> tuple[Detection, ...]:
        if type(frame_index) is not int or frame_index < 0:
            raise ValueError("frame_index must be a non-negative integer")
        self._last_mosaic_candidates = ()
        self._last_detection_frame = frame_index
        image = _rgb_array(image_rgb)
        height, width = image.shape[:2]
        raw: list[Detection] = []
        if self.rfdetr_detector is not None:
            result = self.rfdetr_detector.detect(frame_index, image, threshold=threshold)
            raw.extend(result or ())

        if self.use_gpu:
            from .gpu_kernels import detect_mosaic_blocks_gpu

            try:
                mosaic_candidates = detect_mosaic_blocks_gpu(
                    image,
                    min_area_percent=self.mosaic_min_area_percent,
                    sensitivity=self.sensitivity,
                )
            except Exception as exc:
                if self.require_gpu:
                    raise RuntimeError("CUDA mosaic scan failed; CPU fallback is disabled") from exc
                logger.warning("CUDA mosaic scan failed on frame %s; using CPU for this frame: %s", frame_index, exc)
                mosaic_candidates = detect_mosaic_blocks(
                    image,
                    min_area_percent=self.mosaic_min_area_percent,
                    sensitivity=self.sensitivity,
                )
        else:
            mosaic_candidates = detect_mosaic_blocks(
                image,
                min_area_percent=self.mosaic_min_area_percent,
                sensitivity=self.sensitivity,
            )
        self._last_mosaic_candidates = tuple(mosaic_candidates)
        explicit_face_boxes = [item.box for item in raw if item.kind == "face_mosaic"]
        mosaic_boxes = [item.box for item in raw if item.kind == "mosaic_ltx"]
        candidate_boxes = [item.box for item in mosaic_candidates] + mosaic_boxes + explicit_face_boxes
        face_boxes = list(self.face_router.detect_faces(image, candidate_boxes=candidate_boxes))
        face_boxes.extend(explicit_face_boxes)

        combined: list[Detection] = []
        for item in raw:
            if item.kind == "mosaic_ltx" and any(_overlap_fraction(item.box, face) >= 0.15 for face in face_boxes):
                combined.append(Detection(frame_index, "face_mosaic", item.score, item.box))
            else:
                combined.append(item)
        for candidate in mosaic_candidates:
            is_face = any(_overlap_fraction(candidate.box, face) >= 0.15 for face in face_boxes)
            combined.append(Detection(
                frame_index,
                "face_mosaic" if is_face else "mosaic_ltx",
                candidate.confidence,
                candidate.box,
            ))
        mosaicked_face_boxes = [item.box for item in combined if item.kind == "face_mosaic"]
        if self.use_gpu:
            from .gpu_kernels import detect_localized_blur_gpu

            try:
                blur_candidates = detect_localized_blur_gpu(
                    image,
                    exclude_boxes=tuple(mosaicked_face_boxes),
                    min_area_percent=self.blur_min_area_percent,
                    sensitivity=self.sensitivity,
                )
            except Exception as exc:
                if self.require_gpu:
                    raise RuntimeError("CUDA blur scan failed; CPU fallback is disabled") from exc
                logger.warning("CUDA blur scan failed on frame %s; using CPU for this frame: %s", frame_index, exc)
                blur_candidates = detect_localized_blur(
                    image,
                    exclude_boxes=tuple(mosaicked_face_boxes),
                    min_area_percent=self.blur_min_area_percent,
                    sensitivity=self.sensitivity,
                )
        else:
            blur_candidates = detect_localized_blur(
                image,
                exclude_boxes=tuple(mosaicked_face_boxes),
                min_area_percent=self.blur_min_area_percent,
                sensitivity=self.sensitivity,
            )
        for candidate in blur_candidates:
            # Suppress weak outer-border bokeh false positives when a subject face is present.
            if face_boxes and candidate.confidence < 0.40:
                touches_edge = (
                    candidate.box.x0 <= 12
                    or candidate.box.x1 >= width - 12
                    or candidate.box.y0 <= 12
                )
                if touches_edge:
                    continue
            combined.append(Detection(frame_index, "localized_blur", candidate.confidence, candidate.box))

        detected_face_boxes = [item.box for item in combined if item.kind == "face_mosaic"]
        detected_body_boxes = [item.box for item in combined if item.kind == "mosaic_ltx"]
        if self.use_gpu:
            from .gpu_kernels import detect_subject_torso_blur_gpu

            try:
                torso_blurs = detect_subject_torso_blur_gpu(
                    image,
                    detected_face_boxes,
                    exclude_boxes=tuple(detected_body_boxes),
                )
            except Exception as exc:
                if self.require_gpu:
                    raise RuntimeError("CUDA torso scan failed; CPU fallback is disabled") from exc
                logger.warning("CUDA torso scan failed on frame %s; using CPU for this frame: %s", frame_index, exc)
                torso_blurs = detect_subject_torso_blur(
                    image,
                    detected_face_boxes,
                    exclude_boxes=tuple(detected_body_boxes),
                )
        else:
            torso_blurs = detect_subject_torso_blur(
                image,
                detected_face_boxes,
                exclude_boxes=tuple(detected_body_boxes),
            )
        for candidate in torso_blurs:
            combined.append(Detection(frame_index, "localized_blur", candidate.confidence, candidate.box))

        # Consolidate overlapping/contained same-kind proposals (for example,
        # multi-period lattice fragments across a single face or body mosaic)
        # into one unified box per connected region while keeping distinct
        # semantic classes completely separate.
        consolidated: list[Detection] = []
        by_kind: dict[str, list[Detection]] = {}
        for item in combined:
            by_kind.setdefault(item.kind, []).append(item)
        for kind, items in by_kind.items():
            gap = 16.0 if kind == "face_mosaic" else 12.0
            clusters: list[list[Detection]] = []
            for item in sorted(items, key=lambda value: (-value.score, -value.box.area)):
                matched_indices: list[int] = []
                for idx, cluster in enumerate(clusters):
                    for member in cluster:
                        near = (
                            item.box.x0 <= member.box.x1 + gap
                            and member.box.x0 <= item.box.x1 + gap
                            and item.box.y0 <= member.box.y1 + gap
                            and member.box.y0 <= item.box.y1 + gap
                        )
                        if near or _overlap_fraction(item.box, member.box) >= 0.20 or _box_iou(item.box, member.box) >= 0.12:
                            matched_indices.append(idx)
                            break
                if not matched_indices:
                    clusters.append([item])
                else:
                    primary = matched_indices[0]
                    clusters[primary].append(item)
                    for extra in reversed(matched_indices[1:]):
                        clusters[primary].extend(clusters.pop(extra))
            for cluster in clusters:
                ux0 = min(member.box.x0 for member in cluster)
                uy0 = min(member.box.y0 for member in cluster)
                ux1 = max(member.box.x1 for member in cluster)
                uy1 = max(member.box.y1 for member in cluster)
                best_score = max(member.score for member in cluster)
                consolidated.append(
                    Detection(frame_index, kind, best_score, Box(ux0, uy0, ux1, uy1).clamped(width, height))
                )
        # Merge nested non-face mosaic sub-fragments (>= 70% contained inside an
        # overlapping face_mosaic) into the face_mosaic box so tiny forehead/cheek
        # fragments cannot hijack stride interpolation across frames.
        face_boxes = [item for item in consolidated if item.kind == "face_mosaic"]
        if face_boxes:
            merged_consolidated: list[Detection] = []
            absorbed_indices: set[int] = set()
            expanded_faces: list[Detection] = list(face_boxes)
            for idx, item in enumerate(consolidated):
                if item.kind not in ("mosaic_ltx", "mosaic_kiyo"):
                    continue
                for f_idx, face_det in enumerate(expanded_faces):
                    if _overlap_fraction(item.box, face_det.box) >= 0.70:
                        expanded_faces[f_idx] = Detection(
                            frame_index,
                            "face_mosaic",
                            max(face_det.score, item.score),
                            Box(
                                min(face_det.box.x0, item.box.x0),
                                min(face_det.box.y0, item.box.y0),
                                max(face_det.box.x1, item.box.x1),
                                max(face_det.box.y1, item.box.y1),
                            ).clamped(width, height),
                        )
                        absorbed_indices.add(idx)
                        break
            face_iter = iter(expanded_faces)
            for idx, item in enumerate(consolidated):
                if idx in absorbed_indices:
                    continue
                if item.kind == "face_mosaic":
                    merged_consolidated.append(next(face_iter))
                else:
                    merged_consolidated.append(item)
            consolidated = merged_consolidated
        face_boxes = [item.box for item in consolidated if item.kind == "face_mosaic"]
        if face_boxes:
            clamped_blurs: list[Detection] = []
            for item in consolidated:
                if item.kind != "localized_blur":
                    clamped_blurs.append(item)
                    continue
                containing_faces = [
                    face
                    for face in face_boxes
                    if item.box.x0 <= 0.5 * (face.x0 + face.x1) <= item.box.x1
                ]
                if not containing_faces:
                    clamped_blurs.append(item)
                    continue
                face = min(
                    containing_faces,
                    key=lambda box: abs(0.5 * (box.x0 + box.x1) - 0.5 * (item.box.x0 + item.box.x1)),
                )
                face_cx = 0.5 * (face.x0 + face.x1)
                face_width = face.x1 - face.x0
                max_blur_width = max(420.0, face_width * 2.8)
                blur_width = item.box.x1 - item.box.x0
                if blur_width > max_blur_width:
                    half_width = max(210.0, face_width * 1.40)
                    box = Box(
                        max(item.box.x0, face_cx - half_width),
                        item.box.y0,
                        min(item.box.x1, face_cx + half_width),
                        item.box.y1,
                    ).clamped(width, height)
                    item = Detection(frame_index, item.kind, item.score, box)
                clamped_blurs.append(item)
            consolidated = clamped_blurs
        return self._temporal_smooth(consolidated, frame_index, width, height)

    def reset_tracks(self) -> None:
        """Clear temporal hysteresis tracks (for example, at a hard shot cut)."""
        self._tracks.clear()
        self._last_frame = None

    def scan_video(
        self,
        video_path: str | Path,
        *,
        threshold: float = 0.35,
        sample_stride: int = 1,
        refine_local_stride1: bool = True,
        hard_cut_mad_threshold: float = 26.0,
        cancel_check: Any | None = None,
        progress_callback: Any | None = None,
        use_hwaccel: bool | None = None,
    ) -> MultiPatternScanResult:
        """Scan a video file frame-by-frame with hard-cut detection and per-shot tracking."""
        import av

        if sample_stride < 1:
            raise ValueError("sample_stride must be >= 1")
        path = Path(video_path)
        self.reset_tracks()
        regions: dict[int, tuple[Detection, ...]] = {}
        sampled_frames: set[int] = set()
        hard_cuts: list[int] = []
        width = height = 0
        frame_count = 0
        prev_thumb: np.ndarray | None = None
        previous_anchor_frame: int | None = None
        previous_anchor_dets: tuple[Detection, ...] = ()
        earlier_anchor_frame: int | None = None
        earlier_anchor_dets: tuple[Detection, ...] = ()

        if use_hwaccel is None:
            use_hwaccel = self.use_gpu
        if self.require_gpu and not use_hwaccel:
            raise RuntimeError("Turbo GPU scanning requires CUDA video decode")
        container = None
        if use_hwaccel:
            try:
                hwaccel = av.codec.hwaccel.HWAccel(
                    device_type="cuda",
                    allow_software_fallback=not self.require_gpu,
                )
                container = av.open(str(path), mode="r", hwaccel=hwaccel)
            except Exception as exc:
                if self.require_gpu:
                    raise RuntimeError("CUDA video decode failed; software fallback is disabled") from exc
                # Unsupported FFmpeg builds and streams use the same software decoder path.
                container = None
        if container is None:
            container = av.open(str(path), mode="r")
        with container:
            stream = next((s for s in container.streams if s.type == "video"), None)
            if stream is None:
                raise ValueError(f"No video stream in {path}")
            for idx, frame in enumerate(container.decode(streams=stream.index)):
                if cancel_check is not None and cancel_check():
                    raise RuntimeError("MultiPatternScanner cancelled during scan_video")
                rgb = frame.to_ndarray(format="rgb24")
                if frame_count == 0:
                    height, width = rgb.shape[:2]
                thumb = _gray(rgb[::8, ::8].astype(np.float32))
                is_cut = False
                if prev_thumb is not None:
                    mad = float(np.mean(np.abs(thumb - prev_thumb)))
                    if mad >= hard_cut_mad_threshold:
                        is_cut = True
                        hard_cuts.append(idx)
                        self.reset_tracks()
                        earlier_anchor_frame = None
                        earlier_anchor_dets = ()
                        previous_anchor_frame = None
                        previous_anchor_dets = ()
                prev_thumb = thumb

                if idx % sample_stride == 0 or is_cut:
                    sampled_frames.add(idx)
                    sampled_dets = self.detect(idx, rgb, threshold=threshold)
                    if refine_local_stride1:
                        full_frame_candidates = (
                            self._last_mosaic_candidates
                            if self._last_detection_frame == idx
                            else ()
                        )
                        sampled_dets = tuple(
                            Detection(
                                idx,
                                detection.kind,
                                detection.score,
                                detection.box
                                if _matches_tight_high_confidence_mosaic(detection.box, full_frame_candidates)
                                else _expand_box_to_local_mosaic_edges(
                                    rgb,
                                    detection.box,
                                    use_gpu=self.use_gpu,
                                    require_gpu=self.require_gpu,
                    sensitivity=self.sensitivity,
                                ),
                            )
                            if detection.kind in ("face_mosaic", "mosaic_ltx")
                            else detection
                            for detection in sampled_dets
                        )
                    if previous_anchor_frame is not None and idx > previous_anchor_frame + 1:
                        span = idx - previous_anchor_frame
                        for intermediate in range(previous_anchor_frame + 1, idx):
                            amount = (intermediate - previous_anchor_frame) / float(span)
                            interpolated = _interpolate_detections(
                                previous_anchor_dets,
                                sampled_dets,
                                intermediate,
                                amount,
                            )
                            if interpolated:
                                regions[intermediate] = interpolated
                            else:
                                regions.pop(intermediate, None)
                    earlier_anchor_frame, earlier_anchor_dets = previous_anchor_frame, previous_anchor_dets
                    previous_anchor_frame, previous_anchor_dets = idx, sampled_dets
                    dets = sampled_dets
                else:
                    if previous_anchor_frame is None:
                        dets = ()
                    else:
                        # Hold the latest sampled anchor cleanly for trailing frames
                        # (e.g. just before a hard cut or EOF); interior frames are
                        # backfilled with linear interpolation when the next anchor arrives.
                        dets = tuple(
                            Detection(idx, d.kind, d.score, d.box)
                            for d in previous_anchor_dets
                        )
                if dets:
                    regions[idx] = dets
                else:
                    regions.pop(idx, None)
                frame_count += 1
                if progress_callback is not None and frame_count % 24 == 0:
                    progress_callback({"stage": "scan", "completed": frame_count, "total": frame_count})

        consolidated = _consolidate_shot_tracks(
            regions,
            frame_count=frame_count,
            width=width,
            height=height,
            hard_cut_frames=tuple(hard_cuts),
            max_gap_frames=max(24, sample_stride * 3),
            sampled_frame_indices=frozenset(sampled_frames),
        )
        return MultiPatternScanResult(
            frame_count=frame_count,
            width=width,
            height=height,
            regions=consolidated,
            hard_cut_frames=tuple(hard_cuts),
        )


def _consolidate_shot_tracks(
    regions: dict[int, tuple[Detection, ...]],
    *,
    frame_count: int,
    width: int,
    height: int,
    hard_cut_frames: tuple[int, ...],
    max_gap_frames: int = 24,
    sampled_frame_indices: frozenset[int] | None = None,
) -> dict[int, tuple[Detection, ...]]:
    """Prune transient far-from-subject false positives and bridge short within-shot gaps."""
    if frame_count <= 0:
        return regions
    boundaries = sorted({0, *(c for c in hard_cut_frames if 0 < c < frame_count), frame_count})
    out: dict[int, list[Detection]] = {fi: [] for fi in range(frame_count)}

    for s_start, s_end in zip(boundaries[:-1], boundaries[1:]):
        shot_frames = range(s_start, s_end)
        # Estimate shot-level face anchor if face_mosaic appears in >= 25% of the shot
        face_centers: list[float] = []
        face_widths: list[float] = []
        for fi in shot_frames:
            for d in regions.get(fi, ()):
                if d.kind == "face_mosaic":
                    face_centers.append(0.5 * (d.box.x0 + d.box.x1))
                    face_widths.append(d.box.x1 - d.box.x0)
        has_face_anchor = len(face_centers) >= max(2, int(0.25 * (s_end - s_start)))
        anchor_cx = float(np.median(face_centers)) if has_face_anchor else None
        anchor_fw = float(np.percentile(face_widths, 75)) if has_face_anchor else None
        single_subject = False
        selected_face_ids: dict[int, int] = {}
        if has_face_anchor and anchor_cx is not None and anchor_fw is not None:
            subject_tolerance = max(96.0, anchor_fw * 0.75)
            face_frames = 0
            near_anchor_frames = 0
            for fi in shot_frames:
                faces = [d for d in regions.get(fi, ()) if d.kind == "face_mosaic"]
                if not faces:
                    continue
                face_frames += 1
                near = [
                    d for d in faces
                    if abs(0.5 * (d.box.x0 + d.box.x1) - anchor_cx) <= subject_tolerance
                ]
                if near:
                    near_anchor_frames += 1
                    selected = min(
                        near,
                        key=lambda d: (
                            abs(0.5 * (d.box.x0 + d.box.x1) - anchor_cx),
                            -d.score,
                            -d.box.area,
                        ),
                    )
                    selected_face_ids[fi] = id(selected)
            single_subject = near_anchor_frames >= max(2, math.ceil(face_frames * 0.65))

        # Step 1: filter isolated outlier detections far outside the subject column
        shot_by_kind: dict[str, dict[int, list[Detection]]] = {}
        for fi in shot_frames:
            selected_face = next(
                (
                    d
                    for d in regions.get(fi, ())
                    if d.kind == "face_mosaic" and selected_face_ids.get(fi) == id(d)
                ),
                None,
            )
            sub_cx = (
                0.5 * (selected_face.box.x0 + selected_face.box.x1)
                if selected_face is not None
                else anchor_cx
            )
            sub_fw = (
                selected_face.box.x1 - selected_face.box.x0
                if selected_face is not None
                else anchor_fw
            )
            for d in regions.get(fi, ()):
                if has_face_anchor and anchor_cx is not None and anchor_fw is not None:
                    dcx = 0.5 * (d.box.x0 + d.box.x1)
                    max_dist = max(220.0, anchor_fw * 1.35)
                    if d.kind == "localized_blur":
                        max_width = max(320.0, anchor_fw * 2.6)
                        max_edge_distance = max(240.0, anchor_fw * 1.45)
                        subject_cx = sub_cx if sub_cx is not None else anchor_cx
                        edge_distance = max(subject_cx - d.box.x0, d.box.x1 - subject_cx)
                        spans_subject_center = d.box.x0 <= subject_cx <= d.box.x1
                        exceeds_budget = d.box.x1 - d.box.x0 > max_width or edge_distance > max_edge_distance
                        if spans_subject_center and exceeds_budget:
                            subject_width = sub_fw if sub_fw is not None else anchor_fw
                            half_width = max(210.0, subject_width * 1.40)
                            clamped_box = Box(
                                max(d.box.x0, subject_cx - half_width),
                                d.box.y0,
                                min(d.box.x1, subject_cx + half_width),
                                d.box.y1,
                            ).clamped(width, height)
                            d = Detection(fi, d.kind, d.score, clamped_box)
                            dcx = 0.5 * (d.box.x0 + d.box.x1)
                        elif not spans_subject_center and (
                            exceeds_budget or abs(dcx - subject_cx) > max_dist
                        ):
                            continue
                    subject_cx = sub_cx if sub_cx is not None else anchor_cx
                    if d.kind in ("localized_blur", "mosaic_ltx") and abs(dcx - subject_cx) > max_dist:
                        continue
                    if d.kind == "face_mosaic" and single_subject:
                        if abs(dcx - anchor_cx) > max(96.0, anchor_fw * 0.75):
                            continue
                        if selected_face_ids.get(fi) != id(d):
                            if selected_face is None:
                                continue
                            overlap_width = max(
                                0.0,
                                min(d.box.x1, selected_face.box.x1) - max(d.box.x0, selected_face.box.x0),
                            )
                            overlap_ratio = overlap_width / max(
                                1.0,
                                min(
                                    d.box.x1 - d.box.x0,
                                    selected_face.box.x1 - selected_face.box.x0,
                                ),
                            )
                            vertical_gap = max(
                                0.0,
                                selected_face.box.y0 - d.box.y1,
                                d.box.y0 - selected_face.box.y1,
                            )
                            if overlap_ratio < 0.60 or vertical_gap > max(24.0, height * 0.05):
                                continue
                    elif d.kind == "face_mosaic" and abs(dcx - anchor_cx) > max_dist:
                        continue
                shot_by_kind.setdefault(d.kind, {}).setdefault(fi, []).append(d)

        # Step 2: bridge short detection dropouts within the same shot by linear interpolation
        for kind, by_frame in shot_by_kind.items():
            # Keep strongest/union box per frame for gap bridging
            present = sorted(by_frame.keys())
            if not present:
                continue
            for fi in present:
                out[fi].extend(by_frame[fi])
            for left_f, right_f in zip(present[:-1], present[1:]):
                gap = right_f - left_f - 1
                if gap <= 0 or gap > max_gap_frames:
                    continue
                lb = _union_box([d.box for d in by_frame[left_f]])
                rb = _union_box([d.box for d in by_frame[right_f]])
                lscore = max(d.score for d in by_frame[left_f])
                rscore = max(d.score for d in by_frame[right_f])
                for step_i in range(1, gap + 1):
                    t = step_i / float(gap + 1)
                    interp_box = Box(
                        lb.x0 * (1.0 - t) + rb.x0 * t,
                        lb.y0 * (1.0 - t) + rb.y0 * t,
                        lb.x1 * (1.0 - t) + rb.x1 * t,
                        lb.y1 * (1.0 - t) + rb.y1 * t,
                    ).clamped(width, height)
                    interp_score = float(np.clip((lscore * (1.0 - t) + rscore * t) * 0.9, 0.0, 1.0))
                    out[left_f + step_i].append(Detection(left_f + step_i, kind, interp_score, interp_box))

        def is_lower_torso(detection: Detection) -> bool:
            return (
                detection.kind == "localized_blur"
                and detection.box.y1 >= height * 0.72
                and detection.box.y1 - detection.box.y0 >= height * 0.24
                and detection.box.x1 - detection.box.x0 >= width * 0.16
            )

        def bridge_collapsed_boxes(
            anchor_boxes: dict[int, Box],
            anchor_scores: dict[int, float],
            *,
            output_kind: str,
            max_gap: int,
            center_tolerance: float,
            percentile_window: int,
            stable_area_ratio: float,
        ) -> None:
            """Expand short, bracketed partial boxes to their interpolated envelope."""
            if len(anchor_boxes) < 2:
                return
            full_frames: list[int] = []
            stable_frames: list[int] = []
            for fi, box in anchor_boxes.items():
                local_areas = [
                    other_box.area
                    for other_f, other_box in anchor_boxes.items()
                    if abs(other_f - fi) <= percentile_window
                ]
                local_area_p75 = float(np.percentile(local_areas, 75))
                if box.area >= local_area_p75 * 0.55:
                    full_frames.append(fi)
                if box.area >= local_area_p75 * stable_area_ratio:
                    stable_frames.append(fi)
            full_frames.sort()
            stable_frames.sort()
            # Also test across one or two apparently full frames. A brief
            # partial can sit just above the shot percentile cutoff and would
            # otherwise split the full anchors on either side of it.
            anchor_pairs: set[tuple[int, int]] = set()
            for left_index, left_f in enumerate(full_frames[:-1]):
                for right_index in range(left_index + 1, min(len(full_frames), left_index + 4)):
                    right_f = full_frames[right_index]
                    gap = right_f - left_f - 1
                    if gap <= 0 or gap > max_gap:
                        continue
                    anchor_pairs.add((left_f, right_f))
            # A one-frame collapse can still pass the 55% p75 floor. Check each
            # such box against the nearest stronger anchors on both sides.
            for frame_index in anchor_boxes:
                left = [fi for fi in stable_frames if fi < frame_index]
                right = [fi for fi in stable_frames if fi > frame_index]
                if left and right:
                    left_f, right_f = left[-1], right[0]
                    if right_f - left_f - 1 <= max_gap:
                        anchor_pairs.add((left_f, right_f))

            for left_f, right_f in sorted(anchor_pairs):
                gap = right_f - left_f - 1
                left_box = anchor_boxes[left_f]
                right_box = anchor_boxes[right_f]
                left_score = anchor_scores[left_f]
                right_score = anchor_scores[right_f]
                for step_i in range(1, gap + 1):
                    frame_index = left_f + step_i
                    amount = step_i / float(gap + 1)
                    interp_box = Box(
                        left_box.x0 * (1.0 - amount) + right_box.x0 * amount,
                        left_box.y0 * (1.0 - amount) + right_box.y0 * amount,
                        left_box.x1 * (1.0 - amount) + right_box.x1 * amount,
                        left_box.y1 * (1.0 - amount) + right_box.y1 * amount,
                    ).clamped(width, height)
                    interp_cx = 0.5 * (interp_box.x0 + interp_box.x1)
                    existing = [
                        detection
                        for detection in out[frame_index]
                        if detection.kind == output_kind
                        and (
                            abs(
                                0.5 * (detection.box.x0 + detection.box.x1)
                                - interp_cx
                            ) <= center_tolerance
                            or _overlap_fraction(interp_box, detection.box) >= 0.15
                        )
                    ]
                    existing_union = _union_box(
                        [detection.box for detection in existing]
                    ) if existing else None
                    if existing_union is not None:
                        overlap_x0 = max(interp_box.x0, existing_union.x0)
                        overlap_y0 = max(interp_box.y0, existing_union.y0)
                        overlap_x1 = min(interp_box.x1, existing_union.x1)
                        overlap_y1 = min(interp_box.y1, existing_union.y1)
                        covered_fraction = (
                            max(0.0, overlap_x1 - overlap_x0)
                            * max(0.0, overlap_y1 - overlap_y0)
                            / max(1.0, interp_box.area)
                        )
                        existing_area_fraction = existing_union.area / max(1.0, interp_box.area)
                        if existing_area_fraction >= 0.60 and covered_fraction >= 0.85:
                            continue
                    score = float(np.clip(
                        max(
                            [detection.score for detection in existing]
                            + [max(left_score, right_score) * 0.9]
                        ),
                        0.0,
                        1.0,
                    ))
                    merged_box = _union_box(
                        [interp_box, *[detection.box for detection in existing]]
                    ).clamped(width, height)
                    out[frame_index] = [
                        detection for detection in out[frame_index]
                        if detection not in existing
                    ]
                    out[frame_index].append(
                        Detection(frame_index, output_kind, score, merged_box)
                    )

        # Restrict face-area percentiles to head-sized candidates. Broad face
        # labels can include an upper body or merged scene region, which would
        # hide actual head-sized anchors behind an inflated shot percentile.
        head_anchor_boxes: dict[int, Box] = {}
        head_anchor_scores: dict[int, float] = {}
        max_head_width = width * 0.50
        max_head_height = height * 0.50
        head_center_tolerance = max(96.0, (anchor_fw or 0.0) * 0.75)
        for kind in ("face_mosaic", "mosaic_ltx"):
            for fi, detections in shot_by_kind.get(kind, {}).items():
                candidates = [
                    detection
                    for detection in detections
                    if detection.box.x1 - detection.box.x0 <= max_head_width
                    and detection.box.y1 - detection.box.y0 <= max_head_height
                    and detection.box.y0 <= height * 0.55
                    and (
                        anchor_cx is None
                        or abs(0.5 * (detection.box.x0 + detection.box.x1) - anchor_cx)
                        <= head_center_tolerance
                    )
                ]
                if not candidates:
                    continue
                head_anchor_boxes[fi] = _union_box(
                    [detection.box for detection in candidates]
                )
                head_anchor_scores[fi] = max(detection.score for detection in candidates)
        bridge_collapsed_boxes(
            head_anchor_boxes,
            head_anchor_scores,
            output_kind="face_mosaic",
            max_gap=max(40, max_gap_frames * 2),
            center_tolerance=head_center_tolerance,
            percentile_window=max(16, max_gap_frames),
            stable_area_ratio=0.90,
        )

        # Lower-body mosaic boxes can shrink independently from the face track.
        # Keep this track in the lower image band so a head mosaic does not
        # become an anchor for a hip-region box.
        lower_mosaic_boxes: dict[int, Box] = {}
        lower_mosaic_scores: dict[int, float] = {}
        for fi, detections in shot_by_kind.get("mosaic_ltx", {}).items():
            candidates = [
                detection
                for detection in detections
                if detection.box.y0 >= height * 0.40
                and detection.box.y1 - detection.box.y0 <= height * 0.50
                and detection.box.x1 - detection.box.x0 <= width * 0.50
            ]
            if candidates:
                lower_mosaic_boxes[fi] = _union_box(
                    [detection.box for detection in candidates]
                )
                lower_mosaic_scores[fi] = max(detection.score for detection in candidates)
        bridge_collapsed_boxes(
            lower_mosaic_boxes,
            lower_mosaic_scores,
            output_kind="mosaic_ltx",
            max_gap=max(40, max_gap_frames * 2),
            center_tolerance=max(96.0, width * 0.15),
            percentile_window=max(16, max_gap_frames),
            stable_area_ratio=0.75,
        )

        # Align a torso blur's horizontal envelope with the bracketed hip
        # mosaic. The two regions share the same subject and a clipped blur
        # edge must not leave the neighboring mosaic strip uncovered.
        lower_mosaic_frames = []
        for fi, box in lower_mosaic_boxes.items():
            local_areas = [
                other_box.area
                for other_f, other_box in lower_mosaic_boxes.items()
                if abs(other_f - fi) <= max(16, max_gap_frames)
            ]
            if box.area >= float(np.percentile(local_areas, 75)) * 0.55:
                lower_mosaic_frames.append(fi)
        lower_mosaic_frames.sort()
        max_mosaic_gap = max(40, max_gap_frames * 2)
        for frame_index in shot_frames:
            left_mosaics = [fi for fi in lower_mosaic_frames if fi < frame_index]
            right_mosaics = [fi for fi in lower_mosaic_frames if fi > frame_index]
            if not left_mosaics or not right_mosaics:
                continue
            left_f, right_f = left_mosaics[-1], right_mosaics[0]
            if right_f - left_f - 1 > max_mosaic_gap:
                continue
            amount = (frame_index - left_f) / float(right_f - left_f)
            mosaic_envelope = Box(
                lower_mosaic_boxes[left_f].x0 * (1.0 - amount)
                + lower_mosaic_boxes[right_f].x0 * amount,
                lower_mosaic_boxes[left_f].y0 * (1.0 - amount)
                + lower_mosaic_boxes[right_f].y0 * amount,
                lower_mosaic_boxes[left_f].x1 * (1.0 - amount)
                + lower_mosaic_boxes[right_f].x1 * amount,
                lower_mosaic_boxes[left_f].y1 * (1.0 - amount)
                + lower_mosaic_boxes[right_f].y1 * amount,
            ).clamped(width, height)
            for index, detection in enumerate(out[frame_index]):
                if not is_lower_torso(detection):
                    continue
                if _overlap_fraction(detection.box, mosaic_envelope) < 0.05:
                    continue
                out[frame_index][index] = Detection(
                    frame_index,
                    detection.kind,
                    detection.score,
                    Box(
                        min(detection.box.x0, mosaic_envelope.x0),
                        detection.box.y0,
                        max(detection.box.x1, mosaic_envelope.x1),
                        detection.box.y1,
                    ).clamped(width, height),
                )

        # Lower-torso blur can disappear while an unrelated upper hair blur
        # remains present every frame. Bridge only verified lower-torso anchors
        # inside this shot, independently of those upper localized_blur boxes.
        lower_by_frame: dict[int, list[Detection]] = {}
        for fi, detections in shot_by_kind.get("localized_blur", {}).items():
            if sampled_frame_indices is not None and fi not in sampled_frame_indices:
                continue
            for detection in detections:
                if is_lower_torso(detection):
                    lower_by_frame.setdefault(fi, []).append(detection)
        lower_frames = sorted(lower_by_frame)
        max_lower_gap = max(64, max_gap_frames * 2)
        torso_heights = {
            fi: (
                _union_box([detection.box for detection in detections]).y1
                - _union_box([detection.box for detection in detections]).y0
            )
            for fi, detections in lower_by_frame.items()
        }

        # Preserve the existing lower-torso gap bridge. The full-envelope pass
        # below adds coverage around partial detections without removing boxes
        # that the established bridge already supplied.
        for left_f, right_f in zip(lower_frames[:-1], lower_frames[1:]):
            gap = right_f - left_f - 1
            if gap <= 0 or gap > max_lower_gap:
                continue
            left_box = _union_box([detection.box for detection in lower_by_frame[left_f]])
            right_box = _union_box([detection.box for detection in lower_by_frame[right_f]])
            left_score = max(detection.score for detection in lower_by_frame[left_f])
            right_score = max(detection.score for detection in lower_by_frame[right_f])
            for step_i in range(1, gap + 1):
                frame_index = left_f + step_i
                amount = step_i / float(gap + 1)
                interp_box = Box(
                    left_box.x0 * (1.0 - amount) + right_box.x0 * amount,
                    left_box.y0 * (1.0 - amount) + right_box.y0 * amount,
                    left_box.x1 * (1.0 - amount) + right_box.x1 * amount,
                    left_box.y1 * (1.0 - amount) + right_box.y1 * amount,
                ).clamped(width, height)
                already_covered = (
                    sampled_frame_indices is None or frame_index in sampled_frame_indices
                ) and any(
                    is_lower_torso(detection) and _box_iou(detection.box, interp_box) >= 0.45
                    for detection in out[frame_index]
                )
                if already_covered:
                    continue
                interp_score = float(np.clip(
                    (left_score * (1.0 - amount) + right_score * amount) * 0.9,
                    0.0,
                    1.0,
                ))
                out[frame_index].append(
                    Detection(frame_index, "localized_blur", interp_score, interp_box)
                )

        # Use a rolling shot window for torso height. A shot can contain a
        # large pose or camera-distance change; a single shot-wide percentile
        # would reject every later, still-complete torso envelope as partial.
        torso_window = max(24, max_gap_frames // 2)
        full_lower_frames: list[int] = []
        for fi in lower_frames:
            local_heights = [
                torso_heights[other_f]
                for other_f in lower_frames
                if abs(other_f - fi) <= torso_window
            ]
            local_p75 = float(np.percentile(local_heights, 75))
            if torso_heights[fi] >= max(height * 0.24, local_p75 * 0.65):
                full_lower_frames.append(fi)

        for left_f, right_f in zip(full_lower_frames[:-1], full_lower_frames[1:]):
            gap = right_f - left_f - 1
            if gap <= 0 or gap > max_lower_gap:
                continue
            left_box = _union_box([detection.box for detection in lower_by_frame[left_f]])
            right_box = _union_box([detection.box for detection in lower_by_frame[right_f]])
            left_score = max(detection.score for detection in lower_by_frame[left_f])
            right_score = max(detection.score for detection in lower_by_frame[right_f])
            for step_i in range(1, gap + 1):
                frame_index = left_f + step_i
                amount = step_i / float(gap + 1)
                interp_box = Box(
                    left_box.x0 * (1.0 - amount) + right_box.x0 * amount,
                    left_box.y0 * (1.0 - amount) + right_box.y0 * amount,
                    left_box.x1 * (1.0 - amount) + right_box.x1 * amount,
                    left_box.y1 * (1.0 - amount) + right_box.y1 * amount,
                ).clamped(width, height)
                nearby_faces = [
                    detection.box
                    for detection in out[frame_index]
                    if detection.kind == "face_mosaic"
                    and max(
                        0.0,
                        min(interp_box.x1, detection.box.x1)
                        - max(interp_box.x0, detection.box.x0),
                    )
                    / max(1.0, detection.box.x1 - detection.box.x0)
                    >= 0.25
                    and detection.box.y1 < interp_box.y1 - height * 0.10
                ]
                if nearby_faces:
                    inferred_chest_top = max(box.y1 for box in nearby_faces) + max(
                        6.0, height * 0.01
                    )
                    partial_torso_is_below_face = any(
                        detection.kind == "localized_blur"
                        and is_lower_torso(detection)
                        and detection.box.y0 > inferred_chest_top + height * 0.04
                        for detection in out[frame_index]
                    )
                    if partial_torso_is_below_face:
                        interp_box = Box(
                            interp_box.x0,
                            min(interp_box.y0, inferred_chest_top),
                            interp_box.x1,
                            interp_box.y1,
                        ).clamped(width, height)
                existing_torsos = [
                    detection
                    for detection in out[frame_index]
                    if is_lower_torso(detection)
                ]
                existing_union = _union_box(
                    [detection.box for detection in existing_torsos]
                ) if existing_torsos else None
                if existing_union is not None:
                    overlap_x0 = max(interp_box.x0, existing_union.x0)
                    overlap_y0 = max(interp_box.y0, existing_union.y0)
                    overlap_x1 = min(interp_box.x1, existing_union.x1)
                    overlap_y1 = min(interp_box.y1, existing_union.y1)
                    covered_fraction = (
                        max(0.0, overlap_x1 - overlap_x0)
                        * max(0.0, overlap_y1 - overlap_y0)
                        / max(1.0, interp_box.area)
                    )
                    if covered_fraction >= 0.75:
                        continue
                    interp_box = _union_box(
                        [interp_box, *[detection.box for detection in existing_torsos]]
                    ).clamped(width, height)
                interp_score = float(np.clip((left_score * (1.0 - amount) + right_score * amount) * 0.9, 0.0, 1.0))
                if existing_torsos:
                    out[frame_index] = [
                        detection
                        for detection in out[frame_index]
                        if detection not in existing_torsos
                    ]
                out[frame_index].append(Detection(frame_index, "localized_blur", interp_score, interp_box))

        if lower_frames:
            first_lower = lower_frames[0]
            if first_lower - s_start <= 8:
                first_box = _union_box([detection.box for detection in lower_by_frame[first_lower]])
                first_score = max(detection.score for detection in lower_by_frame[first_lower])
                for frame_index in range(s_start, first_lower):
                    if not any(is_lower_torso(detection) for detection in out[frame_index]):
                        out[frame_index].append(
                            Detection(frame_index, "localized_blur", first_score, first_box)
                        )

            last_lower = lower_frames[-1]
            if (s_end - 1) - last_lower <= 8:
                last_box = _union_box([detection.box for detection in lower_by_frame[last_lower]])
                last_score = max(detection.score for detection in lower_by_frame[last_lower])
                for frame_index in range(last_lower + 1, s_end):
                    if not any(is_lower_torso(detection) for detection in out[frame_index]):
                        out[frame_index].append(
                            Detection(frame_index, "localized_blur", last_score, last_box)
                        )

    return {fi: tuple(dets) for fi, dets in out.items() if dets}


def _union_box(boxes: Sequence[Box]) -> Box:
    return Box(
        min(b.x0 for b in boxes),
        min(b.y0 for b in boxes),
        max(b.x1 for b in boxes),
        max(b.y1 for b in boxes),
    )
