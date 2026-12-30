"""Independent pixel detectors for the restoration proof gate (P2-6).

Pure numpy/scipy. This module must never import the ``nirmal`` package.

Conventions
-----------
* Frames are RGB arrays shaped ``(H, W, 3)`` (uint8 or float).
* A box is ``(x0, y0, x1, y1)`` in pixels with ``x1``/``y1`` exclusive.
* Scores are unitless ratios unless stated otherwise.

Detectors
---------
* :func:`measure_block_lattice_energy` - periodicity of gradient energy at the
  mosaic block pitch (4-64 px, independently on each axis, so 33x19 blocks work).
* :func:`measure_blur_sharpness` - variance of the Laplacian (high-frequency energy).
* :func:`detect_boundary_seams` - gradient discontinuities on the four edges
  of a box and along interior seam lines, normalised by the interior median.
* :func:`measure_smear_anisotropy` - directional gradient-energy ratio; a value
  near 1 is isotropic, large values mean one-directional (wax-style) smearing.
* :func:`measure_temporal_flicker` - mean absolute frame-to-frame change in a ROI.
* :func:`check_non_roi_exact` - exact fidelity outside the restoration mask.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy import ndimage

SEAM_THRESHOLD = 2.0
SMEAR_THRESHOLD = 3.0
BLOCK_MIN = 4
BLOCK_MAX = 64

_SCORE_CAP = 100.0
_ABS_FLOOR = 1.0
_PSNR_CAP_DB = 100.0

Box = tuple[int, int, int, int]


def luma(rgb: Any) -> np.ndarray:
    """BT.601 luma as float64 (accepts ``HxWx3`` RGB or already-gray ``HxW``)."""
    arr = np.asarray(rgb, dtype=np.float64)
    if arr.ndim == 2:
        return arr
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"expected an HxWx3 RGB array, got shape {arr.shape}")
    return 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]


def clip_box(box: Sequence[float], height: int, width: int) -> Box:
    """Round and clip a box to the frame. Raises if the ROI is under 4 px."""
    x0, y0, x1, y1 = (int(round(float(v))) for v in box)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(width, x1), min(height, y1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        raise ValueError(f"ROI {tuple(box)!r} is under 4 px after clipping to {width}x{height}")
    return x0, y0, x1, y1


# ---------------------------------------------------------------------------
# Block lattice (mosaic) energy
# ---------------------------------------------------------------------------

def _lattice_axis_score(profile: np.ndarray) -> float:
    n = profile.size
    max_period = min(BLOCK_MAX, n // 3)  # need at least 3 cycles to call it a lattice
    if max_period < BLOCK_MIN:
        return 1.0
    best = 1.0
    for period in range(BLOCK_MIN, max_period + 1):
        cycles = n // period
        phase_means = profile[: cycles * period].reshape(cycles, period).mean(axis=0)
        score = float(phase_means.max()) / (float(np.median(phase_means)) + 1e-6)
        best = max(best, score)
    return min(best, _SCORE_CAP)


def measure_block_lattice_energy(crop_rgb: Any) -> float:
    """Gradient-periodicity score for square or rectangular mosaic blocks.

    Mean absolute gradient is projected onto each axis. For every candidate
    pitch P in [4, 64] the profile is folded modulo P; a mosaic places all of
    its gradient energy at one phase, so ``max_phase / median_phase`` is large.
    The result is the weaker of the two axis scores, so a real block lattice
    must show on both axes. Clean texture scores near 1.
    """
    g = luma(crop_rgb)
    gx = np.abs(np.diff(g, axis=1)).mean(axis=0)
    gy = np.abs(np.diff(g, axis=0)).mean(axis=1)
    return float(min(_lattice_axis_score(gx), _lattice_axis_score(gy)))


# ---------------------------------------------------------------------------
# Sharpness
# ---------------------------------------------------------------------------

def measure_blur_sharpness(crop_rgb: Any) -> float:
    """Variance of the Laplacian of the luma crop (high-frequency energy)."""
    g = luma(crop_rgb)
    return float(ndimage.laplace(g, mode="reflect").var())


# ---------------------------------------------------------------------------
# Seams
# ---------------------------------------------------------------------------

def _seam_axis(profile: np.ndarray, lo: int, hi: int, size: int) -> tuple[dict[str, float | None], float]:
    """Score one axis. ``profile[j]`` is the gradient between samples j and j+1.

    A seam at boundary column ``c`` (between c-1 and c) lives at ``profile[c-1]``.
    Interior boundaries are ``c`` in [lo+1, hi-1]; edges are ``c = lo`` and ``c = hi``.
    """
    interior = profile[lo : hi - 1]
    median = float(np.median(interior)) if interior.size else 0.0
    denom = median + _ABS_FLOOR
    interior_peak = float(interior.max()) / denom if interior.size else 0.0
    low_j, high_j = lo - 1, hi - 1
    edges: dict[str, float | None] = {
        "low": float(profile[low_j]) / denom if low_j >= 0 else None,
        "high": float(profile[high_j]) / denom if high_j <= size - 2 else None,
    }
    return edges, interior_peak


def detect_boundary_seams(frame_rgb: Any, box: Sequence[float]) -> dict:
    """Flag sharp vertical or horizontal seam lines on and inside a box.

    Each profile uses the *median over rows (columns)* of the absolute gradient,
    so a full-height straight seam dominates while eyes, mouths and other
    short features do not. Edge scores compare the discontinuity crossing each
    box edge with the interior median; interior scores compare the strongest
    interior seam line with the interior median. ``seam_detected`` is true when
    any score reaches :data:`SEAM_THRESHOLD` (2.0).
    """
    g = luma(frame_rgb)
    h, w = g.shape
    x0, y0, x1, y1 = clip_box(box, h, w)
    gx = np.median(np.abs(np.diff(g, axis=1))[y0:y1], axis=0)  # length w-1
    gy = np.median(np.abs(np.diff(g, axis=0))[:, x0:x1], axis=1)  # length h-1

    v_edges, v_interior = _seam_axis(gx, x0, x1, w)
    h_edges, h_interior = _seam_axis(gy, y0, y1, h)

    vertical = max([v_interior] + [s for s in v_edges.values() if s is not None])
    horizontal = max([h_interior] + [s for s in h_edges.values() if s is not None])
    best = max(vertical, horizontal)
    return {
        "box": [x0, y0, x1, y1],
        "vertical_edges": {"left": v_edges["low"], "right": v_edges["high"]},
        "horizontal_edges": {"top": h_edges["low"], "bottom": h_edges["high"]},
        "interior_vertical": v_interior,
        "interior_horizontal": h_interior,
        "vertical_score": vertical,
        "horizontal_score": horizontal,
        "max_score": best,
        "threshold": SEAM_THRESHOLD,
        "seam_detected": bool(best >= SEAM_THRESHOLD),
    }


# ---------------------------------------------------------------------------
# Smear anisotropy
# ---------------------------------------------------------------------------

def smear_horizontal_to_vertical(crop_rgb: Any) -> float:
    """Raw ratio of horizontal to vertical gradient energy.

    Below 1 means horizontal structure has been suppressed (sideways smear).
    Above 1 means vertical structure has been suppressed.
    """
    g = luma(crop_rgb)
    if g.shape[0] < 3 or g.shape[1] < 3:
        raise ValueError("smear needs at least a 3x3 crop")
    gx = g[1:-1, 2:] - g[1:-1, :-2]
    gy = g[2:, 1:-1] - g[:-2, 1:-1]
    ex = float(np.mean(gx * gx))
    ey = float(np.mean(gy * gy))
    return (ex + 1e-9) / (ey + 1e-9)


def measure_smear_anisotropy(crop_rgb: Any) -> float:
    """Symmetric anisotropy, always >= 1. Catches smear in either direction."""
    ratio = smear_horizontal_to_vertical(crop_rgb)
    return float(max(ratio, 1.0 / ratio))


# ---------------------------------------------------------------------------
# Temporal flicker
# ---------------------------------------------------------------------------

def flicker_step(prev_roi: np.ndarray | None, roi: np.ndarray) -> float | None:
    """Mean absolute change between two consecutive ROI crops (None on first frame)."""
    if prev_roi is None or prev_roi.shape != roi.shape:
        return None
    return float(np.mean(np.abs(roi.astype(np.float64) - prev_roi.astype(np.float64))))


def measure_temporal_flicker(frames_rgb: Iterable[Any], box: Sequence[float]) -> float:
    """Mean absolute frame-to-frame difference inside the ROI across a sequence."""
    diffs: list[float] = []
    prev: np.ndarray | None = None
    for frame in frames_rgb:
        arr = np.asarray(frame)
        h, w = arr.shape[:2]
        x0, y0, x1, y1 = clip_box(box, h, w)
        roi = arr[y0:y1, x0:x1]
        value = flicker_step(prev, roi)
        if value is not None:
            diffs.append(value)
        prev = roi
    return float(np.mean(diffs)) if diffs else 0.0


# ---------------------------------------------------------------------------
# Outside-mask fidelity
# ---------------------------------------------------------------------------

def check_non_roi_exact(src_rgb: Any, out_rgb: Any, mask: Any) -> dict:
    """Compare source and output on every pixel where ``mask`` is False.

    ``mask`` is True inside the restoration region. The returned sums let
    callers aggregate exact PSNR and within-2 rates across many frames.
    """
    src = np.asarray(src_rgb, dtype=np.int16)
    out = np.asarray(out_rgb, dtype=np.int16)
    if src.shape != out.shape:
        raise ValueError(f"source {src.shape} and output {out.shape} differ")
    mask_arr = np.asarray(mask, dtype=bool)
    if mask_arr.shape != src.shape[:2]:
        raise ValueError(f"mask {mask_arr.shape} does not match frame {src.shape[:2]}")
    outside = ~mask_arr
    if int(outside.sum()) == 0:
        return {
            "max_abs_diff": 0,
            "mae": 0.0,
            "mse": 0.0,
            "psnr_db": _PSNR_CAP_DB,
            "pct_within_2": 100.0,
            "n_values": 0,
            "sum_abs": 0.0,
            "sum_sq": 0.0,
            "within_2_count": 0,
            "exact": True,
        }
    diff = np.abs(src - out)[outside].astype(np.float64)
    n_values = int(diff.size)
    sum_abs = float(diff.sum())
    sum_sq = float((diff * diff).sum())
    max_abs = int(diff.max())
    mse = sum_sq / n_values
    psnr = _PSNR_CAP_DB if mse == 0 else min(_PSNR_CAP_DB, 10.0 * math.log10(255.0**2 / mse))
    within_2 = int((diff <= 2).sum())
    return {
        "max_abs_diff": max_abs,
        "mae": sum_abs / n_values,
        "mse": mse,
        "psnr_db": psnr,
        "pct_within_2": 100.0 * within_2 / n_values,
        "n_values": n_values,
        "sum_abs": sum_abs,
        "sum_sq": sum_sq,
        "within_2_count": within_2,
        "exact": max_abs == 0,
    }


# ---------------------------------------------------------------------------
# Region helpers (shared by proof_real and contact_sheet)
# ---------------------------------------------------------------------------

REGION_KINDS = ("mosaic", "blur")


def normalize_regions(raw: Mapping[str, Any]) -> dict[str, dict]:
    """Normalise a sidecar/ground-truth ``regions`` mapping.

    Each region is ``{"kind": "mosaic"|"blur", "box": [..]}`` for a static ROI or
    ``{"kind": ..., "per_frame": [[..] | null, ...]}`` for a moving ROI.
    """
    out: dict[str, dict] = {}
    for name, spec in raw.items():
        kind = spec.get("kind")
        if kind not in REGION_KINDS:
            raise ValueError(f"region {name!r} has unsupported kind {kind!r}")
        if "per_frame" in spec:
            per_frame = [None if b is None else tuple(int(v) for v in b) for b in spec["per_frame"]]
            out[name] = {"kind": kind, "box": None, "per_frame": per_frame}
        elif "box" in spec:
            out[name] = {"kind": kind, "box": tuple(int(v) for v in spec["box"]), "per_frame": None}
        else:
            raise ValueError(f"region {name!r} needs 'box' or 'per_frame'")
    return out


def region_box(region: Mapping[str, Any], t: int) -> tuple[int, ...] | None:
    """Box for frame ``t`` (None when the region is absent in that frame)."""
    per_frame = region.get("per_frame")
    if per_frame is not None:
        return per_frame[t] if t < len(per_frame) else None
    return region.get("box")
