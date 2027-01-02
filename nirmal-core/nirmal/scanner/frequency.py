"""Deterministic high-frequency collapse checks for already-demosaiced ROIs.

The verified Kukkiri RF-DETR checkpoint includes a ``genital`` target-localization
class as well as mosaic classes. This module compares that localized ROI with its
immediate scene context; it does not classify a frame or invent a learned detector.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal

from .types import Box


Sensitivity = Literal["low", "normal", "balanced", "high", "aggressive"]
CanonicalSensitivity = Literal["low", "balanced", "aggressive"]
BlurArtifactType = Literal["defocus_blur", "motion_blur", "prior_demosaic_smear", "none"]


class SensitivityPreset(str, Enum):
    """Named scanner sensitivity presets preserving legacy NORMAL/HIGH aliases."""

    LOW = "low"
    BALANCED = "balanced"
    NORMAL = "normal"
    AGGRESSIVE = "aggressive"
    HIGH = "high"


VALID_SENSITIVITIES: frozenset[str] = frozenset({"low", "normal", "balanced", "high", "aggressive"})

_SENSITIVITY_ALIASES: dict[str, CanonicalSensitivity] = {
    "low": "low",
    "normal": "balanced",
    "balanced": "balanced",
    "high": "aggressive",
    "aggressive": "aggressive",
}


@dataclass(frozen=True, slots=True)
class SensitivityCalibration:
    """Calibrated thresholds for mosaic grid, blur, and frequency-collapse detection."""

    preset: CanonicalSensitivity
    laplacian_ratio_limit: float
    high_frequency_ratio_limit: float
    surrounding_laplacian_min: float
    surrounding_high_min: float
    mosaic_ratio_threshold: float
    mosaic_edge_threshold: float
    mosaic_grid_score_min: float
    mosaic_confidence_min: float
    mosaic_min_area_percent: float
    blur_global_factor: float
    blur_local_factor: float
    blur_side_contrast_factor: float
    blur_outside_ratio_min: float
    blur_min_area_percent: float
    blur_dir_norm_limit: float
    blur_dir_anisotropy_limit: float
    motion_coherence_min: float
    detector_threshold: float
    smudge_confidence_min: float
    global_blur_laplacian_max: float
    global_blur_high_freq_max: float


SENSITIVITY_CALIBRATIONS: dict[CanonicalSensitivity, SensitivityCalibration] = {
    "low": SensitivityCalibration(
        preset="low",
        laplacian_ratio_limit=0.24,
        high_frequency_ratio_limit=0.32,
        surrounding_laplacian_min=12.0,
        surrounding_high_min=0.10,
        mosaic_ratio_threshold=3.8,
        mosaic_edge_threshold=10.0,
        mosaic_grid_score_min=0.86,
        mosaic_confidence_min=0.20,
        mosaic_min_area_percent=0.40,
        blur_global_factor=0.34,
        blur_local_factor=0.42,
        blur_side_contrast_factor=1.70,
        blur_outside_ratio_min=1.90,
        blur_min_area_percent=1.50,
        blur_dir_norm_limit=0.32,
        blur_dir_anisotropy_limit=0.34,
        motion_coherence_min=0.46,
        detector_threshold=0.45,
        smudge_confidence_min=0.65,
        global_blur_laplacian_max=20.0,
        global_blur_high_freq_max=0.22,
    ),
    "balanced": SensitivityCalibration(
        preset="balanced",
        laplacian_ratio_limit=0.35,
        high_frequency_ratio_limit=0.45,
        surrounding_laplacian_min=8.0,
        surrounding_high_min=0.08,
        mosaic_ratio_threshold=3.0,
        mosaic_edge_threshold=7.5,
        mosaic_grid_score_min=0.74,
        mosaic_confidence_min=0.12,
        mosaic_min_area_percent=0.25,
        blur_global_factor=0.44,
        blur_local_factor=0.54,
        blur_side_contrast_factor=1.40,
        blur_outside_ratio_min=1.50,
        blur_min_area_percent=1.00,
        blur_dir_norm_limit=0.46,
        blur_dir_anisotropy_limit=0.48,
        motion_coherence_min=0.35,
        detector_threshold=0.35,
        smudge_confidence_min=0.55,
        global_blur_laplacian_max=40.0,
        global_blur_high_freq_max=0.35,
    ),
    "aggressive": SensitivityCalibration(
        preset="aggressive",
        laplacian_ratio_limit=0.55,
        high_frequency_ratio_limit=0.65,
        surrounding_laplacian_min=5.5,
        surrounding_high_min=0.055,
        mosaic_ratio_threshold=2.4,
        mosaic_edge_threshold=5.5,
        mosaic_grid_score_min=0.62,
        mosaic_confidence_min=0.08,
        mosaic_min_area_percent=0.12,
        blur_global_factor=0.56,
        blur_local_factor=0.66,
        blur_side_contrast_factor=1.22,
        blur_outside_ratio_min=1.28,
        blur_min_area_percent=0.50,
        blur_dir_norm_limit=0.60,
        blur_dir_anisotropy_limit=0.62,
        motion_coherence_min=0.26,
        detector_threshold=0.25,
        smudge_confidence_min=0.45,
        global_blur_laplacian_max=80.0,
        global_blur_high_freq_max=0.50,
    ),
}


def normalize_sensitivity(sensitivity: Sensitivity | SensitivityPreset | str) -> CanonicalSensitivity:
    """Resolve a preset name or alias into ``low``, ``balanced``, or ``aggressive``."""

    raw = sensitivity.value if isinstance(sensitivity, SensitivityPreset) else sensitivity
    if not isinstance(raw, str):
        raise ValueError("sensitivity must be one of: low, normal, balanced, high, aggressive")
    canonical = _SENSITIVITY_ALIASES.get(raw.strip().lower())
    if canonical is None:
        raise ValueError(
            f"sensitivity must be one of low, normal, balanced, high, or aggressive; got {raw!r}"
        )
    return canonical


def get_sensitivity_calibration(
    sensitivity: Sensitivity | SensitivityPreset | str = "balanced",
) -> SensitivityCalibration:
    """Return calibrated thresholds for the requested sensitivity preset."""

    return SENSITIVITY_CALIBRATIONS[normalize_sensitivity(sensitivity)]


@dataclass(frozen=True, slots=True)
class FrequencyCollapseEvidence:
    laplacian_ratio: float
    high_frequency_ratio: float
    surrounding_laplacian_variance: float
    surrounding_high_frequency_energy: float
    confidence: float
    artifact_type: BlurArtifactType = "prior_demosaic_smear"
    directional_coherence: float = 0.0
    motion_angle_deg: float | None = None
    sensitivity_preset: CanonicalSensitivity = "balanced"


@dataclass(frozen=True, slots=True)
class FrameBlurAssessment:
    """Explicit full-frame blur assessment with artifact type and confidence."""

    is_blurred: bool
    artifact_type: Literal["sharp", "defocus_blur", "motion_blur"]
    confidence: float
    laplacian_variance: float
    high_frequency_ratio: float
    directional_coherence: float
    motion_angle_deg: float | None
    sensitivity_preset: CanonicalSensitivity


def classify_blur_artifact(
    patch_gray: Any,
    *,
    motion_coherence_min: float = 0.35,
    min_gradient_energy: float = 2.0,
) -> tuple[Literal["defocus_blur", "motion_blur"], float, float | None]:
    """Classify a grayscale patch as directional ``motion_blur`` or ``defocus_blur``.

    Uses the 2D gradient structure tensor ``J = [[Jxx, Jxy], [Jxy, Jyy]]``.
    Under directional motion blur, edges parallel to the motion axis remain
    sharper than edges along it, raising eigenvalue coherence ``(l1 - l2)/(l1 + l2)``.
    The returned ``motion_angle_deg`` is perpendicular to the dominant gradient
    orientation, wrapped to ``[-90, 90)``.
    """

    if getattr(getattr(patch_gray, "device", None), "type", None) == "cuda":
        import torch

        if patch_gray.ndim != 2 or min(patch_gray.shape) < 8:
            return "defocus_blur", 0.0, None
        patch = patch_gray.to(dtype=torch.float32)
        gx = torch.diff(patch, dim=1)
        gy = torch.diff(patch, dim=0)
        h = min(gx.shape[0], gy.shape[0])
        w = min(gx.shape[1], gy.shape[1])
        gx = gx[:h, :w]
        gy = gy[:h, :w]
        jxx = float((gx * gx).to(dtype=torch.float64).mean().item())
        jyy = float((gy * gy).to(dtype=torch.float64).mean().item())
        jxy = float((gx * gy).to(dtype=torch.float64).mean().item())
    else:
        import numpy as np

        patch = np.asarray(patch_gray, dtype=np.float32)
        if patch.ndim != 2 or min(patch.shape) < 8:
            return "defocus_blur", 0.0, None
        gx = np.diff(patch, axis=1)
        gy = np.diff(patch, axis=0)
        h = min(gx.shape[0], gy.shape[0])
        w = min(gx.shape[1], gy.shape[1])
        gx = gx[:h, :w]
        gy = gy[:h, :w]
        jxx = float(np.mean(gx * gx, dtype=np.float64))
        jyy = float(np.mean(gy * gy, dtype=np.float64))
        jxy = float(np.mean(gx * gy, dtype=np.float64))

    trace = jxx + jyy
    if trace <= 1e-8:
        return "defocus_blur", 0.0, None
    delta = math.sqrt(max(0.0, (jxx - jyy) ** 2 + 4.0 * jxy * jxy))
    coherence = min(1.0, max(0.0, delta / trace))
    grad_rms = math.sqrt(trace)
    if coherence >= motion_coherence_min and grad_rms >= min_gradient_energy:
        grad_angle = 0.5 * math.atan2(2.0 * jxy, jxx - jyy)
        motion_deg = math.degrees(grad_angle) + 90.0
        while motion_deg >= 90.0:
            motion_deg -= 180.0
        while motion_deg < -90.0:
            motion_deg += 180.0
        return "motion_blur", coherence, round(motion_deg, 2)
    return "defocus_blur", coherence, None


def _gray(image: Any):
    if getattr(getattr(image, "device", None), "type", None) == "cuda":
        import torch

        if image.ndim == 2:
            return image.to(dtype=torch.float32)
        if image.ndim != 3 or image.shape[2] < 3:
            raise ValueError("frequency analysis requires a grayscale or RGB image")
        rgb = image[..., :3].to(dtype=torch.float32)
        return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722
    import numpy as np

    pixels = np.asarray(image)
    if pixels.ndim == 2:
        return pixels.astype(np.float32, copy=False)
    if pixels.ndim != 3 or pixels.shape[2] < 3:
        raise ValueError("frequency analysis requires a grayscale or RGB image")
    rgb = pixels[..., :3].astype(np.float32, copy=False)
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def _energy(patch: Any) -> tuple[Any, Any]:
    if getattr(getattr(patch, "device", None), "type", None) == "cuda":
        import torch

        if patch.ndim != 2 or min(patch.shape) < 16:
            return 0.0, 0.0
        patch = patch.to(dtype=torch.float32)
        center = patch[1:-1, 1:-1]
        laplacian = (
            patch[:-2, 1:-1]
            + patch[2:, 1:-1]
            + patch[1:-1, :-2]
            + patch[1:-1, 2:]
            - 4.0 * center
        )
        laplacian_variance = laplacian.to(dtype=torch.float64).var(unbiased=False)

        centered = patch - patch.mean(dtype=torch.float64).to(dtype=patch.dtype)
        spectrum = torch.fft.rfft2(centered, norm="ortho")
        power = spectrum.abs().to(dtype=torch.float64).square()
        fy = torch.fft.fftfreq(patch.shape[0], device=patch.device)[:, None]
        fx = torch.fft.rfftfreq(patch.shape[1], device=patch.device)[None, :]
        radius = torch.sqrt(fy.square() + fx.square())
        total_energy = power[radius >= 0.04].sum()
        high_energy = power[radius >= 0.22].sum()
        fraction = torch.where(
            total_energy > 1e-12,
            high_energy / total_energy.clamp_min(1e-12),
            torch.zeros_like(total_energy),
        )
        return laplacian_variance, fraction
    import numpy as np

    if patch.ndim != 2 or min(patch.shape) < 16:
        return 0.0, 0.0
    center = patch[1:-1, 1:-1]
    laplacian = (
        patch[:-2, 1:-1]
        + patch[2:, 1:-1]
        + patch[1:-1, :-2]
        + patch[1:-1, 2:]
        - 4.0 * center
    )
    laplacian_variance = float(np.var(laplacian, dtype=np.float64))

    centered = patch.astype(np.float32, copy=False) - float(np.mean(patch, dtype=np.float64))
    spectrum = np.fft.rfft2(centered, norm="ortho")
    power = np.square(np.abs(spectrum), dtype=np.float64)
    fy = np.fft.fftfreq(patch.shape[0])[:, None]
    fx = np.fft.rfftfreq(patch.shape[1])[None, :]
    radius = np.sqrt(np.square(fy) + np.square(fx))
    usable = radius >= 0.04
    high = radius >= 0.22
    total_energy = float(power[usable].sum(dtype=np.float64))
    high_energy = float(power[high].sum(dtype=np.float64))
    fraction = high_energy / total_energy if total_energy > 1e-12 else 0.0
    return laplacian_variance, fraction


def assess_frame_blur(
    image: Any,
    *,
    sensitivity: Sensitivity | SensitivityPreset | str = "balanced",
) -> FrameBlurAssessment:
    """Assess global frame blur (defocus vs directional motion blur) with confidence."""

    cal = get_sensitivity_calibration(sensitivity)
    gray = _gray(image)
    is_cuda = getattr(getattr(gray, "device", None), "type", None) == "cuda"
    lap_var_raw, high_freq_raw = _energy(gray)
    if is_cuda:
        import torch

        lap_var, high_freq = (float(v) for v in torch.stack((lap_var_raw, high_freq_raw)).detach().cpu().tolist())
    else:
        lap_var, high_freq = float(lap_var_raw), float(high_freq_raw)

    artifact, coherence, angle_deg = classify_blur_artifact(
        gray,
        motion_coherence_min=cal.motion_coherence_min,
        min_gradient_energy=1.5,
    )
    lap_score = max(0.0, min(1.0, 1.0 - lap_var / max(cal.global_blur_laplacian_max, 1e-6)))
    hf_score = max(0.0, min(1.0, 1.0 - high_freq / max(cal.global_blur_high_freq_max, 1e-6)))
    # Motion blur preserves edges perpendicular to the blur vector, so strong
    # directional coherence combined with attenuated high-frequency detail
    # signals motion blur even when Laplacian variance remains moderate.
    motion_hint = (
        artifact == "motion_blur"
        and coherence >= max(0.65, cal.motion_coherence_min + 0.28)
        and high_freq < cal.global_blur_high_freq_max * 2.0
        and lap_var < cal.global_blur_laplacian_max * 8.0
    )
    is_blurred = (lap_var < cal.global_blur_laplacian_max and high_freq < cal.global_blur_high_freq_max) or motion_hint
    if not is_blurred:
        return FrameBlurAssessment(
            is_blurred=False,
            artifact_type="sharp",
            confidence=0.0,
            laplacian_variance=lap_var,
            high_frequency_ratio=high_freq,
            directional_coherence=coherence,
            motion_angle_deg=None,
            sensitivity_preset=cal.preset,
        )
    if motion_hint:
        motion_conf = max(
            0.0,
            min(1.0, 0.5 * coherence + 0.5 * max(hf_score, lap_score)),
        )
        return FrameBlurAssessment(
            is_blurred=True,
            artifact_type="motion_blur",
            confidence=max(motion_conf, min(1.0, 0.5 * (lap_score + hf_score))),
            laplacian_variance=lap_var,
            high_frequency_ratio=high_freq,
            directional_coherence=coherence,
            motion_angle_deg=angle_deg,
            sensitivity_preset=cal.preset,
        )
    defocus_conf = max(0.0, min(1.0, 0.5 * (lap_score + hf_score)))
    return FrameBlurAssessment(
        is_blurred=True,
        artifact_type=artifact,
        confidence=defocus_conf,
        laplacian_variance=lap_var,
        high_frequency_ratio=high_freq,
        directional_coherence=coherence,
        motion_angle_deg=angle_deg,
        sensitivity_preset=cal.preset,
    )


def assess_prior_demosaic(
    image: Any,
    box: Box,
    *,
    sensitivity: Sensitivity | SensitivityPreset | str = "normal",
) -> FrequencyCollapseEvidence | None:
    """Return evidence when a localized target is markedly smoother than context.

    Supports ``"low"``, ``"balanced"`` (alias ``"normal"``), and ``"aggressive"``
    (alias ``"high"``) sensitivity presets. A candidate must have a sufficiently
    textured surrounding ring so uniformly soft scenes abstain safely.
    """

    cal = get_sensitivity_calibration(sensitivity)
    import numpy as np

    gray = _gray(image if getattr(getattr(image, "device", None), "type", None) == "cuda" else np.asarray(image))
    height, width = gray.shape
    try:
        bounded = box.clamped(width, height)
    except ValueError:
        return None
    x0, y0 = int(math.floor(bounded.x0)), int(math.floor(bounded.y0))
    x1, y1 = int(math.ceil(bounded.x1)), int(math.ceil(bounded.y1))
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None

    margin = max(8, min(x1 - x0, y1 - y0) // 3)
    left, top = max(0, x0 - margin), max(0, y0 - margin)
    right, bottom = min(width, x1 + margin), min(height, y1 + margin)
    ring_patches = (
        gray[top:y0, left:right],
        gray[y1:bottom, left:right],
        gray[y0:y1, left:x0],
        gray[y0:y1, x1:right],
    )
    ring_metrics = [_energy(patch) for patch in ring_patches if min(patch.shape, default=0) >= 16]
    if not ring_metrics:
        return None

    roi_patch = gray[y0:y1, x0:x1]
    candidate_laplacian, candidate_high = _energy(roi_patch)
    lap_limit, high_limit = cal.laplacian_ratio_limit, cal.high_frequency_ratio_limit
    if getattr(getattr(gray, "device", None), "type", None) == "cuda":
        import torch

        metrics = torch.stack([torch.stack((lap, high)) for lap, high in ring_metrics])
        sorted_metrics = torch.sort(metrics, dim=0).values
        count = sorted_metrics.shape[0]
        if count % 2 == 1:
            surrounding_values = sorted_metrics[count // 2]
        else:
            surrounding_values = 0.5 * (sorted_metrics[count // 2 - 1] + sorted_metrics[count // 2])
        surrounding_laplacian_t, surrounding_high_t = surrounding_values.unbind()
        laplacian_ratio_t = candidate_laplacian / surrounding_laplacian_t
        high_ratio_t = candidate_high / surrounding_high_t
        scalars = torch.stack((surrounding_laplacian_t, surrounding_high_t, laplacian_ratio_t, high_ratio_t))
        surrounding_laplacian, surrounding_high, laplacian_ratio, high_ratio = (
            float(value) for value in scalars.detach().cpu().tolist()
        )
        if surrounding_laplacian < cal.surrounding_laplacian_min or surrounding_high < cal.surrounding_high_min:
            return None
        if laplacian_ratio >= lap_limit or high_ratio >= high_limit:
            return None
        confidence = max(0.0, min(1.0, 1.0 - max(laplacian_ratio / lap_limit, high_ratio / high_limit)))
        artifact_type, coherence, motion_angle = classify_blur_artifact(
            roi_patch,
            motion_coherence_min=cal.motion_coherence_min,
        )
        return FrequencyCollapseEvidence(
            laplacian_ratio=laplacian_ratio,
            high_frequency_ratio=high_ratio,
            surrounding_laplacian_variance=surrounding_laplacian,
            surrounding_high_frequency_energy=surrounding_high,
            confidence=confidence,
            artifact_type=artifact_type,
            directional_coherence=coherence,
            motion_angle_deg=motion_angle,
            sensitivity_preset=cal.preset,
        )

    surrounding_laplacian = float(np.median([item[0] for item in ring_metrics]))
    surrounding_high = float(np.median([item[1] for item in ring_metrics]))
    if surrounding_laplacian < cal.surrounding_laplacian_min or surrounding_high < cal.surrounding_high_min:
        return None

    laplacian_ratio = candidate_laplacian / surrounding_laplacian
    high_ratio = candidate_high / surrounding_high
    if laplacian_ratio >= lap_limit or high_ratio >= high_limit:
        return None

    confidence = max(0.0, min(1.0, 1.0 - max(laplacian_ratio / lap_limit, high_ratio / high_limit)))
    artifact_type, coherence, motion_angle = classify_blur_artifact(
        roi_patch,
        motion_coherence_min=cal.motion_coherence_min,
    )
    return FrequencyCollapseEvidence(
        laplacian_ratio=laplacian_ratio,
        high_frequency_ratio=high_ratio,
        surrounding_laplacian_variance=surrounding_laplacian,
        surrounding_high_frequency_energy=surrounding_high,
        confidence=confidence,
        artifact_type=artifact_type,
        directional_coherence=coherence,
        motion_angle_deg=motion_angle,
        sensitivity_preset=cal.preset,
    )
