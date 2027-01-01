"""Deterministic high-frequency collapse checks for already-demosaiced ROIs.

The verified Kukkiri RF-DETR checkpoint includes a ``genital`` target-localization
class as well as mosaic classes. This module compares that localized ROI with its
immediate scene context; it does not classify a frame or invent a learned detector.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

from .types import Box


Sensitivity = Literal["normal", "high"]


@dataclass(frozen=True, slots=True)
class FrequencyCollapseEvidence:
    laplacian_ratio: float
    high_frequency_ratio: float
    surrounding_laplacian_variance: float
    surrounding_high_frequency_energy: float
    confidence: float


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


def assess_prior_demosaic(
    image: Any,
    box: Box,
    *,
    sensitivity: Sensitivity = "normal",
) -> FrequencyCollapseEvidence | None:
    """Return evidence when a localized target is markedly smoother than context.

    A candidate must have a sufficiently textured surrounding ring. This makes the
    metric abstain on uniformly soft scenes where it cannot distinguish a restored
    target from natural defocus or a low-detail background.
    """

    if sensitivity not in {"normal", "high"}:
        raise ValueError("sensitivity must be normal or high")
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

    candidate_laplacian, candidate_high = _energy(gray[y0:y1, x0:x1])
    if getattr(getattr(gray, "device", None), "type", None) == "cuda":
        import torch

        metrics = torch.stack([torch.stack((lap, high)) for lap, high in ring_metrics])
        surrounding_values = torch.median(metrics, dim=0).values
        surrounding_laplacian_t, surrounding_high_t = surrounding_values.unbind()
        lap_limit, high_limit = (0.55, 0.65) if sensitivity == "high" else (0.35, 0.45)
        laplacian_ratio_t = candidate_laplacian / surrounding_laplacian_t
        high_ratio_t = candidate_high / surrounding_high_t
        scalars = torch.stack((surrounding_laplacian_t, surrounding_high_t, laplacian_ratio_t, high_ratio_t))
        surrounding_laplacian, surrounding_high, laplacian_ratio, high_ratio = (
            float(value) for value in scalars.detach().cpu().tolist()
        )
        if surrounding_laplacian < 8.0 or surrounding_high < 0.08:
            return None
        if laplacian_ratio >= lap_limit or high_ratio >= high_limit:
            return None
        confidence = max(0.0, min(1.0, 1.0 - max(laplacian_ratio / lap_limit, high_ratio / high_limit)))
        return FrequencyCollapseEvidence(
            laplacian_ratio=laplacian_ratio,
            high_frequency_ratio=high_ratio,
            surrounding_laplacian_variance=surrounding_laplacian,
            surrounding_high_frequency_energy=surrounding_high,
            confidence=confidence,
        )

    surrounding_laplacian = float(np.median([item[0] for item in ring_metrics]))
    surrounding_high = float(np.median([item[1] for item in ring_metrics]))
    if surrounding_laplacian < 8.0 or surrounding_high < 0.08:
        return None

    laplacian_ratio = candidate_laplacian / surrounding_laplacian
    high_ratio = candidate_high / surrounding_high
    lap_limit, high_limit = (0.55, 0.65) if sensitivity == "high" else (0.35, 0.45)
    if laplacian_ratio >= lap_limit or high_ratio >= high_limit:
        return None

    confidence = max(0.0, min(1.0, 1.0 - max(laplacian_ratio / lap_limit, high_ratio / high_limit)))
    return FrequencyCollapseEvidence(
        laplacian_ratio=laplacian_ratio,
        high_frequency_ratio=high_ratio,
        surrounding_laplacian_variance=surrounding_laplacian,
        surrounding_high_frequency_energy=surrounding_high,
        confidence=confidence,
    )
