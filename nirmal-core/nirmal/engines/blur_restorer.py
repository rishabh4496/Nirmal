"""Localized Restormer deblurring with feathered, color-locked compositing."""

from __future__ import annotations

import gc
import logging
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np


BlurBackend = Literal["auto", "restormer_defocus", "restormer_motion"]
logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _NativeRestormerDescriptor:
    model: object
    input_channels: int = 3
    output_channels: int = 3
    scale: float = 1.0

    def __call__(self, image: object) -> object:
        return self.model(image)


@dataclass(frozen=True, slots=True)
class BlurRestoreConfig:
    """Runtime settings for restoring localized soft or motion blur."""

    backend: BlurBackend = "auto"
    passes: int = 2
    detail_enhance_strength: float = 0.35
    tile_size: int = 384
    tile_overlap: int = 32
    tile_batch_size: int = 4
    heavy_blur_multiscale: bool = True
    context_margin_px: int = 32
    feather_px: int = 24
    temporal_blend_alpha: float = 0.25
    device: str = "cuda"
    weights_roots: Sequence[Path] | None = None

    def __post_init__(self) -> None:
        if self.backend not in ("auto", "restormer_defocus", "restormer_motion"):
            raise ValueError(f"unsupported blur-restoration backend: {self.backend!r}")
        if not isinstance(self.passes, int) or isinstance(self.passes, bool) or self.passes < 1:
            raise ValueError("passes must be a positive integer")
        object.__setattr__(self, "passes", min(2, self.passes))
        if not math.isfinite(float(self.detail_enhance_strength)):
            raise ValueError("detail_enhance_strength must be finite")
        object.__setattr__(
            self,
            "detail_enhance_strength",
            min(0.6, max(0.0, float(self.detail_enhance_strength))),
        )
        if self.tile_size < 8 or self.tile_size % 8:
            raise ValueError("tile_size must be a positive multiple of 8")
        if self.tile_overlap < 0 or self.tile_overlap >= self.tile_size:
            raise ValueError("tile_overlap must be between 0 and tile_size - 1")
        if not isinstance(self.tile_batch_size, int) or isinstance(self.tile_batch_size, bool):
            raise ValueError("tile_batch_size must be a positive integer")
        if self.tile_batch_size < 1:
            raise ValueError("tile_batch_size must be a positive integer")
        if type(self.heavy_blur_multiscale) is not bool:
            raise TypeError("heavy_blur_multiscale must be bool")
        if self.context_margin_px < 0 or self.feather_px < 0:
            raise ValueError("context_margin_px and feather_px must be non-negative")
        if not math.isfinite(float(self.temporal_blend_alpha)):
            raise ValueError("temporal_blend_alpha must be finite")
        object.__setattr__(
            self,
            "temporal_blend_alpha",
            min(0.5, max(0.0, float(self.temporal_blend_alpha))),
        )
        if not isinstance(self.device, str) or not self.device.strip():
            raise ValueError("device must be a non-empty torch device string")
        if self.weights_roots is not None:
            object.__setattr__(
                self,
                "weights_roots",
                tuple(Path(root).expanduser() for root in self.weights_roots),
            )


def _validate_rgb_u8(image: np.ndarray, name: str = "image") -> np.ndarray:
    array = np.asarray(image)
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"{name} must be an HWC uint8 RGB image")
    if array.shape[0] < 1 or array.shape[1] < 1:
        raise ValueError(f"{name} must have positive width and height")
    return array


def _pad_to_multiple_of_8(image: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    """Pad only the bottom and right edges for Restormer's three downsamplings."""
    rgb = _validate_rgb_u8(image)
    height, width = rgb.shape[:2]
    pad_bottom = (-height) % 8
    pad_right = (-width) % 8
    if not pad_bottom and not pad_right:
        return np.ascontiguousarray(rgb), (height, width)
    mode = "reflect" if height > 1 and width > 1 else "edge"
    padded = np.pad(rgb, ((0, pad_bottom), (0, pad_right), (0, 0)), mode=mode)
    return np.ascontiguousarray(padded), (height, width)


def _unpad_from_multiple_of_8(image: np.ndarray, original_hw: tuple[int, int]) -> np.ndarray:
    height, width = original_hw
    return np.ascontiguousarray(image[:height, :width])


def _tile_starts(length: int, tile_size: int, overlap: int) -> list[int]:
    if length <= tile_size:
        return [0]
    stride = tile_size - overlap
    starts = list(range(0, length - tile_size + 1, stride))
    final = length - tile_size
    if starts[-1] != final:
        starts.append(final)
    return starts


def _cosine_axis_weights(start: int, span: int, starts: Sequence[int], index: int) -> np.ndarray:
    """Return a one-dimensional partition weight for one overlapping tile edge."""
    weights = np.ones(span, dtype=np.float32)
    if index > 0:
        overlap_before = max(0, starts[index - 1] + span - start)
        if overlap_before:
            ramp = 0.5 - 0.5 * np.cos(
                np.pi * (np.arange(overlap_before, dtype=np.float32) + 0.5) / overlap_before
            )
            weights[:overlap_before] *= ramp
    if index + 1 < len(starts):
        overlap_after = max(0, start + span - starts[index + 1])
        if overlap_after:
            ramp = 0.5 - 0.5 * np.cos(
                np.pi * (np.arange(overlap_after, dtype=np.float32) + 0.5) / overlap_after
            )
            weights[-overlap_after:] *= ramp[::-1]
    return weights


def _accumulate_weighted_tile(
    accumulator: np.ndarray,
    weight_sum: np.ndarray,
    tile: np.ndarray,
    top: int,
    left: int,
    y_weights: np.ndarray,
    x_weights: np.ndarray,
) -> None:
    height, width = tile.shape[:2]
    weights = y_weights[:, None] * x_weights[None, :]
    accumulator[top : top + height, left : left + width] += tile.astype(np.float32) * weights[..., None]
    weight_sum[top : top + height, left : left + width] += weights


def _torch_box_blur_rgb_tensor(image: object, radius: int, torch: object) -> object:
    import torch.nn.functional as functional

    if radius <= 0:
        return image
    height, width = image.shape[-2:]
    mode = "reflect" if height > radius and width > radius else "replicate"
    padded = functional.pad(image, (radius, radius, radius, radius), mode=mode)
    return functional.avg_pool2d(padded, kernel_size=radius * 2 + 1, stride=1)


def _box_blur_rgb(image: np.ndarray, radius: int, *, device: str = "cpu") -> np.ndarray:
    if radius <= 0:
        return np.asarray(image, dtype=np.float32).copy()
    if str(device).startswith("cuda"):
        import torch

        source = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))
        source = source.permute(2, 0, 1).unsqueeze(0).to(device=device)
        if min(source.shape[-2:]) <= radius:
            return _box_blur_rgb(image, radius, device="cpu")
        result = _torch_box_blur_rgb_tensor(source, radius, torch)
        return result[0].permute(1, 2, 0).to(device="cpu").numpy()
    source = np.asarray(image, dtype=np.float32)
    height, width = source.shape[:2]
    mode = "reflect" if height > 1 and width > 1 else "edge"
    padded = np.pad(source, ((radius, radius), (radius, radius), (0, 0)), mode=mode)
    integral = np.pad(padded.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0), (0, 0)))
    diameter = radius * 2 + 1
    sums = (
        integral[diameter:, diameter:]
        - integral[:-diameter, diameter:]
        - integral[diameter:, :-diameter]
        + integral[:-diameter, :-diameter]
    )
    return sums / float(diameter * diameter)


def _lock_smooth_color(
    reference: np.ndarray,
    restored: np.ndarray,
    *,
    device: str = "cpu",
) -> np.ndarray:
    """Match broad local color and exact per-channel mean without flattening detail."""
    if str(device).startswith("cuda"):
        import torch

        source = torch.from_numpy(np.ascontiguousarray(reference, dtype=np.float32))
        result = torch.from_numpy(np.ascontiguousarray(restored, dtype=np.float32))
        source = source.permute(2, 0, 1).unsqueeze(0).to(device=device)
        result = result.permute(2, 0, 1).unsqueeze(0).to(device=device)
        radius = max(1, min(12, min(source.shape[-2:]) // 16))
        if min(source.shape[-2:]) <= radius:
            return _lock_smooth_color(reference, restored, device="cpu")
        source_low = _torch_box_blur_rgb_tensor(source, radius, torch)
        result_low = _torch_box_blur_rgb_tensor(result, radius, torch)
        result = result + (source_low - result_low)
        result = result + source.mean(dim=(2, 3), keepdim=True) - result.mean(
            dim=(2, 3), keepdim=True
        )
        return result[0].permute(1, 2, 0).clamp(0.0, 255.0).to(device="cpu").numpy()
    source = np.asarray(reference, dtype=np.float32)
    result = np.asarray(restored, dtype=np.float32)
    radius = max(1, min(12, min(source.shape[:2]) // 16))
    source_low = _box_blur_rgb(source, radius)
    result_low = _box_blur_rgb(result, radius)
    result = result + (source_low - result_low)
    result += source.mean(axis=(0, 1), dtype=np.float64).astype(np.float32) - result.mean(
        axis=(0, 1), dtype=np.float64
    ).astype(np.float32)
    return np.clip(result, 0.0, 255.0)


def _enhance_multiscale_detail(
    image: np.ndarray,
    strength: float,
    *,
    device: str = "cpu",
) -> np.ndarray:
    if strength <= 0.0:
        return np.asarray(image, dtype=np.float32).copy()
    if str(device).startswith("cuda"):
        import torch

        source = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))
        source = source.permute(2, 0, 1).unsqueeze(0).to(device=device)
        fine = source - _torch_box_blur_rgb_tensor(source, 1, torch)
        broad = source - _torch_box_blur_rgb_tensor(source, 3, torch)
        high_frequency = (0.65 * fine + 0.35 * broad).clamp(-18.0, 18.0)
        result = (source + float(strength) * high_frequency).clamp(0.0, 255.0)
        return result[0].permute(1, 2, 0).to(device="cpu").numpy()
    source = np.asarray(image, dtype=np.float32)
    fine = source - _box_blur_rgb(source, 1)
    broad = source - _box_blur_rgb(source, 3)
    high_frequency = 0.65 * fine + 0.35 * broad
    # Limit edge overshoot before gain so this remains a small detail lift, not a halo filter.
    high_frequency = np.clip(high_frequency, -18.0, 18.0)
    return np.clip(source + float(strength) * high_frequency, 0.0, 255.0)


def _postprocess_restored_crop(
    reference: np.ndarray,
    restored: np.ndarray,
    strength: float,
    *,
    device: str,
    edge_strength: float = 0.0,
    edge_radius: int = 1,
    source_blend: float = 0.0,
) -> np.ndarray:
    """Apply color and detail stages with one host/device round trip on CUDA."""
    if not math.isfinite(float(source_blend)) or not 0.0 <= source_blend <= 1.0:
        raise ValueError("source_blend must be finite and between 0 and 1")
    if not str(device).startswith("cuda"):
        result = (
            _edge_preserving_detail(restored, edge_strength, radius=edge_radius)
            if edge_strength > 0.0
            else np.asarray(restored, dtype=np.float32)
        )
        result = _lock_smooth_color(reference, result)
        result = _enhance_multiscale_detail(result, strength)
        result = _lock_smooth_color(reference, result)
        return result * (1.0 - source_blend) + np.asarray(reference, dtype=np.float32) * source_blend

    import torch

    source = torch.from_numpy(np.ascontiguousarray(reference, dtype=np.float32))
    result = torch.from_numpy(np.ascontiguousarray(restored, dtype=np.float32))
    source = source.permute(2, 0, 1).unsqueeze(0).to(device=device)
    result = result.permute(2, 0, 1).unsqueeze(0).to(device=device)
    radius = max(1, min(12, min(source.shape[-2:]) // 16))
    if min(source.shape[-2:]) <= max(radius, 3):
        result_cpu = result[0].permute(1, 2, 0).to(device="cpu").numpy()
        return _postprocess_restored_crop(
            reference,
            result_cpu,
            strength,
            device="cpu",
            edge_strength=edge_strength,
            edge_radius=edge_radius,
            source_blend=source_blend,
        )

    def lock_color(current: object) -> object:
        source_low = _torch_box_blur_rgb_tensor(source, radius, torch)
        current_low = _torch_box_blur_rgb_tensor(current, radius, torch)
        current = current + (source_low - current_low)
        return current + source.mean(dim=(2, 3), keepdim=True) - current.mean(
            dim=(2, 3), keepdim=True
        )

    if edge_strength > 0.0:
        result = _edge_preserving_detail_tensor(result, edge_strength, edge_radius, torch)
    result = lock_color(result)
    if strength > 0.0:
        fine = result - _torch_box_blur_rgb_tensor(result, 1, torch)
        broad = result - _torch_box_blur_rgb_tensor(result, 3, torch)
        detail = (0.65 * fine + 0.35 * broad).clamp(-18.0, 18.0)
        result = (result + float(strength) * detail).clamp(0.0, 255.0)
    result = lock_color(result).clamp(0.0, 255.0)
    if source_blend > 0.0:
        result = result * (1.0 - source_blend) + source * source_blend
    return result[0].permute(1, 2, 0).to(device="cpu").numpy()


def _edge_preserving_detail_tensor(
    tensor: object,
    strength: float,
    radius: int,
    torch: object,
) -> object:
    import torch.nn.functional as functional

    if strength <= 0.0:
        return tensor
    detail = (tensor - _torch_box_blur_rgb_tensor(tensor, radius, torch)).clamp(-12.0, 12.0)
    candidate = tensor + float(strength) * detail
    padded = functional.pad(tensor, (radius, radius, radius, radius), mode="replicate")
    span = radius * 2 + 1
    high = functional.max_pool2d(padded, kernel_size=span, stride=1)
    low = -functional.max_pool2d(-padded, kernel_size=span, stride=1)
    return torch.maximum(low, torch.minimum(high, candidate)).clamp(0.0, 255.0)


def _edge_preserving_detail(
    image: np.ndarray,
    strength: float,
    *,
    device: str = "cpu",
    radius: int = 1,
) -> np.ndarray:
    """Lift restrained high frequencies while staying inside each 3x3 local envelope."""
    if radius < 1:
        raise ValueError("edge detail radius must be positive")
    source = np.asarray(image, dtype=np.float32)
    if strength <= 0.0:
        return source.copy()
    if str(device).startswith("cuda"):
        import torch

        tensor = torch.from_numpy(np.ascontiguousarray(source))
        tensor = tensor.permute(2, 0, 1).unsqueeze(0).to(device=device)
        result = _edge_preserving_detail_tensor(tensor, strength, radius, torch)
        return result[0].permute(1, 2, 0).to(device="cpu").numpy()

    detail = np.clip(source - _box_blur_rgb(source, radius), -12.0, 12.0)
    candidate = source + float(strength) * detail
    padded = np.pad(source, ((radius, radius), (radius, radius), (0, 0)), mode="edge")
    local_min = source.copy()
    local_max = source.copy()
    span = radius * 2 + 1
    for dy in range(span):
        for dx in range(span):
            neighbor = padded[dy : dy + source.shape[0], dx : dx + source.shape[1]]
            np.minimum(local_min, neighbor, out=local_min)
            np.maximum(local_max, neighbor, out=local_max)
    return np.clip(np.minimum(local_max, np.maximum(local_min, candidate)), 0.0, 255.0)


def _should_use_heavy_blur_multiscale(image: np.ndarray) -> bool:
    """Detect large crops whose interior has a severely collapsed Laplacian response."""
    rgb = _validate_rgb_u8(image)
    height, width = rgb.shape[:2]
    if max(height, width) < 256 or min(height, width) < 16:
        return False
    gray = (
        rgb[..., 0].astype(np.float32) * 0.299
        + rgb[..., 1].astype(np.float32) * 0.587
        + rgb[..., 2].astype(np.float32) * 0.114
    )
    margin_y = min((height - 4) // 2, max(2, int(round(height * 0.1))))
    margin_x = min((width - 4) // 2, max(2, int(round(width * 0.1))))
    interior = gray[margin_y : height - margin_y, margin_x : width - margin_x]
    if min(interior.shape) < 4:
        interior = gray
    laplacian = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    center_lap_y = slice(margin_y - 1, height - margin_y - 1)
    center_lap_x = slice(margin_x - 1, width - margin_x - 1)
    center_laplacian = laplacian[center_lap_y, center_lap_x]
    laplacian_rms = float(np.sqrt(np.mean(center_laplacian * center_laplacian)))
    dynamic_range = float(np.percentile(interior, 95) - np.percentile(interior, 5))
    if dynamic_range < 8.0:
        return False
    collapsed = laplacian_rms <= max(0.95, dynamic_range * 0.004)
    border_mask = np.ones(laplacian.shape, dtype=bool)
    border_mask[center_lap_y, center_lap_x] = False
    border_laplacian = laplacian[border_mask]
    border_rms = float(np.sqrt(np.mean(border_laplacian * border_laplacian)))
    context_collapse = laplacian_rms <= 8.0 and laplacian_rms < border_rms * 0.98
    return collapsed or context_collapse


def _directional_gradient_anisotropy(image: np.ndarray) -> float:
    """Return the larger-to-smaller horizontal/vertical grayscale gradient energy ratio."""
    rgb = _validate_rgb_u8(image)
    gray = (
        rgb[..., 0].astype(np.float32) * 0.299
        + rgb[..., 1].astype(np.float32) * 0.587
        + rgb[..., 2].astype(np.float32) * 0.114
    )
    horizontal = float(np.mean(np.diff(gray, axis=1) ** 2)) if gray.shape[1] > 1 else 0.0
    vertical = float(np.mean(np.diff(gray, axis=0) ** 2)) if gray.shape[0] > 1 else 0.0
    if max(horizontal, vertical) < 0.25:
        return 1.0
    return max(horizontal, vertical) / max(min(horizontal, vertical), 1e-6)


def _resize_rgb(image: np.ndarray, height: int, width: int, *, mode: str) -> np.ndarray:
    """Resize RGB pixels without depending on an optional image-processing package."""
    import torch
    import torch.nn.functional as functional

    source = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).unsqueeze(0)
    source = source.to(dtype=torch.float32)
    if mode == "area":
        resized = functional.interpolate(source, size=(height, width), mode="area")
    elif mode == "bilinear":
        resized = functional.interpolate(
            source, size=(height, width), mode="bilinear", align_corners=False
        )
    else:
        raise ValueError(f"unsupported RGB resize mode: {mode!r}")
    return (
        resized[0]
        .permute(1, 2, 0)
        .clamp(0.0, 255.0)
        .round()
        .to(torch.uint8)
        .numpy()
    )


def _axis_feather_weights(
    coordinates: np.ndarray,
    lo: int,
    hi: int,
    feather_px: int,
) -> np.ndarray:
    weights = np.ones(coordinates.shape, dtype=np.float32)
    if feather_px == 0:
        weights[(coordinates < lo) | (coordinates >= hi)] = 0.0
        return weights
    left = coordinates < lo
    if np.any(left):
        phase = np.clip((coordinates[left] - (lo - feather_px)) / float(feather_px), 0.0, 1.0)
        weights[left] = 0.5 - 0.5 * np.cos(np.pi * phase)
    right = coordinates >= hi
    if np.any(right):
        phase = np.clip(((hi + feather_px) - coordinates[right]) / float(feather_px), 0.0, 1.0)
        weights[right] = 0.5 - 0.5 * np.cos(np.pi * phase)
    return weights


def _composite_restored_crop(
    frame_rgb: np.ndarray,
    restored_crop_rgb: np.ndarray,
    crop_origin: tuple[int, int],
    box: tuple[int, int, int, int],
    feather_px: int,
    *,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Blend a context crop back and return its full-frame mask support."""
    frame = _validate_rgb_u8(frame_rgb, "frame_rgb")
    restored = _validate_rgb_u8(restored_crop_rgb, "restored_crop_rgb")
    x_origin, y_origin = crop_origin
    height, width = frame.shape[:2]
    if restored.shape[0] > height - y_origin or restored.shape[1] > width - x_origin:
        raise ValueError("restored crop extends beyond the source frame")
    x0, y0, x1, y1 = box
    if feather_px < 0 or x1 <= x0 or y1 <= y0:
        raise ValueError("box must be non-empty and feather_px must be non-negative")

    crop_height, crop_width = restored.shape[:2]
    crop_x = x_origin + np.arange(crop_width, dtype=np.int32)
    crop_y = y_origin + np.arange(crop_height, dtype=np.int32)
    x_weights = _axis_feather_weights(crop_x, x0, x1, feather_px)
    y_weights = _axis_feather_weights(crop_y, y0, y1, feather_px)
    crop_mask = y_weights[:, None] * x_weights[None, :]

    result = frame.copy()
    source_crop = result[y_origin : y_origin + crop_height, x_origin : x_origin + crop_width]
    active = crop_mask > 0.0
    if np.any(active):
        if str(device).startswith("cuda"):
            import torch

            source_tensor = torch.from_numpy(np.ascontiguousarray(source_crop)).to(
                device=device, dtype=torch.float32
            )
            restored_tensor = torch.from_numpy(np.ascontiguousarray(restored)).to(
                device=device, dtype=torch.float32
            )
            mask_tensor = torch.from_numpy(crop_mask).to(device=device).unsqueeze(-1)
            blended_tensor = (
                source_tensor * (1.0 - mask_tensor) + restored_tensor * mask_tensor
            ).clamp(0.0, 255.0)
            blended = blended_tensor.round().to(torch.uint8).to(device="cpu").numpy()
        else:
            blended = (
                source_crop.astype(np.float32) * (1.0 - crop_mask[..., None])
                + restored.astype(np.float32) * crop_mask[..., None]
            )
        source_crop[active] = np.rint(np.clip(blended[active], 0.0, 255.0)).astype(np.uint8)
    full_mask = np.zeros((height, width), dtype=np.float32)
    full_mask[y_origin : y_origin + crop_height, x_origin : x_origin + crop_width] = crop_mask
    return result, full_mask


def _motion_gated_temporal_blend(
    frame: np.ndarray,
    previous_source: np.ndarray,
    previous_output: np.ndarray,
    mask: np.ndarray,
    blend_alpha: float,
    *,
    device: str = "cpu",
) -> np.ndarray:
    """Blend a prior restored frame only where source motion stays below the gate."""
    if not str(device).startswith("cuda"):
        motion = np.mean(
            np.abs(frame.astype(np.float32) - previous_source.astype(np.float32)), axis=2
        )
        motion_gate = np.clip((32.0 - motion) / 32.0, 0.0, 1.0)
        alpha = mask * motion_gate * blend_alpha
        output = frame.copy()
        active = alpha > 0.0
        if np.any(active):
            blended = (
                output.astype(np.float32) * (1.0 - alpha[..., None])
                + previous_output.astype(np.float32) * alpha[..., None]
            )
            output[active] = np.rint(np.clip(blended[active], 0.0, 255.0)).astype(np.uint8)
        return output

    import torch

    frame_tensor = torch.from_numpy(np.ascontiguousarray(frame)).to(
        device=device, dtype=torch.float32
    )
    source_tensor = torch.from_numpy(np.ascontiguousarray(previous_source)).to(
        device=device, dtype=torch.float32
    )
    output_tensor = torch.from_numpy(np.ascontiguousarray(previous_output)).to(
        device=device, dtype=torch.float32
    )
    mask_tensor = torch.from_numpy(np.ascontiguousarray(mask, dtype=np.float32)).to(device=device)
    motion = torch.mean(torch.abs(frame_tensor - source_tensor), dim=2)
    motion_gate = ((32.0 - motion) / 32.0).clamp(0.0, 1.0)
    alpha = mask_tensor * motion_gate * float(blend_alpha)
    blended = frame_tensor * (1.0 - alpha.unsqueeze(-1)) + output_tensor * alpha.unsqueeze(-1)
    return blended.clamp(0.0, 255.0).round().to(torch.uint8).to(device="cpu").numpy()


def _default_weight_roots(weights_roots: Sequence[Path] | None = None) -> list[Path]:
    roots: list[Path] = []
    roots.extend(Path(root).expanduser() for root in (weights_roots or ()))
    roots.extend(
        Path(value.strip()).expanduser()
        for value in os.environ.get("NIRMAL_WEIGHTS_ROOTS", "").split(os.pathsep)
        if value.strip()
    )
    for name in ("KUKKIRI_WEIGHTS_ROOT", "NIRMAL_RESTORATION_MODEL_ROOT", "NIRMAL_MODELS_ROOT"):
        configured = os.environ.get(name, "").strip()
        if configured:
            roots.append(Path(configured).expanduser())
    try:
        from nirmal.model_paths import default_models_root

        roots.append(default_models_root())
    except (ImportError, OSError, TypeError, ValueError):
        pass
    try:
        from nirmal.api.model_hub import MANIFEST_NAME, LocalModelManifest

        data_dir = os.environ.get("NIRMAL_DATA_DIR", "").strip()
        app_data = os.environ.get("LOCALAPPDATA", "").strip()
        manifest_value = os.environ.get("NIRMAL_MODEL_HUB_MANIFEST", "").strip()
        manifest_path = (
            Path(manifest_value)
            if manifest_value
            else (Path(data_dir) / MANIFEST_NAME if data_dir else (Path(app_data) / "Nirmal" / "core" / MANIFEST_NAME if app_data else None))
        )
        if manifest_path is not None and manifest_path.is_dir():
            manifest_path = manifest_path / MANIFEST_NAME
        roots.extend(LocalModelManifest(manifest_path).adopted_roots())
    except (ImportError, OSError, TypeError, ValueError):
        pass
    core_root = Path(__file__).resolve().parents[2]
    roots.extend((core_root / "models", core_root.parent / "models"))
    unique: list[Path] = []
    for root in roots:
        normalized = root.resolve(strict=False)
        if normalized not in unique:
            unique.append(normalized)
    return unique


def _load_native_restormer(checkpoint: Path, device: object, torch: object) -> object:
    """Load the pinned Restormer state dict when the optional Spandrel plugin is absent."""
    nn = torch.nn
    functional = torch.nn.functional

    class LayerNorm(nn.Module):
        def __init__(self, channels: int) -> None:
            super().__init__()
            self.body = nn.LayerNorm(channels, eps=1e-5, elementwise_affine=True)

        def forward(self, value):
            value = value.permute(0, 2, 3, 1)
            return self.body(value).permute(0, 3, 1, 2).contiguous()

    class Attention(nn.Module):
        def __init__(self, channels: int, heads: int) -> None:
            super().__init__()
            self.num_heads = heads
            self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
            self.qkv = nn.Conv2d(channels, channels * 3, 1, bias=False)
            self.qkv_dwconv = nn.Conv2d(
                channels * 3, channels * 3, 3, padding=1, groups=channels * 3, bias=False
            )
            self.project_out = nn.Conv2d(channels, channels, 1, bias=False)

        def forward(self, value):
            batch, channels, height, width = value.shape
            q, k, v = self.qkv_dwconv(self.qkv(value)).chunk(3, dim=1)
            q = q.reshape(batch, self.num_heads, channels // self.num_heads, height * width)
            k = k.reshape(batch, self.num_heads, channels // self.num_heads, height * width)
            v = v.reshape(batch, self.num_heads, channels // self.num_heads, height * width)
            q = functional.normalize(q, dim=-1)
            k = functional.normalize(k, dim=-1)
            attention = (q @ k.transpose(-2, -1)) * self.temperature
            attention = attention.softmax(dim=-1)
            output = attention @ v
            output = output.reshape(batch, channels, height, width)
            return self.project_out(output)

    class FeedForward(nn.Module):
        def __init__(self, channels: int) -> None:
            super().__init__()
            hidden = int(channels * 2.66)
            self.project_in = nn.Conv2d(channels, hidden * 2, 1, bias=False)
            self.dwconv = nn.Conv2d(
                hidden * 2, hidden * 2, 3, padding=1, groups=hidden * 2, bias=False
            )
            self.project_out = nn.Conv2d(hidden, channels, 1, bias=False)

        def forward(self, value):
            first, gate = self.dwconv(self.project_in(value)).chunk(2, dim=1)
            return self.project_out(functional.gelu(first) * gate)

    class TransformerBlock(nn.Module):
        def __init__(self, channels: int, heads: int) -> None:
            super().__init__()
            self.norm1 = LayerNorm(channels)
            self.attn = Attention(channels, heads)
            self.norm2 = LayerNorm(channels)
            self.ffn = FeedForward(channels)

        def forward(self, value):
            value = value + self.attn(self.norm1(value))
            return value + self.ffn(self.norm2(value))

    class Downsample(nn.Module):
        def __init__(self, channels: int) -> None:
            super().__init__()
            self.body = nn.Sequential(
                nn.Conv2d(channels, channels // 2, 3, padding=1, bias=False),
                nn.PixelUnshuffle(2),
            )

        def forward(self, value):
            return self.body(value)

    class Upsample(nn.Module):
        def __init__(self, channels: int) -> None:
            super().__init__()
            self.body = nn.Sequential(
                nn.Conv2d(channels, channels * 2, 3, padding=1, bias=False),
                nn.PixelShuffle(2),
            )

        def forward(self, value):
            return self.body(value)

    class Restormer(nn.Module):
        def __init__(self, state: dict[str, object]) -> None:
            super().__init__()
            dim = int(state["patch_embed.proj.weight"].shape[0])

            def block_count(name: str) -> int:
                return 1 + max(
                    int(key.split(".")[1])
                    for key in state
                    if key.startswith(name + ".") and key.split(".")[1].isdigit()
                )

            def stage(name: str, channels: int) -> nn.Sequential:
                heads = int(state[f"{name}.0.attn.temperature"].shape[0])
                return nn.Sequential(
                    *(TransformerBlock(channels, heads) for _ in range(block_count(name)))
                )

            self.patch_embed = nn.Module()
            self.patch_embed.proj = nn.Conv2d(3, dim, 3, padding=1, bias=False)
            self.encoder_level1 = stage("encoder_level1", dim)
            self.down1_2 = Downsample(dim)
            self.encoder_level2 = stage("encoder_level2", dim * 2)
            self.down2_3 = Downsample(dim * 2)
            self.encoder_level3 = stage("encoder_level3", dim * 4)
            self.down3_4 = Downsample(dim * 4)
            self.latent = stage("latent", dim * 8)
            self.up4_3 = Upsample(dim * 8)
            self.reduce_chan_level3 = nn.Conv2d(dim * 8, dim * 4, 1, bias=False)
            self.decoder_level3 = stage("decoder_level3", dim * 4)
            self.up3_2 = Upsample(dim * 4)
            self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, 1, bias=False)
            self.decoder_level2 = stage("decoder_level2", dim * 2)
            self.up2_1 = Upsample(dim * 2)
            self.decoder_level1 = stage("decoder_level1", dim * 2)
            self.refinement = stage("refinement", dim * 2)
            self.output = nn.Conv2d(dim * 2, 3, 3, padding=1, bias=False)

        def forward(self, value):
            level1 = self.encoder_level1(self.patch_embed.proj(value))
            level2 = self.encoder_level2(self.down1_2(level1))
            level3 = self.encoder_level3(self.down2_3(level2))
            latent = self.latent(self.down3_4(level3))
            decoded3 = self.decoder_level3(
                self.reduce_chan_level3(torch.cat((self.up4_3(latent), level3), dim=1))
            )
            decoded2 = self.decoder_level2(
                self.reduce_chan_level2(torch.cat((self.up3_2(decoded3), level2), dim=1))
            )
            decoded1 = self.decoder_level1(torch.cat((self.up2_1(decoded2), level1), dim=1))
            return self.output(self.refinement(decoded1)) + value

    try:
        loaded = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except TypeError:
        loaded = torch.load(checkpoint, map_location="cpu")
    if not isinstance(loaded, dict):
        raise ValueError("Restormer checkpoint does not contain a state dictionary.")
    state = loaded.get("params_ema", loaded.get("params", loaded.get("state_dict", loaded)))
    if not isinstance(state, dict) or not state:
        raise ValueError("Restormer checkpoint state dictionary is empty or invalid.")
    if all(str(key).startswith("module.") for key in state):
        state = {str(key)[7:]: value for key, value in state.items()}
    model = Restormer(state)
    model.load_state_dict(state, strict=True)
    model.to(device=device, dtype=torch.float32)
    model.eval()
    return model


def _resolve_checkpoint(
    backend: BlurBackend,
    model_path: str | Path | None = None,
    *,
    weights_roots: Sequence[Path] | None = None,
) -> Path:
    if model_path is not None:
        path = Path(model_path).expanduser().resolve(strict=False)
        if path.is_file():
            return path
        raise FileNotFoundError(f"blur-restoration checkpoint does not exist: {path}")
    filenames = (
        ("single_image_defocus_deblurring.pth", "motion_deblurring.pth")
        if backend == "auto"
        else (("single_image_defocus_deblurring.pth",) if backend == "restormer_defocus" else ("motion_deblurring.pth",))
    )
    for root in _default_weight_roots(weights_roots):
        specialist_dirs = (root / "restoration" / "specialists", root / "specialists", root)
        for filename in filenames:
            for specialists in specialist_dirs:
                candidate = specialists / filename
                if candidate.is_file():
                    return candidate
    names = ", ".join(filenames)
    raise FileNotFoundError(f"no local blur-restoration checkpoint found ({names})")


class BlurRestorerClient:
    """Load and run a local Spandrel Restormer on localized RGB blur regions."""

    def __init__(
        self,
        config: BlurRestoreConfig = BlurRestoreConfig(),
        *,
        model_path: str | Path | None = None,
    ) -> None:
        import torch
        try:
            checkpoint = _resolve_checkpoint(
                config.backend, model_path, weights_roots=config.weights_roots
            )
        except FileNotFoundError:
            checkpoint = None
        self._torch = torch
        self.config = config
        self.model_path = checkpoint
        self.device = torch.device(config.device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device {self.device} was requested but CUDA is unavailable")
        self._descriptors: dict[BlurBackend, object] = {}
        self._checkpoints: dict[BlurBackend, Path] = {}
        self._fallback_mode = checkpoint is None
        if checkpoint is None:
            logger.warning(
                "No local Restormer checkpoint was found; entering CUDA tensor deconvolution fallback."
            )
        active_backend: BlurBackend = (
            config.backend
            if config.backend != "auto"
            else (
                "restormer_motion"
                if checkpoint is not None and "motion" in checkpoint.name.casefold()
                else "restormer_defocus"
            )
        )
        self._active_backend = active_backend
        self._descriptor = None
        self._closed = False
        self._autocast_fp16 = self.device.type == "cuda"
        if checkpoint is not None:
            import spandrel

            registry = spandrel.MAIN_REGISTRY.copy()
            self._native_restormer = False
            try:
                from spandrel_extra_arches import EXTRA_REGISTRY
            except ImportError:
                self._native_restormer = True
                logger.warning(
                    "spandrel_extra_arches is not installed; using the local Restormer checkpoint loader."
                )
            else:
                registry.add(*EXTRA_REGISTRY.architectures(), ignore_duplicates=True)
            self._registry = registry
            self._spandrel = spandrel
            descriptor = self._load_descriptor(checkpoint)
            self._descriptors[active_backend] = descriptor
            self._checkpoints[active_backend] = checkpoint
            self._descriptor = descriptor
        if config.backend == "auto" and checkpoint is not None:
            try:
                motion_checkpoint = _resolve_checkpoint(
                    "restormer_motion", weights_roots=config.weights_roots
                )
            except FileNotFoundError:
                motion_checkpoint = None
            if motion_checkpoint is not None and motion_checkpoint != checkpoint:
                self._descriptors["restormer_motion"] = self._load_descriptor(motion_checkpoint)
                self._checkpoints["restormer_motion"] = motion_checkpoint

    @property
    def active_backend(self) -> str:
        """Report the actual model path selected for the most recent crop."""
        if self._fallback_mode:
            return f"{self.device.type}_tensor_deconvolution:{self._active_backend}"
        return self._active_backend

    def _load_descriptor(self, checkpoint: Path) -> object:
        if getattr(self, "_native_restormer", False):
            model = _load_native_restormer(checkpoint, self.device, self._torch)
            return _NativeRestormerDescriptor(model)
        descriptor = self._spandrel.ModelLoader(
            device=self.device, registry=self._registry
        ).load_from_file(checkpoint)
        if getattr(descriptor, "input_channels", None) != 3 or getattr(
            descriptor, "output_channels", None
        ) != 3:
            raise ValueError("Restormer checkpoint must accept and return three-channel RGB images")
        if float(getattr(descriptor, "scale", 1.0)) != 1.0:
            raise ValueError("blur-restoration checkpoint must preserve input image scale")
        descriptor.model.to(device=self.device, dtype=self._torch.float32)
        descriptor.model.eval()
        return descriptor

    def _select_backend_for_crop(self, crop_rgb: np.ndarray) -> BlurBackend:
        if self.config.backend == "auto":
            anisotropy = _directional_gradient_anisotropy(crop_rgb)
            requested: BlurBackend = (
                "restormer_motion"
                if anisotropy >= 1.8 and (self._fallback_mode or "restormer_motion" in self._descriptors)
                else "restormer_defocus"
            )
        else:
            requested = self.config.backend
        if not self._fallback_mode and requested not in self._descriptors:
            requested = self._active_backend
        if requested != self._active_backend:
            self._active_backend = requested
            if not self._fallback_mode:
                self._descriptor = self._descriptors[requested]
                self.model_path = self._checkpoints[requested]
        return requested

    def _restore_cuda_deconvolution(self, image_rgb: np.ndarray, backend: BlurBackend) -> np.ndarray:
        """Run a real RGB [0,1] multi-scale Wiener/Richardson-Lucy pass on CUDA."""
        torch = self._torch
        functional = torch.nn.functional
        source = torch.from_numpy(np.array(image_rgb, copy=True, order="C"))
        source = source.permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=torch.float32).div_(255.0)
        height, width = (int(source.shape[-2]), int(source.shape[-1]))
        kernel_size = 9
        if backend == "restormer_motion":
            kernel = torch.zeros((kernel_size, kernel_size), device=self.device, dtype=torch.float32)
            kernel[kernel_size // 2, :] = 1.0 / kernel_size
        else:
            axis = torch.arange(kernel_size, device=self.device, dtype=torch.float32) - kernel_size // 2
            axis = torch.exp(-(axis * axis) / (2.0 * 1.35 * 1.35))
            kernel = axis[:, None] * axis[None, :]
            kernel /= kernel.sum()
        kernel = kernel.view(1, 1, kernel_size, kernel_size).expand(3, 1, -1, -1).contiguous()

        def blur(value: object) -> object:
            pad = kernel_size // 2
            mode = "reflect" if min(value.shape[-2:]) > pad else "replicate"
            return functional.conv2d(functional.pad(value, (pad, pad, pad, pad), mode=mode), kernel, groups=3)

        def deconvolve(value: object, iterations: int) -> object:
            estimate = value.clamp_min(1.0 / 255.0)
            flipped = kernel.flip((-1, -2))
            for _ in range(iterations):
                ratio = value / blur(estimate).clamp_min(1.0 / 255.0)
                pad = kernel_size // 2
                mode = "reflect" if min(ratio.shape[-2:]) > pad else "replicate"
                correction = functional.conv2d(
                    functional.pad(ratio, (pad, pad, pad, pad), mode=mode), flipped, groups=3
                )
                estimate = (estimate * correction).clamp(0.0, 1.0)
            return estimate

        with torch.inference_mode():
            if min(height, width) >= 32:
                half = functional.interpolate(source, scale_factor=0.5, mode="area")
                coarse = deconvolve(half, 2)
                coarse = functional.interpolate(coarse, size=(height, width), mode="bilinear", align_corners=False)
                full_rl = deconvolve(source, 2)
                multiscale = (0.25 * coarse + 0.75 * full_rl)
            else:
                multiscale = deconvolve(source, 3)
            # Regularized frequency-domain Wiener estimate complements the RL result.
            fy = torch.fft.fftfreq(height, device=self.device).view(1, 1, height, 1)
            fx = torch.fft.rfftfreq(width, device=self.device).view(1, 1, 1, -1)
            sigma_x, sigma_y = (1.8, 0.45) if backend == "restormer_motion" else (1.15, 1.15)
            transfer = torch.exp(-2.0 * (math.pi ** 2) * (sigma_y * sigma_y * fy.square() + sigma_x * sigma_x * fx.square()))
            spectrum = torch.fft.rfft2(source)
            wiener = torch.fft.irfft2(spectrum * transfer / (transfer.square() + 0.025), s=(height, width))
            low = blur(multiscale)
            detail = (multiscale - low).clamp(-0.15, 0.15)
            output = (0.72 * multiscale + 0.28 * wiener + 0.18 * detail).clamp(0.0, 1.0)
        return (
            output[0].permute(1, 2, 0).mul(255.0).round().to(device="cpu", dtype=torch.uint8).numpy().copy()
        )

    def _is_dtype_error(self, error: BaseException) -> bool:
        message = str(error).casefold()
        return any(
            marker in message
            for marker in (
                "dtype",
                "half",
                "float16",
                "autocast",
                "expected scalar type",
                "not implemented for",
            )
        )

    def _disable_autocast(self) -> None:
        self._autocast_fp16 = False
        self._descriptor.model.to(device=self.device, dtype=self._torch.float32)

    def _infer_tile(self, tile_rgb: np.ndarray) -> np.ndarray:
        return self._infer_tiles([tile_rgb])[0]

    def _predict_tile_batch(self, tiles_rgb: Sequence[np.ndarray]) -> tuple[object, bool]:
        if self._descriptor is None:
            raise RuntimeError("BlurRestorerClient is closed")
        if not tiles_rgb:
            raise ValueError("a Restormer inference batch cannot be empty")
        torch = self._torch
        expected_shape = tiles_rgb[0].shape
        if any(tile.shape != expected_shape for tile in tiles_rgb):
            raise ValueError("all tiles in a Restormer batch must have the same shape")
        batch = np.stack([np.ascontiguousarray(tile) for tile in tiles_rgb], axis=0)
        image = torch.from_numpy(batch).permute(0, 3, 1, 2)
        image = image.to(device=self.device, dtype=torch.float32).div_(255.0)
        if self.device.type == "cuda":
            image = image.contiguous(memory_format=torch.channels_last)
        autocast_used = self._autocast_fp16
        with torch.inference_mode():
            if self._autocast_fp16:
                try:
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        prediction = self._descriptor(image)
                except (NotImplementedError, RuntimeError, TypeError) as exc:
                    if not self._is_dtype_error(exc):
                        raise
                    self._disable_autocast()
                    autocast_used = False
                    prediction = self._descriptor(image)
            else:
                prediction = self._descriptor(image)
        if tuple(prediction.shape) != (len(tiles_rgb), 3, expected_shape[0], expected_shape[1]):
            raise ValueError(
                f"Restormer returned batch shape {tuple(prediction.shape)}; "
                f"expected {(len(tiles_rgb), 3, expected_shape[0], expected_shape[1])}"
            )
        return prediction.detach(), autocast_used

    def _infer_tiles(self, tiles_rgb: Sequence[np.ndarray]) -> list[np.ndarray]:
        if not tiles_rgb:
            return []
        torch = self._torch
        expected_shape = tiles_rgb[0].shape
        prediction, autocast_used = self._predict_tile_batch(tiles_rgb)
        # The required GPU-to-CPU copy already synchronizes the stream. Validate
        # on the host after that copy rather than issuing one or two extra .item()
        # synchronization points for every tile batch.
        host_prediction = prediction.detach().to(device="cpu", dtype=torch.float32).permute(0, 2, 3, 1).numpy()
        if not np.isfinite(host_prediction).all() and autocast_used and self._autocast_fp16:
            self._disable_autocast()
            prediction, _ = self._predict_tile_batch(tiles_rgb)
            host_prediction = prediction.detach().to(device="cpu", dtype=torch.float32).permute(0, 2, 3, 1).numpy()
        if not np.isfinite(host_prediction).all():
            raise ValueError("Restormer returned non-finite output")
        result = np.rint(np.clip(host_prediction, 0.0, 1.0) * 255.0).astype(np.uint8)
        if result.shape != (len(tiles_rgb), *expected_shape):
            raise ValueError(
                f"Restormer returned batch shape {result.shape}; "
                f"expected {(len(tiles_rgb), *expected_shape)}"
            )
        return [np.ascontiguousarray(tile) for tile in result]

    def _infer_tiled(self, padded_rgb: np.ndarray) -> np.ndarray:
        height, width = padded_rgb.shape[:2]
        tile_height = min(self.config.tile_size, height)
        tile_width = min(self.config.tile_size, width)
        y_starts = _tile_starts(height, tile_height, min(self.config.tile_overlap, tile_height - 1))
        x_starts = _tile_starts(width, tile_width, min(self.config.tile_overlap, tile_width - 1))
        tiles: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = []
        for yi, top in enumerate(y_starts):
            y_weights = _cosine_axis_weights(top, tile_height, y_starts, yi)
            for xi, left in enumerate(x_starts):
                x_weights = _cosine_axis_weights(left, tile_width, x_starts, xi)
                tile = padded_rgb[top : top + tile_height, left : left + tile_width]
                tiles.append((top, left, y_weights, x_weights, tile))

        if self.device.type == "cuda":
            return self._infer_tiled_cuda(tiles, height, width)

        accumulation = np.zeros((height, width, 3), dtype=np.float32)
        weight_sum = np.zeros((height, width), dtype=np.float32)
        for tile in tiles:
            top, left, y_weights, x_weights, source = tile
            prediction = self._infer_tiles([source])[0]
            _accumulate_weighted_tile(
                accumulation,
                weight_sum,
                prediction,
                top,
                left,
                y_weights,
                x_weights,
            )
        if np.any(weight_sum <= 0.0):
            raise RuntimeError("cosine tile blending left uncovered pixels")
        return np.rint(np.clip(accumulation / weight_sum[..., None], 0.0, 255.0)).astype(np.uint8)

    def _infer_tiled_cuda(
        self,
        tiles: Sequence[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]],
        height: int,
        width: int,
    ) -> np.ndarray:
        """Blend FP32 tile predictions on CUDA and copy the final uint8 image once."""
        torch = self._torch
        canvas = torch.zeros((1, 3, height, width), device=self.device, dtype=torch.float32)
        weight_sum = torch.zeros((1, 1, height, width), device=self.device, dtype=torch.float32)
        valid = torch.ones((), device=self.device, dtype=torch.bool)
        used_autocast = False
        batch_size = self.config.tile_batch_size
        for start in range(0, len(tiles), batch_size):
            tile_batch = tiles[start : start + batch_size]
            predictions, autocast_used = self._predict_tile_batch([tile[4] for tile in tile_batch])
            used_autocast = used_autocast or autocast_used
            valid = valid & torch.isfinite(predictions).all()
            predictions = predictions.to(dtype=torch.float32)
            for prediction, (top, left, y_weights, x_weights, _source) in zip(predictions, tile_batch):
                tile_height, tile_width = prediction.shape[-2:]
                y_weight = torch.as_tensor(y_weights, device=self.device, dtype=torch.float32)
                x_weight = torch.as_tensor(x_weights, device=self.device, dtype=torch.float32)
                weights = (y_weight[:, None] * x_weight[None, :]).view(1, 1, tile_height, tile_width)
                region = (..., slice(top, top + tile_height), slice(left, left + tile_width))
                canvas[region] += prediction.unsqueeze(0) * weights
                weight_sum[region] += weights

        blended = canvas / weight_sum.clamp_min(1.0e-12)
        quantized = (
            blended.mul(255.0)
            .round()
            .clamp(0.0, 255.0)
            .to(torch.uint8)
            .permute(0, 2, 3, 1)
            .contiguous()
        )
        # Transfer validity beside the image so finite-output validation adds no
        # per-batch GPU-to-CPU synchronization or extra device-to-host copy.
        packed = torch.cat((quantized.reshape(-1), valid.to(torch.uint8).reshape(1)))
        host = packed.to(device="cpu").numpy()
        if host[-1] == 0:
            if used_autocast and self._autocast_fp16:
                self._disable_autocast()
                return self._infer_tiled_cuda(tiles, height, width)
            raise ValueError("Restormer returned non-finite output")
        return np.ascontiguousarray(host[:-1].reshape(height, width, 3))

    def restore_blur_crop(self, crop_rgb: np.ndarray) -> np.ndarray:
        """Restore a context crop and preserve its low-frequency color balance."""
        if getattr(self, "_closed", False):
            raise RuntimeError("BlurRestorerClient is closed")
        original = _validate_rgb_u8(crop_rgb, "crop_rgb")
        selected_backend = self._select_backend_for_crop(original)
        if self._fallback_mode:
            return self._restore_cuda_deconvolution(original, selected_backend)
        use_multiscale = self.config.heavy_blur_multiscale and _should_use_heavy_blur_multiscale(
            original
        )
        if use_multiscale:
            height, width = original.shape[:2]
            small_height = max(8, int(round(height * 0.5 / 8.0)) * 8)
            small_width = max(8, int(round(width * 0.5 / 8.0)) * 8)
            small = _resize_rgb(
                original,
                small_height,
                small_width,
                mode="area",
            )
            current, original_hw = _pad_to_multiple_of_8(small)
        else:
            current, original_hw = _pad_to_multiple_of_8(original)
        for _ in range(self.config.passes):
            current = self._infer_tiled(current)
        restored = _unpad_from_multiple_of_8(current, original_hw)
        if use_multiscale:
            restored = _resize_rgb(
                restored,
                original.shape[0],
                original.shape[1],
                mode="bilinear",
            )
        restored = restored.astype(np.float32)
        reference = original.astype(np.float32)
        restored = _postprocess_restored_crop(
            reference,
            restored,
            self.config.detail_enhance_strength if not use_multiscale else 0.0,
            device=str(self.device),
        edge_strength=min(1.0, self.config.detail_enhance_strength * 2.0)
        if use_multiscale
        else 0.0,
        edge_radius=2,
        source_blend=0.05 if use_multiscale else 0.0,
        )
        return np.rint(np.clip(restored, 0.0, 255.0)).astype(np.uint8)

    def restore_blur_sequence(
        self,
        frames_rgb: Sequence[np.ndarray],
        boxes: Sequence[tuple[int, int, int, int]],
    ) -> list[np.ndarray]:
        """Restore per-frame half-open boxes with motion-gated temporal blending."""
        if len(frames_rgb) != len(boxes):
            raise ValueError("frames_rgb and boxes must have the same length")
        if not frames_rgb:
            return []
        frames = [_validate_rgb_u8(frame, f"frames_rgb[{index}]") for index, frame in enumerate(frames_rgb)]
        frame_shape = frames[0].shape
        if any(frame.shape != frame_shape for frame in frames):
            raise ValueError("all sequence frames must have the same RGB dimensions")

        outputs: list[np.ndarray] = []
        previous_source: np.ndarray | None = None
        previous_output: np.ndarray | None = None
        frame_height, frame_width = frame_shape[:2]
        for frame, raw_box in zip(frames, boxes):
            if len(raw_box) != 4:
                raise ValueError("each blur box must contain x0, y0, x1, y1")
            x0, y0, x1, y1 = (int(value) for value in raw_box)
            x0 = min(frame_width, max(0, x0))
            x1 = min(frame_width, max(0, x1))
            y0 = min(frame_height, max(0, y0))
            y1 = min(frame_height, max(0, y1))
            output = frame.copy()
            mask = np.zeros((frame_height, frame_width), dtype=np.float32)
            if x1 > x0 and y1 > y0:
                margin = self.config.context_margin_px
                crop_x0 = max(0, x0 - margin)
                crop_y0 = max(0, y0 - margin)
                crop_x1 = min(frame_width, x1 + margin)
                crop_y1 = min(frame_height, y1 + margin)
                crop = frame[crop_y0:crop_y1, crop_x0:crop_x1]
                restored_crop = self.restore_blur_crop(crop)
                output, mask = _composite_restored_crop(
                    frame,
                    restored_crop,
                    (crop_x0, crop_y0),
                    (x0, y0, x1, y1),
                    self.config.feather_px,
                    device=str(self.device),
                )

            if (
                previous_source is not None
                and previous_output is not None
                and self.config.temporal_blend_alpha > 0.0
                and np.any(mask > 0.0)
            ):
                output = _motion_gated_temporal_blend(
                    output,
                    previous_source,
                    previous_output,
                    mask,
                    self.config.temporal_blend_alpha,
                    device=str(self.device),
                )

            outputs.append(output)
            previous_source = frame
            previous_output = output
        return outputs

    def __enter__(self) -> BlurRestorerClient:
        if getattr(self, "_closed", False) or (
            not getattr(self, "_fallback_mode", False)
            and getattr(self, "_descriptor", None) is None
        ):
            raise RuntimeError("BlurRestorerClient is closed")
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

    def close(self) -> None:
        """Drop model references and release cached CUDA allocations."""
        if getattr(self, "_closed", False):
            return
        self._closed = True
        self._descriptor = None
        self._descriptors.clear()
        self._checkpoints.clear()
        gc.collect()
        torch = getattr(self, "_torch", None)
        if (
            torch is not None
            and getattr(self, "device", None) is not None
            and self.device.type == "cuda"
        ):
            cuda = getattr(torch, "cuda", None)
            if cuda is not None and cuda.is_available():
                cuda.empty_cache()
                ipc_collect = getattr(cuda, "ipc_collect", None)
                if callable(ipc_collect):
                    ipc_collect()


__all__ = ["BlurRestoreConfig", "BlurRestorerClient"]
