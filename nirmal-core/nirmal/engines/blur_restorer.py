"""Localized Restormer deblurring with feathered, color-locked compositing."""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np


BlurBackend = Literal["auto", "restormer_defocus", "restormer_motion"]


@dataclass(frozen=True, slots=True)
class BlurRestoreConfig:
    """Runtime settings for restoring localized soft or motion blur."""

    backend: BlurBackend = "auto"
    passes: int = 2
    detail_enhance_strength: float = 0.35
    tile_size: int = 384
    tile_overlap: int = 32
    context_margin_px: int = 32
    feather_px: int = 24
    temporal_blend_alpha: float = 0.25
    device: str = "cuda"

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


def _box_blur_rgb(image: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return np.asarray(image, dtype=np.float32).copy()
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


def _lock_smooth_color(reference: np.ndarray, restored: np.ndarray) -> np.ndarray:
    """Match broad local color and exact per-channel mean without flattening detail."""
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


def _enhance_multiscale_detail(image: np.ndarray, strength: float) -> np.ndarray:
    if strength <= 0.0:
        return np.asarray(image, dtype=np.float32).copy()
    source = np.asarray(image, dtype=np.float32)
    fine = source - _box_blur_rgb(source, 1)
    broad = source - _box_blur_rgb(source, 3)
    high_frequency = 0.65 * fine + 0.35 * broad
    # Limit edge overshoot before gain so this remains a small detail lift, not a halo filter.
    high_frequency = np.clip(high_frequency, -18.0, 18.0)
    return np.clip(source + float(strength) * high_frequency, 0.0, 255.0)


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
        blended = (
            source_crop.astype(np.float32) * (1.0 - crop_mask[..., None])
            + restored.astype(np.float32) * crop_mask[..., None]
        )
        source_crop[active] = np.rint(np.clip(blended[active], 0.0, 255.0)).astype(np.uint8)
    full_mask = np.zeros((height, width), dtype=np.float32)
    full_mask[y_origin : y_origin + crop_height, x_origin : x_origin + crop_width] = crop_mask
    return result, full_mask


def _default_weight_roots() -> list[Path]:
    roots: list[Path] = []
    configured = os.environ.get("NIRMAL_MODELS_ROOT")
    if configured:
        base = Path(configured).expanduser()
        roots.extend((base, base / "models"))
    core_root = Path(__file__).resolve().parents[2]
    roots.extend((core_root / "models", core_root.parent / "models"))
    roots.append(Path("F:/Nirmal/nirmal-core/models"))
    unique: list[Path] = []
    for root in roots:
        normalized = root.resolve(strict=False)
        if normalized not in unique:
            unique.append(normalized)
    return unique


def _resolve_checkpoint(backend: BlurBackend, model_path: str | Path | None = None) -> Path:
    if model_path is not None:
        path = Path(model_path).expanduser().resolve(strict=False)
        if not path.is_file():
            raise FileNotFoundError(f"blur-restoration checkpoint does not exist: {path}")
        return path
    filenames = (
        ("single_image_defocus_deblurring.pth", "motion_deblurring.pth")
        if backend == "auto"
        else (("single_image_defocus_deblurring.pth",) if backend == "restormer_defocus" else ("motion_deblurring.pth",))
    )
    for root in _default_weight_roots():
        specialists = root / "restoration" / "specialists"
        for filename in filenames:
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
        import spandrel
        from spandrel_extra_arches import EXTRA_REGISTRY

        checkpoint = _resolve_checkpoint(config.backend, model_path)
        registry = spandrel.MAIN_REGISTRY.copy()
        registry.add(*EXTRA_REGISTRY.architectures(), ignore_duplicates=True)
        self._torch = torch
        self.config = config
        self.model_path = checkpoint
        self.device = torch.device(config.device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device {self.device} was requested but CUDA is unavailable")
        descriptor = spandrel.ModelLoader(device=self.device, registry=registry).load_from_file(checkpoint)
        if getattr(descriptor, "input_channels", None) != 3 or getattr(descriptor, "output_channels", None) != 3:
            raise ValueError("Restormer checkpoint must accept and return three-channel RGB images")
        if float(getattr(descriptor, "scale", 1.0)) != 1.0:
            raise ValueError("blur-restoration checkpoint must preserve input image scale")
        descriptor.model.to(device=self.device, dtype=torch.float32)
        descriptor.model.eval()
        self._descriptor = descriptor
        self._autocast_fp16 = self.device.type == "cuda"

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
        if self._descriptor is None:
            raise RuntimeError("BlurRestorerClient is closed")
        torch = self._torch
        image = torch.from_numpy(np.ascontiguousarray(tile_rgb)).permute(2, 0, 1).unsqueeze(0)
        image = image.to(device=self.device, dtype=torch.float32).div_(255.0)
        with torch.inference_mode():
            if self._autocast_fp16:
                try:
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        prediction = self._descriptor(image)
                except (NotImplementedError, RuntimeError, TypeError) as exc:
                    if not self._is_dtype_error(exc):
                        raise
                    self._disable_autocast()
                    prediction = self._descriptor(image)
                if not bool(torch.isfinite(prediction).all().item()):
                    self._disable_autocast()
                    prediction = self._descriptor(image)
            else:
                prediction = self._descriptor(image)
        if not bool(torch.isfinite(prediction).all().item()):
            raise ValueError("Restormer returned non-finite output")
        result = (
            prediction[0]
            .detach()
            .to(device="cpu", dtype=torch.float32)
            .clamp(0.0, 1.0)
            .mul(255.0)
            .round()
            .to(torch.uint8)
            .permute(1, 2, 0)
            .numpy()
        )
        if result.shape != tile_rgb.shape:
            raise ValueError(f"Restormer returned shape {result.shape}; expected {tile_rgb.shape}")
        return result

    def _infer_tiled(self, padded_rgb: np.ndarray) -> np.ndarray:
        height, width = padded_rgb.shape[:2]
        tile_height = min(self.config.tile_size, height)
        tile_width = min(self.config.tile_size, width)
        y_starts = _tile_starts(height, tile_height, min(self.config.tile_overlap, tile_height - 1))
        x_starts = _tile_starts(width, tile_width, min(self.config.tile_overlap, tile_width - 1))
        accumulation = np.zeros((height, width, 3), dtype=np.float32)
        weight_sum = np.zeros((height, width), dtype=np.float32)
        for yi, top in enumerate(y_starts):
            y_weights = _cosine_axis_weights(top, tile_height, y_starts, yi)
            for xi, left in enumerate(x_starts):
                x_weights = _cosine_axis_weights(left, tile_width, x_starts, xi)
                tile = padded_rgb[top : top + tile_height, left : left + tile_width]
                prediction = self._infer_tile(tile)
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

    def restore_blur_crop(self, crop_rgb: np.ndarray) -> np.ndarray:
        """Restore a context crop and preserve its low-frequency color balance."""
        original = _validate_rgb_u8(crop_rgb, "crop_rgb")
        current, original_hw = _pad_to_multiple_of_8(original)
        for _ in range(self.config.passes):
            current = self._infer_tiled(current)
        restored = _unpad_from_multiple_of_8(current, original_hw).astype(np.float32)
        reference = original.astype(np.float32)
        restored = _lock_smooth_color(reference, restored)
        restored = _enhance_multiscale_detail(restored, self.config.detail_enhance_strength)
        restored = _lock_smooth_color(reference, restored)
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
                )

            if (
                previous_source is not None
                and previous_output is not None
                and self.config.temporal_blend_alpha > 0.0
                and np.any(mask > 0.0)
            ):
                motion = np.mean(
                    np.abs(frame.astype(np.float32) - previous_source.astype(np.float32)), axis=2
                )
                motion_gate = np.clip((32.0 - motion) / 32.0, 0.0, 1.0)
                alpha = mask * motion_gate * self.config.temporal_blend_alpha
                active = alpha > 0.0
                if np.any(active):
                    blended = (
                        output.astype(np.float32) * (1.0 - alpha[..., None])
                        + previous_output.astype(np.float32) * alpha[..., None]
                    )
                    output[active] = np.rint(np.clip(blended[active], 0.0, 255.0)).astype(np.uint8)

            outputs.append(output)
            previous_source = frame
            previous_output = output
        return outputs

    def __enter__(self) -> BlurRestorerClient:
        if getattr(self, "_descriptor", None) is None:
            raise RuntimeError("BlurRestorerClient is closed")
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

    def close(self) -> None:
        """Drop model references and release cached CUDA allocations."""
        if getattr(self, "_descriptor", None) is None:
            return
        self._descriptor = None
        if getattr(self, "device", None) is not None and self.device.type == "cuda":
            self._torch.cuda.empty_cache()


__all__ = ["BlurRestoreConfig", "BlurRestorerClient"]
