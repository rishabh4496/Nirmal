"""Prior-Demosaic Rescue engine modes for re-restoring previously blurred/demosaiced ROIs.

Supports three deterministic, ROI-scoped rescue modes:

1. ``guided_reanchor_ltx``:
   Applies a trajectory-locked synthetic block grid strictly inside the tracked
   blurred ROI mask before LTX synthesis at elevated strength (default 1.15).
   Pixels outside the ROI mask are preserved bit-for-bit.

2. ``direct_diffusion_refine``:
   Runs a Windows-safe pure-PyTorch diffusion engine (``seedvr2-3b``) or
   quantized ``ltx-2.5-ic-loras`` adapter directly over the tracked ROI crop
   stack and composites back with a feathered mask.

3. ``max_photorealism_two_stage``:
   Runs Guided Re-Anchor LTX (Stage A), then micro-texture polish via Spandrel,
   SeedVR2, or FlashVSR+ (Stage B), followed by source luminance and film-grain
   matching strictly inside the ROI mask (Stage C).

Import-time behavior: pure Python standard library + lightweight contract types;
``numpy`` is imported lazily inside pixel-processing functions.
"""

from __future__ import annotations

import hashlib
import math
import threading
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Protocol

from nirmal.core.errors import NirmalError, PrerequisiteUnavailableError

__all__ = [
    "DEFAULT_GUIDED_REANCHOR_STRENGTH",
    "DEFAULT_REANCHOR_BLOCK_SIZE",
    "GuidedReanchorResult",
    "PriorDemosaicRescueConfig",
    "PriorDemosaicRescueError",
    "PriorDemosaicRescueMode",
    "PriorDemosaicRescueResult",
    "PriorDemosaicRescueUnavailableError",
    "apply_guided_reanchor_grid",
    "match_source_luminance_and_grain",
    "normalize_rescue_mode",
    "run_direct_diffusion_refine",
    "run_max_photorealism_two_stage",
    "run_prior_demosaic_rescue",
]

DEFAULT_GUIDED_REANCHOR_STRENGTH = 1.15
DEFAULT_REANCHOR_BLOCK_SIZE = 12


class PriorDemosaicRescueMode(str, Enum):
    """Canonical Prior-Demosaic Rescue modes."""

    GUIDED_REANCHOR_LTX = "guided_reanchor_ltx"
    DIRECT_DIFFUSION_REFINE = "direct_diffusion_refine"
    MAX_PHOTOREALISM_TWO_STAGE = "max_photorealism_two_stage"


_MODE_ALIASES: dict[str, PriorDemosaicRescueMode] = {
    "guided_reanchor_ltx": PriorDemosaicRescueMode.GUIDED_REANCHOR_LTX,
    "auto_guided": PriorDemosaicRescueMode.GUIDED_REANCHOR_LTX,
    "direct_diffusion_refine": PriorDemosaicRescueMode.DIRECT_DIFFUSION_REFINE,
    "direct_diffusion": PriorDemosaicRescueMode.DIRECT_DIFFUSION_REFINE,
    "max_photorealism_two_stage": PriorDemosaicRescueMode.MAX_PHOTOREALISM_TWO_STAGE,
    "two_stage": PriorDemosaicRescueMode.MAX_PHOTOREALISM_TWO_STAGE,
}


class PriorDemosaicRescueError(NirmalError):
    """Raised when Prior-Demosaic Rescue inputs or outputs violate contracts."""

    code = "rescue_contract_error"


class PriorDemosaicRescueUnavailableError(PrerequisiteUnavailableError):
    """Raised when a required rescue engine runtime or weights are unavailable."""

    code = "rescue_engine_unavailable"


class _RescueEngineProtocol(Protocol):
    model_id: str

    def check_availability(self, *, adapter_path: str | Path | None = None) -> Any: ...

    def restore(self, request: Any) -> Any: ...


@dataclass(frozen=True, slots=True)
class PriorDemosaicRescueConfig:
    """Configuration for Prior-Demosaic Rescue execution."""

    mode: PriorDemosaicRescueMode = PriorDemosaicRescueMode.GUIDED_REANCHOR_LTX
    guided_reanchor_strength: float | None = None
    block_size: int = DEFAULT_REANCHOR_BLOCK_SIZE
    feather_px: int = 8
    luminance_match_weight: float = 0.65
    grain_match_weight: float = 0.50
    grain_seed: int = 1337
    adapter_path: str | Path | None = None

    def __post_init__(self) -> None:
        if self.guided_reanchor_strength is not None and (
            isinstance(self.guided_reanchor_strength, bool)
            or not isinstance(self.guided_reanchor_strength, (int, float))
            or not math.isfinite(float(self.guided_reanchor_strength))
            or not 0.50 <= float(self.guided_reanchor_strength) <= 1.40
        ):
            raise ValueError("guided_reanchor_strength must be a finite number in [0.50, 1.40]")
        if isinstance(self.block_size, bool) or not isinstance(self.block_size, int) or self.block_size < 2:
            raise ValueError("block_size must be an integer >= 2")
        if isinstance(self.feather_px, bool) or not isinstance(self.feather_px, int) or self.feather_px < 0:
            raise ValueError("feather_px must be a non-negative integer")
        if not 0.0 <= float(self.luminance_match_weight) <= 1.0:
            raise ValueError("luminance_match_weight must be in [0.0, 1.0]")
        if not 0.0 <= float(self.grain_match_weight) <= 1.0:
            raise ValueError("grain_match_weight must be in [0.0, 1.0]")


@dataclass(frozen=True, slots=True)
class GuidedReanchorResult:
    """Output of applying a trajectory-locked synthetic block grid strictly inside ROI masks."""

    anchored_crops: Any  # uint8 (N, H, W, 3)
    effective_strength: float
    block_size: int
    phase_offsets: tuple[tuple[int, int], ...]
    masked_pixel_counts: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class PriorDemosaicRescueResult:
    """Unified output across all Prior-Demosaic Rescue modes."""

    mode: PriorDemosaicRescueMode
    crops: Any  # uint8 (N, H, W, 3)
    strength_used: float
    engine_id: str
    polisher_engine_id: str | None = None
    request_ids: tuple[str, ...] = ()
    sha256s: tuple[str, ...] = ()
    diagnostics: dict[str, Any] = field(default_factory=dict)


def normalize_rescue_mode(mode: str | PriorDemosaicRescueMode | Any) -> PriorDemosaicRescueMode:
    """Normalize canonical or API v1/v2 rescue mode enums/strings."""
    if isinstance(mode, PriorDemosaicRescueMode):
        return mode
    raw = getattr(mode, "value", mode)
    if isinstance(raw, str):
        mapped = _MODE_ALIASES.get(raw.strip().lower())
        if mapped is not None:
            return mapped
    raise PriorDemosaicRescueError(f"Unsupported prior-demosaic rescue mode: {mode!r}")


def _require_numpy() -> Any:
    try:
        import numpy as np
    except ImportError as exc:
        raise PriorDemosaicRescueUnavailableError(
            "numpy is required for Prior-Demosaic Rescue pixel operations"
        ) from exc
    return np


def _validate_crop_stack(np: Any, crops: Any, *, label: str = "crops") -> Any:
    arr = np.asarray(crops)
    if arr.ndim != 4 or arr.shape[3] != 3 or arr.dtype != np.uint8:
        raise PriorDemosaicRescueError(
            f"{label} must be a uint8 array of shape (N, H, W, 3), got shape={arr.shape}, dtype={arr.dtype}"
        )
    if arr.shape[0] <= 0 or arr.shape[1] <= 0 or arr.shape[2] <= 0:
        raise PriorDemosaicRescueError(f"{label} dimensions must be positive, got {arr.shape}")
    return arr


def _validate_roi_masks(np: Any, roi_masks: Any, expected_nhw: tuple[int, int, int]) -> Any:
    masks = np.asarray(roi_masks)
    if masks.ndim == 4 and masks.shape[3] == 1:
        masks = masks[..., 0]
    if masks.ndim != 3 or tuple(int(d) for d in masks.shape) != expected_nhw:
        raise PriorDemosaicRescueError(
            f"roi_masks must have shape {expected_nhw} (or with trailing channel 1), got {masks.shape}"
        )
    mask_f = masks.astype(np.float32, copy=False)
    if not bool(np.all(np.isfinite(mask_f))):
        raise PriorDemosaicRescueError("roi_masks contains non-finite values")
    return np.clip(mask_f, 0.0, 1.0)


def apply_guided_reanchor_grid(
    crops: Any,
    roi_masks: Any,
    *,
    block_size: int = DEFAULT_REANCHOR_BLOCK_SIZE,
    strength: float = DEFAULT_GUIDED_REANCHOR_STRENGTH,
) -> GuidedReanchorResult:
    """Apply a trajectory-locked synthetic block grid strictly inside tracked ROI masks.

    The grid origin tracks the frame-to-frame ROI centroid displacement relative
    to frame 0 so synthetic mosaic blocks move rigidly with the target rather
    than sliding across it. Pixels with ``mask <= 0.5`` are never modified.
    """
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 2:
        raise PriorDemosaicRescueError("block_size must be an integer >= 2")
    if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not 0.50 <= float(strength) <= 1.40:
        raise PriorDemosaicRescueError("strength must be a finite number in [0.50, 1.40]")

    np = _require_numpy()
    stack = _validate_crop_stack(np, crops)
    n, h, w, _ = stack.shape
    masks = _validate_roi_masks(np, roi_masks, (n, h, w))

    out = stack.copy()
    anchor_cx: float | None = None
    anchor_cy: float | None = None
    phase_offsets: list[tuple[int, int]] = []
    masked_counts: list[int] = []

    for t in range(n):
        binary = masks[t] > 0.5
        ys, xs = np.nonzero(binary)
        count = int(ys.size)
        masked_counts.append(count)
        if count == 0:
            phase_offsets.append((0, 0))
            continue

        cx = float(xs.mean())
        cy = float(ys.mean())
        if anchor_cx is None or anchor_cy is None:
            anchor_cx, anchor_cy = cx, cy
            dx, dy = 0, 0
        else:
            dx = int(round(cx - anchor_cx))
            dy = int(round(cy - anchor_cy))
        phase_offsets.append((dx, dy))

        # Align block grid origin to trajectory displacement (dx, dy) mod block_size.
        ox = dx % block_size
        oy = dy % block_size
        y_start = (int(ys.min()) - oy) // block_size * block_size + oy
        x_start = (int(xs.min()) - ox) // block_size * block_size + ox
        y_max = int(ys.max()) + 1
        x_max = int(xs.max()) + 1

        frame_src = stack[t]
        frame_dst = out[t]
        for y0 in range(y_start, y_max, block_size):
            cy0 = max(0, y0)
            cy1 = min(h, y0 + block_size)
            if cy1 <= cy0:
                continue
            for x0 in range(x_start, x_max, block_size):
                cx0 = max(0, x0)
                cx1 = min(w, x0 + block_size)
                if cx1 <= cx0:
                    continue
                cell_mask = binary[cy0:cy1, cx0:cx1]
                if not np.any(cell_mask):
                    continue
                cell_pixels = frame_src[cy0:cy1, cx0:cx1][cell_mask]
                mean_rgb = np.rint(cell_pixels.mean(axis=0)).clip(0.0, 255.0).astype(np.uint8)
                patch_dst = frame_dst[cy0:cy1, cx0:cx1]
                patch_dst[cell_mask] = mean_rgb

    return GuidedReanchorResult(
        anchored_crops=np.ascontiguousarray(out, dtype=np.uint8),
        effective_strength=float(strength),
        block_size=block_size,
        phase_offsets=tuple(phase_offsets),
        masked_pixel_counts=tuple(masked_counts),
    )


def _resize_stack_to_hw(np: Any, stack: Any, target_h: int, target_w: int) -> Any:
    """Deterministic pure-NumPy area/bilinear resampling to match ``(N, target_h, target_w, 3)``."""
    n, src_h, src_w, c = stack.shape
    if src_h == target_h and src_w == target_w:
        return stack
    # Exact box average for integer upscaling factors (e.g. 4x Spandrel polisher).
    if src_h % target_h == 0 and src_w % target_w == 0:
        fy = src_h // target_h
        fx = src_w // target_w
        reshaped = stack.reshape(n, target_h, fy, target_w, fx, c).astype(np.float32)
        down = reshaped.mean(axis=(2, 4))
        return np.ascontiguousarray(np.rint(down).clip(0.0, 255.0).astype(np.uint8))

    # General deterministic bilinear sampling.
    y_coords = (np.arange(target_h, dtype=np.float32) + 0.5) * (src_h / float(target_h)) - 0.5
    x_coords = (np.arange(target_w, dtype=np.float32) + 0.5) * (src_w / float(target_w)) - 0.5
    y0 = np.floor(y_coords).astype(np.int64)
    x0 = np.floor(x_coords).astype(np.int64)
    y1 = np.clip(y0 + 1, 0, src_h - 1)
    x1 = np.clip(x0 + 1, 0, src_w - 1)
    y0 = np.clip(y0, 0, src_h - 1)
    x0 = np.clip(x0, 0, src_w - 1)
    wy = (y_coords - y0).clip(0.0, 1.0).reshape(1, target_h, 1, 1)
    wx = (x_coords - x0).clip(0.0, 1.0).reshape(1, 1, target_w, 1)

    src_f = stack.astype(np.float32)
    top = src_f[:, y0][:, :, x0] * (1.0 - wx) + src_f[:, y0][:, :, x1] * wx
    bot = src_f[:, y1][:, :, x0] * (1.0 - wx) + src_f[:, y1][:, :, x1] * wx
    out = top * (1.0 - wy) + bot * wy
    return np.ascontiguousarray(np.rint(out).clip(0.0, 255.0).astype(np.uint8))


def _blend_with_mask(np: Any, original_crops: Any, restored_crops: Any, roi_masks: Any) -> Any:
    """Composite restored crops onto original crops through ``roi_masks`` preserving outside pixels bit-for-bit."""
    mask = roi_masks[..., None].astype(np.float32, copy=False)
    blended = original_crops.astype(np.float32) * (1.0 - mask) + restored_crops.astype(np.float32) * mask
    rounded = np.rint(blended).clip(0.0, 255.0).astype(np.uint8)
    zero = roi_masks == 0.0
    one = roi_masks == 1.0
    rounded[zero] = original_crops[zero]
    rounded[one] = restored_crops[one]
    return np.ascontiguousarray(rounded, dtype=np.uint8)


def match_source_luminance_and_grain(
    source_crops: Any,
    restored_crops: Any,
    roi_masks: Any,
    *,
    luminance_weight: float = 0.65,
    grain_weight: float = 0.50,
    seed: int = 1337,
) -> Any:
    """Match restored ROI luminance and fine grain to the surrounding unmasked source ring.

    Only pixels with ``roi_masks > 0.0`` are adjusted; pixels where
    ``roi_masks == 0.0`` remain bit-for-bit identical to ``source_crops``.
    """
    np = _require_numpy()
    src = _validate_crop_stack(np, source_crops, label="source_crops")
    rest = _validate_crop_stack(np, restored_crops, label="restored_crops")
    if src.shape != rest.shape:
        raise PriorDemosaicRescueError(
            f"source_crops shape {src.shape} != restored_crops shape {rest.shape}"
        )
    n, h, w, _ = src.shape
    masks = _validate_roi_masks(np, roi_masks, (n, h, w))
    rng = np.random.default_rng(seed)
    out = np.empty_like(rest)

    for t in range(n):
        src_f = src[t].astype(np.float32)
        rest_f = rest[t].astype(np.float32)
        mask_t = masks[t]
        inside = mask_t > 0.5
        outside = ~inside

        adjusted = rest_f.copy()
        if np.any(inside) and np.any(outside):
            src_luma = src_f[..., 0] * 0.2126 + src_f[..., 1] * 0.7152 + src_f[..., 2] * 0.0722
            rest_luma = rest_f[..., 0] * 0.2126 + rest_f[..., 1] * 0.7152 + rest_f[..., 2] * 0.0722

            if luminance_weight > 0.0:
                src_mean = float(src_luma[outside].mean())
                src_std = float(src_luma[outside].std())
                rest_mean = float(rest_luma[inside].mean())
                rest_std = float(rest_luma[inside].std())

                gain = 1.0
                if rest_std > 1.0 and src_std > 1.0:
                    raw_gain = src_std / rest_std
                    gain = 1.0 + luminance_weight * (min(max(raw_gain, 0.85), 1.15) - 1.0)
                shift = luminance_weight * min(max(src_mean - rest_mean, -18.0), 18.0)

                delta_luma = (rest_luma - rest_mean) * (gain - 1.0) + shift
                adjusted = np.clip(adjusted + delta_luma[..., None], 0.0, 255.0)

            if grain_weight > 0.0 and h >= 3 and w >= 3:
                # Estimate fine grain amplitude from high-pass residual on unmasked context.
                lap = (
                    src_luma[:-2, 1:-1]
                    + src_luma[2:, 1:-1]
                    + src_luma[1:-1, :-2]
                    + src_luma[1:-1, 2:]
                    - 4.0 * src_luma[1:-1, 1:-1]
                ) / 4.0
                out_interior = outside[1:-1, 1:-1]
                if np.any(out_interior):
                    source_grain_std = float(np.std(lap[out_interior]))
                    # Bound injected grain so clean digital footage stays clean.
                    grain_sigma = min(source_grain_std * grain_weight, 6.0)
                    if grain_sigma >= 0.25:
                        noise = rng.normal(0.0, grain_sigma, size=(h, w, 1)).astype(np.float32)
                        adjusted = np.clip(adjusted + noise, 0.0, 255.0)

        out[t] = np.rint(adjusted).clip(0.0, 255.0).astype(np.uint8)

    return _blend_with_mask(np, src, out, masks)


def _invoke_engine(
    engine: _RescueEngineProtocol,
    crops: Any,
    *,
    strength: float,
    lead: Any = None,
    adapter_path: str | Path | None = None,
    hardware_profile: Any = None,
    cancel_event: threading.Event | None = None,
) -> tuple[Any, str, str, str]:
    """Validate availability and execute one multi-model engine adapter."""
    from .multi_model import EngineExecutionRequest

    availability = engine.check_availability(adapter_path=adapter_path)
    if not availability.available:
        raise PriorDemosaicRescueUnavailableError(
            availability.reason or f"Rescue engine {engine.model_id!r} is unavailable",
            code=availability.code or "rescue_engine_unavailable",
        )
    req = EngineExecutionRequest(
        crops=crops,
        strength=strength,
        lead=lead,
        adapter_path=adapter_path,
        hardware_profile=hardware_profile,
        cancel_event=cancel_event,
    )
    result = engine.restore(req)
    np = _require_numpy()
    frames = _validate_crop_stack(np, result.frames, label=f"{engine.model_id}.frames")
    digest = result.sha256 or hashlib.sha256(frames.tobytes()).hexdigest()
    return frames, result.request_id, digest, result.model_id


def run_direct_diffusion_refine(
    crops: Any,
    roi_masks: Any,
    *,
    engine: _RescueEngineProtocol,
    strength: float = 1.05,
    lead: Any = None,
    adapter_path: str | Path | None = None,
    hardware_profile: Any = None,
    cancel_event: threading.Event | None = None,
) -> PriorDemosaicRescueResult:
    """Run ``direct_diffusion_refine`` via SeedVR2-3B or quantized LTX-2.5 IC-LoRA with feathered ROI compositing."""
    np = _require_numpy()
    src = _validate_crop_stack(np, crops)
    n, h, w, _ = src.shape
    masks = _validate_roi_masks(np, roi_masks, (n, h, w))

    refined, req_id, digest, engine_id = _invoke_engine(
        engine,
        src,
        strength=strength,
        lead=lead,
        adapter_path=adapter_path,
        hardware_profile=hardware_profile,
        cancel_event=cancel_event,
    )
    if refined.shape[0] != n:
        raise PriorDemosaicRescueError(
            f"Direct diffusion engine {engine_id!r} returned {refined.shape[0]} frames, expected {n}"
        )
    if refined.shape[1:3] != (h, w):
        refined = _resize_stack_to_hw(np, refined, h, w)
    composited = _blend_with_mask(np, src, refined, masks)
    return PriorDemosaicRescueResult(
        mode=PriorDemosaicRescueMode.DIRECT_DIFFUSION_REFINE,
        crops=composited,
        strength_used=float(strength),
        engine_id=engine_id,
        request_ids=(req_id,),
        sha256s=(digest,),
        diagnostics={
            "feathered_compositing": bool(np.any((masks > 0.0) & (masks < 1.0))),
            "engine_id": engine_id,
        },
    )


def run_max_photorealism_two_stage(
    crops: Any,
    roi_masks: Any,
    *,
    ltx_engine: _RescueEngineProtocol,
    polisher_engine: _RescueEngineProtocol,
    config: PriorDemosaicRescueConfig = PriorDemosaicRescueConfig(
        mode=PriorDemosaicRescueMode.MAX_PHOTOREALISM_TWO_STAGE
    ),
    lead: Any = None,
    hardware_profile: Any = None,
    cancel_event: threading.Event | None = None,
) -> PriorDemosaicRescueResult:
    """Execute Stage A (Guided Re-Anchor LTX) -> Stage B (micro-texture polish) -> Stage C (luma/grain match)."""
    polisher_availability = polisher_engine.check_availability(adapter_path=None)
    if not polisher_availability.available:
        raise PriorDemosaicRescueUnavailableError(
            polisher_availability.reason
            or f"Rescue polisher {polisher_engine.model_id!r} is unavailable",
            code=polisher_availability.code or "rescue_engine_unavailable",
        )
    np = _require_numpy()
    src = _validate_crop_stack(np, crops)
    n, h, w, _ = src.shape
    masks = _validate_roi_masks(np, roi_masks, (n, h, w))

    # Stage A: Trajectory-locked synthetic block grid + LTX synthesis at elevated strength.
    reanchor = apply_guided_reanchor_grid(
        src,
        masks,
        block_size=config.block_size,
        strength=(
            config.guided_reanchor_strength
            if config.guided_reanchor_strength is not None
            else DEFAULT_GUIDED_REANCHOR_STRENGTH
        ),
    )
    stage_a_frames, req_a, sha_a, engine_a = _invoke_engine(
        ltx_engine,
        reanchor.anchored_crops,
        strength=reanchor.effective_strength,
        lead=lead,
        adapter_path=config.adapter_path,
        hardware_profile=hardware_profile,
        cancel_event=cancel_event,
    )
    if stage_a_frames.shape != src.shape:
        raise PriorDemosaicRescueError(
            f"Stage A LTX engine {engine_a!r} returned shape {stage_a_frames.shape}, expected {src.shape}"
        )

    # Explicitly release intermediate GPU cache between Stage A and Stage B (Windows VRAM invariant).
    from .multi_model import release_gpu_memory

    release_gpu_memory()

    # Stage B: Micro-texture polish (Spandrel / SeedVR2 / FlashVSR+).
    stage_b_frames, req_b, sha_b, engine_b = _invoke_engine(
        polisher_engine,
        stage_a_frames,
        strength=1.0,
        lead=None,
        adapter_path=None,
        hardware_profile=hardware_profile,
        cancel_event=cancel_event,
    )
    if stage_b_frames.shape[0] != n:
        raise PriorDemosaicRescueError(
            f"Stage B polisher engine {engine_b!r} returned {stage_b_frames.shape[0]} frames, expected {n}"
        )
    if stage_b_frames.shape[1:3] != (h, w):
        stage_b_frames = _resize_stack_to_hw(np, stage_b_frames, h, w)

    # Stage C: Source luminance and grain matching strictly inside the ROI mask.
    matched = match_source_luminance_and_grain(
        src,
        stage_b_frames,
        masks,
        luminance_weight=config.luminance_match_weight,
        grain_weight=config.grain_match_weight,
        seed=config.grain_seed,
    )
    return PriorDemosaicRescueResult(
        mode=PriorDemosaicRescueMode.MAX_PHOTOREALISM_TWO_STAGE,
        crops=matched,
        strength_used=reanchor.effective_strength,
        engine_id=engine_a,
        polisher_engine_id=engine_b,
        request_ids=(req_a, req_b),
        sha256s=(sha_a, sha_b),
        diagnostics={
            "block_size": reanchor.block_size,
            "phase_offsets": list(reanchor.phase_offsets),
            "stage_a_engine": engine_a,
            "stage_b_polisher": engine_b,
            "luminance_match_weight": config.luminance_match_weight,
            "grain_match_weight": config.grain_match_weight,
        },
    )


def run_prior_demosaic_rescue(
    crops: Any,
    roi_masks: Any,
    *,
    config: PriorDemosaicRescueConfig = PriorDemosaicRescueConfig(),
    ltx_engine: _RescueEngineProtocol | None = None,
    direct_engine: _RescueEngineProtocol | None = None,
    polisher_engine: _RescueEngineProtocol | None = None,
    lead: Any = None,
    hardware_profile: Any = None,
    cancel_event: threading.Event | None = None,
) -> PriorDemosaicRescueResult:
    """Dispatch Prior-Demosaic Rescue across all three modes with fail-closed validation."""
    mode = normalize_rescue_mode(config.mode)
    np = _require_numpy()
    src = _validate_crop_stack(np, crops)
    n, h, w, _ = src.shape
    masks = _validate_roi_masks(np, roi_masks, (n, h, w))

    if mode is PriorDemosaicRescueMode.GUIDED_REANCHOR_LTX:
        if ltx_engine is None:
            raise PriorDemosaicRescueUnavailableError(
                "guided_reanchor_ltx requires a configured LTX engine adapter"
            )
        reanchor = apply_guided_reanchor_grid(
            src,
            masks,
            block_size=config.block_size,
            strength=(
                config.guided_reanchor_strength
                if config.guided_reanchor_strength is not None
                else DEFAULT_GUIDED_REANCHOR_STRENGTH
            ),
        )
        restored, req_id, digest, engine_id = _invoke_engine(
            ltx_engine,
            reanchor.anchored_crops,
            strength=reanchor.effective_strength,
            lead=lead,
            adapter_path=config.adapter_path,
            hardware_profile=hardware_profile,
            cancel_event=cancel_event,
        )
        if restored.shape != src.shape:
            raise PriorDemosaicRescueError(
                f"Guided re-anchor engine {engine_id!r} returned shape {restored.shape}, expected {src.shape}"
            )
        composited = _blend_with_mask(np, src, restored, masks)
        return PriorDemosaicRescueResult(
            mode=mode,
            crops=composited,
            strength_used=reanchor.effective_strength,
            engine_id=engine_id,
            request_ids=(req_id,),
            sha256s=(digest,),
            diagnostics={
                "block_size": reanchor.block_size,
                "phase_offsets": list(reanchor.phase_offsets),
                "masked_pixel_counts": list(reanchor.masked_pixel_counts),
            },
        )

    if mode is PriorDemosaicRescueMode.DIRECT_DIFFUSION_REFINE:
        if direct_engine is None:
            raise PriorDemosaicRescueUnavailableError(
                "direct_diffusion_refine requires a SeedVR2-3B or LTX-2.5 IC-LoRA engine adapter"
            )
        return run_direct_diffusion_refine(
            src,
            masks,
            engine=direct_engine,
            strength=(
                config.guided_reanchor_strength
                if config.guided_reanchor_strength is not None
                else 1.05
            ),
            lead=lead,
            adapter_path=config.adapter_path,
            hardware_profile=hardware_profile,
            cancel_event=cancel_event,
        )

    if ltx_engine is None or polisher_engine is None:
        raise PriorDemosaicRescueUnavailableError(
            "max_photorealism_two_stage requires both an LTX engine adapter and a polisher engine adapter"
        )
    return run_max_photorealism_two_stage(
        src,
        masks,
        ltx_engine=ltx_engine,
        polisher_engine=polisher_engine,
        config=config,
        lead=lead,
        hardware_profile=hardware_profile,
        cancel_event=cancel_event,
    )
