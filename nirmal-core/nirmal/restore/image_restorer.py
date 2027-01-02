"""Still-image restoration (PNG / JPEG / WebP / BMP / TIFF) on Nirmal's real routing.

Detection uses :class:`nirmal.scanner.multi_pattern.MultiPatternScanner.detect`
on a single frame and restoration uses
:meth:`MultiSpecialistOrchestrator.restore_frames_to_sink`.  Video hysteresis and
``scan_video`` are intentionally not used.

Exact outside-mask preservation is enforced here, not only by the orchestrator:
every pixel outside the union of detected regions is replaced by the decoded
source pixel before encoding.  When verification is enabled the encoded
temporary file is decoded again and compared against the source; it is only
moved into place after that comparison passes for lossless output.

Offline only: no network calls, no cloud APIs.

Run from the command line::

    python -m nirmal.restore.image_restorer --input in.jpg --output out.png --mode turbo_trt
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import multiprocessing
import os
import sys
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from .multi_specialist import (
    FrameRegions,
    MultiSpecialistConfig,
    MultiSpecialistOrchestrator,
    RegionPlan,
    union_mask_for_frame,
)


logger = logging.getLogger(__name__)


SUPPORTED_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"})

_PERFORMANCE_MODES = frozenset({"turbo_trt", "balanced", "cinema"})
_OUTPUT_FORMATS = frozenset({"lossless", "match_input"})
_FACE_BACKENDS = frozenset({"auto", "codeformer", "gfpgan", "off"})
_BLUR_BACKENDS = frozenset({"auto", "restormer_defocus", "restormer_motion", "off"})
# 16-bit and float modes cannot be converted to 8-bit RGB without silent precision loss.
_HIGH_BIT_DEPTH_MODES = frozenset({"I", "I;16", "I;16L", "I;16B", "I;16N", "F"})
_ALPHA_CAPABLE_SUFFIXES = frozenset({".png", ".webp", ".tif", ".tiff"})
_LOSSLESS_SUFFIXES = frozenset({".png", ".webp", ".bmp", ".tif", ".tiff"})
_JPEG_SUFFIXES = frozenset({".jpg", ".jpeg"})
_PIL_FORMAT_BY_SUFFIX = {
    ".png": "PNG",
    ".webp": "WEBP",
    ".bmp": "BMP",
    ".tif": "TIFF",
    ".tiff": "TIFF",
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
}
_ICC_CAPABLE_FORMATS = frozenset({"PNG", "WEBP", "JPEG", "TIFF"})
_JPEG_MATCH_QUALITY = 95


def is_supported_image_path(path: str | Path) -> bool:
    """Return True when the path suffix is a supported still-image extension."""

    return Path(path).suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS


@dataclass(frozen=True, slots=True)
class ImageRestoreConfig:
    """Options for one still-image restoration.

    ``output_format="lossless"`` refuses JPEG output paths so quality is never
    silently reduced; write ``.png`` or ``.webp`` instead.
    ``output_format="match_input"`` additionally allows a ``.jpg``/``.jpeg``
    output written at quality 95 with 4:4:4 chroma.  WebP output is always
    lossless.
    """

    performance_mode: str = "turbo_trt"
    restore_general_enabled: bool = True
    face_enhancement_enabled: bool = True
    face_backend: str = "auto"
    face_fidelity: float = 0.7
    face_identity_lock_enabled: bool = False
    reference_face_path: str | None = None
    allow_non_commercial_identity_models: bool = False
    detect_threshold: float = 0.35
    verify_outside_mask: bool = True
    output_format: str = "lossless"
    restoration_model_id: str | None = None
    blur_rescue_enabled: bool = True
    blur_backend: str = "auto"
    upscale_enabled: bool = False
    upscale_model_id: str | None = None
    scale_factor: float = 2.0
    roi_box: tuple[float, float, float, float] | None = None
    lora_modules: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if self.performance_mode not in _PERFORMANCE_MODES:
            raise ValueError(f"unsupported performance_mode: {self.performance_mode!r}")
        for name in (
            "restore_general_enabled",
            "face_enhancement_enabled",
            "face_identity_lock_enabled",
            "allow_non_commercial_identity_models",
            "verify_outside_mask",
            "blur_rescue_enabled",
            "upscale_enabled",
        ):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be bool")
        if self.face_backend not in _FACE_BACKENDS:
            raise ValueError(f"unsupported face_backend: {self.face_backend!r}")
        if self.blur_backend not in _BLUR_BACKENDS:
            raise ValueError(f"unsupported blur_backend: {self.blur_backend!r}")
        if isinstance(self.scale_factor, bool) or not isinstance(self.scale_factor, (int, float)):
            raise TypeError("scale_factor must be a number")
        if not math.isfinite(float(self.scale_factor)) or not 1.0 <= float(self.scale_factor) <= 4.0:
            raise ValueError("scale_factor must be finite and in [1.0, 4.0]")
        if self.roi_box is not None:
            if len(self.roi_box) != 4:
                raise ValueError("roi_box must contain 4 normalized values (x, y, w, h)")
            rx, ry, rw, rh = self.roi_box
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in (rx, ry, rw, rh)):
                raise ValueError("roi_box values must be finite numbers in [0, 1]")
            if not (0.0 <= float(rx) <= 1.0 and 0.0 <= float(ry) <= 1.0 and 0.0 < float(rw) <= 1.0 and 0.0 < float(rh) <= 1.0):
                raise ValueError("roi_box must satisfy 0 <= x,y <= 1 and 0 < w,h <= 1")
        if self.restoration_model_id is not None and not isinstance(self.restoration_model_id, str):
            raise TypeError("restoration_model_id must be a string or None")
        if self.upscale_model_id is not None and not isinstance(self.upscale_model_id, str):
            raise TypeError("upscale_model_id must be a string or None")
        if self.upscale_enabled and not (self.upscale_model_id and self.upscale_model_id.strip()):
            raise ValueError("upscale_enabled requires a non-empty upscale_model_id")
        if isinstance(self.face_fidelity, bool) or not isinstance(self.face_fidelity, (int, float)):
            raise TypeError("face_fidelity must be a number")
        if not math.isfinite(float(self.face_fidelity)) or not 0.0 <= float(self.face_fidelity) <= 1.0:
            raise ValueError("face_fidelity must be finite and in [0, 1]")
        if self.reference_face_path is not None and not isinstance(self.reference_face_path, str):
            raise TypeError("reference_face_path must be a string or None")
        threshold = self.detect_threshold
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise TypeError("detect_threshold must be a number")
        if not math.isfinite(float(threshold)) or not 0.0 <= float(threshold) <= 1.0:
            raise ValueError("detect_threshold must be finite and in [0, 1]")
        if self.output_format not in _OUTPUT_FORMATS:
            raise ValueError(f"unsupported output_format: {self.output_format!r}")
        if self.face_identity_lock_enabled and not self.allow_non_commercial_identity_models:
            raise ValueError(
                "face_identity_lock_enabled requires allow_non_commercial_identity_models=True"
            )


@dataclass(frozen=True, slots=True)
class ImageRestoreResult:
    input_path: str
    output_path: str
    width: int
    height: int
    regions: tuple[RegionPlan, ...]
    clean_passthrough: bool
    outside_mask_exact_verified: bool
    outside_mask_max_abs_diff: int | None
    elapsed_seconds: float
    performance_mode: str
    stage_timings: dict[str, float]


@dataclass(frozen=True, slots=True)
class _Decoded:
    rgb: np.ndarray
    alpha: np.ndarray | None
    icc_profile: bytes | None


def restore_image(
    input_path: str | Path,
    output_path: str | Path,
    *,
    config: ImageRestoreConfig | None = None,
    scanner: Any = None,
    orchestrator: Any = None,
) -> ImageRestoreResult:
    """Restore one still image and write it to ``output_path``.

    ``scanner`` must expose ``detect(frame_index, rgb, threshold=...)``.
    ``orchestrator`` must expose ``restore_frames_to_sink(frames, regions, sink)``.
    Both default to the production components.  Existing output files are never
    overwritten.
    """

    started = time.perf_counter()
    cfg = ImageRestoreConfig() if config is None else config
    if not isinstance(cfg, ImageRestoreConfig):
        raise TypeError("config must be an ImageRestoreConfig")
    source = _resolve_source(input_path)
    destination = _resolve_destination(output_path, source, cfg)

    timings: dict[str, float] = {}
    stage_started = time.perf_counter()
    decoded = _decode_image(source)
    timings["decode"] = time.perf_counter() - stage_started
    rgb = decoded.rgb
    height, width = int(rgb.shape[0]), int(rgb.shape[1])
    if decoded.alpha is not None and destination.suffix.lower() not in _ALPHA_CAPABLE_SUFFIXES:
        raise ValueError(
            f"source has an alpha channel; {destination.suffix} cannot store it. "
            "Use .png, .webp, .tif or .tiff"
        )

    stage_started = time.perf_counter()
    active_scanner = scanner if scanner is not None else _default_scanner()
    regions = _detect_regions(
        active_scanner,
        rgb,
        threshold=float(cfg.detect_threshold),
        width=width,
        height=height,
    )
    if not cfg.restore_general_enabled:
        # Keep only blur-specialist regions when the general mosaic pass is off.
        # MultiSpecialistOrchestrator uses restore_general_enabled to remove
        # general regions, so it receives this already-filtered set with the
        # matching image config below.
        regions = tuple(
            region
            for region in regions
            if cfg.blur_rescue_enabled and region.kind == "localized_blur"
        )
    if cfg.roi_box is not None and regions:
        rx, ry, rw, rh = cfg.roi_box
        roi_x0 = max(0, min(width, math.floor(float(rx) * width)))
        roi_y0 = max(0, min(height, math.floor(float(ry) * height)))
        roi_x1 = max(0, min(width, math.ceil((float(rx) + float(rw)) * width)))
        roi_y1 = max(0, min(height, math.ceil((float(ry) + float(rh)) * height)))
        clipped_regions: list[RegionPlan] = []
        for region in regions:
            bx0, by0, bx1, by1 = region.box
            ix0, iy0 = max(bx0, roi_x0), max(by0, roi_y0)
            ix1, iy1 = min(bx1, roi_x1), min(by1, roi_y1)
            if ix1 > ix0 and iy1 > iy0:
                clipped_regions.append(RegionPlan(kind=region.kind, box=(ix0, iy0, ix1, iy1), confidence=region.confidence))
        regions = tuple(clipped_regions)
    timings["detect"] = time.perf_counter() - stage_started

    clean_passthrough = not regions
    mask: np.ndarray | None = None
    if clean_passthrough:
        restored = rgb
        timings["restore"] = 0.0
    else:
        stage_started = time.perf_counter()
        active_orchestrator = orchestrator if orchestrator is not None else _default_orchestrator(cfg)
        frame_regions = FrameRegions(0, regions)
        restored = _restore_single_frame(active_orchestrator, rgb, frame_regions)
        mask = union_mask_for_frame(width, height, frame_regions)
        restored[~mask] = rgb[~mask]
        timings["restore"] = time.perf_counter() - stage_started

    if cfg.upscale_enabled:
        stage_started = time.perf_counter()
        restored, decoded_alpha = _upscale_image(
            restored,
            decoded.alpha,
            model_id=str(cfg.upscale_model_id),
            scale_factor=float(cfg.scale_factor),
        )
        decoded = _Decoded(restored, decoded_alpha, decoded.icc_profile)
        timings["upscale"] = time.perf_counter() - stage_started

    stage_started = time.perf_counter()
    suffix = destination.suffix.lower()
    lossless = suffix not in _JPEG_SUFFIXES
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.partial")
    try:
        _write_image(
            temp_path,
            restored,
            decoded.alpha,
            decoded.icc_profile,
            suffix=suffix,
        )
        timings["encode"] = time.perf_counter() - stage_started

        stage_started = time.perf_counter()
        measured: int | None = None
        exact = False
        if cfg.verify_outside_mask:
            if cfg.upscale_enabled:
                _verify_upscaled_written(
                    temp_path,
                    expected_rgb=restored,
                    expected_alpha=decoded.alpha,
                    lossless=lossless,
                )
            else:
                measured = _verify_written(
                    temp_path,
                    source_rgb=rgb,
                    source_alpha=decoded.alpha,
                    mask=mask,
                    lossless=lossless,
                )
                exact = measured == 0
        timings["verify"] = time.perf_counter() - stage_started
        os.replace(temp_path, destination)
    except BaseException:
        _remove_quietly(temp_path)
        raise

    return ImageRestoreResult(
        input_path=str(source),
        output_path=str(destination),
        width=int(restored.shape[1]),
        height=int(restored.shape[0]),
        regions=regions,
        clean_passthrough=clean_passthrough,
        outside_mask_exact_verified=exact,
        outside_mask_max_abs_diff=measured,
        elapsed_seconds=time.perf_counter() - started,
        performance_mode=cfg.performance_mode,
        stage_timings=timings,
    )


def _resolve_source(input_path: str | Path) -> Path:
    source = Path(input_path).expanduser().resolve(strict=True)
    if not source.is_file():
        raise ValueError(f"input is not a file: {source}")
    if not is_supported_image_path(source):
        raise ValueError(f"unsupported image extension: {source.suffix!r}")
    return source


def _resolve_destination(output_path: str | Path, source: Path, cfg: ImageRestoreConfig) -> Path:
    destination = Path(output_path).expanduser().resolve()
    if destination == source:
        raise ValueError("input_path and output_path must be different files")
    suffix = destination.suffix.lower()
    if suffix in _JPEG_SUFFIXES:
        if cfg.output_format != "match_input":
            raise ValueError(
                "JPEG output is lossy and is refused with output_format='lossless'; "
                "write .png or .webp, or use output_format='match_input'"
            )
    elif suffix not in _LOSSLESS_SUFFIXES:
        raise ValueError(f"unsupported output extension: {suffix!r}")
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {destination}")
    return destination


def _decode_image(path: Path) -> _Decoded:
    """Decode to RGB uint8 HWC with EXIF orientation applied and alpha split out."""

    with Image.open(path) as opened:
        if getattr(opened, "n_frames", 1) > 1:
            raise ValueError(
                f"multi-frame images are not supported by the still-image restorer: {path.name}"
            )
        mode = opened.mode
        if mode in _HIGH_BIT_DEPTH_MODES:
            raise ValueError(
                f"{mode} images are not supported; convert the source to 8-bit per channel first"
            )
        info = dict(opened.info)
        has_alpha = mode in {"RGBA", "LA", "PA"} or (
            "transparency" in info and mode in {"P", "L", "RGB", "1"}
        )
        oriented = ImageOps.exif_transpose(opened)
        pixels = np.array(
            oriented.convert("RGBA" if has_alpha else "RGB"), dtype=np.uint8, copy=True
        )
    icc = info.get("icc_profile")
    return _Decoded(
        rgb=np.ascontiguousarray(pixels[..., :3]),
        alpha=np.ascontiguousarray(pixels[..., 3]) if has_alpha else None,
        icc_profile=icc if isinstance(icc, bytes) else None,
    )


def _read_pixels(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    with Image.open(path) as opened:
        has_alpha = opened.mode in {"RGBA", "LA", "PA"}
        pixels = np.array(
            opened.convert("RGBA" if has_alpha else "RGB"), dtype=np.uint8, copy=True
        )
    return (
        np.ascontiguousarray(pixels[..., :3]),
        np.ascontiguousarray(pixels[..., 3]) if has_alpha else None,
    )


def _detect_regions(
    scanner: Any,
    rgb: np.ndarray,
    *,
    threshold: float,
    width: int,
    height: int,
) -> tuple[RegionPlan, ...]:
    detections = scanner.detect(0, rgb, threshold=threshold)
    regions: list[RegionPlan] = []
    for detection in detections or ():
        if float(detection.score) < threshold:
            continue
        plan = _region_from_detection(detection, width=width, height=height)
        if plan is not None:
            regions.append(plan)
    return tuple(regions)


def _upscale_image(
    rgb: np.ndarray,
    alpha: np.ndarray | None,
    *,
    model_id: str,
    scale_factor: float,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Run the verified local Spandrel model, then fit its native output to target scale."""
    from nirmal.api.model_hub import LocalRuntime
    from nirmal.upscale.contract import FrameIdentity, StreamGeometry, WindowSpec
    from nirmal.upscale.spandrel_adapter import create_spandrel_adapter

    source_height, source_width = int(rgb.shape[0]), int(rgb.shape[1])
    status = LocalRuntime().upscale_status(model_id)
    if not status.available or not status.weights_root:
        raise RuntimeError(
            f"The selected upscale model {model_id!r} is not verified and available locally."
        )
    geometry = StreamGeometry(
        width=source_width,
        height=source_height,
        pix_fmt="rgb24",
        color_primaries=None,
        color_transfer=None,
        color_space=None,
        color_range=None,
        fps_num=1,
        fps_den=1,
        frame_count=1,
        time_base_num=1,
        time_base_den=1,
    )
    adapter: Any = None
    try:
        adapter = create_spandrel_adapter(
            model_id,
            status.weights_root,
            geometry,
            device_policy="auto",
        )
        capabilities = adapter.capabilities()
        native_scale = max((float(value) for value in capabilities.scale_factors), default=0.0)
        if native_scale < scale_factor:
            raise ValueError(
                f"The selected upscale model supports up to {native_scale:g}x; "
                f"the requested target is {scale_factor:g}x."
            )
        identity = FrameIdentity(0, 0, 1, 1)
        outputs = adapter.process_window(
            [np.ascontiguousarray(rgb, dtype=np.uint8)],
            WindowSpec(0, 1, 0, 0),
            [identity],
        )
        if len(outputs) != 1 or outputs[0].identity != identity:
            raise RuntimeError("The selected upscaler changed still-image identity or count.")
        upscaled = np.asarray(outputs[0].pixels)
        expected_native = (source_height * int(native_scale), source_width * int(native_scale), 3)
        if upscaled.dtype != np.uint8 or upscaled.shape != expected_native:
            raise RuntimeError("The selected upscaler returned invalid still-image geometry.")

        target_width = max(1, round(source_width * scale_factor))
        target_height = max(1, round(source_height * scale_factor))
        if (target_width, target_height) != (upscaled.shape[1], upscaled.shape[0]):
            upscaled = np.asarray(
                Image.fromarray(np.ascontiguousarray(upscaled)).resize(
                    (target_width, target_height), Image.Resampling.LANCZOS
                ),
                dtype=np.uint8,
            )
        upscaled_alpha = (
            None
            if alpha is None
            else np.asarray(
                Image.fromarray(np.ascontiguousarray(alpha)).resize(
                    (target_width, target_height), Image.Resampling.LANCZOS
                ),
                dtype=np.uint8,
            )
        )
        return np.ascontiguousarray(upscaled), upscaled_alpha
    finally:
        adapter = None
        _release_image_upscale_memory()


def _release_image_upscale_memory() -> None:
    """Drop model references and clear cached CUDA blocks after still-image inference."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is None:
        return
    try:
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:  # noqa: BLE001 - cleanup must not mask the inference result
        logger.debug("Still-image upscaler CUDA cleanup did not complete.", exc_info=True)


def _region_from_detection(detection: Any, *, width: int, height: int) -> RegionPlan | None:
    box = detection.box
    x0 = min(max(math.floor(box.x0), 0), width)
    y0 = min(max(math.floor(box.y0), 0), height)
    x1 = min(max(math.ceil(box.x1), 0), width)
    y1 = min(max(math.ceil(box.y1), 0), height)
    if x1 <= x0 or y1 <= y0:
        return None
    return RegionPlan(
        kind=detection.kind,
        box=(x0, y0, x1, y1),
        confidence=float(detection.score),
    )


def _restore_single_frame(
    orchestrator: Any,
    rgb: np.ndarray,
    frame_regions: FrameRegions,
) -> np.ndarray:
    captured: dict[str, np.ndarray] = {}

    def _sink(index: int, frame: Any) -> None:
        if index != 0:
            raise RuntimeError(f"orchestrator emitted unexpected frame index {index}")
        if "frame" in captured:
            raise RuntimeError("orchestrator emitted the single frame more than once")
        array = np.asarray(frame)
        if array.dtype != np.uint8:
            raise RuntimeError("orchestrator must emit uint8 RGB frames")
        captured["frame"] = np.array(array, dtype=np.uint8, copy=True)

    summary = orchestrator.restore_frames_to_sink([rgb], {0: frame_regions}, _sink)
    written = summary.get("frames_written") if isinstance(summary, Mapping) else None
    if written != 1 or "frame" not in captured:
        raise RuntimeError(f"orchestrator wrote {written!r} frames; expected exactly 1")
    restored = captured["frame"]
    if restored.shape != rgb.shape:
        raise RuntimeError("orchestrator changed the frame geometry")
    return restored


def _write_image(
    path: Path,
    rgb: np.ndarray,
    alpha: np.ndarray | None,
    icc_profile: bytes | None,
    *,
    suffix: str,
) -> None:
    pil_format = _PIL_FORMAT_BY_SUFFIX[suffix]
    pixels = rgb if alpha is None else np.dstack((rgb, alpha))
    image = Image.fromarray(np.ascontiguousarray(pixels))
    kwargs: dict[str, Any] = {}
    if icc_profile is not None and pil_format in _ICC_CAPABLE_FORMATS:
        kwargs["icc_profile"] = icc_profile
    if pil_format == "WEBP":
        kwargs.update(lossless=True, exact=True, method=6)
    elif pil_format == "JPEG":
        kwargs.update(quality=_JPEG_MATCH_QUALITY, subsampling=0)
    image.save(path, format=pil_format, **kwargs)


def _verify_written(
    path: Path,
    *,
    source_rgb: np.ndarray,
    source_alpha: np.ndarray | None,
    mask: np.ndarray | None,
    lossless: bool,
) -> int:
    """Decode the encoded file and return the max abs RGB diff outside the mask.

    Raises ``RuntimeError`` when lossless output is not byte-exact outside the
    mask, or when alpha does not survive losslessly.
    """

    written_rgb, written_alpha = _read_pixels(path)
    if written_rgb.shape != source_rgb.shape:
        raise RuntimeError("written image geometry does not match the source")
    outside = np.ones(source_rgb.shape[:2], dtype=np.bool_) if mask is None else ~mask
    if outside.any():
        diff = np.abs(written_rgb.astype(np.int16) - source_rgb.astype(np.int16)).max(axis=-1)
        max_diff = int(diff[outside].max())
    else:
        max_diff = 0
    if lossless:
        if max_diff != 0:
            raise RuntimeError(
                f"outside-mask verification failed: max abs diff {max_diff} on lossless output"
            )
        if source_alpha is not None and (
            written_alpha is None or not np.array_equal(written_alpha, source_alpha)
        ):
            raise RuntimeError("alpha channel was not preserved exactly in lossless output")
    return max_diff


def _verify_upscaled_written(
    path: Path,
    *,
    expected_rgb: np.ndarray,
    expected_alpha: np.ndarray | None,
    lossless: bool,
) -> None:
    """Check output geometry and lossless encoding after resolution has changed."""
    written_rgb, written_alpha = _read_pixels(path)
    if written_rgb.shape != expected_rgb.shape:
        raise RuntimeError("written upscaled image geometry does not match the target")
    if lossless and not np.array_equal(written_rgb, expected_rgb):
        raise RuntimeError("upscaled RGB pixels changed during lossless output encoding")
    if lossless and expected_alpha is not None and (
        written_alpha is None or not np.array_equal(written_alpha, expected_alpha)
    ):
        raise RuntimeError("alpha channel was not preserved exactly in upscaled lossless output")


def _default_scanner() -> Any:
    from ..scanner.multi_pattern import MultiPatternScanner

    return MultiPatternScanner()


def _multi_specialist_config(cfg: ImageRestoreConfig) -> MultiSpecialistConfig:
    active_loras = tuple(
        (str(module["path"]), float(module.get("strength", 1.0)))
        for module in cfg.lora_modules
        if isinstance(module, Mapping)
        and module.get("enabled") is True
        and isinstance(module.get("path"), str)
    )
    active_adapter = active_loras[0][0] if active_loras else None
    body_model = (
        cfg.restoration_model_id
        if cfg.restoration_model_id in {"kiyo-v4", "kiyo-ltx-v1.2"}
        else "kiyo-v4"
    )
    return MultiSpecialistConfig(
        body_mosaic_model=body_model,  # type: ignore[arg-type]
        performance_mode=cfg.performance_mode,
        # restore_image filters to localized-blur detections before this config
        # reaches the orchestrator when the general mosaic pass is disabled.
        restore_general_enabled=cfg.restore_general_enabled or cfg.blur_rescue_enabled,
        face_backend=cfg.face_backend if cfg.face_enhancement_enabled else "off",
        blur_backend=cfg.blur_backend if cfg.blur_rescue_enabled else "off",
        face_fidelity=float(cfg.face_fidelity),
        enable_face_identity_lock=cfg.face_identity_lock_enabled,
        reference_face_path=cfg.reference_face_path,
        adapter_path=active_adapter,
        lora_strength=active_loras[0][1] if len(active_loras) == 1 else None,
        lora_modules=active_loras,
        unified_ltx_subject=body_model == "kiyo-ltx-v1.2",
    )


def build_identity_locked_orchestrator(
    cfg: ImageRestoreConfig,
) -> tuple[MultiSpecialistOrchestrator, Any | None]:
    """Construct an orchestrator wired with a ``FaceIdentityLocker`` when enabled.

    Callers own the returned locker and must call ``locker.close()`` in a
    ``finally`` block after restoration finishes.
    """
    identity_locker = None
    if cfg.face_identity_lock_enabled:
        from ..engines.face_identity import FaceIdentityConfig, FaceIdentityLocker

        identity_locker = FaceIdentityLocker(
            FaceIdentityConfig(
                swapper_backend="hyperswap_1a_256",
                allow_non_commercial_identity_models=cfg.allow_non_commercial_identity_models,
                face_fidelity=float(cfg.face_fidelity),
            )
        )
    return (
        MultiSpecialistOrchestrator(
            _multi_specialist_config(cfg),
            face_identity_refiner=identity_locker,
        ),
        identity_locker,
    )


def _default_orchestrator(cfg: ImageRestoreConfig) -> MultiSpecialistOrchestrator:
    if cfg.face_identity_lock_enabled:
        raise ValueError(
            "face_identity_lock_enabled needs an orchestrator built with a face_identity_refiner; "
            "pass orchestrator=... explicitly"
        )
    return MultiSpecialistOrchestrator(_multi_specialist_config(cfg))


def _remove_quietly(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def _result_to_json(result: ImageRestoreResult) -> dict[str, Any]:
    return {
        "input_path": result.input_path,
        "output_path": result.output_path,
        "width": result.width,
        "height": result.height,
        "clean_passthrough": result.clean_passthrough,
        "regions": [
            {"kind": region.kind, "box": list(region.box), "confidence": region.confidence}
            for region in result.regions
        ],
        "outside_mask_exact_verified": result.outside_mask_exact_verified,
        "outside_mask_max_abs_diff": result.outside_mask_max_abs_diff,
        "elapsed_seconds": result.elapsed_seconds,
        "performance_mode": result.performance_mode,
        "stage_timings": result.stage_timings,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m nirmal.restore.image_restorer",
        description="Restore pixelated, blurred, smudged, or face-mosaicked still images offline.",
    )
    parser.add_argument("--input", required=True, help="source PNG/JPEG/WebP/BMP/TIFF image")
    parser.add_argument("--output", required=True, help="new output path (never overwritten)")
    parser.add_argument(
        "--mode", choices=sorted(_PERFORMANCE_MODES), default="turbo_trt",
        help="performance mode (default: turbo_trt)",
    )
    parser.add_argument(
        "--output-format", choices=sorted(_OUTPUT_FORMATS), default="lossless",
        help="lossless refuses JPEG output; match_input allows q95 4:4:4 JPEG",
    )
    parser.add_argument("--threshold", type=float, default=0.35, help="detection threshold")
    parser.add_argument(
        "--face-backend", choices=sorted(_FACE_BACKENDS), default="auto",
        help="face restoration backend",
    )
    parser.add_argument("--no-face-enhancement", action="store_true", help="disable face restoration")
    parser.add_argument(
        "--no-general", action="store_true", help="disable general body/blur restoration"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    try:
        config = ImageRestoreConfig(
            performance_mode=args.mode,
            restore_general_enabled=not args.no_general,
            face_enhancement_enabled=not args.no_face_enhancement,
            face_backend=args.face_backend,
            detect_threshold=args.threshold,
            output_format=args.output_format,
        )
        result = restore_image(args.input, args.output, config=config)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(_result_to_json(result), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
