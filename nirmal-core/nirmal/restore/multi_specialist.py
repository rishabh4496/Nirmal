"""Sequential routing for mixed restoration regions.

The module keeps its optional detector and model imports lazy.  The public
orchestrator accepts small duck-typed adapters so the scanner and specialist
lanes can be developed independently while sharing one frame and ROI contract.
"""

from __future__ import annotations

import gc
import hashlib
import importlib
import inspect
import json
import logging
import math
import os
import tempfile
import time
import uuid
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from statistics import median
from typing import Any, Callable, Literal, Mapping, Protocol, Sequence


logger = logging.getLogger(__name__)


SpanKind = Literal[
    "face_mosaic",
    "localized_blur",
    "mosaic_ltx",
    "prior_demosaic_rescue",
    "clean_passthrough",
]
PositiveSpanKind = Literal[
    "face_mosaic", "localized_blur", "mosaic_ltx", "prior_demosaic_rescue"
]
Box = tuple[int, int, int, int]
_KIYO_MAX_TEMPORAL_BATCH_FRAMES = 32
_KIYO_FACE_CONTEXT_MIN_PX = 12
_KIYO_FACE_CONTEXT_RATIO = 0.10
_KIYO_FACE_CROP_MAX_SIDE = 768
_KIYO_FACE_CENTER_SMOOTH_RADIUS = 2
_LTX_FACE_TEMPORAL_BATCH_FRAMES = 96
_LTX_FACE_MIN_SIDE_PX = 360


@dataclass(frozen=True, slots=True)
class RegionPlan:
    """One typed, half-open ROI on one frame.

    ``feather_px`` expands the protection mask around the ROI.  An explicit
    full-frame boolean ``mask`` may be supplied by a detector that has a
    non-rectangular or feathered support mask; the rectangular box remains the
    portable sidecar representation.
    """

    kind: PositiveSpanKind
    box: Box
    confidence: float = 1.0
    feather_px: int = 0
    mask: Any = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.kind not in {
            "face_mosaic", "localized_blur", "mosaic_ltx", "prior_demosaic_rescue"
        }:
            raise ValueError(f"unsupported restoration kind: {self.kind!r}")
        if len(self.box) != 4 or any(type(value) is not int for value in self.box):
            raise TypeError("box must contain four integer half-open coordinates")
        x0, y0, x1, y1 = self.box
        if x0 < 0 or y0 < 0 or x1 <= x0 or y1 <= y0:
            raise ValueError("box must have positive area and non-negative coordinates")
        if not math.isfinite(float(self.confidence)) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be finite and in [0, 1]")
        if type(self.feather_px) is not int or self.feather_px < 0:
            raise ValueError("feather_px must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class FrameRegions:
    """All typed ROI plans for one frame, ordered by source pixel position."""

    frame_index: int
    regions: tuple[RegionPlan, ...] = ()
    shot_index: int = 0

    def __post_init__(self) -> None:
        if type(self.frame_index) is not int or self.frame_index < 0:
            raise ValueError("frame_index must be a non-negative integer")
        if type(self.shot_index) is not int or self.shot_index < 0:
            raise ValueError("shot_index must be a non-negative integer")
        if not all(isinstance(region, RegionPlan) for region in self.regions):
            raise TypeError("regions must contain RegionPlan values")

    @property
    def by_kind(self) -> Mapping[PositiveSpanKind, tuple[RegionPlan, ...]]:
        grouped: dict[PositiveSpanKind, list[RegionPlan]] = {}
        for region in self.regions:
            grouped.setdefault(region.kind, []).append(region)
        return {kind: tuple(values) for kind, values in grouped.items()}


def union_mask_for_frame(
    width: int,
    height: int,
    regions: FrameRegions | Sequence[RegionPlan] | Mapping[Any, Any],
):
    """Return the union of active ROI support as a ``height x width`` bool array."""

    if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
        raise ValueError("width and height must be positive integers")
    import numpy as np

    mask = np.zeros((height, width), dtype=np.bool_)
    if isinstance(regions, FrameRegions):
        values: list[RegionPlan] = list(regions.regions)
    elif isinstance(regions, Mapping):
        values = []
        for grouped_kind, grouped_values in regions.items():
            if isinstance(grouped_values, RegionPlan):
                values.append(grouped_values)
                continue
            if isinstance(grouped_values, Mapping) and "box" in grouped_values:
                grouped_values = (grouped_values,)
            for item in grouped_values:
                if isinstance(item, RegionPlan):
                    values.append(item)
                elif isinstance(item, Mapping) and "box" in item:
                    values.append(
                        RegionPlan(
                            _kind_value(item.get("kind", grouped_kind)),
                            tuple(int(value) for value in item["box"]),
                            float(item.get("confidence", item.get("score", 1.0))),
                            int(item.get("feather_px", 0)),
                            item.get("mask"),
                        )
                    )
    else:
        values = list(regions)

    for region in values:
        if not isinstance(region, RegionPlan):
            continue
        x0, y0, x1, y1 = region.box
        pad = region.feather_px
        x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
        x1, y1 = min(width, x1 + pad), min(height, y1 + pad)
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = True
        if region.mask is not None:
            explicit = np.asarray(region.mask, dtype=np.bool_)
            if explicit.shape != (height, width):
                raise ValueError("explicit ROI mask must match frame height and width")
            mask |= explicit
    return mask


def specialist_output_mask(
    width: int,
    height: int,
    frame_regions: FrameRegions,
    kinds: Sequence[PositiveSpanKind],
    *,
    protect_faces_from_blur: bool = False,
):
    """Build a stage mask while keeping restored face ROIs owned by the face stage."""
    active = tuple(region for region in frame_regions.regions if region.kind in kinds)
    mask = union_mask_for_frame(width, height, active)
    if protect_faces_from_blur and "localized_blur" in kinds:
        face_regions = tuple(
            region for region in frame_regions.regions if region.kind == "face_mosaic"
        )
        if face_regions:
            mask &= ~union_mask_for_frame(width, height, face_regions)
    return mask


@dataclass(frozen=True, slots=True)
class MultiSpecialistConfig:
    body_mosaic_model: Literal["kiyo-v4", "kiyo-ltx-v1.2"] = "kiyo-v4"
    weights_root: Path | None = None
    face_backend: Literal["auto", "codeformer", "gfpgan", "off"] = "auto"
    blur_backend: Literal[
        "auto", "restormer_defocus", "restormer_motion", "off"
    ] = "auto"
    preserve_outside_mask_exact: bool = True
    emit_sidecar_json: bool = True
    device: str = "cuda"
    temporal_batch_frames: int = 8
    face_temporal_batch_frames: int = 32
    output_encoding: Literal["lossless_rgb", "playable_h264"] = "lossless_rgb"
    unified_ltx_subject: bool = True
    ltx_window_frames: int = 65
    ltx_overlap_frames: int = 9
    ltx_seam_mode: Literal["single_owner", "cosine_blend"] = "single_owner"
    ltx_crop_margin_px: int = 64
    ltx_feather_px: int = 24
    ltx_strength: float = 1.05
    lora_strength: float | None = None
    lora_modules: tuple[tuple[str | Path, float], ...] = ()
    gpu_memory_cap_percent: int | None = None
    ltx_max_crop_dim: int = 832
    enable_face_identity_lock: bool = False
    performance_mode: Literal["turbo_trt", "balanced", "cinema"] = "cinema"
    restore_general_enabled: bool = True
    reference_face_path: str | Path | None = None
    reference_frame_index: int | None = None
    face_fidelity: float = 0.7
    adapter_path: str | Path | None = None
    vram_tier: str | None = None
    resident_model_limit: int | None = None
    use_ltx_daemon: bool = True

    def __post_init__(self) -> None:
        if self.performance_mode not in {"turbo_trt", "balanced", "cinema"}:
            raise ValueError("unsupported performance_mode")
        if type(self.restore_general_enabled) is not bool:
            raise TypeError("restore_general_enabled must be bool")
        if type(self.use_ltx_daemon) is not bool:
            raise TypeError("use_ltx_daemon must be bool")
        if self.reference_face_path is not None and not isinstance(self.reference_face_path, (str, Path)):
            raise TypeError("reference_face_path must be a string, Path, or None")
        if self.adapter_path is not None and not isinstance(self.adapter_path, (str, Path)):
            raise TypeError("adapter_path must be a string, Path, or None")
        if self.reference_frame_index is not None and (
            type(self.reference_frame_index) is not int or self.reference_frame_index < 0
        ):
            raise ValueError("reference_frame_index must be a non-negative integer or None")
        if isinstance(self.face_fidelity, bool) or not isinstance(self.face_fidelity, (int, float)) or not math.isfinite(float(self.face_fidelity)) or not 0.0 <= float(self.face_fidelity) <= 1.0:
            raise ValueError("face_fidelity must be finite and in [0, 1]")
        if self.vram_tier is not None and self.vram_tier not in {
            "TIER_6GB_RTX3060", "TIER_8GB", "TIER_12GB_RTX4070",
            "TIER_12GB", "TIER_16GB", "TIER_24GB_PLUS",
        }:
            raise ValueError("unsupported vram_tier")
        if self.resident_model_limit is not None and (
            type(self.resident_model_limit) is not int or self.resident_model_limit < 1
        ):
            raise ValueError("resident_model_limit must be a positive integer or None")
        if self.body_mosaic_model not in {"kiyo-v4", "kiyo-ltx-v1.2"}:
            raise ValueError("unsupported body_mosaic_model")
        if self.weights_root is not None:
            object.__setattr__(self, "weights_root", Path(self.weights_root).expanduser())
        if self.face_backend not in {"auto", "codeformer", "gfpgan", "off"}:
            raise ValueError("unsupported face_backend")
        if self.blur_backend not in {
            "auto", "restormer_defocus", "restormer_motion", "off"
        }:
            raise ValueError("unsupported blur_backend")
        if type(self.preserve_outside_mask_exact) is not bool:
            raise TypeError("preserve_outside_mask_exact must be bool")
        if type(self.emit_sidecar_json) is not bool:
            raise TypeError("emit_sidecar_json must be bool")
        if not isinstance(self.device, str) or not self.device.strip():
            raise ValueError("device must be a non-empty string")
        if type(self.temporal_batch_frames) is not int or self.temporal_batch_frames < 1:
            raise ValueError("temporal_batch_frames must be a positive integer")
        if type(self.face_temporal_batch_frames) is not int or self.face_temporal_batch_frames < 1:
            raise ValueError("face_temporal_batch_frames must be a positive integer")
        if self.output_encoding not in {"lossless_rgb", "playable_h264"}:
            raise ValueError("unsupported output_encoding")
        if type(self.unified_ltx_subject) is not bool:
            raise TypeError("unified_ltx_subject must be bool")
        if self.ltx_seam_mode not in {"single_owner", "cosine_blend"}:
            raise ValueError("unsupported ltx_seam_mode")
        if type(self.enable_face_identity_lock) is not bool:
            raise TypeError("enable_face_identity_lock must be bool")
        if type(self.ltx_window_frames) is not int or self.ltx_window_frames < 9:
            raise ValueError("ltx_window_frames must be an integer >= 9")
        if (
            type(self.ltx_overlap_frames) is not int
            or self.ltx_overlap_frames < 0
            or self.ltx_overlap_frames >= self.ltx_window_frames
        ):
            raise ValueError("ltx_overlap_frames must be in [0, ltx_window_frames - 1]")
        if type(self.ltx_crop_margin_px) is not int or self.ltx_crop_margin_px < 0:
            raise ValueError("ltx_crop_margin_px must be a non-negative integer")
        if type(self.ltx_feather_px) is not int or self.ltx_feather_px < 0:
            raise ValueError("ltx_feather_px must be a non-negative integer")
        if isinstance(self.ltx_strength, bool) or not isinstance(self.ltx_strength, (int, float)):
            raise TypeError("ltx_strength must be a finite number in [0.50, 1.40]")
        if not math.isfinite(float(self.ltx_strength)) or not 0.50 <= float(self.ltx_strength) <= 1.40:
            raise ValueError("ltx_strength must be finite and in [0.50, 1.40]")
        if self.lora_strength is not None and (
            isinstance(self.lora_strength, bool)
            or not isinstance(self.lora_strength, (int, float))
            or not math.isfinite(float(self.lora_strength))
            or not 0.0 <= float(self.lora_strength) <= 2.0
        ):
            raise ValueError("lora_strength must be finite and in [0, 2]")
        if not isinstance(self.lora_modules, (list, tuple)) or len(self.lora_modules) > 32:
            raise ValueError("lora_modules must contain at most 32 (path, strength) pairs")
        seen_lora_paths: set[str] = set()
        normalized_lora: list[tuple[str | Path, float]] = []
        for index, item in enumerate(self.lora_modules):
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError(f"lora_modules[{index}] must be a (path, strength) pair")
            path, strength = item
            if not isinstance(path, (str, Path)) or not str(path):
                raise ValueError(f"lora_modules[{index}] path must be a non-empty path")
            module_path = Path(path).expanduser()
            if not module_path.is_absolute():
                raise ValueError(f"lora_modules[{index}] path must be absolute")
            if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not math.isfinite(float(strength)) or not 0.0 <= float(strength) <= 2.0:
                raise ValueError(f"lora_modules[{index}] strength must be finite and in [0, 2]")
            key = os.path.normcase(os.path.normpath(str(module_path)))
            if key in seen_lora_paths:
                raise ValueError("lora_modules must not contain duplicate paths")
            seen_lora_paths.add(key)
            normalized_lora.append((path, float(strength)))
        object.__setattr__(self, "lora_modules", tuple(normalized_lora))
        if self.gpu_memory_cap_percent is not None and (
            type(self.gpu_memory_cap_percent) is not int or not 1 <= self.gpu_memory_cap_percent <= 90
        ):
            raise ValueError("gpu_memory_cap_percent must be an integer in [1, 90]")
        if type(self.ltx_max_crop_dim) is not int or self.ltx_max_crop_dim < 256 or self.ltx_max_crop_dim % 32 != 0:
            raise ValueError("ltx_max_crop_dim must be a multiple of 32 >= 256")


class FrameBatchRestorer(Protocol):
    """Duck-typed stage interface used by face and blur specialist clients."""

    def restore_batch(
        self,
        frames: Sequence[Any],
        regions: Sequence[FrameRegions],
        *,
        kind: PositiveSpanKind,
        cancel_check: Callable[[], bool] | None = None,
    ) -> Sequence[Any]: ...


@dataclass(frozen=True, slots=True)
class StageMetrics:
    name: str
    elapsed_seconds: float
    fps: float
    peak_vram_bytes: int | None
    frames_processed: int
    vram_cap_exceeded: bool = False


@dataclass(frozen=True, slots=True)
class MultiSpecialistReport:
    output_path: str
    sidecar_path: str | None
    frame_count: int
    stages: tuple[StageMetrics, ...]
    face_mosaic_frames: int
    localized_blur_frames: int
    mosaic_ltx_frames: int
    prior_demosaic_rescue_frames: int
    clean_passthrough_frames: int
    frame_pts_preserved: bool
    color_metadata_preserved: bool
    color_matrix_adapted_for_rgb: bool
    audio_packet_digest_equal: bool
    outside_mask_max_abs_diff: int | None
    stage_counts: Mapping[str, Mapping[str, int]] = field(default_factory=dict)
    vram_tier: str | None = None
    resident_model_limit: int = 1

    @property
    def stage_elapsed_seconds(self) -> Mapping[str, float]:
        return {stage.name: stage.elapsed_seconds for stage in self.stages}

    @property
    def stage_fps(self) -> Mapping[str, float]:
        return {stage.name: stage.fps for stage in self.stages}

    @property
    def stage_peak_vram_bytes(self) -> Mapping[str, int | None]:
        return {stage.name: stage.peak_vram_bytes for stage in self.stages}

    @property
    def stage_vram_cap_exceeded(self) -> Mapping[str, bool]:
        return {stage.name: stage.vram_cap_exceeded for stage in self.stages}


class RestorationCancelledError(RuntimeError):
    """Raised when cancellation is observed at a safe frame or batch boundary."""


@dataclass(frozen=True, slots=True)
class _MediaInfo:
    video_stream_index: int
    width: int
    height: int
    frame_rate: Any
    stream_time_base: Any
    color_metadata: Mapping[str, Any]


class MultiSpecialistOrchestrator:
    """Run scan, body, face, blur, and verified mux stages in sequence.

    Adapters may implement ``restore_batch(frames, regions, kind=...)`` and
    return full-size RGB uint8 frames.  The existing Kiyo clients are also
    supported through their ``restore(crops, ...)`` byte-buffer interface.
    """

    def __init__(
        self,
        config: MultiSpecialistConfig = MultiSpecialistConfig(),
        *,
        scanner: Any = None,
        body_restorer: Any = None,
        face_restorer: Any = None,
        blur_restorer: Any = None,
        face_identity_refiner: Any = None,
        ltx_restorer: Any = None,
        local_runtime: Any = None,
        memory_cleanup_hook: Callable[[], Any] | None = None,
    ) -> None:
        self.config = config
        self.scanner = scanner
        self._gpu_media_required = (
            config.performance_mode == "turbo_trt"
            and config.device.casefold().startswith("cuda")
        )
        self.body_restorer = body_restorer
        self.face_restorer = face_restorer
        self._default_face_uses_ltx = False
        self.blur_restorer = blur_restorer
        self.face_identity_refiner = face_identity_refiner
        self.ltx_restorer = ltx_restorer
        self.local_runtime = local_runtime
        self._memory_cleanup_hook = memory_cleanup_hook or _release_gpu_memory
        self.vram_tier, detected_limit = self._detect_vram_budget()
        if config.resident_model_limit is not None:
            if config.resident_model_limit > detected_limit:
                raise ValueError("resident_model_limit cannot exceed the detected VRAM tier budget")
            self.resident_model_limit = config.resident_model_limit
        else:
            self.resident_model_limit = detected_limit

    def _detect_vram_budget(self) -> tuple[str | None, int]:
        from nirmal.scheduler.resources import classify_vram_tier, resident_model_limit

        if self.config.vram_tier is not None:
            tier = self.config.vram_tier
            return tier, resident_model_limit(tier)
        try:
            torch = importlib.import_module("torch")
            device = torch.device(self.config.device)
            if device.type != "cuda" or not torch.cuda.is_available():
                return None, 1
            properties = torch.cuda.get_device_properties(device)
            tier = classify_vram_tier(int(properties.total_memory), str(properties.name))
            return tier, resident_model_limit(tier)
        except (ImportError, RuntimeError, TypeError, ValueError, AttributeError):
            return None, 1

    def run(
        self,
        input_path: str | Path,
        output_path: str | Path,
        *,
        scan_result: Any = None,
        regions: Sequence[FrameRegions] | Mapping[int, Any] | None = None,
        hard_cut_frames: Sequence[int] = (),
        job_id: str | None = None,
        cancel_check: Callable[[], bool] | None = None,
        progress_callback: Callable[[Mapping[str, Any]], Any] | None = None,
    ) -> MultiSpecialistReport:
        """Restore ``input_path`` to a new output and verify media invariants."""

        if self.config.enable_face_identity_lock and self.face_identity_refiner is None:
            raise ValueError(
                "enable_face_identity_lock requires a face_identity_refiner instance"
            )
        np = _require_numpy()
        av = _require_av()
        source = Path(input_path).resolve(strict=True)
        destination = Path(output_path).resolve()
        if source == destination:
            raise ValueError("input_path and output_path must be different files")
        destination.parent.mkdir(parents=True, exist_ok=True)
        sidecar = Path(str(destination) + ".nirmal-proof.json")
        if destination.exists():
            raise FileExistsError(f"refusing to overwrite existing output: {destination}")
        if self.config.emit_sidecar_json and sidecar.exists():
            raise FileExistsError(f"refusing to overwrite existing proof sidecar: {sidecar}")

        _check_cancel(cancel_check, "probe")
        media_info = _probe_video(av, source)
        temp_root = tempfile.TemporaryDirectory(prefix="nirmal-multispecialist-")
        temp_dir = Path(temp_root.name)
        original_path = temp_dir / "source.rgb"
        try:
            original_pts = _decode_to_rgb_spool(
                av,
                source,
                media_info,
                original_path,
                cancel_check,
                use_cuda=self._gpu_media_required,
            )
        except BaseException:
            temp_root.cleanup()
            raise
        frame_count = len(original_pts)
        if not frame_count:
            temp_root.cleanup()
            raise ValueError("input video contains no decodable video frames")
        original = np.memmap(
            original_path, mode="r", dtype=np.uint8,
            shape=(frame_count, media_info.height, media_info.width, 3),
        )

        cuts = tuple(sorted({int(value) for value in hard_cut_frames}))
        if any(value < 0 or value >= frame_count for value in cuts):
            _close_memmap(original)
            temp_root.cleanup()
            raise ValueError("hard-cut frame index is outside the source video")

        stages: list[StageMetrics] = []
        try:
            _reset_peak_vram(self.config.device)
            scan_started = time.perf_counter()
            _progress(progress_callback, "scan", 0, frame_count)
            if regions is None:
                if scan_result is None:
                    scan_result = self._scan(
                        source,
                        job_id=job_id or uuid.uuid4().hex,
                        cancel_check=cancel_check,
                        progress_callback=progress_callback,
                    )
                cuts = tuple(sorted(set(cuts) | set(_extract_hard_cuts(scan_result))))
                normalized_regions = _normalize_regions(
                    regions=_extract_region_source(scan_result),
                    frame_count=frame_count,
                    width=media_info.width,
                    height=media_info.height,
                    hard_cut_frames=cuts,
                )
            else:
                normalized_regions = _normalize_regions(
                    regions=regions,
                    frame_count=frame_count,
                    width=media_info.width,
                    height=media_info.height,
                    hard_cut_frames=cuts,
                )
            censor_fill = None
            if self.config.performance_mode == "turbo_trt" and self.blur_restorer is None and self.config.blur_backend != "off":
                censor_fill = _load_censor_inpainter(self.config)
                if censor_fill is not None:
                    from nirmal.restore.mosaic_recover import plan_turbo_censors

                    normalized_regions, censor_rects = plan_turbo_censors(
                        original, normalized_regions, cancel_check=cancel_check
                    )
            scan_elapsed = time.perf_counter() - scan_started
            stages.append(self._stage_metrics("scan_route", scan_elapsed, frame_count))
            _progress(progress_callback, "scan_route", frame_count, frame_count)
            self._cleanup_between_stages()

            current_path = original_path
            ltx_regions, specialist_regions = _partition_tier_regions(
                normalized_regions,
                width=media_info.width,
                height=media_info.height,
                performance_mode=self.config.performance_mode,
                restore_general_enabled=self.config.restore_general_enabled,
            )
            if not self.config.unified_ltx_subject:
                if self.config.performance_mode == "turbo_trt" and any(
                    region.kind == "prior_demosaic_rescue"
                    for item in normalized_regions
                    for region in item.regions
                ):
                    raise RuntimeError(
                        "Turbo prior-demosaic rescue requires unified LTX; "
                        "refusing to pass the blurry input through unchanged."
                    )
                ltx_regions = tuple(
                    FrameRegions(item.frame_index, (), item.shot_index) for item in normalized_regions
                )
                specialist_regions = _without_general_regions(
                    normalized_regions, enabled=self.config.restore_general_enabled
                )
            used_unified_ltx = False
            ltx_frame_indices: set[int] = set()
            ltx_windows: list[dict[str, Any]] = []
            restored_stage_frame_indices: dict[str, set[int]] = {
                "body_mosaic": set(),
                "face_mosaic": set(),
                "face_detail": set(),
                "localized_blur": set(),
            }
            ltx_active_frames = sum(1 for item in ltx_regions if item.regions)
            if self.config.unified_ltx_subject and ltx_active_frames > 0:
                _check_cancel(cancel_check, "unified_ltx_subject")
                started = time.perf_counter()
                _reset_peak_vram(self.config.device)
                try:
                    ltx_model = self._resolve_ltx_restorer()
                except Exception:
                    if self.config.performance_mode != "balanced":
                        raise
                    ltx_model = None
                    specialist_regions = _without_general_regions(
                        normalized_regions, enabled=self.config.restore_general_enabled
                    )
                if _supports_unified_ltx_restore(ltx_model):
                    next_path = temp_dir / "unified_ltx_subject.rgb"
                    try:
                        with self._ltx_session(ltx_model) as active_ltx:
                            frames_done, ltx_windows = self._run_unified_ltx_stage(
                                np=np,
                                input_path=current_path,
                                output_path=next_path,
                                original=original,
                                regions=ltx_regions,
                                restorer=active_ltx,
                                cancel_check=cancel_check,
                                progress_callback=progress_callback,
                            )
                    except Exception as exc:
                        if self.config.performance_mode != "balanced" or not _ltx_failure_is_fallback(exc):
                            raise
                        ltx_windows = []
                        specialist_regions = _without_general_regions(
                            normalized_regions, enabled=self.config.restore_general_enabled
                        )
                    else:
                        current_path = next_path
                        ltx_frame_indices.update(
                            item.frame_index for item in ltx_regions if item.regions
                        )
                        _record_restored_region_frames(
                            restored_stage_frame_indices, ltx_regions
                        )
                        used_unified_ltx = self.config.performance_mode == "cinema"
                        elapsed = time.perf_counter() - started
                        stages.append(self._stage_metrics("unified_ltx_subject", elapsed, frames_done))
                    finally:
                        _release_component(ltx_model)
                        self._cleanup_between_stages()
                elif self.config.performance_mode in {"cinema", "balanced"}:
                    specialist_regions = _without_general_regions(
                        normalized_regions, enabled=self.config.restore_general_enabled
                    )
                elif self.config.performance_mode == "turbo_trt" and ltx_active_frames:
                    raise RuntimeError(
                        "Turbo prior-demosaic rescue requires a unified LTX restorer; "
                        "refusing to pass the blurry input through unchanged."
                    )
                if ltx_model is not None:
                    del ltx_model

            if not used_unified_ltx:
                for name, kinds, restorer in (
                    (
                        "body_mosaic",
                        ("mosaic_ltx", "prior_demosaic_rescue"),
                        self._resolve_body_restorer,
                    ),
                    ("face_mosaic", ("face_mosaic",), self._resolve_face_restorer),
                    ("localized_blur", ("localized_blur",), self._resolve_blur_restorer),
                    ("face_detail", ("face_mosaic",), self._resolve_turbo_face_detail_restorer),
                ):
                    _check_cancel(cancel_check, name)
                    started = time.perf_counter()
                    _reset_peak_vram(self.config.device)
                    active_frames = sum(
                        1 for item in specialist_regions
                        if any(region.kind in kinds for region in item.regions)
                    )
                    stage_disabled = (
                        name == "face_mosaic" and self.config.face_backend == "off"
                    ) or (
                        name == "localized_blur" and self.config.blur_backend == "off"
                    ) or (
                        name == "face_detail"
                        and (
                            self.config.performance_mode != "turbo_trt"
                            or self.config.face_backend == "off"
                            or self.face_restorer is not None
                        )
                    )
                    if name == "face_detail" and (stage_disabled or not active_frames):
                        continue
                    model = restorer() if active_frames and not stage_disabled else None
                    if model is not None and name == "localized_blur" and censor_fill is not None:
                        from nirmal.restore.mosaic_recover import CensorAwareBlurRestorer

                        model = CensorAwareBlurRestorer(model, censor_fill, censor_rects)
                    if model is None:
                        frames_done = 0
                        elapsed = time.perf_counter() - started
                        stages.append(self._stage_metrics(name, elapsed, frames_done))
                        _progress(progress_callback, name, frame_count, frame_count)
                        self._cleanup_between_stages()
                        continue

                    next_path = temp_dir / f"{name}.rgb"
                    keep_loaded_state = (False, None)
                    try:
                        keep_loaded_state = _enable_body_keep_loaded(
                            model, enabled=name == "body_mosaic"
                        )
                        frames_done = self._run_specialist_stage(
                            np=np,
                            input_path=current_path,
                            output_path=next_path,
                            original=original,
                            regions=specialist_regions,
                            kinds=kinds,
                            restorer=model,
                            cancel_check=cancel_check,
                            progress_callback=progress_callback,
                            stage_name=name,
                        )
                        restored_stage_frame_indices[name].update(
                            item.frame_index
                            for item in specialist_regions
                            if any(region.kind in kinds for region in item.regions)
                        )
                    finally:
                        try:
                            _restore_body_keep_loaded(model, keep_loaded_state)
                        finally:
                            try:
                                _release_component(model)
                            finally:
                                del model
                                self._cleanup_between_stages()
                    current_path = next_path
                    elapsed = time.perf_counter() - started
                    stages.append(self._stage_metrics(name, elapsed, frames_done))

            if self.face_identity_refiner is not None or self.config.enable_face_identity_lock:
                _check_cancel(cancel_check, "face_identity_lock")
                started = time.perf_counter()
                _reset_peak_vram(self.config.device)
                refiner = self.face_identity_refiner
                next_path = temp_dir / "face_identity_lock.rgb"
                try:
                    frames_done = self._run_face_identity_stage(
                        np=np,
                        input_path=current_path,
                        output_path=next_path,
                        frame_count=frame_count,
                        height=media_info.height,
                        width=media_info.width,
                        regions=_without_general_regions(
                            normalized_regions, enabled=self.config.restore_general_enabled
                        ),
                        hard_cut_frames=cuts,
                        refiner=refiner,
                        cancel_check=cancel_check,
                        reference_face_path=self.config.reference_face_path,
                        reference_frame_index=self.config.reference_frame_index,
                    )
                finally:
                    try:
                        _release_component(refiner)
                    finally:
                        self._cleanup_between_stages()
                current_path = next_path
                elapsed = time.perf_counter() - started
                stages.append(self._stage_metrics("face_identity_lock", elapsed, frames_done))
        except BaseException:
            try:
                self._cleanup_between_stages()
            except Exception:
                pass
            _close_memmap(original)
            temp_root.cleanup()
            raise

        _check_cancel(cancel_check, "verified_mux")
        _reset_peak_vram(self.config.device)
        mux_started = time.perf_counter()
        final_map = np.memmap(
            current_path, mode="r", dtype=np.uint8,
            shape=(frame_count, media_info.height, media_info.width, 3),
        )
        try:
            if self.config.preserve_outside_mask_exact:
                protected_path = temp_dir / "protected.rgb"
                protected = np.memmap(
                    protected_path, mode="w+", dtype=np.uint8,
                    shape=(frame_count, media_info.height, media_info.width, 3),
                )
                try:
                    for frame_index, item in enumerate(normalized_regions):
                        _check_cancel(cancel_check, "exact_pixel_protection")
                        if frame_index in ltx_frame_indices:
                            active_mask = _effective_union_mask_for_frame(
                                np=np,
                                width=media_info.width,
                                height=media_info.height,
                                frame_regions=item,
                                expand_px=12,
                                feather_px=self.config.ltx_feather_px,
                            )
                        else:
                            active_mask = union_mask_for_frame(
                                media_info.width, media_info.height, item
                            )
                        result = np.asarray(final_map[frame_index]).copy()
                        result[~active_mask] = original[frame_index][~active_mask]
                        protected[frame_index] = result
                    protected.flush()
                finally:
                    _close_memmap(protected)
                _close_memmap(final_map)
                del final_map
                current_path = protected_path
                final_map = np.memmap(
                    current_path, mode="r", dtype=np.uint8,
                    shape=(frame_count, media_info.height, media_info.width, 3),
                )
        except BaseException:
            _close_memmap(final_map)
            _close_memmap(original)
            temp_root.cleanup()
            raise

        temp_output = destination.parent / f".{destination.stem}.{uuid.uuid4().hex}{destination.suffix}"
        try:
            mux_proof = _mux_and_verify(
                av=av,
                source=source,
                temp_output=temp_output,
                media_info=media_info,
                restored_frames=final_map,
                original_frames=original,
                frame_regions=normalized_regions,
                expected_pts=original_pts,
                preserve_exact=self.config.preserve_outside_mask_exact and self.config.output_encoding == "lossless_rgb",
                ltx_frame_indices=ltx_frame_indices,
                ltx_feather_px=self.config.ltx_feather_px,
                output_encoding=self.config.output_encoding,
                use_cuda_media=self._gpu_media_required,
                cancel_check=cancel_check,
            )
            os.replace(temp_output, destination)
        except BaseException:
            if temp_output.exists():
                temp_output.unlink()
            _close_memmap(final_map)
            _close_memmap(original)
            temp_root.cleanup()
            raise
        mux_elapsed = time.perf_counter() - mux_started
        stages.append(self._stage_metrics("verified_mux", mux_elapsed, frame_count))
        _progress(progress_callback, "verified_mux", frame_count, frame_count)

        per_kind = {
            kind: sum(
                1 for item in normalized_regions
                if any(region.kind == kind for region in item.regions)
            )
            for kind in (
                "face_mosaic", "localized_blur", "mosaic_ltx", "prior_demosaic_rescue"
            )
        }
        clean_count = sum(1 for item in normalized_regions if not item.regions)
        sidecar_path: str | None = None
        report = MultiSpecialistReport(
            output_path=str(destination),
            sidecar_path=str(sidecar) if self.config.emit_sidecar_json else None,
            frame_count=frame_count,
            stages=tuple(stages),
            face_mosaic_frames=per_kind["face_mosaic"],
            localized_blur_frames=per_kind["localized_blur"],
            mosaic_ltx_frames=per_kind["mosaic_ltx"],
            prior_demosaic_rescue_frames=per_kind["prior_demosaic_rescue"],
            clean_passthrough_frames=clean_count,
            frame_pts_preserved=mux_proof["frame_pts_preserved"],
            color_metadata_preserved=mux_proof["color_metadata_preserved"],
            color_matrix_adapted_for_rgb=mux_proof["color_matrix_adapted_for_rgb"],
            audio_packet_digest_equal=mux_proof["audio_packet_digest_equal"],
            outside_mask_max_abs_diff=mux_proof["outside_mask_max_abs_diff"],
            stage_counts=_stage_counts(normalized_regions, restored_stage_frame_indices),
            vram_tier=self.vram_tier,
            resident_model_limit=self.resident_model_limit,
        )
        _close_memmap(final_map)
        _close_memmap(original)
        temp_root.cleanup()
        if self.config.emit_sidecar_json:
            proof = _sidecar_payload(
                report=report,
                input_path=source,
                output_path=destination,
                regions=normalized_regions,
                stage_metrics=stages,
                mux_proof=mux_proof,
                width=media_info.width,
                height=media_info.height,
                effective_mask_expand_px=12 + self.config.ltx_feather_px,
                ltx_feather_px=self.config.ltx_feather_px,
                ltx_windows=ltx_windows,
                ltx_frame_indices=ltx_frame_indices,
                performance_mode=self.config.performance_mode,
                stage_counts=report.stage_counts,
                vram_tier=self.vram_tier,
                resident_model_limit=self.resident_model_limit,
            )
            sidecar.write_text(json.dumps(proof, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            sidecar_path = str(sidecar)
            report = replace(report, sidecar_path=sidecar_path)
        _progress(progress_callback, "done", frame_count, frame_count)
        return report

    def restore_frames_to_sink(
        self,
        frames: Sequence[Any],
        regions: Sequence[FrameRegions],
        frame_sink: Callable[[int, Any], Any],
        *,
        hard_cut_frames: Sequence[int] = (),
        cancel_check: Callable[[], bool] | None = None,
        progress_callback: Callable[[Mapping[str, Any]], Any] | None = None,
    ) -> Mapping[str, Any]:
        """Restore pre-scanned RGB frames and write each result to a caller sink.

        The caller owns frame decode, verified output, and muxing. This adapter
        only routes restoration work and emits in-order RGB frames.
        """
        if not callable(frame_sink):
            raise TypeError("frame_sink must be callable")
        if self.config.enable_face_identity_lock and self.face_identity_refiner is None:
            raise ValueError("enable_face_identity_lock requires a face_identity_refiner instance")
        np = _require_numpy()
        frame_count = len(frames)
        if frame_count == 0:
            if regions:
                raise ValueError("regions must be empty when no frames are provided")
            return {"frames_written": 0, "performance_mode": self.config.performance_mode}
        first = np.asarray(frames[0])
        if first.dtype != np.uint8 or first.ndim != 3 or first.shape[2] != 3:
            raise ValueError("frames must contain RGB uint8 HWC images")
        height, width = int(first.shape[0]), int(first.shape[1])
        if any(
            (frame := np.asarray(value)).dtype != np.uint8 or frame.shape != first.shape
            for value in frames
        ):
            raise ValueError("all frames must have the same RGB uint8 geometry")
        cuts = tuple(sorted({int(value) for value in hard_cut_frames}))
        if any(value < 0 or value >= frame_count for value in cuts):
            raise ValueError("hard-cut frame index is outside the frame sequence")
        normalized = _normalize_regions(
            regions=regions,
            frame_count=frame_count,
            width=width,
            height=height,
            hard_cut_frames=cuts,
        )
        if (self.config.lora_modules or self.config.adapter_path is not None) and (
            not self.config.unified_ltx_subject or self.config.body_mosaic_model != "kiyo-ltx-v1.2"
        ):
            logger.warning(
                "Enabled LTX LoRA adapters were not applied because this restoration route does not use unified LTX."
            )
        if not any(item.regions for item in normalized):
            for index, frame in enumerate(frames):
                _check_cancel(cancel_check, "clean_passthrough")
                frame_sink(index, np.asarray(frame))
            return {
                "frames_written": frame_count,
                "performance_mode": self.config.performance_mode,
                "lora_applied": False,
            }
        source_frames = [np.asarray(frame) for frame in frames]
        ltx_regions, specialist_regions = _partition_tier_regions(
            normalized,
            width=width,
            height=height,
            performance_mode=self.config.performance_mode,
            restore_general_enabled=self.config.restore_general_enabled,
        )
        if not self.config.unified_ltx_subject:
            if self.config.performance_mode == "turbo_trt" and any(
                region.kind == "prior_demosaic_rescue"
                for item in normalized
                for region in item.regions
            ):
                raise RuntimeError(
                    "Turbo prior-demosaic rescue requires unified LTX; "
                    "refusing to pass the blurry input through unchanged."
                )
            ltx_regions = tuple(
                FrameRegions(item.frame_index, (), item.shot_index) for item in normalized
            )
            specialist_regions = _without_general_regions(
                normalized, enabled=self.config.restore_general_enabled
            )
        restored_frames = [
            np.ascontiguousarray(frame).copy() if item.regions else frame
            for frame, item in zip(source_frames, normalized, strict=True)
        ]
        ltx_windows: list[dict[str, Any]] = []
        restored_stage_frame_indices: dict[str, set[int]] = {
            "body_mosaic": set(),
            "face_mosaic": set(),
            "face_detail": set(),
            "localized_blur": set(),
        }
        ltx_active = any(item.regions for item in ltx_regions) and self.config.unified_ltx_subject
        used_unified_ltx = False
        if ltx_active:
            _check_cancel(cancel_check, "unified_ltx_subject")
            try:
                ltx_model = self._resolve_ltx_restorer()
            except Exception:
                if self.config.performance_mode != "balanced":
                    raise
                ltx_model = None
                specialist_regions = _without_general_regions(
                    normalized, enabled=self.config.restore_general_enabled
                )
            if _supports_unified_ltx_restore(ltx_model):
                ltx_succeeded = False
                with tempfile.TemporaryDirectory(prefix="nirmal-v2-restore-") as temp_name:
                    source_path = Path(temp_name) / "source.rgb"
                    output_path = Path(temp_name) / "ltx.rgb"
                    source_map = np.memmap(
                        source_path, mode="w+", dtype=np.uint8,
                        shape=(len(restored_frames), height, width, 3),
                    )
                    try:
                        for index, frame in enumerate(restored_frames):
                            source_map[index] = frame
                        source_map.flush()
                        with self._ltx_session(ltx_model) as active_ltx:
                            _, ltx_windows = self._run_unified_ltx_stage(
                                np=np,
                                input_path=source_path,
                                output_path=output_path,
                                original=source_map,
                                regions=ltx_regions,
                                restorer=active_ltx,
                                cancel_check=cancel_check,
                                progress_callback=progress_callback,
                            )
                        output_map = np.memmap(
                            output_path, mode="r", dtype=np.uint8,
                            shape=(len(restored_frames), height, width, 3),
                        )
                        try:
                            restored_frames = [
                                np.asarray(output_map[index]).copy() if ltx_regions[index].regions else source_frames[index]
                                for index in range(len(restored_frames))
                            ]
                        finally:
                            _close_memmap(output_map)
                        ltx_succeeded = True
                    except Exception as exc:
                        if self.config.performance_mode != "balanced" or not _ltx_failure_is_fallback(exc):
                            raise
                        ltx_windows = []
                        specialist_regions = _without_general_regions(
                            normalized, enabled=self.config.restore_general_enabled
                        )
                    finally:
                        _close_memmap(source_map)
                        _release_component(ltx_model)
                        self._cleanup_between_stages()
                    used_unified_ltx = self.config.performance_mode == "cinema" and bool(ltx_windows)
                    if ltx_succeeded:
                        _record_restored_region_frames(restored_stage_frame_indices, ltx_regions)
            elif self.config.performance_mode in {"cinema", "balanced"}:
                specialist_regions = _without_general_regions(
                    normalized, enabled=self.config.restore_general_enabled
                )
            elif self.config.performance_mode == "turbo_trt" and ltx_active:
                raise RuntimeError(
                    "Turbo prior-demosaic rescue requires a unified LTX restorer; "
                    "refusing to pass the blurry input through unchanged."
                )
            if ltx_model is not None:
                del ltx_model

        if not used_unified_ltx:
            for name, kinds, resolver in (
                ("body_mosaic", ("mosaic_ltx", "prior_demosaic_rescue"), self._resolve_body_restorer),
                ("face_mosaic", ("face_mosaic",), self._resolve_face_restorer),
                ("localized_blur", ("localized_blur",), self._resolve_blur_restorer),
                ("face_detail", ("face_mosaic",), self._resolve_turbo_face_detail_restorer),
            ):
                active_indices = [
                    item.frame_index for item in specialist_regions
                    if any(region.kind in kinds for region in item.regions)
                ]
                if not active_indices or (name == "face_mosaic" and self.config.face_backend == "off"):
                    continue
                if name == "localized_blur" and self.config.blur_backend == "off":
                    continue
                model = resolver()
                if model is None:
                    continue
                keep_loaded_state = (False, None)
                try:
                    keep_loaded_state = _enable_body_keep_loaded(
                        model, enabled=name == "body_mosaic"
                    )
                    configured_batch_frames = (
                        max(
                            self.config.face_temporal_batch_frames,
                            int(getattr(model, "batch_frames", self.config.face_temporal_batch_frames)),
                        )
                        if name in {"face_mosaic", "face_detail"}
                        else self.config.temporal_batch_frames
                    )
                    batch_size = _specialist_temporal_batch_size(model, configured_batch_frames)
                    for batch_indices in _temporal_batches(
                        specialist_regions, kinds, batch_size
                    ):
                        _check_cancel(cancel_check, name)
                        source_batch = [restored_frames[index].copy() for index in batch_indices]
                        batch_regions = tuple(
                            FrameRegions(
                                index,
                                tuple(region for region in specialist_regions[index].regions if region.kind in kinds),
                                specialist_regions[index].shot_index,
                            )
                            for index in batch_indices
                        )
                        output_batch = _restore_batch(
                            model, source_batch, batch_regions,
                            kind=kinds[0], cancel_check=cancel_check,
                        )
                        for index, before, after, plan in zip(
                            batch_indices, source_batch, output_batch, batch_regions, strict=True
                        ):
                            image = np.asarray(after)
                            if image.shape != before.shape or image.dtype != np.uint8:
                                raise ValueError(f"{name} must return same-size RGB uint8 frames")
                            mask = specialist_output_mask(
                                width,
                                height,
                                specialist_regions[index],
                                kinds,
                                protect_faces_from_blur=(
                                    name == "localized_blur"
                                    and self.config.face_backend != "off"
                                ),
                            )
                            composite = np.ascontiguousarray(image).copy()
                            composite[~mask] = before[~mask]
                            restored_frames[index] = composite
                        _progress(progress_callback, name, len(batch_indices), len(active_indices))
                    restored_stage_frame_indices[name].update(active_indices)
                finally:
                    try:
                        _restore_body_keep_loaded(model, keep_loaded_state)
                    finally:
                        try:
                            _release_component(model)
                        finally:
                            self._cleanup_between_stages()

        if self.face_identity_refiner is not None or self.config.enable_face_identity_lock:
            refiner = self.face_identity_refiner
            method = (
                getattr(refiner, "refine", None)
                or getattr(refiner, "restore", None)
                or (refiner if callable(refiner) else None)
            )
            if method is None:
                raise TypeError("face_identity_refiner must be callable or expose refine()/restore()")
            try:
                refined = _invoke_supported(
                    method,
                    (
                        restored_frames,
                        _without_general_regions(
                            normalized, enabled=self.config.restore_general_enabled
                        ),
                    ),
                    {
                        "hard_cut_frames": cuts,
                        "cancel_check": cancel_check,
                        "reference_face_path": self.config.reference_face_path,
                        "reference_frame_index": self.config.reference_frame_index,
                    },
                )
                if refined is None or len(refined) != len(restored_frames):
                    raise ValueError("face_identity_refiner must return one RGB frame per input frame")
                restored_frames = [np.asarray(frame).copy() for frame in refined]
                if any(frame.dtype != np.uint8 or frame.shape != first.shape for frame in restored_frames):
                    raise ValueError("face_identity_refiner must return same-size RGB uint8 frames")
            finally:
                _release_component(refiner)
                self._cleanup_between_stages()

        for index, frame in enumerate(restored_frames):
            _check_cancel(cancel_check, "frame_sink")
            frame_sink(index, frame)
        return {
            "frames_written": len(restored_frames),
            "performance_mode": self.config.performance_mode,
            "ltx_windows": tuple(ltx_windows),
            "stage_counts": _stage_counts(normalized, restored_stage_frame_indices),
        }

    def restore_video(self, *args: Any, **kwargs: Any) -> MultiSpecialistReport:
        """Alias for callers that prefer a descriptive pipeline method name."""

        return self.run(*args, **kwargs)

    def _scan(
        self,
        source: Path,
        *,
        job_id: str,
        cancel_check: Callable[[], bool] | None,
        progress_callback: Callable[[Mapping[str, Any]], Any] | None,
    ) -> Any:
        scanner = self.scanner or _load_default_scanner(
            self.config.device,
            require_gpu=self._gpu_media_required,
        )
        if self._gpu_media_required:
            require_gpu_paths = getattr(scanner, "require_gpu_paths", None)
            if not callable(require_gpu_paths):
                raise RuntimeError(
                    "Turbo GPU scanning was required, but the configured scanner cannot enforce CUDA-only paths"
                )
            require_gpu_paths()
        method = getattr(scanner, "scan", None) or getattr(scanner, "scan_video", None)
        if method is None and callable(scanner):
            method = scanner
        if method is None:
            raise TypeError("scanner must be callable or expose scan()/scan_video()")
        try:
            return _invoke_supported(
                method,
                (source,),
                {
                    "job_id": job_id,
                    "device": self.config.device,
                    "cancel_check": cancel_check,
                    "control_callback": cancel_check,
                    "progress_callback": progress_callback,
                    "respect_hard_cuts": True,
                },
            )
        finally:
            _release_component(scanner)

    def _resolve_body_restorer(self) -> Any:
        if self.body_restorer is not None:
            return self.body_restorer
        return _call_loader_with_context(
            _load_default_body_restorer,
            self.config,
            runtime=self.local_runtime,
            weights_root=self.config.weights_root,
            force_kiyo=self.config.body_mosaic_model == "kiyo-v4",
        )

    def _resolve_ltx_restorer(self) -> Any:
        if self.ltx_restorer is not None:
            return self.ltx_restorer
        if self.body_restorer is not None:
            return self.body_restorer
        return _call_loader_with_context(
            _load_default_body_restorer,
            self.config,
            runtime=self.local_runtime,
            weights_root=self.config.weights_root,
            force_ltx=True,
        )

    def _ltx_session(self, restorer: Any) -> Any:
        persistent_session = getattr(restorer, "persistent_session", None)
        if self.config.use_ltx_daemon and callable(persistent_session):
            return persistent_session()
        return nullcontext(restorer)

    def _resolve_face_restorer(self) -> Any:
        if self.face_restorer is not None:
            return self.face_restorer
        if self.config.face_backend == "off":
            return None
        restorer = _load_default_face_restorer(
            self.config, runtime=self.local_runtime, weights_root=self.config.weights_root
        )
        self._default_face_uses_ltx = bool(
            getattr(restorer, "_nirmal_face_ltx_route", False)
        )
        return restorer

    def _resolve_turbo_face_detail_restorer(self) -> Any:
        """Load a separate face detail pass after the temporal Kiyo stage is released."""
        if (
            self.config.performance_mode != "turbo_trt"
            or self.config.face_backend == "off"
            or self.face_restorer is not None
        ):
            return None
        return _load_default_turbo_face_detail_restorer(
            self.config, runtime=self.local_runtime, weights_root=self.config.weights_root
        )

    def _resolve_blur_restorer(self) -> Any:
        if self.blur_restorer is not None:
            return self.blur_restorer
        if self.config.blur_backend == "off":
            return None
        return _load_default_blur_restorer(
            self.config, runtime=self.local_runtime, weights_root=self.config.weights_root
        )

    def _run_specialist_stage(
        self,
        *,
        np: Any,
        input_path: Path,
        output_path: Path,
        original: Any,
        regions: tuple[FrameRegions, ...],
        kinds: tuple[PositiveSpanKind, ...],
        restorer: Any,
        cancel_check: Callable[[], bool] | None,
        progress_callback: Callable[[Mapping[str, Any]], Any] | None,
        stage_name: str,
    ) -> int:
        frame_count = len(regions)
        input_frames = np.memmap(
            input_path, mode="r", dtype=np.uint8,
            shape=(frame_count, original.shape[1], original.shape[2], 3),
        )
        output_frames = np.memmap(
            output_path, mode="w+", dtype=np.uint8,
            shape=(frame_count, original.shape[1], original.shape[2], 3),
        )
        try:
            for index in range(frame_count):
                output_frames[index] = input_frames[index]

            configured_batch_frames = (
                max(
                    self.config.face_temporal_batch_frames,
                    int(getattr(restorer, "batch_frames", self.config.face_temporal_batch_frames)),
                )
                if stage_name in {"face_mosaic", "face_detail"}
                else self.config.temporal_batch_frames
            )
            batch_size = _specialist_temporal_batch_size(restorer, configured_batch_frames)
            batches = _temporal_batches(regions, kinds, batch_size)
            total_active = sum(len(batch) for batch in batches)
            processed = 0
            for batch_indices in batches:
                _check_cancel(cancel_check, stage_name)
                source_batch = [np.asarray(input_frames[index]).copy() for index in batch_indices]
                batch_regions = tuple(
                    FrameRegions(
                        frame_index=index,
                        shot_index=regions[index].shot_index,
                        regions=tuple(
                            region for region in regions[index].regions if region.kind in kinds
                        ),
                    )
                    for index in batch_indices
                )
                restored_batch = _restore_batch(
                    restorer,
                    source_batch,
                    batch_regions,
                    kind=kinds[0] if len(kinds) == 1 else "mosaic_ltx",
                    cancel_check=cancel_check,
                )
                if len(restored_batch) != len(batch_indices):
                    raise ValueError(f"{stage_name} restorer returned a different frame count")
                for frame_index, before, after, plan in zip(
                    batch_indices, source_batch, restored_batch, batch_regions, strict=True
                ):
                    image = np.asarray(after)
                    if image.shape != before.shape or image.dtype != np.uint8:
                        raise ValueError(
                            f"{stage_name} restorer must return same-size RGB uint8 frames"
                        )
                    stage_mask = specialist_output_mask(
                        image.shape[1],
                        image.shape[0],
                        regions[frame_index],
                        kinds,
                        protect_faces_from_blur=(
                            stage_name == "localized_blur"
                            and self.config.face_backend != "off"
                        ),
                    )
                    composite = np.ascontiguousarray(image).copy()
                    composite[~stage_mask] = before[~stage_mask]
                    output_frames[frame_index] = composite
                    processed += 1
                    _progress(progress_callback, stage_name, processed, total_active)
            output_frames.flush()
            return processed
        finally:
            try:
                output_frames.flush()
            except Exception:
                pass
            _close_memmap(output_frames)
            _close_memmap(input_frames)

    def _run_unified_ltx_stage(
        self,
        *,
        np: Any,
        input_path: Path,
        output_path: Path,
        original: Any,
        regions: tuple[FrameRegions, ...],
        restorer: Any,
        cancel_check: Callable[[], bool] | None,
        progress_callback: Callable[[Mapping[str, Any]], Any] | None,
    ) -> tuple[int, list[dict[str, Any]]]:
        """Run unified, hard-cut-protected, lead-conditioned LTX windows over all degraded ROIs."""
        frame_count = len(regions)
        height, width = int(original.shape[1]), int(original.shape[2])
        input_frames = np.memmap(
            input_path, mode="r", dtype=np.uint8,
            shape=(frame_count, height, width, 3),
        )
        output_frames = np.memmap(
            output_path, mode="w+", dtype=np.uint8,
            shape=(frame_count, height, width, 3),
        )
        try:
            for index in range(frame_count):
                output_frames[index] = input_frames[index]

            # Group contiguous positive frames strictly by shot_index.
            segments: list[list[int]] = []
            current: list[int] = []
            current_shot: int | None = None
            for item in regions:
                if not item.regions:
                    if current:
                        segments.append(current)
                        current = []
                    current_shot = None
                    continue
                if current and (item.shot_index != current_shot or item.frame_index != current[-1] + 1):
                    segments.append(current)
                    current = []
                current_shot = item.shot_index
                current.append(item.frame_index)
            if current:
                segments.append(current)

            win_len = self.config.ltx_window_frames
            overlap = self.config.ltx_overlap_frames
            step = max(1, win_len - overlap)
            feather_px = self.config.ltx_feather_px
            margin_px = self.config.ltx_crop_margin_px
            total_active = sum(len(seg) for seg in segments)
            processed_frames: set[int] = set()
            ltx_windows: list[dict[str, Any]] = []

            for segment_index, segment in enumerate(segments):
                windows: list[list[int]] = []
                pos = 0
                while pos < len(segment):
                    chunk = segment[pos : pos + win_len]
                    windows.append(chunk)
                    if pos + win_len >= len(segment):
                        break
                    pos += step

                prev_restored_full: dict[int, Any] = {}
                for win_idx, win_indices in enumerate(windows):
                    _check_cancel(cancel_check, "unified_ltx_subject")
                    crop_box = _window_aligned_crop_box(
                        [regions[fi] for fi in win_indices],
                        width=width,
                        height=height,
                        margin_px=margin_px,
                        align=32,
                    )
                    cx0, cy0, cx1, cy1 = crop_box
                    crop_w, crop_h = cx1 - cx0, cy1 - cy0
                    # Deep temporal restorers receive native 1:1 mosaic samples. The
                    # ROI is bounded by its context crop; it is never pre-smoothed or
                    # downscaled before Kiyo/LTX sees the block grid.
                    scale_h, scale_w = _clamped_aligned_dims(
                        crop_h, crop_w, max_dim=self.config.ltx_max_crop_dim
                    )

                    overlap_indices = [fi for fi in win_indices if fi in prev_restored_full]
                    src_crops = [
                        np.ascontiguousarray(
                            _resize_lanczos(
                                input_frames[fi][cy0:cy1, cx0:cx1], scale_h, scale_w
                            )
                        )
                        for fi in win_indices
                    ]
                    crop_stack = np.ascontiguousarray(np.stack(src_crops))
                    roi_masks = np.ascontiguousarray(
                        np.stack(
                            [
                                _resize_float_mask(
                                    _soft_union_mask_for_frame(
                                        np=np,
                                        width=width,
                                        height=height,
                                        frame_regions=regions[fi],
                                        feather_px=feather_px,
                                        expand_px=12,
                                    )[cy0:cy1, cx0:cx1],
                                    scale_h,
                                    scale_w,
                                )
                                for fi in win_indices
                            ]
                        ),
                        dtype=np.float32,
                    )
                    call_strength = self.config.ltx_strength

                    lead_stack = None
                    if win_idx > 0 and overlap_indices:
                        lead_crops = [
                            np.ascontiguousarray(
                                _resize_lanczos(
                                    prev_restored_full[fi][cy0:cy1, cx0:cx1],
                                    scale_h,
                                    scale_w,
                                )
                            )
                            for fi in overlap_indices
                        ]
                        lead_stack = np.ascontiguousarray(np.stack(lead_crops))

                    restored_list, runtime_report = _restore_ltx_window_with_oom_tiles(
                        restorer,
                        crop_stack,
                        lead_stack=lead_stack,
                        roi_masks=roi_masks,
                        strength=call_strength,
                        adapter_path=self.config.adapter_path,
                        lora_strength=self.config.lora_strength,
                        lora_modules=self.config.lora_modules,
                        gpu_memory_cap_percent=self.config.gpu_memory_cap_percent,
                    )

                    raw_restored_full: dict[int, Any] = {}
                    for local_i, fi in enumerate(win_indices):
                        patch = np.asarray(restored_list[local_i])
                        if patch.shape != (scale_h, scale_w, 3) or patch.dtype != np.uint8:
                            raise ValueError(
                                "deep temporal restorer must preserve the clamped RGB crop geometry"
                            )
                        if (scale_h, scale_w) != (crop_h, crop_w):
                            patch = _resize_lanczos(patch, crop_h, crop_w)
                        full_restored = np.asarray(input_frames[fi]).copy()
                        full_restored[cy0:cy1, cx0:cx1] = patch
                        raw_restored_full[fi] = full_restored

                    cutover_frame = (
                        _select_ltx_seam_cut(
                            overlap_indices,
                            source_frames=input_frames,
                            previous_restored=prev_restored_full,
                            current_restored=raw_restored_full,
                        )
                        if self.config.ltx_seam_mode == "single_owner"
                        else None
                    )
                    ltx_windows.append({
                        "segment_index": segment_index,
                        "window_index": win_idx,
                        "frame_indices": list(win_indices),
                        "crop_box": list(crop_box),
                        "scale_hw": [scale_h, scale_w],
                        "scale_x": 1.0,
                        "scale_y": 1.0,
                        "cutover_frame": cutover_frame,
                        "seam_mode": self.config.ltx_seam_mode,
                        "runtime": dict(runtime_report) if isinstance(runtime_report, Mapping) else {},
                    })

                    next_restored_full: dict[int, Any] = {}
                    n_overlap = len(overlap_indices)
                    for local_i, fi in enumerate(win_indices):
                        full_restored = raw_restored_full[fi]

                        if (
                            self.config.ltx_seam_mode == "single_owner"
                            and fi in prev_restored_full
                            and cutover_frame is not None
                            and fi < cutover_frame
                        ):
                            # One whole window owns each frame; never double-expose a seam.
                            full_restored = prev_restored_full[fi]
                        elif (
                            self.config.ltx_seam_mode == "cosine_blend"
                            and fi in prev_restored_full
                            and n_overlap > 0
                        ):
                            # Explicit compatibility mode for the former cosine seam.
                            ov_pos = overlap_indices.index(fi)
                            alpha_t = 0.5 - 0.5 * math.cos(math.pi * (ov_pos + 0.5) / n_overlap)
                            blended_full = (
                                prev_restored_full[fi].astype(np.float32) * (1.0 - alpha_t)
                                + full_restored.astype(np.float32) * alpha_t
                            )
                            full_restored = np.clip(np.rint(blended_full), 0, 255).astype(np.uint8)

                        # Smooth feathered spatial composite over the frame's detected ROI union
                        soft_mask = _soft_union_mask_for_frame(
                            np=np,
                            width=width,
                            height=height,
                            frame_regions=regions[fi],
                            feather_px=feather_px,
                            expand_px=12,
                        )
                        orig_frame = np.asarray(input_frames[fi])
                        active = soft_mask > 0.0
                        composited = orig_frame.copy()
                        if np.any(active):
                            a = soft_mask[..., None]
                            mix = orig_frame.astype(np.float32) * (1.0 - a) + full_restored.astype(np.float32) * a
                            composited[active] = np.clip(np.rint(mix[active]), 0, 255).astype(np.uint8)

                        output_frames[fi] = composited
                        # The next window's lead must be raw LTX output, before mask feathering.
                        next_restored_full[fi] = raw_restored_full[fi]
                        processed_frames.add(fi)
                        _progress(progress_callback, "unified_ltx_subject", len(processed_frames), total_active)

                    # Retain only the tail frames needed for the next window's overlap/lead
                    tail_keep = set(win_indices[-max(1, overlap) :])
                    prev_restored_full = {k: v for k, v in next_restored_full.items() if k in tail_keep}

            output_frames.flush()
            return len(processed_frames), ltx_windows
        finally:
            try:
                output_frames.flush()
            except Exception:
                pass
            _close_memmap(output_frames)
            _close_memmap(input_frames)

    def _run_face_identity_stage(
        self,
        *,
        np: Any,
        input_path: Path,
        output_path: Path,
        frame_count: int,
        height: int,
        width: int,
        regions: tuple[FrameRegions, ...],
        hard_cut_frames: Sequence[int],
        refiner: Any,
        cancel_check: Callable[[], bool] | None,
        reference_face_path: str | Path | None = None,
        reference_frame_index: int | None = None,
    ) -> int:
        """Run the optional identity refiner in its own sequential frame stage."""
        input_frames = np.memmap(
            input_path, mode="r", dtype=np.uint8,
            shape=(frame_count, height, width, 3),
        )
        output_frames = np.memmap(
            output_path, mode="w+", dtype=np.uint8,
            shape=(frame_count, height, width, 3),
        )
        try:
            method = (
                getattr(refiner, "refine", None)
                or getattr(refiner, "restore", None)
                or (refiner if callable(refiner) else None)
            )
            if method is None:
                raise TypeError(
                    "face_identity_refiner must be callable or expose refine()/restore()"
                )
            refined = _invoke_supported(
                method,
                (input_frames, regions),
                {
                    "hard_cut_frames": tuple(hard_cut_frames),
                    "cancel_check": cancel_check,
                    "reference_face_path": reference_face_path,
                    "reference_frame_index": reference_frame_index,
                },
            )
            if refined is None or len(refined) != frame_count:
                raise ValueError(
                    "face_identity_refiner must return one RGB frame per input frame"
                )
            for frame_index, value in enumerate(refined):
                _check_cancel(cancel_check, "face_identity_lock")
                frame = np.asarray(value)
                if frame.shape != (height, width, 3) or frame.dtype != np.uint8:
                    raise ValueError(
                        "face_identity_refiner must return same-size RGB uint8 frames"
                    )
                output_frames[frame_index] = frame
            output_frames.flush()
            return frame_count
        finally:
            try:
                output_frames.flush()
            except Exception:
                pass
            _close_memmap(output_frames)
            _close_memmap(input_frames)

    def _cleanup_between_stages(self) -> None:
        self._memory_cleanup_hook()

    def _stage_metrics(self, name: str, elapsed: float, frames: int) -> StageMetrics:
        vram: int | None = None
        vram_cap_exceeded = False
        try:
            torch = importlib.import_module("torch")
            device = torch.device(self.config.device)
            if device.type == "cuda" and torch.cuda.is_available():
                vram = int(torch.cuda.max_memory_reserved(device))
                total_vram = int(torch.cuda.get_device_properties(device).total_memory)
                cap_percent = self.config.gpu_memory_cap_percent
                effective_cap_percent = cap_percent
                cap_bytes = (
                    int(total_vram * cap_percent / 100.0)
                    if cap_percent is not None
                    else None
                )
                if self.vram_tier == "TIER_6GB_RTX3060":
                    from nirmal.scheduler.resources import LOW_VRAM_THRESHOLD_BYTES

                    profile_percent = cap_percent if cap_percent is not None else 90
                    effective_cap_percent = profile_percent
                    profile_cap_bytes = int(LOW_VRAM_THRESHOLD_BYTES * profile_percent / 100.0)
                    cap_bytes = min(cap_bytes, profile_cap_bytes) if cap_bytes is not None else profile_cap_bytes
                if cap_bytes is not None and vram > cap_bytes:
                    vram_cap_exceeded = True
                    logger.warning(
                        "GPU specialist stage exceeded its configured VRAM cap.",
                        extra={
                            "stage": name,
                            "vram_cap_exceeded": True,
                            "peak_vram_bytes": vram,
                            "vram_cap_bytes": cap_bytes,
                            "gpu_memory_cap_percent": effective_cap_percent,
                            "vram_tier": self.vram_tier,
                        },
                    )
        except Exception:
            vram = None
        return StageMetrics(
            name=name,
            elapsed_seconds=max(0.0, float(elapsed)),
            fps=(float(frames) / elapsed) if elapsed > 0 and frames > 0 else 0.0,
            peak_vram_bytes=vram,
            frames_processed=frames,
            vram_cap_exceeded=vram_cap_exceeded,
        )


def _require_numpy() -> Any:
    try:
        return importlib.import_module("numpy")
    except ImportError as exc:
        raise RuntimeError("NumPy is required by the multi-specialist pipeline") from exc


def _require_av() -> Any:
    try:
        return importlib.import_module("av")
    except ImportError as exc:
        raise RuntimeError("PyAV is required for multi-specialist video processing") from exc


def _release_gpu_memory() -> None:
    gc.collect()
    try:
        torch = importlib.import_module("torch")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        # CPU-only unit tests and installations without torch still collect Python
        # objects.  Real CUDA workers load torch in their own stage runtime.
        pass


def _reset_peak_vram(device: str) -> None:
    try:
        torch = importlib.import_module("torch")
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)
    except Exception:
        pass


def _close_memmap(value: Any) -> None:
    mapping = getattr(value, "_mmap", None)
    if mapping is not None:
        try:
            mapping.close()
        except (BufferError, OSError, ValueError):
            pass


def _release_component(component: Any) -> None:
    """Ask a stage client to free owned model/process resources, if supported."""

    for method_name in ("release", "unload", "close"):
        method = getattr(component, method_name, None)
        if callable(method):
            method()
            return


def _enable_body_keep_loaded(restorer: Any, *, enabled: bool) -> tuple[bool, Any]:
    if not enabled:
        return False, None
    try:
        previous = getattr(restorer, "keep_loaded")
    except AttributeError:
        return False, None
    setattr(restorer, "keep_loaded", True)
    return True, previous


def _restore_body_keep_loaded(restorer: Any, state: tuple[bool, Any]) -> None:
    should_restore, previous = state
    if should_restore:
        setattr(restorer, "keep_loaded", previous)


def _check_cancel(cancel_check: Callable[[], bool] | None, stage: str) -> None:
    if cancel_check is not None and cancel_check():
        raise RestorationCancelledError(f"multi-specialist run cancelled during {stage}")


def _progress(
    callback: Callable[[Mapping[str, Any]], Any] | None,
    stage: str,
    completed: int,
    total: int,
) -> None:
    if callback is not None:
        callback({"stage": stage, "completed": int(completed), "total": int(total)})


def _probe_video(av: Any, path: Path) -> _MediaInfo:
    with av.open(str(path), mode="r") as container:
        stream = next((item for item in container.streams if item.type == "video"), None)
        if stream is None:
            raise ValueError("input media has no video stream")
        context = stream.codec_context
        color = {
            name: getattr(context, name, None)
            for name in ("colorspace", "color_primaries", "color_trc", "color_range", "chroma_location")
        }
        return _MediaInfo(
            video_stream_index=int(stream.index),
            width=int(context.width or stream.width),
            height=int(context.height or stream.height),
            frame_rate=stream.average_rate or stream.base_rate or stream.guessed_rate,
            stream_time_base=stream.time_base,
            color_metadata=color,
        )


def _decode_to_rgb_spool(
    av: Any,
    path: Path,
    info: _MediaInfo,
    spool_path: Path,
    cancel_check: Callable[[], bool] | None,
    *,
    use_cuda: bool = False,
) -> tuple[Fraction | None, ...]:
    pts: list[Fraction | None] = []
    container = _open_video_container(av, path, use_cuda=use_cuda)
    with container, spool_path.open("wb") as raw:
        stream = next((item for item in container.streams if item.index == info.video_stream_index), None)
        if stream is None:
            raise ValueError("video stream disappeared while decoding input")
        for frame in container.decode(streams=stream.index):
            _check_cancel(cancel_check, "source_decode")
            if frame.width != info.width or frame.height != info.height:
                raise ValueError("variable frame dimensions are unsupported by the RGB spool")
            rgb = frame.to_ndarray(format="rgb24")
            raw.write(rgb.tobytes(order="C"))
            time_base = frame.time_base or stream.time_base
            pts.append(Fraction(int(frame.pts) * time_base) if frame.pts is not None and time_base else None)
    return tuple(pts)


def _open_video_container(av: Any, path: Path, *, use_cuda: bool):
    """Open a reader with CUDA decode and no software retry when requested."""
    if not use_cuda:
        return av.open(str(path), mode="r")
    try:
        hwaccel = av.codec.hwaccel.HWAccel(
            device_type="cuda",
            allow_software_fallback=False,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Turbo requires CUDA video decode; HWAccel setup failed ({type(exc).__name__})"
        ) from exc
    try:
        return av.open(str(path), mode="r", hwaccel=hwaccel)
    except Exception as exc:
        raise RuntimeError(
            f"Turbo CUDA video decode failed for {path}; software fallback is disabled"
        ) from exc


def _extract_hard_cuts(scan_result: Any) -> tuple[int, ...]:
    if scan_result is None:
        return ()
    values = getattr(scan_result, "hard_cut_frames", ())
    return tuple(int(value) for value in values)


def _extract_region_source(scan_result: Any) -> Any:
    if scan_result is None:
        return ()
    direct = getattr(scan_result, "regions", None)
    if direct is not None:
        return direct
    manifest = getattr(scan_result, "manifest", None)
    if manifest is not None and getattr(manifest, "spans", None) is not None:
        return manifest.spans
    return scan_result


def _kind_value(value: Any) -> str:
    return str(getattr(value, "value", value))


def _box_tuple(box: Any, width: int, height: int) -> Box:
    if hasattr(box, "x0"):
        raw = (box.x0, box.y0, box.x1, box.y1)
    elif isinstance(box, Mapping):
        raw = (box["x0"], box["y0"], box["x1"], box["y1"])
    else:
        raw = tuple(box)
    if len(raw) != 4:
        raise ValueError("detector ROI must have four coordinates")
    x0 = max(0, min(width, math.floor(float(raw[0]))))
    y0 = max(0, min(height, math.floor(float(raw[1]))))
    x1 = max(0, min(width, math.ceil(float(raw[2]))))
    y1 = max(0, min(height, math.ceil(float(raw[3]))))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("detector ROI does not intersect the source frame")
    return (x0, y0, x1, y1)


def _region_from(value: Any, default_kind: str, width: int, height: int) -> RegionPlan:
    if isinstance(value, RegionPlan):
        box = _box_tuple(value.box, width, height)
        return RegionPlan(value.kind, box, value.confidence, value.feather_px, value.mask)
    if isinstance(value, Mapping):
        kind = _kind_value(value.get("kind", default_kind))
        box_value = value.get("box", value)
        confidence = float(value.get("confidence", value.get("score", 1.0)))
        feather = int(value.get("feather_px", 0))
        mask = value.get("mask")
    else:
        kind = _kind_value(getattr(value, "kind", default_kind))
        box_value = getattr(value, "box", value)
        confidence = float(getattr(value, "confidence", getattr(value, "score", 1.0)))
        feather = int(getattr(value, "feather_px", 0))
        mask = getattr(value, "mask", None)
    if kind == "clean_passthrough":
        raise ValueError("clean_passthrough is represented by an empty FrameRegions")
    return RegionPlan(kind, _box_tuple(box_value, width, height), confidence, feather, mask)


def _normalize_regions(
    *,
    regions: Any,
    frame_count: int,
    width: int,
    height: int,
    hard_cut_frames: Sequence[int],
) -> tuple[FrameRegions, ...]:
    per_frame: list[list[RegionPlan]] = [[] for _ in range(frame_count)]
    if isinstance(regions, Mapping):
        for raw_index, value in regions.items():
            frame_index = int(raw_index)
            if not 0 <= frame_index < frame_count:
                raise ValueError(f"region frame index {frame_index} is outside the source")
            candidates = value.regions if isinstance(value, FrameRegions) else value
            if isinstance(candidates, Mapping):
                grouped: list[Any] = []
                for kind, group_values in candidates.items():
                    if isinstance(group_values, RegionPlan):
                        group_values = (group_values,)
                    elif isinstance(group_values, Mapping) and "box" in group_values:
                        group_values = (group_values,)
                    for group_value in group_values:
                        if isinstance(group_value, Mapping):
                            grouped.append({"kind": _kind_value(kind), **group_value})
                        else:
                            grouped.append({"kind": _kind_value(kind), "box": group_value})
                candidates = grouped
            if isinstance(candidates, RegionPlan):
                candidates = (candidates,)
            for candidate in candidates:
                per_frame[frame_index].append(_region_from(candidate, "mosaic_ltx", width, height))
    else:
        values = tuple(regions or ())
        if values and all(isinstance(item, FrameRegions) for item in values):
            for item in values:
                if item.frame_index >= frame_count:
                    raise ValueError("FrameRegions index is outside the source")
                per_frame[item.frame_index].extend(
                    _region_from(region, "mosaic_ltx", width, height) for region in item.regions
                )
        else:
            for span in values:
                kind = _kind_value(getattr(span, "kind", "mosaic_ltx"))
                confidence = float(getattr(span, "confidence", 1.0))
                feather_px = int(getattr(span, "feather_px", 0))
                if kind == "clean_passthrough":
                    continue
                rois = getattr(span, "rois", None)
                if rois is None and isinstance(span, Mapping):
                    rois = span.get("rois", ())
                    kind = _kind_value(span.get("kind", kind))
                    confidence = float(span.get("confidence", span.get("score", confidence)))
                    feather_px = int(span.get("feather_px", feather_px))
                for roi_item in rois or ():
                    if isinstance(roi_item, tuple) and len(roi_item) == 2:
                        frame_index, box = roi_item
                    elif isinstance(roi_item, Mapping):
                        frame_index = roi_item.get("frame_index", roi_item.get("frame"))
                        box = roi_item.get("box", roi_item)
                    else:
                        frame_index = getattr(roi_item, "frame_index", getattr(roi_item, "frame", None))
                        box = getattr(roi_item, "box", roi_item)
                    if frame_index is None:
                        raise ValueError("span ROI is missing its frame index")
                    frame_index = int(frame_index)
                    if not 0 <= frame_index < frame_count:
                        raise ValueError("span ROI frame index is outside the source")
                    per_frame[frame_index].append(
                        _region_from(
                            {
                                "kind": kind,
                                "box": box,
                                "confidence": confidence,
                                "feather_px": feather_px,
                            },
                            kind,
                            width,
                            height,
                        )
                    )
                if not rois:
                    start = int(getattr(span, "start_frame", -1))
                    end = int(getattr(span, "end_frame", -1))
                    if isinstance(span, Mapping):
                        start = int(span.get("start_frame", start))
                        end = int(span.get("end_frame", end))
                    if start >= 0 and end >= start and kind in {
                        "face_mosaic", "localized_blur", "mosaic_ltx", "prior_demosaic_rescue"
                    }:
                        raise ValueError(f"positive span {start}:{end} has no per-frame ROI boxes")

    cuts = tuple(sorted(set(int(value) for value in hard_cut_frames)))
    normalized: list[FrameRegions] = []
    for frame_index, frame_regions in enumerate(per_frame):
        ordered = tuple(sorted(
            frame_regions,
            key=lambda item: (item.kind, item.box[1], item.box[0], item.box[3], item.box[2]),
        ))
        shot_index = sum(1 for cut in cuts if cut <= frame_index)
        normalized.append(FrameRegions(frame_index, ordered, shot_index))
    return tuple(normalized)


def _without_general_regions(
    regions: Sequence[FrameRegions], *, enabled: bool
) -> tuple[FrameRegions, ...]:
    if enabled:
        return tuple(regions)
    return tuple(
        FrameRegions(
            item.frame_index,
            tuple(region for region in item.regions if region.kind == "face_mosaic"),
            item.shot_index,
        )
        for item in regions
    )


def _record_restored_region_frames(
    restored: dict[str, set[int]], regions: Sequence[FrameRegions]
) -> None:
    for item in regions:
        kinds = {region.kind for region in item.regions}
        if kinds.intersection({"mosaic_ltx", "prior_demosaic_rescue"}):
            restored["body_mosaic"].add(item.frame_index)
        if "face_mosaic" in kinds:
            restored["face_mosaic"].add(item.frame_index)
        if "localized_blur" in kinds:
            restored["localized_blur"].add(item.frame_index)


def _stage_counts(
    regions: Sequence[FrameRegions], restored: Mapping[str, set[int]]
) -> dict[str, dict[str, int]]:
    kind_groups = {
        "body_mosaic": {"mosaic_ltx", "prior_demosaic_rescue"},
        "face_mosaic": {"face_mosaic"},
        "localized_blur": {"localized_blur"},
    }
    counts: dict[str, dict[str, int]] = {}
    for stage, kinds in kind_groups.items():
        detected_frames = {
            item.frame_index
            for item in regions
            if any(region.kind in kinds for region in item.regions)
        }
        restored_frames = detected_frames.intersection(restored.get(stage, set()))
        counts[stage] = {
            "detected_frames": len(detected_frames),
            "restored_frames": len(restored_frames),
            "skipped_frames": len(detected_frames) - len(restored_frames),
        }
    return counts


def _partition_tier_regions(
    regions: Sequence[FrameRegions],
    *,
    width: int,
    height: int,
    performance_mode: str,
    restore_general_enabled: bool,
) -> tuple[tuple[FrameRegions, ...], tuple[FrameRegions, ...]]:
    routed = _without_general_regions(regions, enabled=restore_general_enabled)
    if not restore_general_enabled:
        return tuple(FrameRegions(item.frame_index, (), item.shot_index) for item in routed), routed
    if performance_mode == "turbo_trt":
        # BasicVSR++ is useful for block mosaics but cannot synthesize detail
        # missing from a prior demosaic. Keep that rescue on the generative LTX
        # path even in Turbo, and fail closed when that model cannot run.
        ltx_regions = tuple(
            FrameRegions(
                item.frame_index,
                tuple(region for region in item.regions if region.kind == "prior_demosaic_rescue"),
                item.shot_index,
            )
            for item in routed
        )
        specialist_regions = tuple(
            FrameRegions(
                item.frame_index,
                tuple(region for region in item.regions if region.kind != "prior_demosaic_rescue"),
                item.shot_index,
            )
            for item in routed
        )
        return ltx_regions, specialist_regions
    if performance_mode == "cinema":
        return routed, tuple(FrameRegions(item.frame_index, (), item.shot_index) for item in routed)

    # Face mosaics use the temporal LTX model; only broad blur boxes take its
    # slower path because the region contract has no separate severity value.
    selected = tuple(
        region
        for item in routed
        for region in item.regions
        if region.kind == "face_mosaic"
        or (
            region.kind == "localized_blur"
            and (region.box[2] - region.box[0]) * (region.box[3] - region.box[1])
            >= width * height * 0.20
        )
    )
    selected_ids = {id(region) for region in selected}
    ltx_regions = tuple(
        FrameRegions(
            item.frame_index,
            tuple(region for region in item.regions if id(region) in selected_ids),
            item.shot_index,
        )
        for item in routed
    )
    specialist_regions = tuple(
        FrameRegions(
            item.frame_index,
            tuple(region for region in item.regions if id(region) not in selected_ids),
            item.shot_index,
        )
        for item in routed
    )
    return ltx_regions, specialist_regions


def _ltx_failure_is_fallback(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    value = getattr(code, "value", code)
    return value in {
        "runtime_unavailable",
        "weights_unavailable",
        "inference_failed",
        "subprocess_failed",
        "timeout",
    }


def _temporal_batches(
    regions: Sequence[FrameRegions],
    kinds: Sequence[PositiveSpanKind],
    batch_size: int,
) -> tuple[tuple[int, ...], ...]:
    batches: list[tuple[int, ...]] = []
    active: list[int] = []
    active_shot: int | None = None
    for item in regions:
        has_kind = any(region.kind in kinds for region in item.regions)
        if not has_kind:
            if active:
                batches.extend(tuple(active[i : i + batch_size]) for i in range(0, len(active), batch_size))
                active = []
            active_shot = None
            continue
        if active and (item.shot_index != active_shot or item.frame_index != active[-1] + 1):
            batches.extend(tuple(active[i : i + batch_size]) for i in range(0, len(active), batch_size))
            active = []
        active_shot = item.shot_index
        active.append(item.frame_index)
    if active:
        batches.extend(tuple(active[i : i + batch_size]) for i in range(0, len(active), batch_size))
    return tuple(batches)


def _specialist_temporal_batch_size(restorer: Any, configured: int) -> int:
    """Use one bounded frame limit for both file and sink restoration paths."""
    if type(configured) is not int or configured < 1:
        raise ValueError("temporal batch size must be a positive integer")
    restorer_limit = getattr(restorer, "batch_frames", None)
    if restorer_limit is None:
        return configured
    if type(restorer_limit) is not int or restorer_limit < 1:
        raise ValueError("restorer batch_frames must be a positive integer")
    return min(configured, restorer_limit)


def _invoke_supported(function: Callable[..., Any], positional: tuple[Any, ...], kwargs: Mapping[str, Any]) -> Any:
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        return function(*positional, **dict(kwargs))
    if any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in signature.parameters.values()):
        return function(*positional, **dict(kwargs))
    accepted = {key: value for key, value in kwargs.items() if key in signature.parameters}
    return function(*positional, **accepted)


def _restore_batch(
    restorer: Any,
    frames: Sequence[Any],
    regions: Sequence[FrameRegions],
    *,
    kind: PositiveSpanKind,
    cancel_check: Callable[[], bool] | None,
) -> list[Any]:
    tensor_method = getattr(restorer, "restore_tensor_batch", None)
    if callable(tensor_method):
        torch = importlib.import_module("torch")
        if isinstance(frames, torch.Tensor):
            if frames.ndim != 4:
                raise ValueError("tensor specialist input must be BCHW")
            tensor_batch = frames
            tensor_count = int(frames.shape[0])
        elif isinstance(frames, (list, tuple)) and frames and all(
            isinstance(frame, torch.Tensor) and frame.ndim == 3 for frame in frames
        ):
            tensor_batch = torch.stack(list(frames), dim=0)
            tensor_count = len(frames)
        else:
            tensor_batch = None
            tensor_count = 0
        if tensor_batch is not None:
            result = _invoke_supported(
                tensor_method,
                (tensor_batch,),
                {"regions": regions, "kind": kind, "cancel_check": cancel_check},
            )
            if not isinstance(result, torch.Tensor) or result.ndim != 4 or int(result.shape[0]) != tensor_count:
                raise ValueError("tensor specialist output must preserve BCHW batch layout")
            return list(result.unbind(0))

    method = (
        getattr(restorer, "restore_batch", None)
        or getattr(restorer, "process_batch", None)
        or getattr(restorer, "restore_regions", None)
    )
    kwargs = {"regions": regions, "frame_regions": regions, "kind": kind, "cancel_check": cancel_check}
    if method is not None:
        result = _invoke_supported(method, (frames,), kwargs)
    elif hasattr(restorer, "restore_face_sequence") and kind == "face_mosaic":
        out = [frame.copy() for frame in frames]
        max_slots = max((sum(1 for r in item.regions if r.kind == kind) for item in regions), default=0)
        for slot in range(max_slots):
            idxs = [i for i, item in enumerate(regions) if sum(1 for r in item.regions if r.kind == kind) > slot]
            if not idxs:
                continue
            sub_frames = [out[i] for i in idxs]
            sub_boxes = [[r.box for r in regions[i].regions if r.kind == kind][slot] for i in idxs]
            restored_sub = restorer.restore_face_sequence(sub_frames, sub_boxes)
            for i, img in zip(idxs, restored_sub, strict=True):
                out[i] = img
        return out
    elif hasattr(restorer, "restore_blur_sequence") and kind == "localized_blur":
        out = [frame.copy() for frame in frames]
        frame_boxes = [
            _coalesce_frame_boxes(
                [region.box for region in item.regions if region.kind == kind]
            )
            for item in regions
        ]
        max_slots = max((len(boxes) for boxes in frame_boxes), default=0)
        for slot in range(max_slots):
            idxs = [i for i, boxes in enumerate(frame_boxes) if len(boxes) > slot]
            if not idxs:
                continue
            sub_frames = [out[i] for i in idxs]
            sub_boxes = [frame_boxes[i][slot] for i in idxs]
            restored_sub = restorer.restore_blur_sequence(sub_frames, sub_boxes)
            for i, img in zip(idxs, restored_sub, strict=True):
                out[i] = img
        return out
    else:
        method = getattr(restorer, "restore_frame", None)
        if method is not None:
            return [
                _invoke_supported(method, (frame,), {"regions": plan, "frame_regions": plan, "kind": kind, "cancel_check": cancel_check})
                for frame, plan in zip(frames, regions, strict=True)
            ]
        method = getattr(restorer, "restore", None)
        if method is None:
            if callable(restorer):
                method = restorer
            else:
                raise TypeError("specialist must expose restore_batch(), restore_frame(), restore(), or be callable")
        try:
            signature = inspect.signature(method)
            parameters = signature.parameters
        except (TypeError, ValueError):
            parameters = {}
        if "crops" in parameters:
            return _restore_kiyo_crops(
                method,
                frames,
                regions,
                kind,
                cancel_check,
                max_group_frames=getattr(restorer, "batch_frames", _KIYO_MAX_TEMPORAL_BATCH_FRAMES),
                restore_kwargs=getattr(restorer, "restore_kwargs", None),
            )
        if "frames" in parameters:
            result = _invoke_supported(method, (), {"frames": frames, **kwargs})
        else:
            result = _invoke_supported(method, (frames,), kwargs)
    return _as_frame_list(result, len(frames))


def _restore_kiyo_crops(
    method: Callable[..., Any],
    frames: Sequence[Any],
    regions: Sequence[FrameRegions],
    kind: PositiveSpanKind,
    cancel_check: Callable[[], bool] | None,
    *,
    max_group_frames: int = _KIYO_MAX_TEMPORAL_BATCH_FRAMES,
    restore_kwargs: Mapping[str, Any] | None = None,
) -> list[Any]:
    if type(max_group_frames) is not int or max_group_frames < 1:
        raise ValueError("max_group_frames must be a positive integer")
    np = _require_numpy()
    output = [np.asarray(frame).copy() for frame in frames]
    slot_count = max((sum(1 for region in item.regions if region.kind == kind) for item in regions), default=0)
    for slot in range(slot_count):
        targets: list[tuple[int, RegionPlan]] = []
        for local_index, (frame, item) in enumerate(zip(frames, regions, strict=True)):
            candidates = [region for region in item.regions if region.kind == kind]
            if slot >= len(candidates):
                continue
            plan = candidates[slot]
            targets.append((local_index, plan))
        crop_groups: list[tuple[int, ...]] = []
        current: list[int] = []
        previous_local = -2
        previous_frame_index: int | None = None
        for target_index, (local_index, _) in enumerate(targets):
            source_frame_index = regions[local_index].frame_index
            if current and (
                local_index != previous_local + 1
                or previous_frame_index is None
                or source_frame_index != previous_frame_index + 1
                or len(current) >= max_group_frames
            ):
                crop_groups.append(tuple(current))
                current = []
            current.append(target_index)
            previous_local = local_index
            previous_frame_index = source_frame_index
        if current:
            crop_groups.append(tuple(current))
        for indices in crop_groups:
            crop_h = max(
                targets[index][1].box[3] - targets[index][1].box[1]
                for index in indices
            )
            crop_w = max(
                targets[index][1].box[2] - targets[index][1].box[0]
                for index in indices
            )
            if kind == "face_mosaic":
                crop_h = crop_w = _kiyo_face_context_crop_side(
                    tuple(targets[index][1].box for index in indices)
                )
            prepared_crops: list[Any] = []
            crop_origins: list[tuple[int, int]] = []
            for target_index in indices:
                local_index, plan = targets[target_index]
                center = (
                    _smoothed_kiyo_face_crop_center(
                        tuple(targets[index][1].box for index in indices),
                        indices.index(target_index),
                        crop_h=crop_h,
                        crop_w=crop_w,
                    )
                    if kind == "face_mosaic"
                    else None
                )
                crop, origin = _centered_kiyo_crop(
                    np,
                    frames[local_index],
                    plan.box,
                    crop_h=crop_h,
                    crop_w=crop_w,
                    center=center,
                )
                prepared_crops.append(crop)
                crop_origins.append(origin)
            batch_crops = np.ascontiguousarray(np.stack(prepared_crops))
            _check_cancel(cancel_check, "body_mosaic")
            call_kwargs: dict[str, Any] = {
                "crops_shape": tuple(int(value) for value in batch_crops.shape),
                "crops_dtype": "uint8",
                "input_color_order": "RGB",
                "output_color_order": "RGB",
                "cancel_check": cancel_check,
            }
            call_kwargs.update(dict(restore_kwargs or {}))
            result = _invoke_supported(method, (batch_crops,), call_kwargs)
            restored = _as_frame_list(result, len(indices))
            for crop_index, target_index in enumerate(indices):
                local_index, plan = targets[target_index]
                x0, y0, x1, y1 = plan.box
                restored_crop = _resize_lanczos(restored[crop_index], crop_h, crop_w)
                crop_x0, crop_y0 = crop_origins[crop_index]
                patch = restored_crop[
                    y0 - crop_y0 : y1 - crop_y0,
                    x0 - crop_x0 : x1 - crop_x0,
                ]
                feather_px = plan.feather_px
                if kind == "face_mosaic":
                    roi_side = min(y1 - y0, x1 - x0)
                    feather_px = max(
                        feather_px,
                        min(12, max(2, int(math.ceil(roi_side * 0.10)))),
                    )
                if feather_px > 0:
                    patch = _feather_crop_composite(
                        np,
                        output[local_index][y0:y1, x0:x1],
                        patch,
                        feather_px,
                    )
                output[local_index][y0:y1, x0:x1] = patch
    return output


def _kiyo_face_context_crop_side(boxes: Sequence[Box]) -> int:
    """Return one bounded square crop size with source context for a face window."""
    boxes = tuple(boxes)
    if not boxes:
        raise ValueError("face context crop requires at least one box")
    face_side = max(
        max(x1 - x0, y1 - y0)
        for x0, y0, x1, y1 in boxes
    )
    context = max(_KIYO_FACE_CONTEXT_MIN_PX, int(math.ceil(face_side * _KIYO_FACE_CONTEXT_RATIO)))
    if face_side + 2 * context > _KIYO_FACE_CROP_MAX_SIDE:
        context = (_KIYO_FACE_CROP_MAX_SIDE - face_side) // 2
    if context < _KIYO_FACE_CONTEXT_MIN_PX:
        raise ValueError(
            f"face mosaic ROI is too large for a bounded Kiyo context crop (max side {_KIYO_FACE_CROP_MAX_SIDE}px)"
        )
    return face_side + 2 * context


def _smoothed_kiyo_face_crop_center(
    boxes: Sequence[Box],
    index: int,
    *,
    crop_h: int,
    crop_w: int,
) -> tuple[float, float]:
    """Median-smooth face crop centers while keeping each tracked box inside."""
    if not boxes or not 0 <= index < len(boxes):
        raise ValueError("face crop center index must refer to a non-empty box sequence")
    first = max(0, index - _KIYO_FACE_CENTER_SMOOTH_RADIUS)
    last = min(len(boxes), index + _KIYO_FACE_CENTER_SMOOTH_RADIUS + 1)
    neighborhood = boxes[first:last]
    center_x = float(median((x0 + x1) / 2.0 for x0, _, x1, _ in neighborhood))
    center_y = float(median((y0 + y1) / 2.0 for _, y0, _, y1 in neighborhood))
    x0, y0, x1, y1 = boxes[index]
    center_x = min(max(center_x, x1 - crop_w / 2.0), x0 + crop_w / 2.0)
    center_y = min(max(center_y, y1 - crop_h / 2.0), y0 + crop_h / 2.0)
    return center_x, center_y


def _centered_kiyo_crop(
    np: Any,
    frame: Any,
    box: Box,
    *,
    crop_h: int,
    crop_w: int,
    center: tuple[float, float] | None = None,
) -> tuple[Any, tuple[int, int]]:
    image = np.asarray(frame)
    frame_h, frame_w = image.shape[:2]
    x0, y0, x1, y1 = box
    center_x, center_y = center or ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
    crop_x0 = math.floor(center_x - crop_w / 2.0)
    crop_y0 = math.floor(center_y - crop_h / 2.0)
    if crop_w <= frame_w:
        crop_x0 = min(max(crop_x0, 0), frame_w - crop_w)
    if crop_h <= frame_h:
        crop_y0 = min(max(crop_y0, 0), frame_h - crop_h)

    source_x0 = max(crop_x0, 0)
    source_y0 = max(crop_y0, 0)
    source_x1 = min(crop_x0 + crop_w, frame_w)
    source_y1 = min(crop_y0 + crop_h, frame_h)
    crop = np.ascontiguousarray(image[source_y0:source_y1, source_x0:source_x1])
    pad_top = source_y0 - crop_y0
    pad_left = source_x0 - crop_x0
    pad_bottom = crop_y0 + crop_h - source_y1
    pad_right = crop_x0 + crop_w - source_x1
    if pad_top or pad_bottom or pad_left or pad_right:
        crop = np.pad(
            crop,
            ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
            mode="edge",
        )
    return np.ascontiguousarray(crop), (crop_x0, crop_y0)


def _coalesce_frame_boxes(boxes: Sequence[Box], gap_px: int = 24) -> list[Box]:
    if type(gap_px) is not int or gap_px < 0:
        raise ValueError("gap_px must be a non-negative integer")
    components: list[tuple[int, Box]] = []
    for source_index, source_box in enumerate(boxes):
        merged_box = source_box
        first_index = source_index
        changed = True
        while changed:
            changed = False
            for component_index, (component_order, component_box) in enumerate(components):
                if not _boxes_within_gap(merged_box, component_box, gap_px):
                    continue
                merged_box = (
                    min(merged_box[0], component_box[0]),
                    min(merged_box[1], component_box[1]),
                    max(merged_box[2], component_box[2]),
                    max(merged_box[3], component_box[3]),
                )
                first_index = min(first_index, component_order)
                del components[component_index]
                changed = True
                break
        components.append((first_index, merged_box))
    return [box for _, box in sorted(components, key=lambda component: component[0])]


def _boxes_within_gap(left: Box, right: Box, gap_px: int) -> bool:
    x_gap = max(0, max(left[0], right[0]) - min(left[2], right[2]))
    y_gap = max(0, max(left[1], right[1]) - min(left[3], right[3]))
    return x_gap <= gap_px and y_gap <= gap_px


def _feather_crop_composite(np: Any, source: Any, restored: Any, feather_px: int) -> Any:
    """Cosine-feather a crop edit inward from its ROI edges."""
    height, width = source.shape[:2]
    yy, xx = np.indices((height, width), dtype=np.float32)
    distance = np.minimum.reduce((xx, width - 1 - xx, yy, height - 1 - yy))
    phase = np.clip(distance / float(feather_px), 0.0, 1.0)
    alpha = (0.5 - 0.5 * np.cos(np.pi * phase))[..., None]
    blended = source.astype(np.float32) * (1.0 - alpha) + restored.astype(np.float32) * alpha
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)


def _resize_nearest(image: Any, height: int, width: int) -> Any:
    np = _require_numpy()
    source = np.asarray(image)
    if source.shape[:2] == (height, width):
        return np.ascontiguousarray(source)
    yi = np.minimum((np.arange(height, dtype=np.float64) * source.shape[0] / height).astype(np.int64), source.shape[0] - 1)
    xi = np.minimum((np.arange(width, dtype=np.float64) * source.shape[1] / width).astype(np.int64), source.shape[1] - 1)
    return np.ascontiguousarray(source[yi[:, None], xi[None, :]])


def _as_frame_list(value: Any, expected_count: int) -> list[Any]:
    np = _require_numpy()
    if hasattr(value, "data") and hasattr(value, "shape"):
        shape = tuple(int(item) for item in value.shape)
        array = np.frombuffer(value.data, dtype=np.uint8).reshape(shape)
        if getattr(value, "color_order", "RGB") == "BGR":
            array = array[..., ::-1]
        value = array
    if isinstance(value, np.ndarray):
        if value.ndim == 3 and expected_count == 1:
            values = [value]
        elif value.ndim == 4:
            values = [value[index] for index in range(value.shape[0])]
        else:
            raise ValueError("specialist output must be an RGB frame or frame batch")
    else:
        values = list(value)
    if len(values) != expected_count:
        raise ValueError("specialist output frame count does not match its input")
    return [np.ascontiguousarray(item) for item in values]


def _is_cuda_oom(error: BaseException) -> bool:
    return type(error).__name__ == "OutOfMemoryError" or "cuda out of memory" in str(error).casefold()


def _restore_ltx_window_with_oom_tiles(
    restorer: Any,
    crop_stack: Any,
    *,
    lead_stack: Any,
    roi_masks: Any,
    strength: float,
    adapter_path: str | Path | None,
    lora_strength: float | None = None,
    lora_modules: Sequence[tuple[str | Path, float]] = (),
    gpu_memory_cap_percent: int | None = None,
) -> tuple[list[Any], dict[str, Any]]:
    """Retry CUDA OOM windows as native-resolution overlapping spatial tiles."""
    np = _require_numpy()

    def invoke(crops: Any, masks: Any, lead: Any) -> tuple[list[Any], dict[str, Any]]:
        result = _invoke_supported(
            restorer.restore,
            (crops,),
            {
                "crops_shape": tuple(int(d) for d in crops.shape),
                "crops_dtype": "uint8",
                "input_color_order": "RGB",
                "lead": lead,
                "lead_shape": tuple(int(d) for d in lead.shape) if lead is not None else None,
                "lead_dtype": "uint8" if lead is not None else None,
                "lead_color_order": "RGB" if lead is not None else None,
                "output_color_order": "RGB",
                "strength": strength,
                "lora_strength": lora_strength,
                "lora_modules": list(lora_modules),
                "gpu_memory_cap_percent": gpu_memory_cap_percent,
                "roi_masks": masks,
                "adapter_path": adapter_path,
            },
        )
        frames = _as_frame_list(result, int(crops.shape[0]))
        runtime = getattr(result, "runtime", {})
        return frames, dict(runtime) if isinstance(runtime, Mapping) else {}

    initial_oom: BaseException | None = None
    try:
        return invoke(crop_stack, roi_masks, lead_stack)
    except Exception as exc:
        if not _is_cuda_oom(exc):
            raise
        initial_oom = exc
    try:
        torch = importlib.import_module("torch")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except (ImportError, RuntimeError, AttributeError):
        pass

    frame_count, height, width = (int(crop_stack.shape[0]), int(crop_stack.shape[1]), int(crop_stack.shape[2]))
    assert initial_oom is not None
    last_oom: BaseException = initial_oom
    for tile_size in (1024, 768, 512, 256):
        if tile_size >= max(height, width):
            continue
        overlap = min(64, max(16, tile_size // 8))
        stride = max(1, tile_size - 2 * overlap)

        def starts(length: int) -> list[int]:
            if length <= tile_size:
                return [0]
            points = list(range(0, max(1, length - tile_size + 1), stride))
            final = length - tile_size
            if points[-1] != final:
                points.append(final)
            return points

        y_starts, x_starts = starts(height), starts(width)
        accumulated = np.zeros((frame_count, height, width, 3), dtype=np.float32)
        weight_sum = np.zeros((height, width), dtype=np.float32)
        try:
            for top in y_starts:
                bottom = min(height, top + tile_size)
                for left in x_starts:
                    right = min(width, left + tile_size)
                    tile_crops = np.ascontiguousarray(crop_stack[:, top:bottom, left:right])
                    tile_masks = np.ascontiguousarray(roi_masks[:, top:bottom, left:right])
                    tile_lead = (
                        np.ascontiguousarray(lead_stack[:, top:bottom, left:right])
                        if lead_stack is not None
                        else None
                    )
                    restored, _ = invoke(tile_crops, tile_masks, tile_lead)
                    expected_shape = (bottom - top, right - left, 3)
                    if any(np.asarray(frame).shape != expected_shape for frame in restored):
                        raise ValueError("deep restorer tile output must preserve native RGB tile geometry")

                    wy = np.ones((bottom - top,), dtype=np.float32)
                    wx = np.ones((right - left,), dtype=np.float32)
                    if top > 0:
                        count = min(overlap, len(wy))
                        wy[:count] = np.linspace(1.0 / count, 1.0, count, dtype=np.float32)
                    if bottom < height:
                        count = min(overlap, len(wy))
                        wy[-count:] = np.linspace(1.0, 1.0 / count, count, dtype=np.float32)
                    if left > 0:
                        count = min(overlap, len(wx))
                        wx[:count] = np.linspace(1.0 / count, 1.0, count, dtype=np.float32)
                    if right < width:
                        count = min(overlap, len(wx))
                        wx[-count:] = np.linspace(1.0, 1.0 / count, count, dtype=np.float32)
                    weights = wy[:, None] * wx[None, :]
                    for frame_index, frame in enumerate(restored):
                        accumulated[frame_index, top:bottom, left:right] += (
                            np.asarray(frame, dtype=np.float32) * weights[..., None]
                        )
                    weight_sum[top:bottom, left:right] += weights
            combined = np.clip(
                accumulated / np.maximum(weight_sum[None, ..., None], 1e-6), 0.0, 255.0
            ).round().astype(np.uint8)
            return [combined[index] for index in range(frame_count)], {
                "oom_tile_size": tile_size,
                "oom_tile_count": len(y_starts) * len(x_starts),
            }
        except Exception as exc:
            if not _is_cuda_oom(exc):
                raise
            last_oom = exc
            try:
                torch = importlib.import_module("torch")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except (ImportError, RuntimeError, AttributeError):
                pass
    raise last_oom


def _load_default_scanner(device: str, *, require_gpu: bool = False) -> Any:
    module = importlib.import_module("nirmal.scanner.multi_pattern")
    for name in ("MultiPatternScanner", "MultiPatternDetector", "Scanner"):
        factory = getattr(module, name, None)
        if factory is not None:
            return _construct_with_supported_kwargs(
                factory,
                {"device": device, "require_gpu": require_gpu},
            )
    factory = getattr(module, "scan_video", None)
    if factory is not None:
        return factory
    raise RuntimeError("nirmal.scanner.multi_pattern has no supported scanner entry point")


def _supports_unified_ltx_restore(restorer: Any) -> bool:
    method = getattr(restorer, "restore", None)
    if not callable(method):
        return False
    try:
        params = inspect.signature(method).parameters
    except (TypeError, ValueError):
        return False
    return "crops" in params and "lead" in params


def _window_aligned_crop_box(
    frame_regions: Sequence[FrameRegions],
    *,
    width: int,
    height: int,
    margin_px: int = 64,
    align: int = 32,
) -> Box:
    """Return a padded crop box that never clips edge ROIs even when dim % align != 0."""
    xs0, ys0, xs1, ys1 = [], [], [], []
    for item in frame_regions:
        for reg in item.regions:
            xs0.append(reg.box[0])
            ys0.append(reg.box[1])
            xs1.append(reg.box[2])
            ys1.append(reg.box[3])
    if not xs0:
        return (0, 0, width, height)

    x0 = max(0, min(xs0) - margin_px)
    y0 = max(0, min(ys0) - margin_px)
    x1 = min(width, max(xs1) + margin_px)
    y1 = min(height, max(ys1) + margin_px)

    def _expand_span(lo: int, hi: int, limit: int) -> tuple[int, int]:
        span = hi - lo
        target = max(align * 4, ((span + align - 1) // align) * align)
        if target >= limit:
            # Cover the entire frame axis; Lanczos alignment to a multiple of
            # ``align`` happens in _clamped_aligned_dims so edge ROIs are never clipped.
            return 0, limit
        center = 0.5 * (lo + hi)
        new_lo = int(round(center - target / 2.0))
        new_lo = max(0, min(limit - target, new_lo))
        return new_lo, new_lo + target

    ax0, ax1 = _expand_span(x0, x1, width)
    ay0, ay1 = _expand_span(y0, y1, height)
    return (ax0, ay0, ax1, ay1)


def _clamped_aligned_dims(height: int, width: int, *, max_dim: int = 832, align: int = 32) -> tuple[int, int]:
    """Keep native dimensions unless a crop exceeds the model's maximum size.

    The LTX worker reflect-pads dimensions to its model alignment and trims them
    after inference, so host-side upscaling to an aligned size is unnecessary.
    ``align`` remains in the signature for callers, while downscaled dimensions
    are snapped to even pixels to preserve aspect ratio without a second resize.
    """
    del align
    if height <= max_dim and width <= max_dim:
        return height, width

    scale = float(max_dim) / float(max(height, width))
    nh = max(2, int(round((height * scale) / 2.0)) * 2)
    nw = max(2, int(round((width * scale) / 2.0)) * 2)
    if nh > max_dim:
        nh = max_dim - (max_dim % 2)
    if nw > max_dim:
        nw = max_dim - (max_dim % 2)
    return nh, nw


def _select_ltx_seam_cut(
    overlap_indices: Sequence[int],
    *,
    source_frames: Any,
    previous_restored: Mapping[int, Any],
    current_restored: Mapping[int, Any],
) -> int | None:
    """Choose one deterministic frame where ownership changes between LTX windows."""
    indices = tuple(int(index) for index in overlap_indices)
    if not indices:
        return None
    if len(indices) <= 2:
        return indices[len(indices) // 2]

    scored: list[tuple[float, int]] = []
    for frame_index in indices:
        source_motion = 0.0
        if frame_index > 0:
            before = source_frames[frame_index - 1].astype("int16")
            after = source_frames[frame_index].astype("int16")
            source_motion = float(abs(after - before).mean())
        previous = previous_restored[frame_index].astype("int16")
        current = current_restored[frame_index].astype("int16")
        candidate_disagreement = float(abs(current - previous).mean())
        scored.append((source_motion + 0.5 * candidate_disagreement, frame_index))
    return min(scored, key=lambda value: (value[0], value[1]))[1]


def _resize_lanczos(image: Any, height: int, width: int) -> Any:
    np = _require_numpy()
    arr = np.asarray(image, dtype=np.uint8)
    if arr.shape[:2] == (height, width):
        return np.ascontiguousarray(arr)
    try:
        from PIL import Image

        return np.asarray(
            Image.fromarray(arr, mode="RGB").resize((width, height), Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )
    except Exception:
        return _resize_nearest(arr, height, width)


def _resize_float_mask(mask: Any, height: int, width: int) -> Any:
    """Resize a feather mask with the same geometry as its associated LTX crop."""
    np = _require_numpy()
    source = np.asarray(mask, dtype=np.float32)
    if source.shape == (height, width):
        return np.ascontiguousarray(source)
    try:
        from PIL import Image

        resized = Image.fromarray(source, mode="F").resize(
            (width, height), Image.Resampling.BILINEAR
        )
        return np.ascontiguousarray(np.asarray(resized, dtype=np.float32).clip(0.0, 1.0))
    except Exception:
        y = np.clip(
            np.floor((np.arange(height, dtype=np.float32) + 0.5) * source.shape[0] / height).astype(np.intp),
            0,
            source.shape[0] - 1,
        )
        x = np.clip(
            np.floor((np.arange(width, dtype=np.float32) + 0.5) * source.shape[1] / width).astype(np.intp),
            0,
            source.shape[1] - 1,
        )
        return np.ascontiguousarray(source[y[:, None], x[None, :]])


def _soft_union_mask_for_frame(
    *,
    np: Any,
    width: int,
    height: int,
    frame_regions: FrameRegions,
    feather_px: int = 24,
    expand_px: int = 12,
) -> Any:
    """Build a smooth [0, 1] float32 cosine-feathered union mask across all ROIs."""
    mask = np.zeros((height, width), dtype=np.float32)
    yy = np.arange(height, dtype=np.float32)
    xx = np.arange(width, dtype=np.float32)
    for reg in frame_regions.regions:
        rx0, ry0, rx1, ry1 = reg.box
        fpx = max(feather_px, int(reg.feather_px))
        effective_box = _effective_expanded_box(
            reg.box,
            width,
            height,
            expand_px=expand_px,
            feather_px=fpx,
        )
        ex0 = max(0, rx0 - expand_px)
        ey0 = max(0, ry0 - expand_px)
        ex1 = min(width, rx1 + expand_px)
        ey1 = min(height, ry1 + expand_px)
        if fpx <= 0:
            mask[ey0:ey1, ex0:ex1] = 1.0
            continue
        wx = np.ones(width, dtype=np.float32)
        left = xx < ex0
        if np.any(left):
            phase = np.clip((xx[left] - (ex0 - fpx)) / float(fpx), 0.0, 1.0)
            wx[left] = 0.5 - 0.5 * np.cos(np.pi * phase)
        right = xx >= ex1
        if np.any(right):
            phase = np.clip(((ex1 + fpx) - xx[right]) / float(fpx), 0.0, 1.0)
            wx[right] = 0.5 - 0.5 * np.cos(np.pi * phase)

        wy = np.ones(height, dtype=np.float32)
        top = yy < ey0
        if np.any(top):
            phase = np.clip((yy[top] - (ey0 - fpx)) / float(fpx), 0.0, 1.0)
            wy[top] = 0.5 - 0.5 * np.cos(np.pi * phase)
        bottom = yy >= ey1
        if np.any(bottom):
            phase = np.clip(((ey1 + fpx) - yy[bottom]) / float(fpx), 0.0, 1.0)
            wy[bottom] = 0.5 - 0.5 * np.cos(np.pi * phase)

        reg_mask = wy[:, None] * wx[None, :]
        sx0, sy0, sx1, sy1 = effective_box
        reg_mask[:sy0] = 0.0
        reg_mask[sy1:] = 0.0
        reg_mask[:, :sx0] = 0.0
        reg_mask[:, sx1:] = 0.0
        mask = np.maximum(mask, reg_mask)
    return mask


def _effective_expanded_box(
    box: Box,
    width: int,
    height: int,
    expand_px: int,
    feather_px: int,
) -> Box:
    """Return the clipped pixel support of a padded, feathered ROI."""
    x0, y0, x1, y1 = box
    total = max(0, int(expand_px)) + max(0, int(feather_px))
    return (
        max(0, x0 - total),
        max(0, y0 - total),
        min(width, x1 + total),
        min(height, y1 + total),
    )


def _effective_union_mask_for_frame(
    *,
    np: Any,
    width: int,
    height: int,
    frame_regions: FrameRegions,
    expand_px: int = 12,
    feather_px: int = 24,
) -> Any:
    """Return the binary support shared by LTX compositing and proof checks."""
    mask = np.zeros((height, width), dtype=np.bool_)
    for region in frame_regions.regions:
        effective_box = _effective_expanded_box(
            region.box,
            width,
            height,
            expand_px=expand_px,
            feather_px=max(feather_px, region.feather_px),
        )
        x0, y0, x1, y1 = effective_box
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = True
    return mask


def _load_default_body_restorer(
    config: MultiSpecialistConfig,
    *,
    runtime: Any = None,
    weights_root: str | Path | None = None,
    force_ltx: bool = False,
    force_kiyo: bool = False,
) -> Any:
    model_hub = importlib.import_module("nirmal.api.model_hub")
    rt = runtime or model_hub.LocalRuntime()
    configured_root = weights_root or config.weights_root
    roots = list(getattr(rt, "restoration_roots", lambda: [])())
    selected_root = Path(configured_root).expanduser() if configured_root is not None else (roots[0] if roots else None)
    resolved_roots: list[Path] = []
    for root in ([selected_root] if selected_root is not None else []) + roots:
        resolved = Path(root).expanduser()
        if resolved not in resolved_roots:
            resolved_roots.append(resolved)

    if force_kiyo or (not force_ltx and config.body_mosaic_model == "kiyo-v4"):
        module = importlib.import_module("nirmal.engines.kiyo_v4_engine")
        factory = getattr(module, "KiyoV4WorkerClient")
        client = _construct_with_supported_kwargs(
            factory,
            {
                "weights_root": [selected_root] if selected_root is not None else resolved_roots,
                "device": config.device,
                "keep_loaded": True,
            },
        )
        client.batch_frames = min(
            config.temporal_batch_frames,
            _KIYO_MAX_TEMPORAL_BATCH_FRAMES,
        )
        return client
    py = rt.ltx_python()
    if py and selected_root is not None:
        return rt.ltx_client(selected_root, py)
    ltx_module = importlib.import_module("nirmal.engines.ltx_worker")
    env_py = os.environ.get("NIRMAL_LTX_WORKER_PYTHON")
    env_weights = os.environ.get("NIRMAL_WEIGHTS_ROOTS", "")
    py_candidate = Path(py) if py else (Path(env_py) if env_py else Path(r"F:\kukkiri\python.exe"))
    env_roots = [Path(value.strip()).expanduser() for value in env_weights.split(os.pathsep) if value.strip()]
    weights_candidate = selected_root or next(
        (root for root in env_roots if root.is_dir()),
        Path(r"F:\kukkiri\models"),
    )
    if py_candidate.is_file() and weights_candidate.is_dir():
        cfg = ltx_module.LtxWorkerConfig(
            enabled=True,
            python_executable=py_candidate,
            weights_root=weights_candidate,
            weights_version="ltx-v1.2",
            device=config.device,
        )
        return ltx_module.LtxWorkerClient(cfg)
    factory = getattr(ltx_module, "KiyoLtxWorkerClient", None) or getattr(ltx_module, "LtxWorkerClient", None)
    if factory is None:
        raise RuntimeError("LtxWorkerClient is not available in this build")
    return _construct_with_supported_kwargs(factory, {"device": config.device})


def _call_loader_with_context(
    loader: Callable[..., Any], config: MultiSpecialistConfig, **kwargs: Any
) -> Any:
    """Keep small legacy/custom loader adapters compatible with added context."""
    try:
        signature = inspect.signature(loader)
    except (TypeError, ValueError):
        return loader(config, **kwargs)
    if any(item.kind is inspect.Parameter.VAR_KEYWORD for item in signature.parameters.values()):
        supported = kwargs
    else:
        supported = {name: value for name, value in kwargs.items() if name in signature.parameters}
    return loader(config, **supported)


def _load_default_face_restorer(
    config: MultiSpecialistConfig,
    *,
    runtime: Any = None,
    weights_root: str | Path | None = None,
) -> Any:
    if config.face_backend == "off":
        return None
    roots = _resolved_restoration_roots(runtime, weights_root or config.weights_root)
    if config.performance_mode == "turbo_trt":
        adaptive_ltx = _call_loader_with_context(
            _load_default_turbo_ltx_face_restorer,
            config,
            runtime=runtime,
            weights_root=weights_root or config.weights_root,
        )
        if adaptive_ltx is not None:
            return adaptive_ltx
        client = _call_loader_with_context(
            _load_default_body_restorer,
            config,
            runtime=runtime,
            weights_root=weights_root or config.weights_root,
            force_kiyo=True,
        )
        client.batch_frames = min(
            config.face_temporal_batch_frames,
            _KIYO_MAX_TEMPORAL_BATCH_FRAMES,
        )
        return client
    module = importlib.import_module("nirmal.engines.face_restorer")
    cfg = module.FaceRestoreConfig(
        backend=config.face_backend,
        device=config.device,
        fidelity_weight=float(config.face_fidelity),
        weights_roots=roots,
    )
    return module.FaceRestorerClient(cfg)


def _load_default_turbo_ltx_face_restorer(
    config: MultiSpecialistConfig,
    *,
    runtime: Any = None,
    weights_root: str | Path | None = None,
) -> Any:
    ltx = _call_loader_with_context(
        _load_default_body_restorer,
        config,
        runtime=runtime,
        weights_root=weights_root,
        force_ltx=True,
    )
    availability = ltx.check_availability(probe_runtime=True)
    if not availability.available:
        _release_component(ltx)
        return None
    kiyo = _call_loader_with_context(
        _load_default_body_restorer,
        config,
        runtime=runtime,
        weights_root=weights_root,
        force_kiyo=True,
    )
    return _TurboAdaptiveFaceRestorer(
        ltx,
        kiyo,
        strength=config.ltx_strength,
        min_face_side_px=_LTX_FACE_MIN_SIDE_PX,
        use_ltx_daemon=config.use_ltx_daemon,
    )


class _TurboAdaptiveFaceRestorer:
    """Use temporal LTX for large faces and the bounded Kiyo path for small ones."""

    batch_frames = _LTX_FACE_TEMPORAL_BATCH_FRAMES
    _nirmal_face_ltx_route = True

    def __init__(
        self,
        ltx_restorer: Any,
        kiyo_restorer: Any,
        *,
        strength: float,
        min_face_side_px: int = _LTX_FACE_MIN_SIDE_PX,
        use_ltx_daemon: bool = True,
    ) -> None:
        if not math.isfinite(float(strength)) or not 0.50 <= float(strength) <= 1.40:
            raise ValueError("strength must be finite and in [0.50, 1.40]")
        if type(min_face_side_px) is not int or min_face_side_px < 1:
            raise ValueError("min_face_side_px must be a positive integer")
        if type(use_ltx_daemon) is not bool:
            raise TypeError("use_ltx_daemon must be bool")
        self.ltx_restorer = ltx_restorer
        self.kiyo_restorer = kiyo_restorer
        self.strength = float(strength)
        self.min_face_side_px = min_face_side_px
        self.use_ltx_daemon = use_ltx_daemon
        self._ltx_session: Any | None = None
        self._active_ltx_restorer: Any | None = None

    def _get_ltx_restorer(self) -> Any:
        session_factory = getattr(self.ltx_restorer, "persistent_session", None)
        if not self.use_ltx_daemon or not callable(session_factory):
            return self.ltx_restorer
        if self._active_ltx_restorer is None:
            session = session_factory()
            active_restorer = session.__enter__()
            self._ltx_session = session
            self._active_ltx_restorer = active_restorer
        return self._active_ltx_restorer

    def _close_ltx_session(self) -> None:
        session = self._ltx_session
        self._ltx_session = None
        self._active_ltx_restorer = None
        if session is not None:
            session.__exit__(None, None, None)

    def restore_batch(
        self,
        frames: Sequence[Any],
        regions: Sequence[FrameRegions],
        *,
        kind: PositiveSpanKind,
        cancel_check: Callable[[], bool] | None = None,
    ) -> list[Any]:
        if kind != "face_mosaic":
            raise ValueError("Turbo adaptive face restoration only accepts face_mosaic regions")
        if len(frames) != len(regions):
            raise ValueError("frames and regions must have the same length")
        np = _require_numpy()
        output = [np.asarray(frame).copy() for frame in frames]
        large: list[tuple[int, FrameRegions]] = []
        small: list[tuple[int, FrameRegions]] = []
        for index, item in enumerate(regions):
            large_regions: list[RegionPlan] = []
            small_regions: list[RegionPlan] = []
            for region in item.regions:
                if region.kind != "face_mosaic":
                    continue
                x0, y0, x1, y1 = region.box
                target = (
                    large_regions
                    if max(x1 - x0, y1 - y0) >= self.min_face_side_px
                    else small_regions
                )
                target.append(region)
            if large_regions:
                large.append((index, FrameRegions(item.frame_index, tuple(large_regions), item.shot_index)))
            if small_regions:
                small.append((index, FrameRegions(item.frame_index, tuple(small_regions), item.shot_index)))

        if large:
            _check_cancel(cancel_check, "face_ltx")
            # The LTX worker streams a large model on the GPU. Release Kiyo first
            # so the two models never occupy VRAM at the same time.
            _release_component(self.kiyo_restorer)
            large_indices = [index for index, _item in large]
            ltx_frames = [output[index] for index in large_indices]
            ltx_regions = tuple(item for _index, item in large)
            active_ltx = self._get_ltx_restorer()
            try:
                ltx_output = _restore_kiyo_crops(
                    active_ltx.restore,
                    ltx_frames,
                    ltx_regions,
                    "face_mosaic",
                    cancel_check,
                    max_group_frames=self.batch_frames,
                    restore_kwargs={"strength": self.strength},
                )
            except BaseException:
                self._close_ltx_session()
                raise
            for index, image in zip(large_indices, ltx_output, strict=True):
                output[index] = image

        if small:
            # The LTX daemon retains its model on the GPU. Close it before
            # loading Kiyo so the two face models never overlap in VRAM.
            self._close_ltx_session()
            _check_cancel(cancel_check, "face_kiyo")
            small_indices = [index for index, _item in small]
            kiyo_frames = [output[index] for index in small_indices]
            kiyo_regions = tuple(item for _index, item in small)
            kiyo_output = _restore_kiyo_crops(
                self.kiyo_restorer.restore,
                kiyo_frames,
                kiyo_regions,
                "face_mosaic",
                cancel_check,
                max_group_frames=_KIYO_MAX_TEMPORAL_BATCH_FRAMES,
            )
            for index, image in zip(small_indices, kiyo_output, strict=True):
                output[index] = image
        return output

    def release(self) -> None:
        try:
            self._close_ltx_session()
        finally:
            try:
                _release_component(self.kiyo_restorer)
            finally:
                _release_component(self.ltx_restorer)


def _face_box_iou(left: Box, right: Box) -> float:
    intersection_width = max(0, min(left[2], right[2]) - max(left[0], right[0]))
    intersection_height = max(0, min(left[3], right[3]) - max(left[1], right[1]))
    intersection = intersection_width * intersection_height
    left_area = max(0, left[2] - left[0]) * max(0, left[3] - left[1])
    right_area = max(0, right[2] - right[0]) * max(0, right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union else 0.0


class _TurboFaceDetailRestorer:
    """High fidelity face detail pass, composited only inside detected face ROIs."""

    def __init__(
        self,
        restorer: Any,
        *,
        batch_frames: int,
        blend: float = 0.85,
        max_face_side_px: int | None = None,
    ) -> None:
        if type(batch_frames) is not int or batch_frames < 1:
            raise ValueError("batch_frames must be a positive integer")
        if not math.isfinite(blend) or not 0.0 <= blend <= 1.0:
            raise ValueError("blend must be finite and in [0, 1]")
        if max_face_side_px is not None and (
            type(max_face_side_px) is not int or max_face_side_px < 1
        ):
            raise ValueError("max_face_side_px must be a positive integer or None")
        self.restorer = restorer
        self.batch_frames = min(batch_frames, _KIYO_MAX_TEMPORAL_BATCH_FRAMES)
        self.blend = float(blend)
        self.max_face_side_px = max_face_side_px

    def restore_batch(
        self,
        frames: Sequence[Any],
        regions: Sequence[FrameRegions],
        *,
        kind: PositiveSpanKind,
        cancel_check: Callable[[], bool] | None = None,
    ) -> list[Any]:
        if kind != "face_mosaic":
            raise ValueError("Turbo face detail restoration only accepts face_mosaic regions")
        if len(frames) != len(regions):
            raise ValueError("frames and regions must have the same length")
        np = _require_numpy()
        output = [np.asarray(frame).copy() for frame in frames]
        if not output:
            return output
        face_records: list[tuple[int, RegionPlan, int]] = []
        active_tracks: list[tuple[int, Box]] = []
        previous_frame: int | None = None
        previous_shot: int | None = None
        next_track_id = 0

        for frame_offset, item in enumerate(regions):
            _check_cancel(cancel_check, "face_detail")
            source_frame = item.frame_index
            if (
                previous_frame is None
                or source_frame != previous_frame + 1
                or item.shot_index != previous_shot
            ):
                active_tracks = []
            candidates = [region for region in item.regions if self._accept_region(region)]
            possible_matches: list[tuple[float, int, int]] = []
            for candidate_index, candidate in enumerate(candidates):
                for active_index, (_track_id, prior_box) in enumerate(active_tracks):
                    overlap = _face_box_iou(candidate.box, prior_box)
                    if overlap >= 0.12:
                        possible_matches.append((overlap, active_index, candidate_index))
            matches: dict[int, int] = {}
            used_active: set[int] = set()
            used_candidates: set[int] = set()
            for _overlap, active_index, candidate_index in sorted(
                possible_matches, reverse=True
            ):
                if active_index in used_active or candidate_index in used_candidates:
                    continue
                matches[candidate_index] = active_tracks[active_index][0]
                used_active.add(active_index)
                used_candidates.add(candidate_index)

            current_tracks: list[tuple[int, Box]] = []
            for candidate_index, candidate in enumerate(candidates):
                track_id = matches.get(candidate_index)
                if track_id is None:
                    track_id = next_track_id
                    next_track_id += 1
                current_tracks.append((track_id, candidate.box))
                face_records.append((frame_offset, candidate, track_id))
            active_tracks = current_tracks
            previous_frame = source_frame
            previous_shot = item.shot_index

        if face_records:
            face_records.sort(key=lambda record: (record[2], regions[record[0]].frame_index))
            frame_indices = [record[0] for record in face_records]
            plans = [record[1] for record in face_records]
            track_ids = [record[2] for record in face_records]
            source = [output[index].copy() for index in frame_indices]
            refined = _invoke_supported(
                self.restorer.restore_face_sequence,
                (source, [plan.box for plan in plans]),
                {
                    "batch_size": 4,
                    "use_fp16": True,
                    "temporal_group_ids": track_ids,
                },
            )
            if refined is None or len(refined) != len(face_records):
                raise ValueError("face detail restorer must return one frame per face input")
            for index, before, result, plan in zip(
                frame_indices, source, refined, plans, strict=True
            ):
                image = np.asarray(result)
                if image.shape != before.shape or image.dtype != np.uint8:
                    raise ValueError("face detail restorer must return same-size RGB uint8 frames")
                mask = union_mask_for_frame(
                    int(before.shape[1]), int(before.shape[0]), (plan,)
                )
                if not bool(mask.any()):
                    continue
                base = output[index]
                blended = np.rint(
                    base[mask].astype(np.float32) * (1.0 - self.blend)
                    + image[mask].astype(np.float32) * self.blend
                )
                base[mask] = np.clip(blended, 0.0, 255.0).astype(np.uint8)
        return output

    def _accept_region(self, region: RegionPlan) -> bool:
        if region.kind != "face_mosaic":
            return False
        if self.max_face_side_px is None:
            return True
        x0, y0, x1, y1 = region.box
        return max(x1 - x0, y1 - y0) < self.max_face_side_px

    def release(self) -> None:
        _release_component(self.restorer)


def _load_default_turbo_face_detail_restorer(
    config: MultiSpecialistConfig,
    *,
    runtime: Any = None,
    weights_root: str | Path | None = None,
) -> Any:
    module = importlib.import_module("nirmal.engines.face_restorer")
    roots = _resolved_restoration_roots(runtime, weights_root or config.weights_root)
    face_config = module.FaceRestoreConfig(
        backend=config.face_backend,
        fidelity_weight=0.95,
        context_expand=1.35,
        temporal_blend_alpha=0.20,
        device=config.device,
        batch_size=4,
        use_fp16=True,
        weights_roots=roots,
    )
    client = module.FaceRestorerClient(face_config)
    return _TurboFaceDetailRestorer(
        client,
        batch_frames=config.face_temporal_batch_frames,
        blend=0.85,
        max_face_side_px=(
            _LTX_FACE_MIN_SIDE_PX
            if config.performance_mode == "turbo_trt"
            else None
        ),
    )


def _load_censor_inpainter(config: MultiSpecialistConfig) -> Any:
    """LaMa fill for censor rectangles, or None when its weights are absent."""
    module = importlib.import_module("nirmal.restore.mosaic_recover")
    inpainter = module.CensorInpainter(device=config.device)
    return inpainter if inpainter.available else None


def _resolved_restoration_roots(runtime: Any, weights_root: str | Path | None) -> tuple[Path, ...]:
    model_hub = importlib.import_module("nirmal.api.model_hub")
    rt = runtime or model_hub.LocalRuntime()
    roots = ([Path(weights_root).expanduser()] if weights_root is not None else []) + list(
        getattr(rt, "restoration_roots", lambda: [])()
    )
    unique: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        candidate = Path(root).expanduser()
        key = os.path.normcase(str(candidate.resolve(strict=False)))
        if key not in seen:
            seen.add(key)
            unique.append(candidate)
    return tuple(unique)


def _load_default_blur_restorer(
    config: MultiSpecialistConfig,
    *,
    runtime: Any = None,
    weights_root: str | Path | None = None,
) -> Any:
    module = importlib.import_module("nirmal.engines.blur_restorer")
    cfg = module.BlurRestoreConfig(
        backend=config.blur_backend,
        device=config.device,
        passes=1 if config.performance_mode == "turbo_trt" else 2,
        weights_roots=_resolved_restoration_roots(runtime, weights_root or config.weights_root),
    )
    return module.BlurRestorerClient(cfg)


def _construct_with_supported_kwargs(factory: Callable[..., Any], kwargs: Mapping[str, Any]) -> Any:
    try:
        signature = inspect.signature(factory)
    except (TypeError, ValueError):
        return factory(**dict(kwargs))
    accepted = {
        key: value for key, value in kwargs.items()
        if key in signature.parameters or any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in signature.parameters.values()
        )
    }
    return factory(**accepted)


def _mux_and_verify(
    *,
    av: Any,
    source: Path,
    temp_output: Path,
    media_info: _MediaInfo,
    restored_frames: Any,
    original_frames: Any,
    frame_regions: Sequence[FrameRegions],
    expected_pts: Sequence[Fraction | None],
    preserve_exact: bool,
    ltx_frame_indices: set[int],
    ltx_feather_px: int = 24,
    output_encoding: Literal["lossless_rgb", "playable_h264"] = "lossless_rgb",
    use_cuda_media: bool = False,
    cancel_check: Callable[[], bool] | None,
) -> dict[str, Any]:
    np = _require_numpy()
    if use_cuda_media and output_encoding == "lossless_rgb":
        raise RuntimeError(
            "Turbo GPU mux requires playable_h264; the NVENC RGB lossless path did not pass exact-pixel verification"
        )
    source_audio_hash = hashlib.sha256()
    source_audio_packets = 0
    with _open_video_container(av, source, use_cuda=use_cuda_media) as input_container:
        input_video = next(item for item in input_container.streams if item.index == media_info.video_stream_index)
        audio_streams = [item for item in input_container.streams if item.type == "audio"]
        container_opts = {"movflags": "+faststart"} if temp_output.suffix.casefold() == ".mp4" else {}
        with av.open(str(temp_output), mode="w", format=Path(temp_output).suffix.lstrip(".") or None, options=container_opts) as output_container:
            output_container.metadata.update(dict(input_container.metadata))
            rate = media_info.frame_rate or Fraction(30, 1)
            if output_encoding == "playable_h264":
                if use_cuda_media:
                    encoder_name = "h264_nvenc"
                    encoder_options = {"preset": "p4", "rc": "vbr", "cq": "13"}
                else:
                    encoder_name = "libx264"
                    encoder_options = {"crf": "13", "preset": "medium"}
                    vui_params = _x264_vui_params(media_info.color_metadata)
                    if vui_params:
                        encoder_options["x264-params"] = vui_params
                output_video = output_container.add_stream(
                    encoder_name, rate=rate, options=encoder_options
                )
                output_video.codec_context.pix_fmt = "yuv420p"
            else:
                encoder_name = "libx264rgb"
                output_video = output_container.add_stream(
                    encoder_name, rate=rate, options={"crf": "0", "preset": "ultrafast"}
                )
                output_video.codec_context.pix_fmt = "rgb24"
            output_video.codec_context.width = media_info.width
            output_video.codec_context.height = media_info.height
            if media_info.stream_time_base is not None:
                output_video.time_base = media_info.stream_time_base
            # For lossless RGB, x264 carries an RGB matrix; for playable yuv420p,
            # preserve the exact source colorspace/primaries/trc/range verbatim.
            for name, value in media_info.color_metadata.items():
                if name == "chroma_location":
                    continue
                if output_encoding == "lossless_rgb" and name == "colorspace":
                    continue
                if value is not None:
                    with _suppress_attribute_error():
                        setattr(output_video.codec_context, name, value)
            output_video.metadata.update(dict(input_video.metadata))
            audio_outputs: dict[int, Any] = {}
            for audio in audio_streams:
                audio_outputs[int(audio.index)] = output_container.add_stream_from_template(audio)

            decoded_index = 0
            for packet in input_container.demux([input_video, *audio_streams]):
                _check_cancel(cancel_check, "verified_mux")
                if packet.stream.type == "audio":
                    if packet.size:
                        payload = bytes(packet)
                        source_audio_hash.update(payload)
                        source_audio_packets += 1
                        packet.stream = audio_outputs[int(packet.stream.index)]
                        output_container.mux(packet)
                    continue
                if packet.stream.type != "video":
                    continue
                for source_frame in packet.decode():
                    if decoded_index >= len(expected_pts):
                        raise ValueError("input decoded more frames during mux than during scan")
                    _check_cancel(cancel_check, "verified_mux")
                    output_frame = av.VideoFrame.from_ndarray(
                        np.ascontiguousarray(restored_frames[decoded_index]), format="rgb24"
                    )
                    output_frame.pts = source_frame.pts
                    output_frame.time_base = source_frame.time_base or input_video.time_base
                    frame_color_fields = (
                        ("colorspace", "color_primaries", "color_trc", "color_range")
                        if output_encoding == "playable_h264"
                        else ("color_primaries", "color_trc", "color_range")
                    )
                    for name in frame_color_fields:
                        value = getattr(source_frame, name, None)
                        if value is not None:
                            with _suppress_attribute_error():
                                setattr(output_frame, name, value)
                    for encoded in output_video.encode(output_frame):
                        output_container.mux(encoded)
                    decoded_index += 1
            for encoded in output_video.encode(None):
                output_container.mux(encoded)
            if decoded_index != len(expected_pts):
                raise ValueError("input frame count changed between probe and mux")

    output_pts: list[Fraction | None] = []
    output_audio_hash = hashlib.sha256()
    output_audio_packets = 0
    max_outside_diff = 0
    output_color: dict[str, Any] = {}
    decoded_output = 0
    with _open_video_container(av, temp_output, use_cuda=use_cuda_media) as output_container:
        output_video = next(item for item in output_container.streams if item.type == "video")
        output_context = output_video.codec_context
        output_color = {
            name: getattr(output_context, name, None)
            for name in ("colorspace", "color_primaries", "color_trc", "color_range", "chroma_location")
        }
        output_audio_streams = [item for item in output_container.streams if item.type == "audio"]
        for packet in output_container.demux([output_video, *output_audio_streams]):
            if packet.stream.type == "audio":
                if packet.size:
                    output_audio_hash.update(bytes(packet))
                    output_audio_packets += 1
                continue
            if packet.stream.type != "video":
                continue
            for frame in packet.decode():
                if decoded_output >= len(expected_pts):
                    raise ValueError("output contains more decoded frames than the source")
                time_base = frame.time_base or output_video.time_base
                output_pts.append(Fraction(int(frame.pts) * time_base) if frame.pts is not None and time_base else None)
                if preserve_exact:
                    rendered = frame.to_ndarray(format="rgb24")
                    if decoded_output in ltx_frame_indices:
                        active = _effective_union_mask_for_frame(
                            np=np,
                            width=media_info.width,
                            height=media_info.height,
                            frame_regions=frame_regions[decoded_output],
                            expand_px=12,
                            feather_px=ltx_feather_px,
                        )
                    else:
                        active = union_mask_for_frame(
                            media_info.width, media_info.height, frame_regions[decoded_output]
                        )
                    delta = np.abs(
                        rendered[~active].astype(np.int16)
                        - original_frames[decoded_output][~active].astype(np.int16)
                    )
                    if delta.size:
                        max_outside_diff = max(max_outside_diff, int(delta.max()))
                decoded_output += 1
    if decoded_output != len(expected_pts):
        raise ValueError("output frame count does not match the source")
    pts_preserved = tuple(output_pts) == tuple(expected_pts)
    # RGB output uses the RGB matrix by definition; playable yuv420p must
    # preserve colorspace matrix as well as primaries/transfer/range verbatim.
    checked_color_fields = (
        {"colorspace", "color_primaries", "color_trc", "color_range"}
        if output_encoding == "playable_h264"
        else {"color_primaries", "color_trc", "color_range"}
    )
    color_preserved = all(
        output_color.get(name) == value
        for name, value in media_info.color_metadata.items()
        if name in checked_color_fields and value is not None
    )
    audio_equal = (
        source_audio_packets == output_audio_packets
        and source_audio_hash.digest() == output_audio_hash.digest()
    )
    if not pts_preserved:
        raise ValueError("verified mux did not preserve exact video presentation timestamps")
    if not color_preserved:
        raise ValueError("verified mux did not preserve source video color metadata")
    if not audio_equal:
        raise ValueError("verified mux did not preserve the source audio packet payloads")
    if preserve_exact and max_outside_diff != 0:
        raise ValueError(f"outside-mask pixel verification failed (max_abs_diff={max_outside_diff})")
    return {
        "frame_pts_preserved": pts_preserved,
        "color_metadata_preserved": color_preserved,
        "video_decoder": "cuda" if use_cuda_media else "software",
        "video_encoder": encoder_name,
        "cuda_media_required": use_cuda_media,
        "audio_packet_digest_equal": audio_equal,
        "audio_packet_count": source_audio_packets,
        "audio_packet_sha256": source_audio_hash.hexdigest(),
        "outside_mask_exact_verified": preserve_exact,
        "outside_mask_max_abs_diff": max_outside_diff if preserve_exact else None,
        "source_color_metadata": _jsonable(media_info.color_metadata),
        "output_color_metadata": _jsonable(output_color),
        "color_matrix_adapted_for_rgb": media_info.color_metadata.get("colorspace") not in (None, 0),
    }


class _suppress_attribute_error:
    """Tiny context manager avoiding optional PyAV attribute setter failures."""

    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        return exc_type is AttributeError


def _x264_vui_params(color_metadata: Mapping[str, Any]) -> str:
    """Build x264-params VUI tags matching PyAV source color metadata."""
    space_map = {1: "bt709", 5: "bt470bg", 6: "smpte170m"}
    prim_map = {1: "bt709", 5: "bt470bg", 6: "smpte170m"}
    trc_map = {1: "bt709", 5: "bt470bg", 6: "smpte170m"}
    parts: list[str] = []
    cs = color_metadata.get("colorspace")
    cp = color_metadata.get("color_primaries")
    ct = color_metadata.get("color_trc")
    cr = color_metadata.get("color_range")
    if isinstance(cp, int) and cp in prim_map:
        parts.append(f"colorprim={prim_map[cp]}")
    if isinstance(ct, int) and ct in trc_map:
        parts.append(f"transfer={trc_map[ct]}")
    if isinstance(cs, int) and cs in space_map:
        parts.append(f"colormatrix={space_map[cs]}")
    if cr == 1:
        parts.append("fullrange=off")
    elif cr == 2:
        parts.append("fullrange=on")
    return ":".join(parts)


def _sidecar_payload(
    *,
    report: MultiSpecialistReport,
    input_path: Path,
    output_path: Path,
    regions: Sequence[FrameRegions],
    stage_metrics: Sequence[StageMetrics],
    mux_proof: Mapping[str, Any],
    width: int,
    height: int,
    effective_mask_expand_px: int = 36,
    ltx_feather_px: int = 24,
    ltx_windows: Sequence[Mapping[str, Any]] = (),
    ltx_frame_indices: set[int] | frozenset[int] = frozenset(),
    performance_mode: str = "cinema",
    stage_counts: Mapping[str, Mapping[str, int]] | None = None,
    vram_tier: str | None = None,
    resident_model_limit: int = 1,
) -> dict[str, Any]:
    frames = []
    proof_regions: dict[str, dict[str, Any]] = {}
    np = _require_numpy()
    kind_to_proof = {
        "face_mosaic": ("face_mosaic", "mosaic"),
        "localized_blur": ("torso_blur", "blur"),
        "mosaic_ltx": ("body_mosaic", "mosaic"),
        "prior_demosaic_rescue": ("body_mosaic", "mosaic"),
    }
    for item in regions:
        if item.frame_index in ltx_frame_indices:
            frame_mask = _effective_union_mask_for_frame(
                np=np,
                width=width,
                height=height,
                frame_regions=item,
                expand_px=12,
                feather_px=ltx_feather_px,
            )
        else:
            frame_mask = union_mask_for_frame(width, height, item)
        frames.append({
            "frame_index": item.frame_index,
            "shot_index": item.shot_index,
            "clean_passthrough": not item.regions,
            "mosaic_mask_sha256": hashlib.sha256(frame_mask.tobytes()).hexdigest(),
            "regions": [
                {
                    "kind": region.kind,
                    "box": list(region.box),
                    "confidence": region.confidence,
                    "feather_px": region.feather_px,
                }
                for region in item.regions
            ],
        })
        per_proof_box: dict[str, list[int]] = {}
        for region in item.regions:
            mapped = kind_to_proof.get(region.kind)
            if mapped is None:
                continue
            pname, pkind = mapped
            proof_regions.setdefault(pname, {"kind": pkind, "per_frame": [None] * report.frame_count})
            rx0, ry0, rx1, ry1 = region.box
            if pname not in per_proof_box:
                per_proof_box[pname] = [rx0, ry0, rx1, ry1]
            else:
                cur = per_proof_box[pname]
                cur[0] = min(cur[0], rx0)
                cur[1] = min(cur[1], ry0)
                cur[2] = max(cur[2], rx1)
                cur[3] = max(cur[3], ry1)
        for pname, box in per_proof_box.items():
            proof_regions[pname]["per_frame"][item.frame_index] = box

    src_cs = (mux_proof.get("source_color_metadata") or {}).get("colorspace")
    expected_color = "bt601" if src_cs in (5, 6) else ("bt709" if src_cs == 1 else None)
    ltx_runtime = [window.get("runtime", {}) for window in ltx_windows]
    ltx_runtime = [runtime for runtime in ltx_runtime if isinstance(runtime, Mapping)]
    resident_values = [
        int(runtime["resolved_resident_blocks"])
        for runtime in ltx_runtime
        if isinstance(runtime.get("resolved_resident_blocks"), int)
    ]
    return {
        "schema_version": 1,
        "input_path": str(input_path),
        "output_path": str(output_path),
        "frame_count": report.frame_count,
        "frames_total": report.frame_count,
        "expected_color": expected_color,
        "performance_mode": performance_mode,
        "vram_tier": vram_tier,
        "resident_model_limit": resident_model_limit,
        "ltx_daemon_reused": any(bool(runtime.get("daemon_reused")) for runtime in ltx_runtime),
        "ltx_model_load_seconds": sum(
            float(runtime.get("model_load_seconds", 0.0)) for runtime in ltx_runtime
        ),
        "ltx_inference_seconds": sum(
            float(runtime.get("inference_seconds", 0.0)) for runtime in ltx_runtime
        ),
        "resolved_resident_blocks": max(resident_values) if resident_values else None,
        "effective_mask_expand_px": int(effective_mask_expand_px),
        "ltx_windows": [_jsonable(window) for window in ltx_windows],
        "counts": {
            "face_mosaic": report.face_mosaic_frames,
            "localized_blur": report.localized_blur_frames,
            "mosaic_ltx": report.mosaic_ltx_frames,
            "prior_demosaic_rescue": report.prior_demosaic_rescue_frames,
            "clean_passthrough": report.clean_passthrough_frames,
        },
        "stage_counts": {
            name: dict(counts)
            for name, counts in (stage_counts or report.stage_counts).items()
        },
        "regions": proof_regions,
        "frames": frames,
        "stages": [asdict(metric) for metric in stage_metrics],
        "verification": dict(mux_proof),
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, Fraction):
        return {"numerator": value.numerator, "denominator": value.denominator}
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "name") and not isinstance(value, (str, bytes)):
        return str(value.name)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)
