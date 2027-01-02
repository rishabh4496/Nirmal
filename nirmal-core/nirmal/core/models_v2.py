"""Strict request and response models for the additive API v2 surface."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path, PureWindowsPath
from typing import Annotated, Any, Literal, TypeAlias

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from .models import (
    DevicePolicy,
    JobSettings,
    Quality,
    Quantization,
    RescueMode,
    Sensitivity,
    TeaCache,
    VerificationSettings,
)
from .paths import is_safe_local_path
from nirmal.scanner.artifact_sampler import ARTIFACT_TYPE_CATALOG


class StrictV2Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, validate_assignment=True)


_MODEL_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,127}$")
_V2_MODE = Literal[
    "restore_only",
    "upscale_only",
    "restore_then_upscale",
    "subtitle_only",
    "restore_only_and_subtitle",
    "upscale_only_and_subtitle",
    "restore_then_upscale_and_subtitle",
    "convert_only",
    "convert_and_subtitle",
]
CONVERT_MODES = frozenset({"convert_only", "convert_and_subtitle"})
SUBTITLE_MODES = frozenset({
    "subtitle_only",
    "restore_only_and_subtitle",
    "upscale_only_and_subtitle",
    "restore_then_upscale_and_subtitle",
    "convert_and_subtitle",
})
COMBINED_SUBTITLE_MODES = frozenset({
    "restore_only_and_subtitle",
    "upscale_only_and_subtitle",
    "restore_then_upscale_and_subtitle",
})
VIDEO_ONLY_MODES = frozenset({"restore_only", "upscale_only", "restore_then_upscale"})
VIDEO_REQUIRED_MODES = VIDEO_ONLY_MODES | COMBINED_SUBTITLE_MODES
RESTORATION_MODES = frozenset({
    "restore_only",
    "restore_then_upscale",
    "restore_only_and_subtitle",
    "restore_then_upscale_and_subtitle",
})
UPSCALE_MODES = frozenset({
    "upscale_only",
    "restore_then_upscale",
    "upscale_only_and_subtitle",
    "restore_then_upscale_and_subtitle",
})
ALL_V2_MODES = VIDEO_REQUIRED_MODES | SUBTITLE_MODES | CONVERT_MODES
# Every v2 mode now has a production executor binding. Per-mode admission is
# decided by live runtime readiness (verified weights, worker runtimes), never
# by a static slice gate, so this set is intentionally empty.
UNSUPPORTED_V2_MODES: frozenset[str] = frozenset()
# Ordered executor stages per mode. ``assemble`` includes subtitle generation
# and muxing; ``output_verify`` is the final verified publication gate.
V2_MODE_STAGES: dict[str, tuple[str, ...]] = {
    "subtitle_only": ("assemble", "output_verify"),
    "convert_only": ("assemble", "output_verify"),
    "convert_and_subtitle": ("assemble", "output_verify"),
    "restore_only": ("scan", "restore", "verify", "assemble", "output_verify"),
    "upscale_only": ("upscale", "assemble", "output_verify"),
    "restore_only_and_subtitle": ("scan", "restore", "verify", "assemble", "output_verify"),
    "upscale_only_and_subtitle": ("upscale", "assemble", "output_verify"),
    "restore_then_upscale": ("scan", "restore", "verify", "upscale", "assemble", "output_verify"),
    "restore_then_upscale_and_subtitle": ("scan", "restore", "verify", "upscale", "assemble", "output_verify"),
}
SUBTITLE_CHECKPOINT = "faster-whisper-small"


def _has_restoration_action(settings: RestorationSettings) -> bool:
    return bool(
        settings.restore_general_enabled
        or settings.face_enhancement_enabled
        or settings.face_identity_lock_enabled
        or settings.coverage_mode != "auto_spans"
        or any(module.get("enabled") is True for module in settings.lora_modules)
    )


def _absolute_local_path(value: str, field: str) -> str:
    if not is_safe_local_path(value):
        raise ValueError(f"{field} must be an absolute local path")
    segments = re.split(r"[\\/]", value)
    if ".." in segments:
        raise ValueError(f"{field} must not contain parent traversal segments")
    if not (PureWindowsPath(value).is_absolute() or Path(value).is_absolute()):
        raise ValueError(f"{field} must be an absolute local path")
    return value


class FactorScale(StrictV2Model):
    kind: Literal["factor"]
    value: Literal[1.5, 2.0, 4.0]  # type: ignore[valid-type]


class TargetScale(StrictV2Model):
    kind: Literal["target"]
    width: Annotated[int, Field(strict=True, gt=0)]
    height: Annotated[int, Field(strict=True, gt=0)]


Scale: TypeAlias = Annotated[FactorScale | TargetScale, Field(discriminator="kind")]


class SegmentationSettings(StrictV2Model):
    enabled: Literal["auto"] | bool = "auto"
    target_part_duration_seconds: Annotated[int, Field(strict=True, ge=60, le=1800)] = 300
    hard_cut_snap_tolerance_seconds: Annotated[int, Field(strict=True, ge=0, le=60)] = 30
    keep_parts: bool = True


class UpscaleSettings(StrictV2Model):
    family: Literal["fast", "temporal", "generative"]
    model_id: Annotated[str, Field(min_length=1, max_length=128)]
    quality_preset: Literal["fast", "balanced", "detail"] = "balanced"
    scale: Scale
    target_policy: Literal["preserve_aspect", "crop", "pad"] = "preserve_aspect"
    temporal_stability: Literal["native", "off", "flow_confidence"]
    detail_synthesis: Literal["conservative", "balanced", "high"]
    device_policy: Literal["auto", "explicit"]
    device_ids: list[Annotated[str, Field(min_length=1, max_length=256)]] = Field(default_factory=list)
    precision: Literal["auto", "fp16", "fp32"] = Field(default="auto", exclude_if=lambda value: value == "auto")
    tile_size: Annotated[int, Field(strict=True, gt=0)] | None = None
    tile_overlap: Annotated[int, Field(strict=True, gt=0)] | None = None
    segmentation: SegmentationSettings = Field(default_factory=SegmentationSettings)

    @field_validator("model_id")
    @classmethod
    def valid_model_id(cls, value: str) -> str:
        if not _MODEL_ID.fullmatch(value):
            raise ValueError("model_id must be a registered-style lowercase identifier")
        return value

    @model_validator(mode="after")
    def valid_device_and_tiles(self) -> UpscaleSettings:
        if self.device_policy == "explicit" and not self.device_ids:
            raise ValueError("explicit device_policy requires at least one device_id")
        if self.device_policy == "auto" and self.device_ids:
            raise ValueError("device_ids must be empty when device_policy is auto")
        if len(set(self.device_ids)) != len(self.device_ids):
            raise ValueError("device_ids must be unique")
        if (self.tile_size is None) != (self.tile_overlap is None):
            raise ValueError("tile_size and tile_overlap must both be null or positive integers")
        return self


class RestorationSettings(StrictV2Model):
    """Restoration-only subset; output paths and final encoding stay in v2 output."""
    detector_id: Literal["rfdetr-seg-medium"] = "rfdetr-seg-medium"
    model_id: str = "kiyo-ltx-v1.2"
    selected_artifact_types: list[str] | None = None
    blur_backend: Literal["auto", "restormer_defocus", "restormer_motion", "off"] = "auto"
    restore_general_enabled: bool = True
    face_enhancement_enabled: bool = False
    face_backend: Literal["auto", "codeformer", "gfpgan"] = "gfpgan"
    face_identity_lock_enabled: bool = False
    allow_non_commercial_identity_models: bool = False
    reference_face_path: str | None = None
    coverage_mode: Literal["auto_spans", "manual_brush", "full_frame"] = "auto_spans"
    manual_strokes: list[dict[str, Any]] = Field(default_factory=list)
    roi_box: tuple[float, float, float, float] | None = None
    trim_range_frames: tuple[Annotated[int, Field(strict=True, ge=0)], Annotated[int, Field(strict=True, ge=0)]] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    excluded_frame_ranges: list[
        tuple[Annotated[int, Field(strict=True, ge=0)], Annotated[int, Field(strict=True, ge=0)]]
    ] = Field(default_factory=list, exclude_if=lambda value: not value)
    face_fidelity: Annotated[float, Field(strict=True, ge=0.0, le=1.0, allow_inf_nan=False)] = 0.7
    reference_frame_index: Annotated[int, Field(strict=True, ge=0)] | None = None
    lora_modules: list[dict[str, Any]] = Field(default_factory=list)
    strict_auto_revert: bool = False
    non_commercial_accepted: bool = Field(default=False, exclude_if=lambda value: value is False)
    sensitivity: Sensitivity = Sensitivity.NORMAL
    prior_demosaic_sensitivity: Sensitivity = Sensitivity.NORMAL
    minimum_area_percent: Annotated[float, Field(strict=True, ge=0.0, le=100.0, allow_inf_nan=False)] = 2.0
    gap_bridge_frames: Annotated[int, Field(strict=True, ge=0)] = 18
    context_padding_frames: Annotated[int, Field(strict=True, ge=0)] = 12
    respect_hard_cuts: bool = True
    protect_faces: bool = True
    restore_even_if_uncensored: bool = False
    rescue_mode: RescueMode = RescueMode.AUTO_GUIDED
    ltx_strength: Annotated[float, Field(strict=True, ge=0.50, le=1.40, allow_inf_nan=False)] | None = None
    ltx_window_frames: Annotated[int, Field(strict=True, gt=0)] | None = None
    ltx_overlap_frames: Annotated[int, Field(strict=True, gt=0)] | None = None
    tail_reflect_pad_frames: Annotated[int, Field(strict=True, ge=0)] | None = None
    full_frame: bool = False
    lora_paths: list[str] = Field(default_factory=list)
    quantization: Quantization = Quantization.AUTO
    tea_cache: TeaCache = Field(default_factory=TeaCache)
    verification: VerificationSettings = Field(default_factory=VerificationSettings)
    device_policy: DevicePolicy = DevicePolicy.AUTO
    device_ids: list[Annotated[str, Field(min_length=1, max_length=256)]] = Field(default_factory=list)
    gpu_memory_cap_percent: Annotated[int, Field(strict=True, ge=1, le=90)] = 90
    ram_cap_bytes: Annotated[int, Field(strict=True, gt=0)] | None = None
    gpu_time_cap_seconds: Annotated[int, Field(strict=True, gt=0)] | None = None

    @field_validator("reference_face_path")
    @classmethod
    def valid_reference_face_path(cls, value: str | None) -> str | None:
        return _absolute_local_path(value, "restoration_settings.reference_face_path") if value is not None else None

    @field_validator("roi_box")
    @classmethod
    def valid_roi_box(cls, value: tuple[float, float, float, float] | None) -> tuple[float, float, float, float] | None:
        if value is None:
            return None
        if len(value) != 4:
            raise ValueError("roi_box must contain exactly 4 values: (x, y, w, h)")
        x, y, w, h = value
        if any(isinstance(coord, bool) or not isinstance(coord, (int, float)) or not math.isfinite(float(coord)) for coord in (x, y, w, h)):
            raise ValueError("roi_box coordinates must be finite numbers in [0, 1]")
        xf, yf, wf, hf = float(x), float(y), float(w), float(h)
        if not (0.0 <= xf <= 1.0 and 0.0 <= yf <= 1.0 and 0.0 < wf <= 1.0 and 0.0 < hf <= 1.0):
            raise ValueError("roi_box values must satisfy 0 <= x,y <= 1 and 0 < w,h <= 1")
        if xf + wf > 1.0 + 1e-6 or yf + hf > 1.0 + 1e-6:
            raise ValueError("roi_box must fit within normalized frame bounds [0, 1]")
        return (xf, yf, wf, hf)

    @field_validator("trim_range_frames")
    @classmethod
    def valid_trim_range_frames(
        cls, value: tuple[int, int] | None
    ) -> tuple[int, int] | None:
        if value is None:
            return None
        if len(value) != 2 or any(type(frame) is not int or frame < 0 for frame in value):
            raise ValueError("trim_range_frames must contain two non-negative strict integers")
        if value[0] > value[1]:
            raise ValueError("trim_range_frames start must not exceed end")
        return value

    @field_validator("excluded_frame_ranges")
    @classmethod
    def valid_excluded_frame_ranges(
        cls, value: list[tuple[int, int]]
    ) -> list[tuple[int, int]]:
        for index, frame_range in enumerate(value):
            if len(frame_range) != 2 or any(type(frame) is not int or frame < 0 for frame in frame_range):
                raise ValueError(f"excluded_frame_ranges[{index}] must contain two non-negative strict integers")
            if frame_range[0] > frame_range[1]:
                raise ValueError(f"excluded_frame_ranges[{index}] start must not exceed end")
        return value

    @field_validator("manual_strokes")
    @classmethod
    def valid_manual_strokes(cls, value: list[dict[str, Any]]) -> list[dict[str, Any]]:
        for index, stroke in enumerate(value):
            required = {"stroke_id", "frame_index", "points", "radius_px", "erase"}
            if not required.issubset(stroke):
                raise ValueError(f"manual_strokes[{index}] is missing required brush fields")
            if not isinstance(stroke["stroke_id"], str) or not stroke["stroke_id"]:
                raise ValueError(f"manual_strokes[{index}].stroke_id must be a non-empty string")
            if type(stroke["frame_index"]) is not int or stroke["frame_index"] < 0:
                raise ValueError(f"manual_strokes[{index}].frame_index must be a non-negative integer")
            if type(stroke["erase"]) is not bool:
                raise ValueError(f"manual_strokes[{index}].erase must be a bool")
            radius = stroke["radius_px"]
            if isinstance(radius, bool) or not isinstance(radius, (int, float)) or not 0.0 < float(radius) < float("inf"):
                raise ValueError(f"manual_strokes[{index}].radius_px must be finite and positive")
            points = stroke["points"]
            if not isinstance(points, list) or not points:
                raise ValueError(f"manual_strokes[{index}].points must be a non-empty list")
            for point in points:
                if not isinstance(point, (list, tuple)) or len(point) != 2:
                    raise ValueError(f"manual_strokes[{index}] points must contain x/y pairs")
                if any(isinstance(coord, bool) or not isinstance(coord, (int, float)) or not 0.0 <= float(coord) <= 1.0 for coord in point):
                    raise ValueError(f"manual_strokes[{index}] point coordinates must be in [0, 1]")
            start = stroke.get("start_frame")
            end = stroke.get("end_frame")
            if start is not None and (type(start) is not int or start < 0):
                raise ValueError(f"manual_strokes[{index}].start_frame must be a non-negative integer")
            if end is not None and (type(end) is not int or end < 0):
                raise ValueError(f"manual_strokes[{index}].end_frame must be a non-negative integer")
            if start is not None and end is not None and start > end:
                raise ValueError(f"manual_strokes[{index}] frame interval is reversed")
            if stroke.get("propagate_mode", "none") not in {"none", "bbox_track", "optical_flow"}:
                raise ValueError(f"manual_strokes[{index}].propagate_mode is unsupported")
        return value

    @field_validator("lora_modules")
    @classmethod
    def valid_lora_modules(cls, value: list[dict[str, Any]]) -> list[dict[str, Any]]:
        for index, module in enumerate(value):
            path = module.get("path")
            if not isinstance(path, str):
                raise ValueError(f"lora_modules[{index}].path must be a local path")
            _absolute_local_path(path, f"restoration_settings.lora_modules[{index}].path")
            if type(module.get("enabled")) is not bool:
                raise ValueError(f"lora_modules[{index}].enabled must be a bool")
            strength = module.get("strength")
            if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not 0.0 <= float(strength) <= 2.0:
                raise ValueError(f"lora_modules[{index}].strength must be in [0, 2]")
        return value

    @field_validator("selected_artifact_types")
    @classmethod
    def valid_selected_artifact_types(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        selected: list[str] = []
        seen: set[str] = set()
        for artifact_type in value:
            if artifact_type not in ARTIFACT_TYPE_CATALOG:
                raise ValueError(f"unknown selected artifact type: {artifact_type}")
            if artifact_type not in seen:
                selected.append(artifact_type)
                seen.add(artifact_type)
        return selected

    @model_validator(mode="after")
    def valid_device_policy(self) -> RestorationSettings:
        if self.device_policy is DevicePolicy.EXPLICIT and not self.device_ids:
            raise ValueError("explicit device_policy requires at least one device_id")
        if self.device_policy is DevicePolicy.AUTO and self.device_ids:
            raise ValueError("device_ids must be empty when device_policy is auto")
        if self.face_identity_lock_enabled and not self.allow_non_commercial_identity_models:
            raise ValueError("face_identity_lock_enabled requires allow_non_commercial_identity_models=true")
        try:
            values = self.model_dump(mode="json")
            for name in (
                "restore_general_enabled",
                "face_enhancement_enabled",
                "face_backend",
                "blur_backend",
                "selected_artifact_types",
                "face_identity_lock_enabled",
                "allow_non_commercial_identity_models",
                "reference_face_path",
                "coverage_mode",
                "manual_strokes",
                "roi_box",
                "trim_range_frames",
                "excluded_frame_ranges",
                "face_fidelity",
                "reference_frame_index",
                "lora_modules",
                "strict_auto_revert",
            ):
                values.pop(name, None)
            for name in ("ltx_strength", "ltx_window_frames", "ltx_overlap_frames", "tail_reflect_pad_frames"):
                if values[name] is None:
                    values.pop(name)
            JobSettings.model_validate_json(json.dumps(values))
        except ValidationError as exc:
            raise ValueError("restoration_settings is not a valid v1 restoration settings subset") from exc
        return self


class SubtitleSettings(StrictV2Model):
    """Offline subtitle-engine selection, frozen with the batch or job request.

    The local model root is server configuration (``NIRMAL_SUBTITLE_MODEL_ROOT``),
    never a client path.
    """

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    checkpoint: Literal[
        "faster-whisper-tiny",
        "faster-whisper-base",
        "faster-whisper-small",
        "faster-whisper-medium",
        "faster-whisper-large-v3-turbo",
    ] = SUBTITLE_CHECKPOINT
    device: Literal["auto", "cuda", "cpu"] = "auto"
    vad_filter: bool = Field(default=False, exclude_if=lambda value: value is False)
    source_language: str = Field(default="auto", min_length=2, max_length=4, exclude_if=lambda value: value == "auto")
    task: Literal["auto", "transcribe", "translate"] = Field(default="auto", exclude_if=lambda value: value == "auto")
    sidecar_srt: bool = Field(default=False, exclude_if=lambda value: value is False)

    @field_validator("source_language")
    @classmethod
    def _source_language_code(cls, value: str) -> str:
        normalized = value.casefold()
        if normalized != "auto" and not re.fullmatch(r"[a-z]{2,3}", normalized):
            raise ValueError("source_language must be 'auto' or a 2- or 3-letter ISO language code")
        return normalized


ConvertPreset = Literal[
    "cinema_projector",
    "max_compress_5x",
    "universal_tv_mobile",
    "rtx_turbo_gpu",
    "custom",
]


class ConvertSettings(StrictV2Model):
    """Perceptual video conversion & compression settings frozen with the job."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    preset: ConvertPreset = "cinema_projector"
    codec: Literal["av1", "hevc", "h264"] = "av1"
    bit_depth: Literal[8, 10] = 10
    rate_mode: Literal["target_vmaf", "target_size", "crf"] = "target_vmaf"
    target_vmaf: Annotated[float, Field(ge=80.0, le=99.5)] = 95.0
    target_size_mb: Annotated[float, Field(gt=0.0, le=1_000_000.0)] | None = None
    target_size_percent: Annotated[float, Field(ge=5.0, le=95.0)] | None = None
    crf: Annotated[int, Field(strict=True, ge=8, le=55)] | None = None
    min_vmaf_floor: Annotated[float, Field(ge=75.0, le=99.0)] = 93.0
    encoder_preference: Literal["auto", "nvenc", "cpu"] = "auto"
    audio_mode: Literal["copy", "aac_192k", "opus_128k"] = "aac_192k"
    deband: bool = False
    denoise: Literal["off", "light_hqdn3d", "vulkan_nlmeans"] = "off"
    film_grain: Annotated[int, Field(strict=True, ge=0, le=50)] = 0
    sharpen: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0
    faststart: bool = True

    @model_validator(mode="after")
    def valid_convert_shape(self) -> ConvertSettings:
        if self.bit_depth == 10 and self.codec == "h264":
            raise ValueError("10-bit output requires av1 or hevc; h264 uses 8-bit High profile")
        if self.film_grain > 0 and self.codec != "av1":
            raise ValueError("film_grain synthesis is only supported for av1")
        if self.rate_mode == "target_size" and self.target_size_mb is None and self.target_size_percent is None:
            raise ValueError("target_size mode requires target_size_mb or target_size_percent")
        if self.rate_mode == "crf" and self.crf is None:
            raise ValueError("crf is required when rate_mode is crf")
        return self


def mode_validation_field(
    mode: Any,
    *,
    restoration_settings: Any,
    upscale: Any,
    subtitle: Any,
    convert: Any = None,
    profile_id: Any = None,
) -> str | None:
    """Return the offending wire field for a mode/settings shape mismatch."""
    if not isinstance(mode, str):
        return None
    if profile_id is not None and (subtitle is not None or mode in SUBTITLE_MODES):
        return "profile_id"
    if mode not in SUBTITLE_MODES and subtitle is not None:
        return "subtitle"
    if mode == "subtitle_only" and convert is not None:
        return "convert"
    expected: dict[str, dict[str, bool]] = {
        "restore_only": {"restoration_settings": True, "upscale": False},
        "upscale_only": {"restoration_settings": False, "upscale": True},
        "restore_then_upscale": {"restoration_settings": True, "upscale": True},
        "subtitle_only": {"restoration_settings": False, "upscale": False, "subtitle": True},
        "restore_only_and_subtitle": {"restoration_settings": True, "upscale": False, "subtitle": True},
        "upscale_only_and_subtitle": {"restoration_settings": False, "upscale": True, "subtitle": True},
        "restore_then_upscale_and_subtitle": {"restoration_settings": True, "upscale": True, "subtitle": True},
        "convert_only": {"restoration_settings": False, "upscale": False, "convert": True},
        "convert_and_subtitle": {"restoration_settings": False, "upscale": False, "subtitle": True, "convert": True},
    }
    rules = expected.get(mode)
    if rules is None:
        return None
    values = {
        "restoration_settings": restoration_settings,
        "upscale": upscale,
        "subtitle": subtitle,
        "convert": convert,
    }
    for name, required in rules.items():
        if required and values[name] is None:
            return name
    for name, required in rules.items():
        if not required and values[name] is not None:
            return name
    return None


def _validate_mode_shape(
    mode: str,
    *,
    restoration_settings: Any,
    upscale: Any,
    subtitle: Any,
    convert: Any = None,
    profile_id: str | None = None,
) -> None:
    """Shared mode/settings matrix for batch and single-job v2 requests."""
    if subtitle is not None and profile_id is not None:
        raise ValueError(f"{mode} requires profile_id=null when subtitle settings are provided")
    if mode in SUBTITLE_MODES and profile_id is not None:
        raise ValueError(f"{mode} requires profile_id=null")
    if mode == "restore_only" and (restoration_settings is None or upscale is not None):
        raise ValueError("restore_only requires restoration_settings and upscale=null")
    if mode == "upscale_only" and (restoration_settings is not None or upscale is None):
        raise ValueError("upscale_only requires restoration_settings=null and upscale settings")
    if mode == "restore_then_upscale" and (restoration_settings is None or upscale is None):
        raise ValueError("restore_then_upscale requires restoration_settings and upscale settings")
    if mode == "subtitle_only" and (
        restoration_settings is not None or upscale is not None or subtitle is None or convert is not None
    ):
        raise ValueError("subtitle_only requires subtitle settings and null restoration_settings/upscale/convert")
    if mode == "convert_only" and (
        restoration_settings is not None or upscale is not None or subtitle is not None or convert is None
    ):
        raise ValueError("convert_only requires convert settings and null restoration_settings/upscale/subtitle")
    if mode == "convert_and_subtitle" and (
        restoration_settings is not None or upscale is not None or subtitle is None or convert is None
    ):
        raise ValueError("convert_and_subtitle requires convert and subtitle settings and null restoration_settings/upscale")
    if mode == "restore_only_and_subtitle" and (
        restoration_settings is None or upscale is not None or subtitle is None
    ):
        raise ValueError("restore_only_and_subtitle requires restoration_settings, upscale=null, and subtitle settings")
    if mode == "upscale_only_and_subtitle" and (
        restoration_settings is not None or upscale is None or subtitle is None
    ):
        raise ValueError("upscale_only_and_subtitle requires restoration_settings=null, upscale, and subtitle settings")
    if mode == "restore_then_upscale_and_subtitle" and (
        restoration_settings is None or upscale is None or subtitle is None
    ):
        raise ValueError("restore_then_upscale_and_subtitle requires restoration_settings, upscale, and subtitle settings")
    if mode not in SUBTITLE_MODES and subtitle is not None:
        raise ValueError("subtitle settings are only valid for subtitle modes")


def validate_upscale_against_model(settings: UpscaleSettings, model: Any) -> None:
    """Raise a client-facing ValueError when settings exceed a model descriptor."""
    if settings.family != model.family:
        raise ValueError("family does not match the selected model")
    if isinstance(settings.scale, FactorScale) and settings.scale.value not in model.supported_scales:
        supported = tuple(float(value) for value in getattr(model, "supported_scales", ()))
        fast_4x_resample = (
            settings.family == "fast"
            and getattr(model, "family", None) == "fast"
            and 4.0 in supported
            and settings.scale.value in {1.5, 2.0}
        )
        if not fast_4x_resample:
            raise ValueError("scale.value is not supported by the selected model")
    if settings.temporal_stability not in model.temporal_stability_modes:
        raise ValueError("temporal_stability is not supported by the selected model")
    if not model.detail_levels:
        raise ValueError("detail_synthesis is not supported by the selected model")
    if settings.detail_synthesis not in model.detail_levels:
        raise ValueError("detail_synthesis is not supported by the selected model")
    if settings.tile_size is not None and not model.tile_support:
        raise ValueError("tiling is not supported by the selected model")


class BatchSource(StrictV2Model):
    kind: Literal["directory", "file"]
    path: Annotated[str, Field(min_length=1, max_length=4096)]

    @field_validator("path")
    @classmethod
    def valid_path(cls, value: str) -> str:
        return _absolute_local_path(value, "sources.path")


class OutputSettings(StrictV2Model):
    output_root: Annotated[str, Field(min_length=1, max_length=4096)]
    temp_root: Annotated[str, Field(min_length=1, max_length=4096)] | None = None
    container: Literal["auto", "mp4", "mkv"] = "auto"
    codec: Literal["h264", "hevc", "av1"]
    quality: Quality
    encoder_preference: Literal["auto", "nvenc", "cpu"] = Field(default="auto", exclude_if=lambda value: value == "auto")
    splice_mode: Literal["auto", "smart_gop", "full_reencode"] = Field(default="auto", exclude_if=lambda value: value == "auto")
    overwrite: Literal["reject", "replace"] = "reject"
    color_policy: Literal["sdr_bt709_only", "preserve_source"]

    @field_validator("output_root")
    @classmethod
    def valid_output_root(cls, value: str) -> str:
        return _absolute_local_path(value, "output.output_root")

    @field_validator("temp_root")
    @classmethod
    def valid_temp_root(cls, value: str | None) -> str | None:
        return _absolute_local_path(value, "output.temp_root") if value is not None else None


class BatchCreateRequest(StrictV2Model):
    sources: Annotated[list[BatchSource], Field(min_length=1)]
    recursive: bool = False
    on_error: Literal["continue"] = "continue"
    mode: _V2_MODE
    performance_mode: Literal["turbo_trt", "balanced", "cinema"] = "balanced"
    profile_id: str | None = None
    restoration_settings: RestorationSettings | None = None
    upscale: UpscaleSettings | None = None
    subtitle: SubtitleSettings | None = None
    convert: ConvertSettings | None = Field(default=None, exclude_if=lambda value: value is None)
    segmentation: SegmentationSettings | None = None
    output: OutputSettings

    @model_validator(mode="after")
    def valid_mode_fields(self) -> BatchCreateRequest:
        _validate_mode_shape(
            self.mode,
            restoration_settings=self.restoration_settings,
            upscale=self.upscale,
            subtitle=self.subtitle,
            convert=self.convert,
            profile_id=self.profile_id,
        )
        if (
            self.mode in RESTORATION_MODES
            and self.restoration_settings is not None
            and not _has_restoration_action(self.restoration_settings)
        ):
            raise ValueError("restoration modes require at least one restoration toggle enabled")
        if self.segmentation is not None and self.upscale is not None and self.segmentation != self.upscale.segmentation:
            raise ValueError("top-level and upscale segmentation settings must match")
        return self


class JobCreateV2Request(StrictV2Model):
    source: BatchSource
    restoration_settings: RestorationSettings | None = None
    upscale: UpscaleSettings | None = None
    subtitle: SubtitleSettings | None = None
    convert: ConvertSettings | None = Field(default=None, exclude_if=lambda value: value is None)
    segmentation: SegmentationSettings | None = None
    output: OutputSettings
    mode: _V2_MODE
    performance_mode: Literal["turbo_trt", "balanced", "cinema"] = "balanced"

    @model_validator(mode="after")
    def file_only(self) -> JobCreateV2Request:
        if self.source.kind != "file":
            raise ValueError("source.kind must be file for POST /api/v2/jobs")
        _validate_mode_shape(
            self.mode,
            restoration_settings=self.restoration_settings,
            upscale=self.upscale,
            subtitle=self.subtitle,
            convert=self.convert,
        )
        if (
            self.mode in RESTORATION_MODES
            and self.restoration_settings is not None
            and not _has_restoration_action(self.restoration_settings)
        ):
            raise ValueError("restoration modes require at least one restoration toggle enabled")
        if self.segmentation is not None and self.upscale is not None and self.segmentation != self.upscale.segmentation:
            raise ValueError("top-level and upscale segmentation settings must match")
        return self


class DiscardRequest(StrictV2Model):
    artifact_ids: Annotated[list[Annotated[str, Field(min_length=1, max_length=128)]], Field(min_length=1, max_length=256)]

    @model_validator(mode="after")
    def unique_artifacts(self) -> DiscardRequest:
        if len(set(self.artifact_ids)) != len(self.artifact_ids):
            raise ValueError("artifact_ids must be unique")
        return self


def model_dump_jsonable(value: BaseModel) -> dict[str, Any]:
    return value.model_dump(mode="json")
