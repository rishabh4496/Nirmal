"""Frozen, dependency-free Nirmal pipeline vocabulary.

This module defines shared contract types only. Runtime modules do not import it
yet; passing a type check is not evidence that a processing worker is available.
"""

from __future__ import annotations

from typing import Literal, NotRequired, Required, TypedDict

CanonicalJobState = Literal[
    "IDLE",
    "QUEUED",
    "PROBING",
    "DETECTING",
    "RECONSTRUCTING",
    "UPSCALING",
    "MUXING",
    "PAUSED",
    "STOPPING",
    "CANCELLING",
    "CANCELLED",
    "DONE",
    "FAILED",
]
V1PersistedJobState = Literal[
    "queued", "probing", "scanning", "restoring", "verifying", "assembling",
    "paused", "cancelling", "completed", "failed", "cancelled",
]
V2PersistedJobState = Literal[
    "queued", "probing", "scanning", "restoring", "verifying", "upscaling",
    "output_verifying", "assembling", "paused", "stopping", "stopped",
    "cancelling", "completed", "failed", "cancelled",
]
V2RunControlState = Literal["none", "stopping", "stopped"]
V2PartState = Literal["queued", "processing", "finalizing", "ready", "partial_ready", "failed"]
V1Stage = Literal["scan", "restore", "verify", "assemble"]
V2Stage = Literal["scan", "restore", "verify", "upscale", "assemble", "output_verify"]
# Canonical legacy tiers (TIER_12GB_RTX4070, TIER_6GB_RTX3060) are retained alongside
# revamp v2 VRAM capacity tiers (TIER_8GB, TIER_12GB, TIER_16GB, TIER_24GB_PLUS).
VramTier = Literal[
    "TIER_12GB_RTX4070",
    "TIER_6GB_RTX3060",
    "TIER_8GB",
    "TIER_12GB",
    "TIER_16GB",
    "TIER_24GB_PLUS",
]
GpuAccelerationRung = Literal[
    "RUNG_1_TENSORRT_RTX",
    "RUNG_2_TORCH_COMPILE_OR_ORT_CUDA",
    "RUNG_3_PYTORCH_CUDA_FP16",
    "RUNG_4_DIAGNOSTIC_CPU",
]
CoverageMode = Literal["auto_spans", "manual_brush", "full_frame"]
SpliceMode = Literal["auto", "smart_gop", "full_reencode"]
VerificationMode = Literal["telemetry_only", "strict_auto_revert"]
InstantFrameTier = Literal[1, 2]
V1EventType = Literal[
    "job.snapshot", "job.state", "stage.changed", "probe.completed", "scan.progress",
    "span.updated", "restore.progress", "verification.result", "assembly.progress",
    "telemetry.sample", "log", "job.completed", "job.failed", "job.cancelled",
]


class GpuPreflightStatus(TypedDict):
    active_rung: GpuAccelerationRung
    preferred_rung: GpuAccelerationRung
    cuda_available: bool
    diagnostic_cpu_fallback_allowed: bool
    diagnostic_cpu_active: bool
    device_name: str | None
    driver_version: str | None
    vram_total_mb: float | None
    vram_free_mb: float | None
    vram_tier: VramTier | None
    wddm_mode: str | None
    trt_rtx_available: bool
    ort_cuda_available: bool
    pynv_codec_available: bool
    degraded_reason: str | None


class ManualBrushStroke(TypedDict, total=False):
    stroke_id: str
    frame_index: int
    start_frame: int | None
    end_frame: int | None
    propagate_mode: Literal["none", "bbox_track", "optical_flow"]
    points: list[tuple[float, float]]
    radius_px: float
    erase: bool


class FaceIdentityPayload(TypedDict, total=False):
    face_enhancement_enabled: bool
    face_backend: Literal["auto", "codeformer", "gfpgan"]
    face_identity_lock_enabled: bool
    allow_non_commercial_identity_models: bool
    reference_face_path: str | None
    reference_frame_index: int | None
    fidelity: float


class LoraModulePayload(TypedDict, total=False):
    module_id: str | None
    path: str
    strength: float
    enabled: bool


class VerificationPolicy(TypedDict):
    mode: Required[VerificationMode]
    strict_auto_revert: Required[bool]
    residual_block_threshold: NotRequired[float]
    minimum_sharpness_gain: NotRequired[float]


class InstantFrameWsRequest(TypedDict):
    type: Required[Literal["preview.request"]]
    request_seq: Required[int]
    path: Required[str]
    media_kind: Required[Literal["video", "image"]]
    render_mode: Required[str]
    coverage_mode: Required[CoverageMode]
    frame_index: NotRequired[int | None]
    timestamp_seconds: NotRequired[float | None]
    tiers: NotRequired[list[InstantFrameTier]]
    temporal_window_frames: NotRequired[int]
    roi_box: NotRequired[list[float] | None]
    manual_strokes: NotRequired[list[ManualBrushStroke]]
    restoration_model_id: NotRequired[str]
    restoration_strength: NotRequired[float]
    blur_backend: NotRequired[str]
    face_identity: NotRequired[FaceIdentityPayload | None]
    lora_modules: NotRequired[list[LoraModulePayload]]
    upscale_model_id: NotRequired[str | None]
    scale_factor: NotRequired[float | None]
    non_commercial_accepted: NotRequired[bool]
    sensitivity: NotRequired[Literal["low", "normal", "balanced", "high", "aggressive"] | None]
    restore_general_enabled: NotRequired[bool | None]
    performance_mode: NotRequired[str | None]
    convert_settings: NotRequired[dict[str, object] | None]
    subtitle_preview: NotRequired[dict[str, object] | None]


class InstantFrameWsHeader(TypedDict):
    type: Required[Literal["preview.frame", "preview.cancelled", "preview.error"]]
    request_seq: Required[int]
    tier: Required[InstantFrameTier | None]
    frame_index: Required[int]
    width: Required[int]
    height: Required[int]
    mime_type: Required[Literal["image/webp", "image/png", "application/octet-stream"]]
    elapsed_ms: Required[float]
    gpu_rung: Required[GpuAccelerationRung | None]
    temporal_window_used: Required[int]
    cancelled: Required[bool]
    asset_url: NotRequired[str | None]
    error: NotRequired[dict[str, object] | None]


class TelemetryFrame(TypedDict):
    fps_current: float | None
    fps_avg: float | None
    vram_used_mb: float | None
    vram_total_mb: float | None
    stage_name: str | None
    stage_pct: float | None
    overall_pct: float | None
    eta_sec: float | None
    skipped_frames: int
    reconstructed_frames: int
    bottleneck_stage: str | None
    worker_pid: int | None
    gpu_rung: NotRequired[GpuAccelerationRung | None]
    vram_tier: NotRequired[VramTier | None]


class ErrorEnvelope(TypedDict):
    """Worker-level typed error; HTTP/WebSocket API errors use a separate schema."""

    code: str
    stage: str | None
    recoverable: bool
    message: str
    remediation: str | None
    trace_id: str


class CanonicalJobProjection(TypedDict):
    job_state: CanonicalJobState
    persisted_state: V1PersistedJobState | V2PersistedJobState
    run_control_state: V2RunControlState


class V1EventEnvelope(TypedDict):
    protocol_version: Literal[1]
    job_id: str
    seq: int
    at: str
    type: V1EventType
    data: dict[str, object]


class V2PersistedEventEnvelope(TypedDict):
    protocol_version: Literal[2]
    batch_id: str
    job_id: str | None
    seq: int
    batch_seq: int
    job_seq: int | None
    at: str
    type: Literal[
        "batch.snapshot", "batch.item", "upscale.progress", "upscale.profile",
        "output_verification.result", "part.progress", "part.ready",
        "output.partial_ready", "job.stopping", "job.stopped", "job.state",
        "job.snapshot",
    ]
    data: dict[str, object]
