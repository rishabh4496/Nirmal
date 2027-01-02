"""Strict Pydantic v2 contracts for jobs, spans, and durable events."""

from __future__ import annotations

import re
from datetime import datetime
from enum import Enum
from pathlib import Path, PureWindowsPath
from typing import Annotated, Any, Literal, TypeAlias, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_serializer,
    model_validator,
)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, validate_assignment=True)


class JobState(str, Enum):
    QUEUED = "queued"
    PROBING = "probing"
    SCANNING = "scanning"
    RESTORING = "restoring"
    VERIFYING = "verifying"
    ASSEMBLING = "assembling"
    PAUSED = "paused"
    CANCELLING = "cancelling"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class Stage(str, Enum):
    SCAN = "scan"
    RESTORE = "restore"
    VERIFY = "verify"
    ASSEMBLE = "assemble"


class StageRunState(str, Enum):
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class SpanKind(str, Enum):
    CLEAN_PASSTHROUGH = "clean_passthrough"
    MOSAIC_LTX = "mosaic_ltx"
    PRIOR_DEMOSAIC_RESCUE = "prior_demosaic_rescue"
    FACE_MOSAIC = "face_mosaic"
    LOCALIZED_BLUR = "localized_blur"


class SpanState(str, Enum):
    DETECTED = "detected"
    RESTORING = "restoring"
    VERIFYING = "verifying"
    VERIFIED = "verified"
    RETRY_PENDING = "retry_pending"
    FLAGGED = "flagged"
    DISABLED = "disabled"
    FAILED = "failed"


class EventType(str, Enum):
    JOB_SNAPSHOT = "job.snapshot"
    JOB_STATE = "job.state"
    STAGE_CHANGED = "stage.changed"
    PROBE_COMPLETED = "probe.completed"
    SCAN_PROGRESS = "scan.progress"
    SPAN_UPDATED = "span.updated"
    RESTORE_PROGRESS = "restore.progress"
    VERIFICATION_RESULT = "verification.result"
    ASSEMBLY_PROGRESS = "assembly.progress"
    TELEMETRY_SAMPLE = "telemetry.sample"
    LOG = "log"
    JOB_COMPLETED = "job.completed"
    JOB_FAILED = "job.failed"
    JOB_CANCELLED = "job.cancelled"


class VerificationVerdict(str, Enum):
    PASS = "pass"
    BORDERLINE = "borderline"
    FAIL = "fail"


class Sensitivity(str, Enum):
    LOW = "low"
    NORMAL = "normal"
    BALANCED = "balanced"
    HIGH = "high"
    AGGRESSIVE = "aggressive"


class RescueMode(str, Enum):
    AUTO_GUIDED = "auto_guided"
    DIRECT_DIFFUSION = "direct_diffusion"
    TWO_STAGE = "two_stage"


class Quantization(str, Enum):
    AUTO = "auto"
    FP8 = "fp8"
    INT8 = "int8"
    NF4 = "nf4"
    NONE = "none"


class DevicePolicy(str, Enum):
    AUTO = "auto"
    EXPLICIT = "explicit"


class OutputCodec(str, Enum):
    H264 = "h264"
    HEVC = "hevc"
    AV1 = "av1"


class Quality(str, Enum):
    SAME_AS_SOURCE = "same_as_source"
    HIGHER = "higher"


class PostJobAction(str, Enum):
    NONE = "none"
    SLEEP = "sleep"
    SHUTDOWN = "shutdown"


class TeaCache(StrictModel):
    mode: Literal["auto", "enabled", "disabled"] = "auto"
    threshold: Annotated[float, Field(strict=True, ge=0.0, le=1.0, allow_inf_nan=False)] | None = None


class VerificationSettings(StrictModel):
    residual_block_threshold: Annotated[float, Field(strict=True, ge=0.0, le=1.0, allow_inf_nan=False)] = 0.15
    minimum_sharpness_gain: Annotated[float, Field(strict=True, ge=0.0, allow_inf_nan=False)] = 0.10
    max_retries: Annotated[int, Field(strict=True, ge=0, le=2)] = 2


_MODEL_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,127}$")
_LTX_MODELS = {"kiyo-ltx-v1.2", "open-jasna-ltx", "ltx-2.5-ic-loras"}
_TIME_RE = re.compile(r"^([0-9]{2}):([0-9]{2}):([0-9]{2})\.([0-9]{3})$")
_UTC_TIMESTAMP = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]+)?Z$")


def _valid_local_absolute_path(value: str) -> bool:
    if not value or re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", value):
        return False
    if value.startswith(("\\\\", "//")):
        return False
    return PureWindowsPath(value).is_absolute() or Path(value).is_absolute()


class JobSettings(StrictModel):
    detector_id: Literal["rfdetr-seg-medium"] = "rfdetr-seg-medium"
    model_id: str = "kiyo-ltx-v1.2"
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
    device_ids: list[str] = Field(default_factory=list)
    gpu_memory_cap_percent: Annotated[int, Field(strict=True, ge=1, le=90)] = 90
    ram_cap_bytes: Annotated[int, Field(strict=True, gt=0)] | None = None
    gpu_time_cap_seconds: Annotated[int, Field(strict=True, gt=0)] | None = None
    output_codec: OutputCodec = OutputCodec.H264
    quality: Quality = Quality.SAME_AS_SOURCE
    limit_1080p: bool = False
    keep_full_frame_rate: bool = False
    vr_video: bool = False
    export_patch: bool = False
    # No machine path is assumed: a request or its profile must supply both roots, and
    # JobStore.create_job rejects the effective settings when either is still missing.
    weights_root: str | None = None
    output_root: str | None = None
    temp_root: str | None = None
    post_job_action: PostJobAction = PostJobAction.NONE

    @model_serializer(mode="wrap")
    def serialize_selected_pipeline(self, handler: Any) -> dict[str, Any]:
        data = handler(self)
        if self.model_id not in _LTX_MODELS:
            for key in ("ltx_strength", "ltx_window_frames", "ltx_overlap_frames", "tail_reflect_pad_frames"):
                data.pop(key, None)
        elif self.model_id not in {"kiyo-ltx-v1.2", "open-jasna-ltx"}:
            data.pop("ltx_window_frames", None)
            data.pop("ltx_overlap_frames", None)
        return data

    @field_validator("model_id")
    @classmethod
    def validate_model_id(cls, value: str) -> str:
        if not _MODEL_ID.fullmatch(value):
            raise ValueError("model_id must be a registered-style lowercase identifier")
        return value

    @model_validator(mode="after")
    def validate_cross_fields(self) -> JobSettings:
        explicit = self.model_fields_set
        ltx_keys = {"ltx_strength", "ltx_window_frames", "ltx_overlap_frames", "tail_reflect_pad_frames"}
        frame_models = {"kiyo-ltx-v1.2", "open-jasna-ltx"}
        if self.model_id not in _LTX_MODELS and explicit.intersection(ltx_keys):
            raise ValueError("LTX-only settings are not accepted for a non-LTX model")
        if self.model_id in _LTX_MODELS:
            if self.ltx_strength is None:
                if "ltx_strength" in explicit:
                    raise ValueError("LTX strength cannot be null")
                object.__setattr__(self, "ltx_strength", 1.05)
            if self.tail_reflect_pad_frames is None:
                if "tail_reflect_pad_frames" in explicit:
                    raise ValueError("LTX pipelines require tail_reflect_pad_frames=8")
                object.__setattr__(self, "tail_reflect_pad_frames", 8)
            if self.model_id not in frame_models and explicit.intersection({"ltx_window_frames", "ltx_overlap_frames"}):
                raise ValueError("This model does not accept LTX window settings")
            defaults = {"kiyo-ltx-v1.2": (96, 12), "open-jasna-ltx": (121, 17)}.get(self.model_id)
            if defaults is not None:
                if self.ltx_window_frames is None and "ltx_window_frames" not in explicit:
                    object.__setattr__(self, "ltx_window_frames", defaults[0])
                if self.ltx_overlap_frames is None and "ltx_overlap_frames" not in explicit:
                    object.__setattr__(self, "ltx_overlap_frames", defaults[1])
        else:
            object.__setattr__(self, "ltx_strength", None)
            object.__setattr__(self, "ltx_window_frames", None)
            object.__setattr__(self, "ltx_overlap_frames", None)
            object.__setattr__(self, "tail_reflect_pad_frames", None)
        if self.model_id in {"kiyo-ltx-v1.2", "open-jasna-ltx"}:
            expected = (96, 12) if self.model_id == "kiyo-ltx-v1.2" else (121, 17)
            if (self.ltx_window_frames, self.ltx_overlap_frames) != expected:
                raise ValueError(f"{self.model_id} requires ltx_window_frames/ltx_overlap_frames={expected[0]}/{expected[1]}")
        if self.model_id in _LTX_MODELS and self.tail_reflect_pad_frames != 8:
            raise ValueError("LTX pipelines require tail_reflect_pad_frames=8")
        if self.device_policy is DevicePolicy.EXPLICIT and not self.device_ids:
            raise ValueError("explicit device_policy requires at least one device_id")
        if len(set(self.device_ids)) != len(self.device_ids):
            raise ValueError("device_ids must be unique")
        for field_name in ("weights_root", "output_root"):
            value = getattr(self, field_name)
            if value is not None and not _valid_local_absolute_path(value):
                raise ValueError(f"{field_name} must be an absolute local directory")
        if self.temp_root is not None and not _valid_local_absolute_path(self.temp_root):
            raise ValueError("temp_root must be an absolute local directory or null")
        for path in self.lora_paths:
            if not _valid_local_absolute_path(path):
                raise ValueError("lora_paths must contain absolute local paths")
        return self


class WholeSelection(StrictModel):
    kind: Literal["whole"]


class RangeSelection(StrictModel):
    kind: Literal["range"]
    start: str
    end: str

    @field_validator("start", "end")
    @classmethod
    def validate_time(cls, value: str) -> str:
        return _parse_time(value)

    @field_validator("end")
    @classmethod
    def increasing(cls, value: str, info: ValidationInfo) -> str:
        # Checked on the field so the error is reported at selection.end.
        start = info.data.get("start")
        if start is not None and _time_millis(start) >= _time_millis(value):
            raise ValueError("The end time must follow the start time.")
        return value


class StartDurationSelection(StrictModel):
    kind: Literal["start_duration"]
    start: str
    duration: str

    @field_validator("start", "duration")
    @classmethod
    def validate_time(cls, value: str) -> str:
        return _parse_time(value)

    @field_validator("duration")
    @classmethod
    def positive_duration(cls, value: str) -> str:
        if _time_millis(value) <= 0:
            raise ValueError("selection.duration must be greater than zero")
        return value


def _parse_time(value: str) -> str:
    match = _TIME_RE.fullmatch(value)
    if not match or int(match.group(2)) > 59 or int(match.group(3)) > 59:
        raise ValueError("time must use strict HH:MM:SS.mmm format")
    return value


def _time_millis(value: str) -> int:
    match = _TIME_RE.fullmatch(value)
    assert match is not None
    hours, minutes, seconds, millis = map(int, match.groups())
    return (((hours * 60) + minutes) * 60 + seconds) * 1000 + millis


def _valid_utc_timestamp(value: str) -> str:
    if not _UTC_TIMESTAMP.fullmatch(value):
        raise ValueError("timestamp must be an RFC 3339 UTC string ending in Z")
    try:
        datetime.fromisoformat(value[:-1] + "+00:00")  # noqa: FURB162 — preserve the locked v1 timestamp parser.
    except ValueError as exc:
        raise ValueError("timestamp must be a valid RFC 3339 UTC date and time") from exc
    return value


Selection: TypeAlias = Annotated[WholeSelection | RangeSelection | StartDurationSelection, Field(discriminator="kind")]


class JobCreateRequest(StrictModel):
    input: str
    output: str
    selection: Selection
    profile_id: str | None = None
    settings: JobSettings = Field(default_factory=JobSettings)

    @field_validator("profile_id")
    @classmethod
    def valid_profile_id(cls, value: str | None) -> str | None:
        return _uuid4(value, nullable=True)


class RectShape(StrictModel):
    kind: Literal["rect"]
    rect: tuple[Annotated[int, Field(strict=True)], Annotated[int, Field(strict=True)], Annotated[int, Field(strict=True)], Annotated[int, Field(strict=True)]]

    @field_validator("rect")
    @classmethod
    def ordered(cls, value: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        x0, y0, x1, y1 = value
        if x0 < 0 or y0 < 0 or x0 >= x1 or y0 >= y1:
            raise ValueError("rectangle must have non-negative, ordered, non-empty bounds")
        return value


class PolygonShape(StrictModel):
    kind: Literal["polygon"]
    points: list[tuple[Annotated[int, Field(strict=True)], Annotated[int, Field(strict=True)]]]

    @field_validator("points")
    @classmethod
    def enough_points(cls, value: list[tuple[int, int]]) -> list[tuple[int, int]]:
        if len(value) < 3:
            raise ValueError("polygon requires at least three points")
        if any(x < 0 or y < 0 for x, y in value):
            raise ValueError("polygon points must be non-negative")
        return value


RoiShape: TypeAlias = Annotated[RectShape | PolygonShape, Field(discriminator="kind")]


class ManualRoi(StrictModel):
    roi_id: str
    start_frame: Annotated[int, Field(strict=True, ge=0)]
    end_frame: Annotated[int, Field(strict=True, ge=0)]
    forced_kind: Literal["mosaic_ltx", "prior_demosaic_rescue"]
    enabled: bool = True
    shape: RoiShape

    @field_validator("roi_id")
    @classmethod
    def valid_roi_id(cls, value: str) -> str:
        return cast(str, _uuid4(value))

    @model_validator(mode="after")
    def ordered_frames(self) -> ManualRoi:
        if self.start_frame > self.end_frame:
            raise ValueError("manual ROI frame bounds are inclusive and ordered")
        return self


class SpanPatch(StrictModel):
    expected_revision: Annotated[int, Field(strict=True, ge=0)]
    enabled: bool | None = None
    manual_rois: list[ManualRoi] | None = None

    @model_validator(mode="after")
    def has_patch(self) -> SpanPatch:
        if "enabled" not in self.model_fields_set and "manual_rois" not in self.model_fields_set:
            raise ValueError("at least one of enabled or manual_rois is required")
        return self


class SpanROI(StrictModel):
    frame: Annotated[int, Field(strict=True, ge=0)]
    x0: Annotated[int, Field(strict=True, ge=0)]
    y0: Annotated[int, Field(strict=True, ge=0)]
    x1: Annotated[int, Field(strict=True, gt=0)]
    y1: Annotated[int, Field(strict=True, gt=0)]

    @model_validator(mode="after")
    def ordered(self) -> SpanROI:
        if self.x0 >= self.x1 or self.y0 >= self.y1:
            raise ValueError("ROI bounds must be ordered and non-empty")
        return self


class SourceMedia(StrictModel):
    path: str
    sha256: str
    width: Annotated[int, Field(strict=True, gt=0)]
    height: Annotated[int, Field(strict=True, gt=0)]
    fps_num: Annotated[int, Field(strict=True, gt=0)]
    fps_den: Annotated[int, Field(strict=True, gt=0)]
    time_base_num: Annotated[int, Field(strict=True, gt=0)]
    time_base_den: Annotated[int, Field(strict=True, gt=0)]

    @field_validator("sha256")
    @classmethod
    def valid_sha256(cls, value: str) -> str:
        if not re.fullmatch(r"[0-9a-fA-F]{64}", value):
            raise ValueError("sha256 must contain 64 hexadecimal characters")
        return value.lower()


class SpanRecord(StrictModel):
    span_id: str
    revision: Annotated[int, Field(strict=True, ge=0)] = 0
    start_frame: Annotated[int, Field(strict=True, ge=0)]
    end_frame: Annotated[int, Field(strict=True, ge=0)]
    kind: SpanKind
    state: SpanState = SpanState.DETECTED
    shot_id: Annotated[int, Field(strict=True, ge=0)] | None = None
    confidence: Annotated[float, Field(strict=True, ge=0.0, le=1.0, allow_inf_nan=False)] | None = None
    rois: list[SpanROI] = Field(default_factory=list)
    context_start_frame: Annotated[int, Field(strict=True, ge=0)] | None = None
    context_end_frame: Annotated[int, Field(strict=True, ge=0)] | None = None
    retry_count: Annotated[int, Field(strict=True, ge=0)] = 0
    manual_rois: list[ManualRoi] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    output_ref: str | None = None
    stage2_result: dict[str, Any] | None = None

    @field_validator("span_id")
    @classmethod
    def valid_span_id(cls, value: str) -> str:
        return cast(str, _uuid4(value))

    @model_validator(mode="after")
    def valid_bounds(self) -> SpanRecord:
        if self.start_frame > self.end_frame:
            raise ValueError("span frame bounds must be inclusive and ordered")
        if self.context_start_frame is not None and self.context_start_frame > self.start_frame:
            raise ValueError("context_start_frame cannot follow start_frame")
        if self.context_end_frame is not None and self.context_end_frame < self.end_frame:
            raise ValueError("context_end_frame cannot precede end_frame")
        if any(not self.start_frame <= roi.frame <= self.end_frame for roi in self.rois):
            raise ValueError("ROI frames must be inside the inclusive span frame range")
        if any(roi.start_frame < self.start_frame or roi.end_frame > self.end_frame for roi in self.manual_rois):
            raise ValueError("manual ROI frames must be inside the inclusive span frame range")
        if self.kind is SpanKind.CLEAN_PASSTHROUGH and self.state in {
            SpanState.RESTORING, SpanState.VERIFYING, SpanState.VERIFIED, SpanState.RETRY_PENDING, SpanState.FLAGGED
        }:
            raise ValueError("clean_passthrough spans do not enter restoration or verification states")
        return self


class SpanManifest(StrictModel):
    manifest_version: Literal[1] = 1
    job_id: str
    source: SourceMedia | None = None
    revision: Annotated[int, Field(strict=True, ge=0)] = 0
    spans: list[SpanRecord] = Field(default_factory=list)

    @field_validator("job_id")
    @classmethod
    def valid_job_id(cls, value: str) -> str:
        return cast(str, _uuid4(value))


class ResolvedMedia(StrictModel):
    path: str | None = None
    sha256: str | None = None
    width: Annotated[int, Field(strict=True, gt=0)] | None = None
    height: Annotated[int, Field(strict=True, gt=0)] | None = None
    fps_num: Annotated[int, Field(strict=True, gt=0)] | None = None
    fps_den: Annotated[int, Field(strict=True, gt=0)] | None = None
    time_base_num: Annotated[int, Field(strict=True, gt=0)] | None = None
    time_base_den: Annotated[int, Field(strict=True, gt=0)] | None = None
    total_frames: Annotated[int, Field(strict=True, gt=0)] | None = None
    start_frame: Annotated[int, Field(strict=True, ge=0)] | None = None
    end_frame: Annotated[int, Field(strict=True, ge=0)] | None = None

    @field_validator("sha256")
    @classmethod
    def valid_sha256(cls, value: str | None) -> str | None:
        if value is not None and not re.fullmatch(r"[0-9a-fA-F]{64}", value):
            raise ValueError("sha256 must contain 64 hexadecimal characters")
        return value.lower() if value is not None else None


class StageRunRecord(StrictModel):
    job_id: str
    stage: Stage
    attempt: Annotated[int, Field(strict=True, ge=1)]
    state: StageRunState
    started_at: str
    finished_at: str | None = None
    checkpoint: dict[str, Any] | None = None
    error: dict[str, Any] | None = None

    @field_validator("job_id")
    @classmethod
    def valid_job_id(cls, value: str) -> str:
        return cast(str, _uuid4(value))

    @field_validator("started_at", "finished_at")
    @classmethod
    def valid_times(cls, value: str | None) -> str | None:
        return _valid_utc_timestamp(value) if value is not None else None


class JobSnapshot(StrictModel):
    job_id: str
    state: JobState
    stage: Stage | None
    created_at: str
    updated_at: str
    request: dict[str, Any]
    resolved_media: ResolvedMedia | dict[str, Any] | None = None
    progress: dict[str, Any] = Field(default_factory=dict)
    retry_count: Annotated[int, Field(strict=True, ge=0)] = 0
    output_path: str
    error: dict[str, Any] | None = None
    requested_action: Literal["pause", "cancel"] | None = None
    event_cursor: Annotated[int, Field(strict=True, ge=0)] = 0
    stage_runs: list[StageRunRecord] = Field(default_factory=list)

    @field_validator("job_id")
    @classmethod
    def valid_job_id(cls, value: str) -> str:
        return cast(str, _uuid4(value))

    @field_validator("created_at", "updated_at")
    @classmethod
    def valid_times(cls, value: str) -> str:
        return _valid_utc_timestamp(value)


class EventEnvelope(StrictModel):
    protocol_version: Literal[1]
    job_id: str
    seq: Annotated[int, Field(strict=True, ge=1)]
    at: str
    type: EventType
    data: dict[str, Any]

    @field_validator("job_id")
    @classmethod
    def valid_job_id(cls, value: str) -> str:
        return cast(str, _uuid4(value))

    @field_validator("at")
    @classmethod
    def valid_time(cls, value: str) -> str:
        return _valid_utc_timestamp(value)


class ControlResult(StrictModel):
    snapshot: JobSnapshot
    changed: bool


class ModelArtifactRecord(StrictModel):
    model_id: str
    artifact_path: str
    expected_bytes: Annotated[int, Field(strict=True, ge=0)] | None = None
    observed_bytes: Annotated[int, Field(strict=True, ge=0)] | None = None
    sha256: str | None = None
    license_id: str | None = None
    verification_state: Literal["verified", "unverified", "mismatch", "missing"]
    verified_at: str | None = None

    @field_validator("sha256")
    @classmethod
    def valid_sha256(cls, value: str | None) -> str | None:
        if value is not None and not re.fullmatch(r"[0-9a-fA-F]{64}", value):
            raise ValueError("sha256 must contain 64 hexadecimal characters")
        return value.lower() if value is not None else None

    @field_validator("verified_at")
    @classmethod
    def valid_time(cls, value: str | None) -> str | None:
        return _valid_utc_timestamp(value) if value is not None else None


def _uuid4(value: str | None, *, nullable: bool = False) -> str | None:
    if value is None and nullable:
        return None
    if not isinstance(value, str) or not re.fullmatch(
        r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}", value
    ):
        raise ValueError("ID must be a lowercase UUIDv4 string")
    return value
