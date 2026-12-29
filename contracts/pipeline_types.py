"""Frozen, dependency-free Nirmal pipeline vocabulary.

This module defines shared contract types only. Runtime modules do not import it
yet; passing a type check is not evidence that a processing worker is available.
"""

from __future__ import annotations

from typing import Literal, TypedDict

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
VramTier = Literal["TIER_12GB_RTX4070", "TIER_6GB_RTX3060"]
V1EventType = Literal[
    "job.snapshot", "job.state", "stage.changed", "probe.completed", "scan.progress",
    "span.updated", "restore.progress", "verification.result", "assembly.progress",
    "telemetry.sample", "log", "job.completed", "job.failed", "job.cancelled",
]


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
