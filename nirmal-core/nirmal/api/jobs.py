"""Background dispatch for durable, real Stage 1 scan jobs."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import math
import os
import re
import shutil
import threading
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from nirmal.core import (
    ConflictError,
    EventType,
    JobState,
    JobStore,
    SpanKind,
    SpanROI,
    SpanState,
    Stage,
    StageRunState,
    VerificationSettings,
    VerificationVerdict,
)
from nirmal.engines.ltx_worker import LtxWorkerClient, LtxWorkerConfig
from nirmal.muxer.frame_mux import FrameMuxConfig, FrameMuxResult, FrameMuxStatus, ReplacementFrameStore, mux_video_with_replacements
from nirmal.restore import (
    RestoreConfig,
    compute_window_crop_rect,
    effective_roi_for_frame,
    iter_frame_range,
    probe_video_stream,
    resolve_span_rois,
    restore_manifest,
)
from nirmal.scanner import RfdetrDetector, run_scan_stage
from nirmal.scanner.manifest import sha256_file
from nirmal.scanner.stage import ScanStageCancelled, ScanStagePaused
from nirmal.restore.types import ManifestRestoreResult, RestoreCheckpoint
from nirmal.verifier import (
    CheckStatus,
    MetricCheck,
    RetryRecommendation,
    VerificationResult,
    VerificationStatus,
    verify_frame_pairs,
)
from nirmal.verifier.rfdetr import RfdetrResidualBlockDetector


logger = logging.getLogger(__name__)


class RestoreStagePaused(RuntimeError):
    """Internal control signal raised when restore reaches a pause boundary."""


class RestoreStageCancelled(RuntimeError):
    """Internal control signal raised when restore reaches a cancel boundary."""


class PipelineStagePaused(RuntimeError):
    """Internal control signal raised after a durable pipeline-stage pause."""


class PipelineStageCancelled(RuntimeError):
    """Internal control signal raised when a pipeline stage is cancelled."""


class PipelineStageControlLost(RuntimeError):
    """A stopping signal arrived without a durable pause or cancel behind it."""


class CleanCopyCancelled(RuntimeError):
    """A cancel or pause reached the clean-copy publication before its atomic link."""


# States a shutdown cancels. PAUSED jobs are left as they are, so they can be resumed later.
_SHUTDOWN_CANCELLABLE_STATES = frozenset(
    {
        JobState.PROBING,
        JobState.SCANNING,
        JobState.RESTORING,
        JobState.VERIFYING,
        JobState.ASSEMBLING,
    }
)


def _restore_worker(settings: dict[str, Any]) -> LtxWorkerClient:
    """Build the opt-in isolated LTX worker from local, explicit configuration."""
    python_executable = os.environ.get("NIRMAL_LTX_WORKER_PYTHON")
    model_id = settings.get("model_id")
    # The release contract in ltx_env currently documents this exact model/version
    # pairing. Other registered model IDs remain unavailable until their weights
    # layout and adapter contract are verified.
    weights_version = "ltx-v1.2" if model_id == "kiyo-ltx-v1.2" else None
    weights_root = settings.get("weights_root")
    raw_lora_paths = settings.get("lora_paths")
    supported_adapters = not isinstance(raw_lora_paths, list) or len(raw_lora_paths) <= 1
    enabled = bool(
        python_executable
        and weights_version
        and supported_adapters
        and isinstance(weights_root, str)
        and weights_root
    )
    return LtxWorkerClient(
        LtxWorkerConfig(
            enabled=enabled,
            python_executable=python_executable,
            weights_root=weights_root if isinstance(weights_root, str) else None,
            weights_version=weights_version or "ltx-v1.2",
        )
    )


def _sensitivity_threshold(sensitivity: Any) -> float:
    from nirmal.scanner.frequency import get_sensitivity_calibration

    return get_sensitivity_calibration(sensitivity if sensitivity is not None else "balanced").detector_threshold


def _verification_detector(settings: dict[str, Any]) -> RfdetrResidualBlockDetector:
    """Load the residual detector for every positive span kind Stage 3 supports."""
    return RfdetrResidualBlockDetector.load_verified(
        settings.get("weights_root"),
        device=_resolve_scan_device(settings),
        temp_dir=settings.get("temp_root") if isinstance(settings.get("temp_root"), str) else None,
        threshold=_sensitivity_threshold(settings.get("sensitivity", "balanced")),
        prior_demosaic_sensitivity=settings.get("prior_demosaic_sensitivity", "normal"),
        include_kinds=("mosaic_ltx", "prior_demosaic_rescue"),
    )


def _restore_config(settings: dict[str, Any]) -> RestoreConfig:
    raw_lora_paths = settings.get("lora_paths")
    adapter_path = raw_lora_paths[0] if isinstance(raw_lora_paths, list) and len(raw_lora_paths) == 1 else None
    strength = settings.get("ltx_strength", 1.05)
    window_frames = settings.get("ltx_window_frames", 96)
    overlap_frames = settings.get("ltx_overlap_frames", 12)
    return RestoreConfig(
        strength=float(strength) if isinstance(strength, (int, float)) and not isinstance(strength, bool) else 1.05,
        window_frames=window_frames if isinstance(window_frames, int) and not isinstance(window_frames, bool) else 96,
        seam_overlap_frames=overlap_frames if isinstance(overlap_frames, int) and not isinstance(overlap_frames, bool) else 12,
        adapter_path=adapter_path,
    )


def _span_status_counts(result: ManifestRestoreResult) -> dict[str, int]:
    counts: dict[str, int] = {}
    for span_result in result.span_results:
        key = span_result.status.value
        counts[key] = counts.get(key, 0) + 1
    return counts


def _replacement_digests_from_checkpoint(value: Any) -> dict[int, str]:
    """Validate and decode the durable Stage 3 replacement-content identity map."""
    if not isinstance(value, dict):
        raise ValueError("durable Stage 3 replacement content identity is missing")
    decoded: dict[int, str] = {}
    for raw_index, digest in value.items():
        if not isinstance(raw_index, str) or not re.fullmatch(r"0|[1-9][0-9]*", raw_index):
            raise ValueError("durable Stage 3 replacement frame index is malformed")
        index = int(raw_index)
        if index in decoded or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("durable Stage 3 replacement frame digest is malformed")
        decoded[index] = digest
    return decoded


def _verified_replacement_indices(spans: Any) -> list[int]:
    """Return the exact absolute frame coverage that verified spans require."""
    return sorted(
        index
        for span in spans
        if span.kind is not SpanKind.CLEAN_PASSTHROUGH and span.state is SpanState.VERIFIED
        for index in range(span.start_frame, span.end_frame + 1)
    )


def _require_exact_replacement_coverage(expected: list[int], actual: list[int]) -> None:
    if expected != actual:
        raise ValueError("verified frame coverage does not match restored-frame artifacts")


def _require_all_active_spans_verified(spans: Any) -> None:
    """Refuse assembly while any active span lacks a Stage 3 PASS outcome.

    Without this check an unverified span is silently left out of the expected
    replacement coverage, and a manifest with no verified spans takes the clean-copy
    path, which would publish the unrestored source as verified output.
    """
    for span in spans:
        if span.kind is SpanKind.CLEAN_PASSTHROUGH or span.state is SpanState.DISABLED:
            continue
        if span.state is not SpanState.VERIFIED:
            raise ValueError("verified assembly requires every active span to be verified")


# The muxer reports every decoded frame. Persisting each report would write one durable
# event per frame, so assembly progress is admitted once per this many frames.
ASSEMBLY_PROGRESS_STRIDE_FRAMES = 300


class _AssemblyProgressThrottle:
    """Admit assembly progress at a bounded frame cadence, always including the first frame."""

    def __init__(self, stride_frames: int = ASSEMBLY_PROGRESS_STRIDE_FRAMES) -> None:
        self._stride = stride_frames
        self._last_admitted: int | None = None

    def admit(self, total_frames: int) -> bool:
        if self._last_admitted is not None and total_frames - self._last_admitted < self._stride:
            return False
        self._last_admitted = total_frames
        return True


# Temporary files left by an interrupted atomic spill write in ReplacementFrameStore.
# They begin with a dot, so they are never valid replacement frames.
_SPILL_TEMPORARY_PATTERN = re.compile(r"\.frame_[0-9]{8}\.rgb\.[0-9a-f]{32}\.tmp")


def _remove_spill_temporaries(directory: Path) -> None:
    for path in directory.iterdir():
        if _SPILL_TEMPORARY_PATTERN.fullmatch(path.name) and path.is_file() and not path.is_symlink():
            path.unlink(missing_ok=True)


def _verification_result_from_json(value: Any) -> VerificationResult:
    if not isinstance(value, dict) or not isinstance(value.get("metrics"), dict):
        raise ValueError("durable Stage 3 result is malformed")
    raw_retry = value.get("retry")
    if (
        not isinstance(raw_retry, dict)
        or not isinstance(raw_retry.get("recommended"), bool)
        or isinstance(raw_retry.get("retries_used"), bool)
        or not isinstance(raw_retry.get("retries_used"), int)
        or raw_retry["retries_used"] < 0
        or isinstance(raw_retry.get("max_retries"), bool)
        or not isinstance(raw_retry.get("max_retries"), int)
        or raw_retry["max_retries"] < 0
        or not isinstance(raw_retry.get("reason"), str)
    ):
        raise ValueError("durable Stage 3 retry result is malformed")
    frame_count = value.get("frame_count")
    start_frame = value.get("start_frame")
    end_frame = value.get("end_frame")
    source_sha256 = value.get("source_sha256")
    thresholds_calibrated = value.get("thresholds_calibrated")
    if isinstance(frame_count, bool) or not isinstance(frame_count, int) or frame_count <= 0:
        raise ValueError("durable Stage 3 frame count is malformed")
    if isinstance(start_frame, bool) or not isinstance(start_frame, int) or start_frame < 0:
        raise ValueError("durable Stage 3 start frame is malformed")
    if (
        isinstance(end_frame, bool)
        or not isinstance(end_frame, int)
        or end_frame != start_frame + frame_count - 1
    ):
        raise ValueError("durable Stage 3 frame range is inconsistent")
    if not isinstance(source_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", source_sha256):
        raise ValueError("durable Stage 3 source identity is malformed")
    if not isinstance(thresholds_calibrated, bool):
        raise ValueError("durable Stage 3 calibration flag is malformed")
    metrics: dict[str, MetricCheck] = {}
    for name, raw in value["metrics"].items():
        if (
            not isinstance(name, str)
            or not isinstance(raw, dict)
            or not isinstance(raw.get("status"), str)
            or raw.get("reason") is not None and not isinstance(raw.get("reason"), str)
        ):
            raise ValueError("durable Stage 3 metric is malformed")
        for field in ("value", "threshold"):
            metric_value = raw.get(field)
            if metric_value is not None and (
                isinstance(metric_value, bool)
                or not isinstance(metric_value, (int, float))
                or not math.isfinite(float(metric_value))
            ):
                raise ValueError("durable Stage 3 metric value is malformed")
        metrics[name] = MetricCheck(
            status=CheckStatus(raw["status"]),
            value=raw.get("value"),
            threshold=raw.get("threshold"),
            reason=raw.get("reason"),
        )
    return VerificationResult(
        status=VerificationStatus(value["status"]),
        metrics=metrics,
        frame_count=frame_count,
        retry=RetryRecommendation(
            recommended=raw_retry["recommended"],
            retries_used=raw_retry["retries_used"],
            max_retries=raw_retry["max_retries"],
            reason=raw_retry["reason"],
        ),
        thresholds_calibrated=thresholds_calibrated,
        start_frame=start_frame,
        source_sha256=source_sha256,
    )


class GpuWorkGate:
    """Process-local exclusive reservation for workloads that own a GPU.

    The reservation is deliberately small and thread-safe because scan jobs run
    on the ASGI event loop while NeMo's container runner runs in an executor
    thread. Callers use short atomic ``try_acquire`` attempts; scanner waiters
    sleep asynchronously between attempts so cancellation never strands a
    blocked executor thread.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._owner: str | None = None

    def try_acquire(self, owner: str) -> bool:
        if not isinstance(owner, str) or not owner:
            raise ValueError("GPU reservation owner must be a non-empty string")
        with self._lock:
            if self._owner is not None:
                return False
            self._owner = owner
            return True

    def release(self, owner: str) -> bool:
        """Release only the matching owner; return false for stale cleanup."""
        with self._lock:
            if self._owner != owner:
                return False
            self._owner = None
            return True

_CUDA_ORDINAL_RE = re.compile(r"^cuda:(0|[1-9][0-9]*)$", re.IGNORECASE)


def _normalized_gpu_uuid(value: str) -> str:
    normalized = value.strip().casefold()
    if normalized.startswith("gpu-"):
        normalized = normalized[4:]
    return normalized


def _cuda_device_for_capability_id(capability_id: str, visible_gpu_uuids: tuple[str, ...]) -> str:
    """Resolve an API capability ID against CUDA's current visible-device order.

    `/capabilities` exposes stable NVIDIA UUIDs. PyTorch accepts CUDA ordinals,
    so compare each visible CUDA device's UUID rather than treating a GPU UUID
    as an ordinal or silently falling back to device zero.
    """
    if not isinstance(capability_id, str) or not capability_id.strip():
        raise ValueError("explicit GPU selection must contain a non-empty capability ID")
    selected = capability_id.strip()
    ordinal_match = _CUDA_ORDINAL_RE.fullmatch(selected)
    if ordinal_match is not None:
        ordinal = int(ordinal_match.group(1))
        if ordinal >= len(visible_gpu_uuids):
            raise ValueError("selected CUDA ordinal is not visible to this process")
        return f"cuda:{ordinal}"

    target = _normalized_gpu_uuid(selected)
    matches = [
        ordinal
        for ordinal, visible_uuid in enumerate(visible_gpu_uuids)
        if _normalized_gpu_uuid(visible_uuid) == target
    ]
    if len(matches) != 1:
        raise ValueError("selected GPU capability ID did not match exactly one visible CUDA device")
    return f"cuda:{matches[0]}"


def _resolve_scan_device(settings: dict[str, Any]) -> str:
    """Resolve automatic or explicit job selection to a valid RF-DETR device."""
    if settings.get("device_policy") != "explicit":
        return "cuda"
    device_ids = settings.get("device_ids")
    if not isinstance(device_ids, list) or not device_ids or not isinstance(device_ids[0], str):
        raise ValueError("explicit GPU selection has no usable capability ID")

    try:
        import torch
    except ImportError as exc:
        raise ValueError("explicit GPU selection requires the CUDA runtime") from exc
    if not torch.cuda.is_available():
        raise ValueError("explicit GPU selection requires an available CUDA device")
    visible_gpu_uuids: list[str] = []
    for ordinal in range(torch.cuda.device_count()):
        device_uuid = getattr(torch.cuda.get_device_properties(ordinal), "uuid", None)
        if device_uuid is None:
            raise ValueError("CUDA runtime did not provide a UUID for every visible device")
        visible_gpu_uuids.append(str(device_uuid))
    return _cuda_device_for_capability_id(device_ids[0], tuple(visible_gpu_uuids))


class ScanJobDispatcher:
    """Run durable scan and restoration stages without blocking the ASGI loop."""

    def __init__(self, store: JobStore, *, journal_root: str | Path, gpu_gate: GpuWorkGate | None = None) -> None:
        self._store = store
        self._journal_root = Path(journal_root).resolve()
        self._lock = asyncio.Lock()
        self._gpu_slot = asyncio.Semaphore(1)
        # Workers currently parked behind _gpu_slot. They hold no slot, reservation, or stage.
        self._parked: dict[str, asyncio.Task[None]] = {}
        self._gpu_gate = gpu_gate or GpuWorkGate()
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._shutdown_cancel_tasks: set[asyncio.Task[None]] = set()
        self._shutdown_cancel_by_job: dict[str, asyncio.Task[None]] = {}
        self._replacement_stores: dict[str, ReplacementFrameStore] = {}
        # Admission stops under the lock before close() takes its task snapshot, so no
        # worker can be created outside that snapshot. Timed-out shutdown requests stay
        # tracked so workers don't settle before their store calls return.
        self._admission_closed = False
        self._closing = False

    async def submit(self, job_id: str) -> None:
        """Schedule a newly queued or resumed scan exactly once per process."""
        async with self._lock:
            if self._admission_closed or self._closing:
                return
            current = self._tasks.get(job_id)
            if current is not None and not current.done():
                return
            task = asyncio.create_task(self._run(job_id), name=f"nirmal-scan-{job_id}")
            self._tasks[job_id] = task
            task.add_done_callback(lambda finished, key=job_id: self._forget(key, finished))

    async def wait_idle(self, job_id: str) -> None:
        """Wait for the currently tracked worker to exit before resubmitting it.

        This is used by the pause/resume path: the pause checkpoint is durable
        before the worker returns, so a resume must wait for that worker to
        release its task slot before calling ``submit`` again.
        """
        async with self._lock:
            task = self._tasks.get(job_id)
        if task is not None and not task.done():
            await asyncio.shield(asyncio.gather(task, return_exceptions=True))

    def _replacement_store_for_job(self, snapshot) -> ReplacementFrameStore:
        """Open bounded replacement-frame storage, recovering verified spill files.

        The frame index is rebuilt from deterministic spill names on process restart.
        Every file is checked for regular-file status and exact source-frame byte size
        before it can enter the in-memory index.
        """
        cached = self._replacement_stores.get(snapshot.job_id)
        request = snapshot.request
        settings = request.get("settings") if isinstance(request, dict) else None
        if not isinstance(settings, dict):
            raise ValueError("job settings are missing")
        source_path = request.get("input")
        if not isinstance(source_path, str) or not source_path:
            raise ValueError("restore source is missing")
        info = probe_video_stream(source_path)
        expected_hw = (info.height, info.width)
        if cached is not None:
            if cached.expected_hw != expected_hw:
                raise ValueError("restored-frame dimensions changed after Stage 2")
            return cached

        configured_temp = settings.get("temp_root")
        base = Path(configured_temp) if isinstance(configured_temp, str) and configured_temp else self._journal_root
        work_dir = (base / "nirmal-restored-frames" / snapshot.job_id).resolve(strict=False)
        source = Path(source_path).resolve(strict=True)
        output = Path(snapshot.output_path).resolve(strict=False)
        if (
            work_dir == source
            or work_dir == output
            or work_dir in source.parents
            or work_dir in output.parents
        ):
            raise ValueError("restored-frame storage overlaps the input or output path")
        work_dir.mkdir(parents=True, exist_ok=True)
        store = ReplacementFrameStore(
            expected_hw=expected_hw,
            max_memory_frames=0,
            max_memory_bytes=0,
            spill_dir=work_dir,
            # A resumed Stage 2 restore can re-emit frames whose original spill
            # remains on disk; put() now replaces those atomically after success.
            allow_overwrite=True,
        )
        try:
            for path in sorted(work_dir.iterdir()):
                if _SPILL_TEMPORARY_PATTERN.fullmatch(path.name) and path.is_file() and not path.is_symlink():
                    # Left by a write interrupted before publication; no writer exists yet.
                    path.unlink(missing_ok=True)
                    continue
                match = re.fullmatch(r"frame_([0-9]{8})\.rgb", path.name)
                if match is None:
                    if path.name.startswith("frame_"):
                        raise ValueError("restored-frame storage contains a malformed frame entry")
                    continue
                frame_index = int(match.group(1))
                store.index_existing_spill(frame_index)
        except Exception:
            store.close(preserve_spill_files=True)
            raise
        self._replacement_stores[snapshot.job_id] = store
        return store

    def _release_replacement_store(self, job_id: str) -> None:
        store = self._replacement_stores.pop(job_id, None)
        if store is None:
            return
        spill_dir = store.spill_dir
        store.close()
        if spill_dir is not None:
            try:
                _remove_spill_temporaries(spill_dir)
                spill_dir.rmdir()
            except OSError:
                pass

    async def _settle_cancelling(self, job_id: str) -> None:
        """Finish a cancel whose worker is exiting, then release its replacement spills.

        A job left in CANCELLING with no worker can never reach a terminal state, so
        the exiting worker completes the cancellation. CANCELLED is terminal and cannot
        be resumed, so its replacement spills are released with it.
        """
        try:
            snapshot = await asyncio.to_thread(self._store.get_job, job_id)
            # A cancel finished by another branch (for example a fail-fast path that already
            # reached CANCELLED) can still leave a RUNNING stage behind, so close it here too.
            if snapshot.state in {JobState.CANCELLING, JobState.CANCELLED}:
                for run in snapshot.stage_runs:
                    if run.state is StageRunState.RUNNING:
                        await asyncio.to_thread(
                            self._store.finish_stage,
                            job_id,
                            run.stage,
                            run.attempt,
                            StageRunState.FAILED,
                            error={
                                "code": "stage_cancelled",
                                "message": "The stage was cancelled by the user.",
                                "retryable": False,
                                "details": {},
                            },
                        )
            if snapshot.state is JobState.CANCELLING:
                snapshot = await asyncio.to_thread(self._store.finish_cancel, job_id)
        except Exception as exc:
            logger.warning("Could not settle cancellation for job %s (%s)", job_id, type(exc).__name__, exc_info=exc, extra={"source": "job", "job_id": job_id})
            return
        if snapshot.state is JobState.CANCELLED:
            await asyncio.to_thread(self._release_replacement_store, job_id)

    def _forget(self, job_id: str, task: asyncio.Task[None]) -> None:
        if self._tasks.get(job_id) is task:
            self._tasks.pop(job_id, None)
        if not task.cancelled():
            # _run records worker failures itself; retrieving the result prevents
            # an unhandled-task warning if an unexpected bug escaped that boundary.
            try:
                task.result()
            except Exception as exc:
                logger.error("Unhandled scan dispatcher failure for job %s", job_id, exc_info=exc, extra={"source": "job", "job_id": job_id})

    @contextlib.asynccontextmanager
    async def _gpu_slot_turn(self, job_id: str) -> AsyncIterator[None]:
        """Hold the in-process GPU slot, recording the job while it waits behind another worker.

        A parked worker has no slot, reservation, or running stage, so cancelling it cannot
        disturb the holder. It settles its own cancellation: the holder may stall past the
        shutdown deadline and never release the slot to wake this worker.
        """
        task = asyncio.current_task()
        self._parked[job_id] = task
        try:
            await self._gpu_slot.acquire()
        except asyncio.CancelledError:
            await self._settle_cancelling(job_id)
            raise
        finally:
            if self._parked.get(job_id) is task:
                del self._parked[job_id]
        try:
            yield
        finally:
            self._gpu_slot.release()

    async def _run(self, job_id: str) -> None:
        async with self._gpu_slot_turn(job_id):
            reservation_owner = f"video:{job_id}"
            acquired = await self._wait_for_gpu_reservation(job_id, reservation_owner)
            if not acquired:
                # Shutdown or a cancel can end the wait while the job is CANCELLING with no
                # worker left to finish it. A shutdown store call can outlive close()'s
                # deadline, so wait for that call before deciding whether cancellation landed.
                await self._wait_for_shutdown_cancel(job_id)
                await self._settle_cancelling(job_id)
                return
            try:
                snapshot = await asyncio.to_thread(self._store.get_job, job_id)
                if snapshot.state is JobState.CANCELLED:
                    return
                if snapshot.state is JobState.CANCELLING:
                    await asyncio.to_thread(self._store.finish_cancel, job_id)
                    return
                if snapshot.state is JobState.RESTORING:
                    await self._run_restore_stage(job_id)
                    snapshot = await asyncio.to_thread(self._store.get_job, job_id)
                if snapshot.state is JobState.VERIFYING:
                    await self._run_verify_stage(job_id)
                    snapshot = await asyncio.to_thread(self._store.get_job, job_id)
                if snapshot.state is JobState.ASSEMBLING:
                    await self._run_assemble_stage(job_id)
                    return
                if snapshot.state is JobState.QUEUED:
                    snapshot = await asyncio.to_thread(self._store.transition_job, job_id, JobState.PROBING)
                if snapshot.state not in {JobState.PROBING, JobState.SCANNING}:
                    return

                settings = snapshot.request.get("settings")
                if not isinstance(settings, dict):
                    raise ValueError("job settings are missing")
                weights_root = settings.get("weights_root")
                if not isinstance(weights_root, str) or not weights_root:
                    raise ValueError("a verified RF-DETR weights root is required")
                temp_root = settings.get("temp_root")
                device = _resolve_scan_device(settings)

                detector = await asyncio.to_thread(
                    RfdetrDetector.load_verified,
                    weights_root,
                    device=device,
                    temp_dir=temp_root if isinstance(temp_root, str) else None,
                )
                latest = await asyncio.to_thread(self._store.get_job, job_id)
                if latest.state is JobState.CANCELLED:
                    return
                if latest.state is JobState.CANCELLING:
                    await asyncio.to_thread(self._store.finish_cancel, job_id)
                    return
                if latest.state is JobState.PAUSED:
                    return

                options: dict[str, Any] = {
                    "coarse_stride": 6,
                    "threshold": _sensitivity_threshold(settings.get("sensitivity", "balanced")),
                    "prior_demosaic_sensitivity": settings.get("prior_demosaic_sensitivity", "normal"),
                    "gap_bridge_frames": settings.get("gap_bridge_frames", 18),
                    "context_padding_frames": settings.get("context_padding_frames", 12),
                    "minimum_area_percent": settings.get("minimum_area_percent", 2.0),
                    "respect_hard_cuts": settings.get("respect_hard_cuts", True),
                }
                if options["respect_hard_cuts"] is not True:
                    raise ValueError("Stage 1 currently requires hard-cut protection to remain enabled")

                self._journal_root.mkdir(parents=True, exist_ok=True)
                journal_path = self._journal_root / f"{job_id}.scan.sqlite3"
                await asyncio.to_thread(
                    run_scan_stage,
                    self._store,
                    job_id,
                    detector,
                    journal_path=journal_path,
                    **options,
                )
                await self._run_restore_stage(job_id)
                snapshot = await asyncio.to_thread(self._store.get_job, job_id)
                if snapshot.state is JobState.VERIFYING:
                    await self._run_verify_stage(job_id)
                    snapshot = await asyncio.to_thread(self._store.get_job, job_id)
                if snapshot.state is JobState.ASSEMBLING:
                    await self._run_assemble_stage(job_id)
            except (ScanStagePaused, ScanStageCancelled):
                return
            except Exception as exc:
                # Never put raw exception text or filesystem paths into events.
                logger.warning("Scan worker failed for job %s (%s)", job_id, type(exc).__name__, exc_info=exc, extra={"source": "job", "job_id": job_id})
                try:
                    latest = await asyncio.to_thread(self._store.get_job, job_id)
                    if latest.state is JobState.CANCELLING:
                        await asyncio.to_thread(self._store.finish_cancel, job_id)
                    elif latest.state is JobState.QUEUED:
                        await asyncio.to_thread(self._store.transition_job, job_id, JobState.PROBING)
                        await asyncio.to_thread(
                            self._store.fail_job,
                            job_id,
                            {
                                "code": "scan_worker_failed",
                                "message": "The verified detector could not start this scan. Check the selected weights and CUDA runtime.",
                                "retryable": True,
                                "details": {},
                            },
                        )
                    elif latest.state in {
                        JobState.PROBING,
                        JobState.SCANNING,
                        JobState.RESTORING,
                        JobState.VERIFYING,
                        JobState.ASSEMBLING,
                    }:
                        await asyncio.to_thread(
                            self._store.fail_job,
                            job_id,
                            {
                                "code": "scan_worker_failed",
                                "message": "The scan could not complete. Check the verified detector, media input, and CUDA runtime.",
                                "retryable": True,
                                "details": {},
                            },
                        )
                except Exception as exc:
                    logger.error("Could not persist scan worker failure for job %s", job_id, exc_info=exc, extra={"source": "job", "job_id": job_id})
            finally:
                try:
                    await self._settle_cancelling(job_id)
                finally:
                    # Release the GPU even if settling is interrupted, or the next job starves.
                    self._gpu_gate.release(reservation_owner)

    async def _run_restore_stage(self, job_id: str) -> None:
        """Run Stage 2, persist each safe checkpoint, and stop at Stage 3."""
        snapshot = await asyncio.to_thread(self._store.get_job, job_id)
        if snapshot.state is JobState.SCANNING:
            scan_checkpoint = await asyncio.to_thread(
                self._store.latest_checkpoint, job_id, Stage.SCAN
            )
            if not isinstance(scan_checkpoint, dict) or scan_checkpoint.get("complete") is not True:
                raise RuntimeError("completed Stage 1 scan checkpoint is required before restoration")
            snapshot = await asyncio.to_thread(
                self._store.transition_job,
                job_id,
                JobState.RESTORING,
                reason="scan_completed",
            )
        if snapshot.state is not JobState.RESTORING:
            return

        settings = snapshot.request.get("settings")
        if not isinstance(settings, dict):
            await self._fail_restore(job_id, "restore_configuration_invalid")
            return

        attempt = 1
        try:
            stage = await asyncio.to_thread(self._store.start_stage, job_id, Stage.RESTORE, attempt)
        except Exception as exc:
            logger.warning("Restore stage could not start for job %s (%s)", job_id, type(exc).__name__, exc_info=exc, extra={"source": "job", "job_id": job_id})
            await self._fail_restore(job_id, "restore_stage_start_failed", attempt=attempt)
            return
        if stage.state is StageRunState.COMPLETED:
            await self._advance_after_restore(job_id)
            return
        if stage.state is StageRunState.FAILED:
            await self._fail_restore(job_id, "restore_stage_previously_failed")
            return
        if stage.state is StageRunState.PAUSED:
            # request_resume normally moves this back to RUNNING before dispatch.
            return

        try:
            manifest = await asyncio.to_thread(self._store.get_spans, job_id)
            source_path = snapshot.request.get("input")
            if not isinstance(source_path, str) or not source_path:
                raise ValueError("restore source is missing")
            if settings.get("full_frame") is True:
                raise ValueError("full-frame restoration is unavailable in this worker contract")
            worker = _restore_worker(settings)
            config = _restore_config(settings)
            needs_replacements = any(
                span.kind is not SpanKind.CLEAN_PASSTHROUGH and span.state is not SpanState.DISABLED
                for span in manifest.spans
            )
            replacements = (
                await asyncio.to_thread(self._replacement_store_for_job, snapshot)
                if needs_replacements
                else None
            )
            for span in manifest.spans:
                if span.kind is SpanKind.CLEAN_PASSTHROUGH or span.state is SpanState.DISABLED:
                    continue
                if span.state in {SpanState.DETECTED, SpanState.RETRY_PENDING, SpanState.FAILED}:
                    await asyncio.to_thread(
                        self._store.transition_span,
                        job_id,
                        span.span_id,
                        SpanState.RESTORING,
                    )
        except Exception as exc:
            logger.warning("Restore stage configuration is unavailable for job %s (%s)", job_id, type(exc).__name__, exc_info=exc, extra={"source": "job", "job_id": job_id})
            await self._fail_restore(job_id, "restore_configuration_unavailable", attempt=attempt)
            return
        cancel_event = threading.Event()

        def control_check() -> bool:
            current = self._store.get_job(job_id)
            if current.state in {JobState.CANCELLING, JobState.CANCELLED} or current.requested_action == "cancel":
                cancel_event.set()
                return True
            if current.state is JobState.PAUSED or current.requested_action == "pause":
                if current.state is not JobState.PAUSED:
                    try:
                        self._store.acknowledge_pause(job_id)
                    except Exception:
                        latest = self._store.get_job(job_id)
                        if latest.state not in {JobState.PAUSED, JobState.CANCELLING, JobState.CANCELLED}:
                            raise
                cancel_event.set()
                return True
            if self._closing:
                cancel_event.set()
                try:
                    self._store.request_cancel(job_id)
                except Exception:
                    pass
                return True
            return False

        def checkpoint(checkpoint: RestoreCheckpoint) -> None:
            progress: dict[str, Any] = {
                "phase": checkpoint.phase,
                "span_id": checkpoint.span_id,
                "window_index": checkpoint.window_index,
                "window_count": checkpoint.window_count,
                "last_completed_frame": checkpoint.last_completed_frame,
            }
            if checkpoint.status is not None:
                progress["status"] = checkpoint.status.value
            durable = {
                "checkpoint_version": 1,
                "progress": progress,
                "span_id": checkpoint.span_id,
                "window_index": checkpoint.window_index,
                "last_completed_frame": checkpoint.last_completed_frame,
                "phase": checkpoint.phase,
            }
            if checkpoint.worker_request_id is not None:
                durable["worker_request_id"] = checkpoint.worker_request_id
            if checkpoint.worker_output_sha256 is not None:
                durable["worker_output_sha256"] = checkpoint.worker_output_sha256
            if checkpoint.crop_rect is not None:
                durable["crop_rect"] = list(checkpoint.crop_rect.as_tuple())
            self._store.checkpoint_stage(
                job_id,
                Stage.RESTORE,
                attempt,
                durable,
                emit_event=False,
            )
            self._store.append_event(job_id, EventType.RESTORE_PROGRESS, progress)
            if control_check():
                current = self._store.get_job(job_id)
                if current.state is JobState.PAUSED:
                    raise RestoreStagePaused("restoration paused at a durable window boundary")
                raise RestoreStageCancelled("restoration cancelled at a durable window boundary")

        monitor = asyncio.create_task(
            self._watch_restore_controls(job_id, cancel_event),
            name=f"nirmal-restore-controls-{job_id}",
        )
        try:
            result = await asyncio.to_thread(
                restore_manifest,
                manifest=manifest,
                source_path=source_path,
                worker=worker,
                config=config,
                frame_sink=replacements.frame_sink if replacements is not None else None,
                cancel_event=cancel_event,
                cancel_check=control_check,
                checkpoint_callback=checkpoint,
            )
        except RestoreStagePaused:
            cancel_event.set()
            return
        except RestoreStageCancelled:
            cancel_event.set()
            await self._finish_restore_cancel(job_id, attempt, "restore_cancelled")
            return
        except Exception as exc:
            logger.warning("Restore worker failed for job %s (%s)", job_id, type(exc).__name__, exc_info=exc, extra={"source": "job", "job_id": job_id})
            await self._fail_restore(job_id, "restore_stage_failed", attempt=attempt)
            return
        finally:
            await self._stop_control_monitor(monitor, cancel_event)

        current = await asyncio.to_thread(self._store.get_job, job_id)
        if current.state is JobState.PAUSED:
            return
        if current.state is JobState.CANCELLING or result.status == "cancelled":
            await self._finish_restore_cancel(job_id, attempt, "restore_cancelled")
            return
        if current.state is not JobState.RESTORING:
            return
        if current.requested_action == "pause":
            try:
                await asyncio.to_thread(self._store.acknowledge_pause, job_id)
            except Exception:
                latest = await asyncio.to_thread(self._store.get_job, job_id)
                if latest.state is JobState.PAUSED:
                    return
                if latest.state in {JobState.CANCELLING, JobState.CANCELLED} or latest.requested_action == "cancel":
                    # A cancel won the race with the pause acknowledgement. Finish the
                    # cancellation rather than recording a completed restore.
                    await self._finish_restore_cancel(job_id, attempt, "restore_cancelled")
                    return
            else:
                return
        if current.requested_action == "cancel":
            await self._finish_restore_cancel(job_id, attempt, "restore_cancelled")
            return
        checkpoint_payload = {
            "checkpoint_version": 1,
            "complete": result.status == "completed",
            "status": result.status,
            "span_count": len(result.span_results),
            "total_inference_calls": result.total_inference_calls,
            "span_status_counts": _span_status_counts(result),
        }
        if result.status != "completed":
            error_code = result.error_code or "restore_unavailable"
            message = (
                "The isolated LTX worker or required local weights are unavailable."
                if result.status == "unavailable"
                else "The restoration stage did not produce a complete result."
            )
            await asyncio.to_thread(
                self._store.finish_stage,
                job_id,
                Stage.RESTORE,
                attempt,
                StageRunState.FAILED,
                checkpoint_payload,
                {"code": error_code, "message": message, "retryable": result.status == "unavailable", "details": {}},
            )
            await asyncio.to_thread(
                self._store.fail_job,
                job_id,
                {"code": error_code, "message": message, "retryable": result.status == "unavailable", "details": {}},
            )
            return

        await asyncio.to_thread(
            self._store.finish_stage,
            job_id,
            Stage.RESTORE,
            attempt,
            StageRunState.COMPLETED,
            checkpoint_payload,
        )
        restored_by_id = {span_result.span_id: span_result for span_result in result.span_results}
        for span in manifest.spans:
            span_result = restored_by_id.get(span.span_id)
            if span_result is None or span_result.status.value != "restored":
                continue
            await asyncio.to_thread(
                self._store.transition_span,
                job_id,
                span.span_id,
                SpanState.RESTORING,
                metrics={
                    **span.metrics,
                    "stage2": {
                        "status": span_result.status.value,
                        "frames_processed": span_result.frames_processed,
                        "windows_completed": span_result.windows_completed,
                        "inference_calls": span_result.inference_calls,
                        "worker_request_ids": list(span_result.worker_request_ids),
                        "output_sha256s": list(span_result.output_sha256s),
                    },
                },
                output_ref=(
                    str(replacements.spill_dir)
                    if replacements is not None and replacements.spill_dir is not None
                    else None
                ),
            )
        await self._advance_after_restore(job_id)

    async def _watch_restore_controls(self, job_id: str, cancel_event: threading.Event) -> None:
        """Propagate durable API controls to the active isolated restoration call.

        The worker is released only once a pause is durably acknowledged or the job is
        durably PAUSED or CANCELLING. A pause resumed before its acknowledgement lands is
        refused here, so the watcher keeps polling instead of stopping the stage.

        The watcher stops when the stage sets ``cancel_event``. It is never cancelled as a
        task, because that would abandon an acknowledgement still running in a thread (see
        ``_stop_control_monitor``).
        """
        while not cancel_event.is_set():
            if self._closing:
                # Shutdown: make the cancellation durable before releasing the worker, so
                # the stage never exits without a control request behind it.
                await self._request_shutdown_cancel(job_id)
                cancel_event.set()
                return
            snapshot = await asyncio.to_thread(self._store.get_job, job_id)
            if snapshot.state in {JobState.CANCELLING, JobState.CANCELLED, JobState.PAUSED}:
                cancel_event.set()
                return
            if snapshot.requested_action == "pause":
                try:
                    await asyncio.to_thread(self._store.acknowledge_pause, job_id)
                except Exception:
                    # Refused because the pause was cleared or superseded; the durable
                    # state is re-read on the next pass rather than assumed here.
                    pass
                else:
                    cancel_event.set()
                    return
            await asyncio.sleep(0.05)

    @staticmethod
    async def _stop_control_monitor(monitor: asyncio.Task[None], cancel_event: threading.Event) -> None:
        """Stop a control monitor cooperatively and wait until it has fully exited.

        Cancelling the task returns at once and abandons an acknowledgement still running in
        a worker thread. That acknowledgement could then land after the stage has chosen its
        outcome, leaving a published job PAUSED. Setting the event lets the monitor exit at
        its next check, and awaiting it guarantees no acknowledgement outlives the stage.
        """
        cancel_event.set()
        await asyncio.gather(monitor, return_exceptions=True)

    async def _finish_restore_cancel(self, job_id: str, attempt: int, code: str) -> None:
        snapshot = await asyncio.to_thread(self._store.get_job, job_id)
        if snapshot.state is JobState.PAUSED:
            return
        if snapshot.state is JobState.CANCELLING:
            try:
                await asyncio.to_thread(
                    self._store.finish_stage,
                    job_id,
                    Stage.RESTORE,
                    attempt,
                    StageRunState.FAILED,
                    error={"code": code, "message": "Restoration was cancelled by the user.", "retryable": False, "details": {}},
                )
            except Exception as exc:
                logger.debug("Could not finalize cancelled restore stage for job %s", job_id, exc_info=exc, extra={"source": "job", "job_id": job_id})
            await asyncio.to_thread(self._store.finish_cancel, job_id)

    async def _fail_restore(self, job_id: str, code: str, *, attempt: int = 1) -> None:
        snapshot = await asyncio.to_thread(self._store.get_job, job_id)
        if snapshot.state is JobState.CANCELLING:
            await asyncio.to_thread(self._store.finish_cancel, job_id)
            return
        if snapshot.state is JobState.PAUSED:
            return
        message = "The restoration stage could not start with the configured source and worker settings."
        try:
            stage = await asyncio.to_thread(self._store.start_stage, job_id, Stage.RESTORE, attempt)
            if stage.state not in {StageRunState.COMPLETED, StageRunState.FAILED, StageRunState.PAUSED}:
                await asyncio.to_thread(
                    self._store.finish_stage,
                    job_id,
                    Stage.RESTORE,
                    attempt,
                    StageRunState.FAILED,
                    error={"code": code, "message": message, "retryable": False, "details": {}},
                )
        except Exception as exc:
            logger.debug("Could not finalize failed restore stage for job %s", job_id, exc_info=exc, extra={"source": "job", "job_id": job_id})
        if snapshot.state in {JobState.RESTORING, JobState.SCANNING}:
            await asyncio.to_thread(
                self._store.fail_job,
                job_id,
                {"code": code, "message": message, "retryable": False, "details": {}},
            )

    @staticmethod
    def _verification_rois(span, width: int, height: int) -> tuple[SpanROI, ...]:
        resolved = resolve_span_rois(span, width, height)
        if resolved is None:
            raise ValueError("restored span has no usable ROI evidence")
        values: list[SpanROI] = []
        for frame_index in range(span.start_frame, span.end_frame + 1):
            boxes, polygons = effective_roi_for_frame(resolved, frame_index, width, height)
            rect = compute_window_crop_rect([(boxes, polygons)], width, height, margin_px=0, align_multiple=1)
            values.append(SpanROI(frame=frame_index, x0=rect.x0, y0=rect.y0, x1=rect.x1, y1=rect.y1))
        return tuple(values)

    @staticmethod
    def _verification_json(result: VerificationResult) -> dict[str, Any]:
        return {
            "status": result.status.value,
            "frame_count": result.frame_count,
            "start_frame": result.start_frame,
            "end_frame": result.end_frame,
            "source_sha256": result.source_sha256,
            "thresholds_calibrated": result.thresholds_calibrated,
            "metrics": {
                name: {
                    "status": metric.status.value,
                    "value": metric.value,
                    "threshold": metric.threshold,
                    "reason": metric.reason,
                }
                for name, metric in result.metrics.items()
            },
            "retry": {
                "recommended": result.retry.recommended,
                "retries_used": result.retry.retries_used,
                "max_retries": result.retry.max_retries,
                "reason": result.retry.reason,
            },
        }

    async def _run_verify_stage(self, job_id: str) -> None:
        snapshot = await asyncio.to_thread(self._store.get_job, job_id)
        if snapshot.state is not JobState.VERIFYING:
            return
        attempt = 1
        try:
            stage = await asyncio.to_thread(self._store.start_stage, job_id, Stage.VERIFY, attempt)
        except Exception as exc:
            logger.warning("Verification stage could not start for job %s (%s)", job_id, type(exc).__name__, exc_info=exc, extra={"source": "job", "job_id": job_id})
            await self._fail_pipeline_stage(job_id, Stage.VERIFY, "verification_stage_start_failed", attempt)
            return
        if stage.state is StageRunState.COMPLETED:
            await self._advance_after_verify(job_id)
            return
        if stage.state is StageRunState.FAILED:
            await self._fail_pipeline_stage(job_id, Stage.VERIFY, "verification_stage_previously_failed", attempt)
            return
        if stage.state is StageRunState.PAUSED:
            return

        request = snapshot.request
        settings = request.get("settings") if isinstance(request, dict) else None
        source_path = request.get("input") if isinstance(request, dict) else None
        manifest = await asyncio.to_thread(self._store.get_spans, job_id)
        active_spans = [
            span for span in manifest.spans
            if span.kind is not SpanKind.CLEAN_PASSTHROUGH and span.state is not SpanState.DISABLED
        ]
        if not isinstance(settings, dict) or not isinstance(source_path, str) or not source_path:
            await self._fail_pipeline_stage(job_id, Stage.VERIFY, "verification_configuration_invalid", attempt)
            return
        if manifest.source is None and active_spans:
            await self._fail_pipeline_stage(job_id, Stage.VERIFY, "verification_source_identity_missing", attempt)
            return

        cancel_event = threading.Event()
        monitor = asyncio.create_task(
            self._watch_restore_controls(job_id, cancel_event),
            name=f"nirmal-verify-controls-{job_id}",
        )
        verified: list[VerificationResult] = []
        try:
            source_digest = await asyncio.to_thread(sha256_file, source_path)
            if manifest.source is not None and source_digest != manifest.source.sha256:
                raise ValueError("source media changed after Stage 1 scan")
            replacements = None
            info = None
            if active_spans:
                info = await asyncio.to_thread(probe_video_stream, source_path)
                replacements = await asyncio.to_thread(self._replacement_store_for_job, snapshot)
                detector = await asyncio.to_thread(_verification_detector, settings)
                raw_verification_settings = settings.get("verification", {})
                verification_settings = VerificationSettings.model_validate(raw_verification_settings)
                saved: list[dict[str, Any]] = []
                for span in active_spans:
                    if cancel_event.is_set():
                        self._raise_pipeline_control(job_id, cancel_event)
                    current_manifest = await asyncio.to_thread(self._store.get_spans, job_id)
                    current_span = next((item for item in current_manifest.spans if item.span_id == span.span_id), span)
                    if current_span.state not in {SpanState.VERIFIED, SpanState.VERIFYING}:
                        if current_span.state is SpanState.RESTORING:
                            await asyncio.to_thread(
                                self._store.transition_span,
                                job_id,
                                current_span.span_id,
                                SpanState.VERIFYING,
                            )
                        else:
                            raise ValueError(f"span {span.span_id} has no completed Stage 2 restoration state")
                    indices = range(span.start_frame, span.end_frame + 1)
                    missing = [index for index in indices if index not in replacements]
                    if missing:
                        raise ValueError(f"restored-frame artifacts are missing for span {span.span_id}")
                    rois = self._verification_rois(span, info.width, info.height)

                    def source_frames():
                        for _, frame in iter_frame_range(
                            source_path,
                            span.start_frame,
                            span.end_frame,
                            expected_width=info.width,
                            expected_height=info.height,
                            cancel_check=lambda: False,
                        ):
                            if cancel_event.is_set():
                                self._raise_pipeline_control(job_id, cancel_event)
                            yield frame

                    def restored_frames():
                        for index in range(span.start_frame, span.end_frame + 1):
                            if cancel_event.is_set():
                                self._raise_pipeline_control(job_id, cancel_event)
                            yield replacements.get(index)

                    result = await asyncio.to_thread(
                        verify_frame_pairs,
                        source_frames(),
                        restored_frames(),
                        detector=detector,
                        rois=rois,
                        start_frame=span.start_frame,
                        source_sha256=source_digest,
                        retries_used=span.retry_count,
                        settings=verification_settings,
                    )
                    verified.append(result)
                    serialized = self._verification_json(result)
                    saved.append({"span_id": span.span_id, **serialized})
                    metrics = {**span.metrics, "verification": serialized}
                    if current_span.state is SpanState.VERIFIED:
                        verdict = result.status is VerificationStatus.PASS
                    elif result.status is VerificationStatus.UNAVAILABLE:
                        await asyncio.to_thread(
                            self._store.transition_span,
                            job_id,
                            span.span_id,
                            SpanState.FLAGGED,
                            metrics=metrics,
                        )
                        verdict = False
                    else:
                        store_verdict = {
                            VerificationStatus.PASS: VerificationVerdict.PASS,
                            VerificationStatus.BORDERLINE: VerificationVerdict.BORDERLINE,
                            VerificationStatus.FAIL: VerificationVerdict.FAIL,
                        }[result.status]
                        await asyncio.to_thread(
                            self._store.record_verification,
                            job_id,
                            span.span_id,
                            store_verdict,
                            metrics,
                            max_retries=0,
                        )
                        verdict = result.status is VerificationStatus.PASS
                    progress = {
                        "span_id": span.span_id,
                        "start_frame": span.start_frame,
                        "end_frame": span.end_frame,
                        "status": result.status.value,
                        "thresholds_calibrated": result.thresholds_calibrated,
                        "completed_spans": len(saved),
                        "total_spans": len(active_spans),
                    }
                    await asyncio.to_thread(
                        self._store.checkpoint_stage,
                        job_id,
                        Stage.VERIFY,
                        attempt,
                        {"checkpoint_version": 1, "completed_spans": len(saved), "total_spans": len(active_spans), "results": saved},
                        emit_event=False,
                    )
                    await asyncio.to_thread(self._store.append_event, job_id, EventType.VERIFICATION_RESULT, progress)
                    if not verdict:
                        raise ValueError(f"Stage 3 did not pass for span {span.span_id}")

            expected_indices = sorted(
                index
                for result in verified
                for index in range(result.start_frame, result.end_frame + 1)
            )
            replacement_indices = list(replacements.frame_indices) if replacements is not None else []
            if expected_indices != replacement_indices:
                if active_spans or replacement_indices:
                    raise ValueError("verified frame coverage does not match restored-frame artifacts")
            replacement_sha256_by_frame = {
                str(index): replacements.frame_sha256(index)
                for index in expected_indices
            } if replacements is not None else {}
            payload = {
                "checkpoint_version": 1,
                "complete": True,
                "span_count": len(active_spans),
                "verified_span_count": len(verified),
                "verified_frame_count": sum(result.frame_count for result in verified),
                "source_sha256": source_digest,
                "replacement_sha256_by_frame": replacement_sha256_by_frame,
                "thresholds_calibrated": all(result.thresholds_calibrated for result in verified),
                "results": [self._verification_json(result) for result in verified],
            }
            await asyncio.to_thread(self._store.finish_stage, job_id, Stage.VERIFY, attempt, StageRunState.COMPLETED, payload)
        except (PipelineStagePaused,):
            return
        except PipelineStageCancelled:
            await self._finish_pipeline_cancel(job_id, Stage.VERIFY, attempt, "verification_cancelled")
            return
        except Exception as exc:
            logger.warning("Verification stage failed for job %s (%s)", job_id, type(exc).__name__, exc_info=exc, extra={"source": "job", "job_id": job_id})
            await self._fail_pipeline_stage(job_id, Stage.VERIFY, "verification_failed", attempt)
            return
        finally:
            await self._stop_control_monitor(monitor, cancel_event)
        await self._advance_after_verify(job_id)

    def _raise_pipeline_control(self, job_id: str, cancel_event: threading.Event) -> None:
        if not cancel_event.is_set():
            return
        snapshot = self._store.get_job(job_id)
        if snapshot.requested_action == "pause" and snapshot.state is not JobState.PAUSED:
            # A pause requested after the control monitor stopped has no other owner to
            # acknowledge it; without this the stage would exit with the pause still pending.
            try:
                self._store.acknowledge_pause(job_id)
            except ConflictError:
                pass
            snapshot = self._store.get_job(job_id)
        if snapshot.state is JobState.PAUSED:
            raise PipelineStagePaused("pipeline stage paused at a safe boundary")
        if snapshot.state in {JobState.CANCELLING, JobState.CANCELLED} or snapshot.requested_action == "cancel":
            raise PipelineStageCancelled("pipeline stage cancelled at a safe boundary")
        # The monitor sets the event only after a durable pause or cancel. Reaching here
        # means that control is gone, so fail the stage rather than exit it silently.
        raise PipelineStageControlLost("pipeline stage lost its durable control request")

    async def _advance_after_verify(self, job_id: str) -> None:
        snapshot = await asyncio.to_thread(self._store.get_job, job_id)
        if snapshot.state is JobState.VERIFYING:
            await asyncio.to_thread(
                self._store.transition_job,
                job_id,
                JobState.ASSEMBLING,
                reason="verification_completed",
            )

    async def _run_assemble_stage(self, job_id: str) -> None:
        snapshot = await asyncio.to_thread(self._store.get_job, job_id)
        if snapshot.state is not JobState.ASSEMBLING:
            return
        attempt = 1
        try:
            stage = await asyncio.to_thread(self._store.start_stage, job_id, Stage.ASSEMBLE, attempt)
        except Exception as exc:
            logger.warning("Assembly stage could not start for job %s (%s)", job_id, type(exc).__name__, exc_info=exc, extra={"source": "job", "job_id": job_id})
            await self._fail_pipeline_stage(job_id, Stage.ASSEMBLE, "assembly_stage_start_failed", attempt)
            return
        if stage.state is StageRunState.COMPLETED:
            await asyncio.to_thread(self._store.transition_job, job_id, JobState.COMPLETED, reason="assembly_completed")
            self._release_replacement_store(job_id)
            return
        if stage.state is StageRunState.FAILED:
            await self._fail_pipeline_stage(job_id, Stage.ASSEMBLE, "assembly_stage_previously_failed", attempt)
            return
        if stage.state is StageRunState.PAUSED:
            return

        request = snapshot.request
        source_path = request.get("input") if isinstance(request, dict) else None
        settings = request.get("settings") if isinstance(request, dict) else None
        verify_checkpoint = await asyncio.to_thread(self._store.latest_checkpoint, job_id, Stage.VERIFY)
        if not isinstance(source_path, str) or not isinstance(settings, dict) or not isinstance(verify_checkpoint, dict) or verify_checkpoint.get("complete") is not True:
            await self._fail_pipeline_stage(job_id, Stage.ASSEMBLE, "verified_restore_required", attempt)
            return

        cancel_event = threading.Event()
        monitor = asyncio.create_task(
            self._watch_restore_controls(job_id, cancel_event),
            name=f"nirmal-assemble-controls-{job_id}",
        )
        try:
            manifest = await asyncio.to_thread(self._store.get_spans, job_id)
            _require_all_active_spans_verified(manifest.spans)
            needs_replacements = any(
                span.kind is not SpanKind.CLEAN_PASSTHROUGH
                and span.state is SpanState.VERIFIED
                for span in manifest.spans
            )
            replacements = (
                await asyncio.to_thread(self._replacement_store_for_job, snapshot)
                if needs_replacements
                else None
            )
            expected_replacement_indices = _verified_replacement_indices(manifest.spans)
            replacement_indices = list(replacements.frame_indices) if replacements is not None else []
            _require_exact_replacement_coverage(expected_replacement_indices, replacement_indices)
            output_path = snapshot.output_path
            if expected_replacement_indices:
                from nirmal.muxer.verified import assemble_verified_output

                results = tuple(_verification_result_from_json(item) for item in verify_checkpoint.get("results", []))
                expected_replacement_sha256 = _replacement_digests_from_checkpoint(
                    verify_checkpoint.get("replacement_sha256_by_frame")
                )
                codec_names = {"h264": "libx264", "hevc": "libx265", "av1": "libsvtav1"}
                codec_options = {
                    "h264": (("preset", "medium"), ("crf", "16")),
                    "hevc": (("preset", "medium"), ("crf", "18")),
                    "av1": (("preset", "8"), ("crf", "24")),
                }
                codec_id = str(settings.get("output_codec", "h264"))
                if codec_id not in codec_names:
                    raise ValueError("requested output codec is unsupported")
                clean_ranges = tuple(
                    (span.start_frame, span.end_frame)
                    for span in (await asyncio.to_thread(self._store.get_spans, job_id)).spans
                    if span.kind is SpanKind.CLEAN_PASSTHROUGH or span.state is SpanState.DISABLED
                )
                config = FrameMuxConfig(
                    video_codec=codec_names[codec_id],
                    codec_options=codec_options[codec_id],
                    overwrite=False,
                    preserve_audio=True,
                    preserve_subtitles=True,
                    preserve_metadata=True,
                    expected_clean_ranges=clean_ranges,
                )
                progress_throttle = _AssemblyProgressThrottle()
                last_reported: dict[str, int] = {}

                def emit_assembly_progress(total: int, replaced: int) -> None:
                    if progress_throttle.admit(total):
                        last_reported.update(total_video_frames=total, replaced_frame_count=replaced)
                        self._store.append_event(
                            job_id,
                            EventType.ASSEMBLY_PROGRESS,
                            {"total_video_frames": total, "replaced_frame_count": replaced},
                        )

                result = await asyncio.to_thread(
                    assemble_verified_output,
                    source_path,
                    output_path,
                    replacements,
                    results,
                    source_sha256=verify_checkpoint.get("source_sha256"),
                    expected_replacement_sha256=expected_replacement_sha256,
                    config=config,
                    cancel_event=cancel_event,
                    progress_callback=emit_assembly_progress,
                )
                if not result.ok:
                    if result.status is FrameMuxStatus.CANCELLED:
                        self._raise_pipeline_control(job_id, cancel_event)
                    raise RuntimeError(result.error_code or "frame_mux_failed")
                # The throttle can end on a partial window, so report the true final total,
                # unless the last admitted progress already reported exactly that.
                final_progress = {
                    "total_video_frames": result.total_video_frames,
                    "replaced_frame_count": result.replaced_frame_count,
                }
                if final_progress != last_reported:
                    await asyncio.to_thread(
                        self._store.append_event,
                        job_id,
                        EventType.ASSEMBLY_PROGRESS,
                        final_progress,
                    )
                assembly_payload = {
                    "checkpoint_version": 1,
                    "complete": True,
                    "strategy": "frame_replacement_reencode",
                    "output_path": result.output_path,
                    "total_video_frames": result.total_video_frames,
                    "replaced_frame_count": result.replaced_frame_count,
                    "passthrough_frame_count": result.passthrough_frame_count,
                    "video_reencoded": result.video_reencoded,
                    "clean_passthrough_packet_copied": result.clean_passthrough_packet_copied,
                    "timeline_verified": result.timeline_verified,
                    "audio_streams_copied": result.audio_streams_copied,
                    "subtitle_streams_copied": result.subtitle_streams_copied,
                }
            else:
                try:
                    assembly_payload = await asyncio.to_thread(
                        self._copy_clean_source,
                        source_path,
                        output_path,
                        verify_checkpoint.get("source_sha256"),
                        cancel_event,
                    )
                except CleanCopyCancelled:
                    self._raise_pipeline_control(job_id, cancel_event)
                    raise PipelineStageControlLost("clean copy stopped without a durable control request")
            # Publication is complete, so no worker boundary remains. Stop the monitor and
            # wait for it before the final decision: an acknowledgement still in flight could
            # otherwise land between this read and COMPLETED, which the store refuses from
            # PAUSED and would strand the job.
            await self._stop_control_monitor(monitor, cancel_event)
            current = await asyncio.to_thread(self._store.get_job, job_id)
            if current.state is JobState.CANCELLING:
                # The output was published atomically before this cancel took effect. It is
                # kept rather than erased, and the stage records that it exists, so the
                # cancelled state stays truthful about what is on disk.
                await self._finish_pipeline_cancel(
                    job_id, Stage.ASSEMBLE, attempt, "assembly_cancelled", published=assembly_payload
                )
                return
            if current.state is JobState.PAUSED:
                # The output was published atomically after its final verification, so no
                # work remains to pause. Clear the late pause so completion is recorded
                # durably; a resume must never re-run publication over its own output.
                await asyncio.to_thread(self._store.request_resume, job_id)
            await asyncio.to_thread(self._store.finish_stage, job_id, Stage.ASSEMBLE, attempt, StageRunState.COMPLETED, assembly_payload)
            await asyncio.to_thread(self._store.transition_job, job_id, JobState.COMPLETED, reason="assembly_completed")
            self._release_replacement_store(job_id)
        except PipelineStagePaused:
            return
        except PipelineStageCancelled:
            await self._finish_pipeline_cancel(job_id, Stage.ASSEMBLE, attempt, "assembly_cancelled")
        except Exception as exc:
            logger.warning("Assembly stage failed for job %s (%s)", job_id, type(exc).__name__, exc_info=exc, extra={"source": "job", "job_id": job_id})
            await self._fail_pipeline_stage(job_id, Stage.ASSEMBLE, "assembly_failed", attempt)
        finally:
            await self._stop_control_monitor(monitor, cancel_event)

    @staticmethod
    def _copy_clean_source(
        source_path: str,
        output_path: str,
        expected_sha256: Any,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Publish a bit-exact copy of the source, honouring cancellation until the link.

        ``os.link`` is the publication point. A cancel or pause observed before it leaves no
        output behind; once it succeeds the output stays, and the caller records it.
        """
        if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
            raise ValueError("Stage 3 source identity is missing or malformed")
        source = Path(source_path).resolve(strict=True)
        output = Path(output_path).resolve(strict=False)
        if source == output:
            raise ValueError("source and output paths must differ")
        if output.exists():
            raise FileExistsError("output file already exists")
        output.parent.mkdir(parents=True, exist_ok=True)
        partial = output.with_name(f".{output.name}.{os.urandom(8).hex()}.partial")
        digest = hashlib.sha256()

        def stop_requested() -> bool:
            return cancel_event is not None and cancel_event.is_set()

        try:
            with source.open("rb") as reader, partial.open("xb") as writer:
                while True:
                    if stop_requested():
                        raise CleanCopyCancelled("clean copy stopped before publication")
                    chunk = reader.read(1024 * 1024)
                    if not chunk:
                        break
                    writer.write(chunk)
                    digest.update(chunk)
                writer.flush()
                os.fsync(writer.fileno())
            if partial.stat().st_size != source.stat().st_size:
                raise IOError("clean passthrough copy size changed")
            if digest.hexdigest() != expected_sha256:
                raise IOError("source media changed after Stage 3 verification")
            if stop_requested():
                raise CleanCopyCancelled("clean copy stopped before publication")
            os.link(partial, output)
            return {
                "checkpoint_version": 1,
                "complete": True,
                "strategy": "bit_exact_clean_passthrough_copy",
                "output_path": str(output),
                "output_sha256": digest.hexdigest(),
                "video_reencoded": False,
                "clean_passthrough_packet_copied": True,
                "timeline_verified": True,
                "replaced_frame_count": 0,
            }
        finally:
            partial.unlink(missing_ok=True)

    async def _finish_pipeline_cancel(
        self,
        job_id: str,
        stage: Stage,
        attempt: int,
        code: str,
        *,
        published: dict[str, Any] | None = None,
    ) -> None:
        """Close a cancelled pipeline stage and its job.

        ``published`` is the record of an output that was already atomically published before
        the cancel took effect. It is stored on the stage as an incomplete, published result,
        so the cancelled job still truthfully reports the output that remains on disk.
        """
        snapshot = await asyncio.to_thread(self._store.get_job, job_id)
        if snapshot.state is JobState.CANCELLING:
            if published is None:
                message = "The pipeline stage was cancelled by the user."
                checkpoint = None
            else:
                message = "The pipeline stage was cancelled by the user after its verified output was published. The output was kept."
                checkpoint = {**published, "complete": False, "output_published": True}
            try:
                await asyncio.to_thread(
                    self._store.finish_stage,
                    job_id,
                    stage,
                    attempt,
                    StageRunState.FAILED,
                    checkpoint,
                    {"code": code, "message": message, "retryable": False, "details": {}},
                )
            except Exception as exc:
                logger.debug("Could not finalize cancelled %s stage for job %s", stage.value, job_id, exc_info=exc, extra={"source": "job", "job_id": job_id})
            await asyncio.to_thread(self._store.finish_cancel, job_id)

    async def _fail_pipeline_stage(self, job_id: str, stage: Stage, code: str, attempt: int) -> None:
        snapshot = await asyncio.to_thread(self._store.get_job, job_id)
        if snapshot.state is JobState.CANCELLING:
            await asyncio.to_thread(self._store.finish_cancel, job_id)
            return
        if snapshot.state is JobState.PAUSED:
            return
        message = {
            Stage.VERIFY: "One or more restored spans did not pass the Stage 3 verification gate.",
            Stage.ASSEMBLE: "The verified output could not be assembled and validated.",
        }[stage]
        try:
            stage_record = await asyncio.to_thread(self._store.start_stage, job_id, stage, attempt)
            if stage_record.state not in {StageRunState.COMPLETED, StageRunState.FAILED, StageRunState.PAUSED}:
                await asyncio.to_thread(
                    self._store.finish_stage,
                    job_id,
                    stage,
                    attempt,
                    StageRunState.FAILED,
                    error={"code": code, "message": message, "retryable": False, "details": {}},
                )
        except Exception as exc:
            logger.debug("Could not finalize failed %s stage for job %s", stage.value, job_id, exc_info=exc, extra={"source": "job", "job_id": job_id})
        if snapshot.state in {JobState.RESTORING, JobState.VERIFYING, JobState.ASSEMBLING}:
            await asyncio.to_thread(
                self._store.fail_job,
                job_id,
                {"code": code, "message": message, "retryable": False, "details": {}},
            )

    async def _advance_after_restore(self, job_id: str) -> None:
        snapshot = await asyncio.to_thread(self._store.get_job, job_id)
        if snapshot.state is JobState.RESTORING:
            # Stage 3 remains an independent durable quality gate before assembly.
            await asyncio.to_thread(
                self._store.transition_job,
                job_id,
                JobState.VERIFYING,
                reason="restore_completed",
            )

    async def _wait_for_gpu_reservation(self, job_id: str, owner: str) -> bool:
        """Wait without blocking a worker thread, honoring durable user controls."""
        if self._closing:
            return False
        while not self._gpu_gate.try_acquire(owner):
            if self._closing:
                return False
            snapshot = await asyncio.to_thread(self._store.get_job, job_id)
            if snapshot.state is JobState.CANCELLED:
                return False
            if snapshot.state is JobState.CANCELLING:
                await asyncio.to_thread(self._store.finish_cancel, job_id)
                return False
            if snapshot.state is JobState.PAUSED:
                return False
            await asyncio.sleep(0.05)
        return True

    async def _request_shutdown_cancel(self, job_id: str) -> None:
        """Durably cancel an active job at shutdown; paused and finished jobs keep their state."""
        try:
            snapshot = await asyncio.to_thread(self._store.get_job, job_id)
            if snapshot.state in _SHUTDOWN_CANCELLABLE_STATES:
                await asyncio.to_thread(self._store.request_cancel, job_id)
        except Exception:
            logger.debug("Shutdown cancellation request did not apply for job %s", job_id)

    async def _wait_for_shutdown_cancel(self, job_id: str) -> None:
        request = self._shutdown_cancel_by_job.get(job_id)
        if request is not None:
            await asyncio.shield(request)

    def _forget_shutdown_cancel(self, job_id: str, request: asyncio.Task[None]) -> None:
        self._shutdown_cancel_tasks.discard(request)
        if self._shutdown_cancel_by_job.get(job_id) is request:
            self._shutdown_cancel_by_job.pop(job_id, None)

    def _cancel_parked_after_shutdown_cancel(self, job_id: str, request: asyncio.Task[None]) -> None:
        """Cancel a parked worker only after its shutdown store call has fully returned."""
        if request.cancelled():
            return
        try:
            request.result()
        except Exception:
            # The request task still finished, so any store call it started has returned.
            pass
        parked = self._parked.get(job_id)
        if parked is not None and not parked.done():
            parked.cancel()

    async def close(self, *, timeout_seconds: float = 3.0) -> None:
        """Request cancellation and let workers reach a scanner control boundary.

        Admission stops under the lock before the task snapshot is taken, so every worker
        that can exist is in ``active``. One deadline bounds the wait for shutdown store
        calls and workers. A store call already running in a thread stays tracked after the
        deadline; workers that stop waiting join that call before settling their state.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(timeout_seconds, 0.0)
        async with self._lock:
            self._admission_closed = True
            active = tuple((job_id, task) for job_id, task in self._tasks.items() if not task.done())
        cancel_requests = {
            job_id: asyncio.create_task(self._request_shutdown_cancel(job_id))
            for job_id, _ in active
        }
        self._shutdown_cancel_tasks.update(cancel_requests.values())
        self._shutdown_cancel_by_job.update(cancel_requests)
        for job_id, request in cancel_requests.items():
            request.add_done_callback(
                lambda completed, job_id=job_id: self._forget_shutdown_cancel(job_id, completed)
            )
        if cancel_requests:
            _, pending_requests = await asyncio.wait(
                tuple(cancel_requests.values()),
                timeout=max(deadline - loop.time(), 0.0),
            )
        else:
            pending_requests = set()
        if pending_requests:
            logger.warning("Shutdown cancellation requests did not finish before timeout")
        self._closing = True
        # A timed-out to_thread call keeps running. Keep its parked worker alive until the
        # call returns, then let that worker settle any durable CANCELLING state itself.
        for job_id, request in cancel_requests.items():
            if request.done():
                self._cancel_parked_after_shutdown_cancel(job_id, request)
            else:
                request.add_done_callback(
                    lambda completed, job_id=job_id: self._cancel_parked_after_shutdown_cancel(job_id, completed)
                )
        tasks = [task for _, task in active if not task.done()]
        if not tasks:
            return
        _, pending = await asyncio.wait(tasks, timeout=max(deadline - loop.time(), 0.0))
        if pending:
            logger.warning("Scan workers did not reach shutdown checkpoint before timeout")

