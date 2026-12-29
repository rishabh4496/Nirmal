"""Background dispatch for durable, real Stage 1 scan jobs."""

from __future__ import annotations

import asyncio
import logging
import re
import threading
from pathlib import Path
from typing import Any

from nirmal.core import JobState, JobStore
from nirmal.scanner import RfdetrDetector, run_scan_stage
from nirmal.scanner.stage import ScanStageCancelled, ScanStagePaused


logger = logging.getLogger(__name__)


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
    """Run one verified detector scan at a time without blocking the ASGI loop.

    This dispatcher deliberately implements Stage 1 only. A completed scan stays
    in the ``scanning`` job state until the restore pipeline is available.
    """

    def __init__(self, store: JobStore, *, journal_root: str | Path, gpu_gate: GpuWorkGate | None = None) -> None:
        self._store = store
        self._journal_root = Path(journal_root).resolve()
        self._lock = asyncio.Lock()
        self._gpu_slot = asyncio.Semaphore(1)
        self._gpu_gate = gpu_gate or GpuWorkGate()
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._closing = False

    async def submit(self, job_id: str) -> None:
        """Schedule a newly queued or resumed scan exactly once per process."""
        async with self._lock:
            if self._closing:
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

    def _forget(self, job_id: str, task: asyncio.Task[None]) -> None:
        if self._tasks.get(job_id) is task:
            self._tasks.pop(job_id, None)
        if not task.cancelled():
            # _run records worker failures itself; retrieving the result prevents
            # an unhandled-task warning if an unexpected bug escaped that boundary.
            try:
                task.result()
            except Exception:
                logger.error("Unhandled scan dispatcher failure for job %s", job_id)

    async def _run(self, job_id: str) -> None:
        async with self._gpu_slot:
            reservation_owner = f"video:{job_id}"
            acquired = await self._wait_for_gpu_reservation(job_id, reservation_owner)
            if not acquired:
                return
            try:
                snapshot = await asyncio.to_thread(self._store.get_job, job_id)
                if snapshot.state is JobState.CANCELLED:
                    return
                if snapshot.state is JobState.CANCELLING:
                    await asyncio.to_thread(self._store.finish_cancel, job_id)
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
                    "threshold": 0.25 if settings.get("sensitivity") == "high" else 0.35,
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
            except (ScanStagePaused, ScanStageCancelled):
                return
            except Exception as exc:
                # Never put raw exception text or filesystem paths into events.
                logger.warning("Scan worker failed for job %s (%s)", job_id, type(exc).__name__)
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
                    elif latest.state in {JobState.PROBING, JobState.SCANNING}:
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
                except Exception:
                    logger.error("Could not persist scan worker failure for job %s", job_id)
            finally:
                self._gpu_gate.release(reservation_owner)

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

    async def close(self, *, timeout_seconds: float = 3.0) -> None:
        """Request cancellation and let workers reach a scanner control boundary."""
        self._closing = True
        active = tuple(self._tasks.items())
        for job_id, task in active:
            if task.done():
                continue
            try:
                snapshot = await asyncio.to_thread(self._store.get_job, job_id)
                if snapshot.state in {
                    JobState.PROBING,
                    JobState.SCANNING,
                    JobState.RESTORING,
                    JobState.VERIFYING,
                    JobState.ASSEMBLING,
                }:
                    await asyncio.to_thread(self._store.request_cancel, job_id)
            except Exception:
                logger.debug("Shutdown cancellation request did not apply for job %s", job_id)
        tasks = [task for _, task in active if not task.done()]
        if tasks:
            try:
                await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=timeout_seconds)
            except asyncio.TimeoutError:
                logger.warning("Scan workers did not reach shutdown checkpoint before timeout")

