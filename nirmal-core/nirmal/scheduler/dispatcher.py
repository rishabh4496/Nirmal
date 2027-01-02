"""Single-GPU and multi-GPU heterogeneous work-stealing dispatcher.

Concurrency invariants:
- A single ``threading.Lock`` (paired with one ``threading.Condition``) guards
  all queue, counter, and lifecycle state to eliminate lock-order deadlocks.
- Task handlers, pressure probes, and live memory queries execute OUTSIDE the
  lock so cancellation, shutdown, and peer work-stealing never block on a GPU
  kernel or subprocess call.
- A task pinned to a specific GPU UUID is never stolen by another GPU.
- A task whose ``required_vram_bytes`` exceeds a GPU's driver-safe usable VRAM
  budget (default 90% cap) is never assigned to or stolen by that GPU.
- Never fabricates a second GPU worker when only one GPU is present.
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
import math
import threading
import time
from typing import Any, Callable, Iterator

from .resources import (
    DEFAULT_MAX_RAM_LOAD_PERCENT,
    DEFAULT_MIN_FREE_RAM_BYTES,
    DEFAULT_VRAM_CAP_RATIO,
    HostMemorySnapshot,
    PressureAssessment,
    VramBudget,
    _validate_max_ram_load_percent,
    _validate_non_negative_int,
    assess_resource_pressure,
    compute_vram_budget,
    probe_host_memory,
)
from .topology import GpuDevice, normalize_gpu_uuid


def _validate_finite_float(
    value: float,
    name: str,
    *,
    min_value: float,
    allow_equal: bool,
) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number")
    fval = float(value)
    if allow_equal:
        if fval < min_value:
            raise ValueError(f"{name} must be >= {min_value}")
    elif fval <= min_value:
        raise ValueError(f"{name} must be > {min_value}")
    return fval


class DispatchError(RuntimeError):
    """Base exception for GPU dispatch errors."""


class NoDispatchableGpuError(DispatchError):
    """Raised when zero dispatchable GPUs are available."""


class InvalidDeviceSelectionError(DispatchError):
    """Raised when a task pins an unknown or non-dispatchable GPU."""


class InsufficientVramError(DispatchError):
    """Raised when no eligible GPU has sufficient driver-safe usable VRAM."""


class ResourcePressureTimeoutError(DispatchError):
    """Raised when RAM/VRAM pressure persists beyond the backpressure timeout."""


class _PressureProbeError(Exception):
    """Internal wrapper carrying waited backpressure seconds on probe failure."""

    def __init__(self, cause: Exception, backpressure_seconds: float) -> None:
        super().__init__(str(cause))
        self.cause = cause
        self.backpressure_seconds = backpressure_seconds


@dataclass(frozen=True)
class GpuTask:
    """Unit of work scheduled onto a GPU worker."""

    task_id: str
    payload: Any = None
    required_vram_bytes: int = 0
    pinned_device_uuid: str | None = None

    def __post_init__(self) -> None:
        if not self.task_id or not isinstance(self.task_id, str):
            raise ValueError("task_id must be a non-empty string")
        if (
            isinstance(self.required_vram_bytes, bool)
            or not isinstance(self.required_vram_bytes, int)
            or self.required_vram_bytes < 0
        ):
            raise ValueError("required_vram_bytes must be a non-negative integer")


@dataclass(frozen=True)
class TaskResult:
    """Outcome of a single dispatched task."""

    task_id: str
    status: str  # "completed" | "failed" | "cancelled" | "pressure_timeout"
    device_uuid: str | None = None
    cuda_ordinal: int | None = None
    stolen_from_uuid: str | None = None
    value: Any = None
    error: str | None = None
    runtime_seconds: float = 0.0
    backpressure_seconds: float = 0.0


@dataclass(frozen=True)
class DeviceDispatchStats:
    """Per-GPU execution counters."""

    device_uuid: str
    name: str
    cuda_ordinal: int | None
    usable_vram_bytes: int
    tasks_completed: int
    tasks_stolen: int
    tasks_failed: int
    tasks_cancelled: int
    backpressure_waits: int
    backpressure_seconds: float
    peak_required_vram_bytes: int
    total_runtime_seconds: float
    tasks_pressure_timeout: int = 0


@dataclass(frozen=True)
class DispatchResult:
    """Summary returned after draining or shutting down a dispatch run."""

    results: dict[str, TaskResult]
    device_stats: tuple[DeviceDispatchStats, ...]
    all_workers_stopped: bool
    cancelled: bool


@dataclass
class _QueuedTask:
    task: GpuTask
    owner_uuid: str


@dataclass
class _DeviceSlot:
    device: GpuDevice
    norm_uuid: str
    budget: VramBudget
    weight: float
    queue: deque[_QueuedTask]
    assigned_tasks: int = 0
    # Scheduler-side reservation for the active task's declared peak VRAM.
    # This is accounting only; it is not a measurement of actual GPU memory.
    leased_vram_bytes: int = 0
    tasks_completed: int = 0
    tasks_stolen: int = 0
    tasks_failed: int = 0
    tasks_cancelled: int = 0
    tasks_pressure_timeout: int = 0
    backpressure_waits: int = 0
    backpressure_seconds: float = 0.0
    peak_required_vram_bytes: int = 0
    total_runtime_seconds: float = 0.0

    @property
    def assigned_load(self) -> float:
        return self.assigned_tasks / self.weight


TaskHandler = Callable[[GpuDevice, GpuTask, threading.Event], Any]
PressureProbe = Callable[[GpuDevice, GpuTask], PressureAssessment]
VramFreeProvider = Callable[[GpuDevice], int | None]


class GpuDispatcher:
    """Thread-safe dispatcher supporting 1-GPU and heterogeneous multi-GPU hosts.

    Fails closed when constructed with 0 dispatchable GPUs.

    Note: Without ``pressure_probe`` or ``vram_free_provider``, the default
    backpressure probe only refreshes host RAM via ``host_memory_provider`` and
    reuses construction-time ``device.vram_free_bytes``.
    """

    def __init__(
        self,
        devices: tuple[GpuDevice, ...] | list[GpuDevice],
        handler: TaskHandler,
        *,
        cap_ratio: float = DEFAULT_VRAM_CAP_RATIO,
        reserve_bytes: int = 0,
        min_free_ram_bytes: int = DEFAULT_MIN_FREE_RAM_BYTES,
        max_ram_load_percent: float = DEFAULT_MAX_RAM_LOAD_PERCENT,
        require_cuda_ordinal: bool = False,
        enable_work_stealing: bool = True,
        pressure_probe: PressureProbe | None = None,
        host_memory_provider: Callable[[], HostMemorySnapshot] | None = None,
        vram_free_provider: VramFreeProvider | None = None,
        backpressure_poll_seconds: float = 0.05,
        backpressure_timeout_seconds: float = 30.0,
    ) -> None:
        poll_seconds = _validate_finite_float(
            backpressure_poll_seconds,
            "backpressure_poll_seconds",
            min_value=0.0,
            allow_equal=False,
        )
        timeout_seconds = _validate_finite_float(
            backpressure_timeout_seconds,
            "backpressure_timeout_seconds",
            min_value=0.0,
            allow_equal=True,
        )
        validated_min_free_ram_bytes = _validate_non_negative_int(
            min_free_ram_bytes,
            "min_free_ram_bytes",
        )
        validated_max_ram_load_percent = _validate_max_ram_load_percent(max_ram_load_percent)

        eligible_devices: list[GpuDevice] = []
        seen_uuids: set[str] = set()
        for device in devices:
            if not device.available_for_dispatch:
                continue
            if require_cuda_ordinal and device.cuda_ordinal is None:
                continue
            norm = normalize_gpu_uuid(device.uuid)
            if not norm or norm in seen_uuids:
                continue
            if device.vram_total_bytes is None or device.vram_free_bytes is None:
                continue
            seen_uuids.add(norm)
            eligible_devices.append(device)

        if not eligible_devices:
            raise NoDispatchableGpuError("No dispatchable NVIDIA GPUs are available.")

        self._handler = handler
        self._cap_ratio = cap_ratio
        self._reserve_bytes = reserve_bytes
        self._min_free_ram_bytes = validated_min_free_ram_bytes
        self._max_ram_load_percent = validated_max_ram_load_percent
        self._enable_work_stealing = bool(enable_work_stealing) and len(eligible_devices) > 1
        self._pressure_probe = pressure_probe
        self._host_memory_provider = host_memory_provider or probe_host_memory
        self._vram_free_provider = vram_free_provider
        self._backpressure_poll_seconds = poll_seconds
        self._backpressure_timeout_seconds = timeout_seconds

        self._slots: list[_DeviceSlot] = []
        self._slot_by_uuid: dict[str, _DeviceSlot] = {}
        for device in eligible_devices:
            budget = compute_vram_budget(
                device.vram_total_bytes or 0,
                device.vram_free_bytes or 0,
                cap_ratio=cap_ratio,
                reserve_bytes=reserve_bytes,
                device_name=device.name,
            )
            weight = max(0.5, budget.usable_bytes / (1024 * 1024 * 1024)) if budget.usable_bytes > 0 else 0.5
            norm = normalize_gpu_uuid(device.uuid)
            slot = _DeviceSlot(
                device=device,
                norm_uuid=norm,
                budget=budget,
                weight=weight,
                queue=deque(),
            )
            self._slots.append(slot)
            self._slot_by_uuid[norm] = slot

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._cancel_event = threading.Event()
        self._threads: list[threading.Thread] = []
        self._results: dict[str, TaskResult] = {}
        self._started = False
        self._closing = False
        self._stopping = False
        self._in_flight = 0
        self._queued_count = 0
        self._seen_task_ids: set[str] = set()

    @property
    def worker_count(self) -> int:
        return len(self._slots)

    @property
    def devices(self) -> tuple[GpuDevice, ...]:
        return tuple(slot.device for slot in self._slots)

    @property
    def work_stealing_enabled(self) -> bool:
        return self._enable_work_stealing

    def __enter__(self) -> GpuDispatcher:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.shutdown(wait=True, cancel_queued=(exc_type is not None))

    def _start_locked(self) -> None:
        if self._started:
            return
        if self._stopping:
            raise DispatchError("Cannot start a dispatcher that is already shutting down.")
        self._started = True
        for slot in self._slots:
            thread = threading.Thread(
                target=self._worker_loop,
                args=(slot,),
                name=f"nirmal-gpu-{slot.device.index}",
                daemon=True,
            )
            self._threads.append(thread)
            thread.start()

    def start(self) -> None:
        with self._lock:
            self._start_locked()

    def submit(self, task: GpuTask) -> str:
        """Assign ``task`` to the best eligible GPU queue."""
        with self._lock:
            if self._closing or self._stopping:
                raise DispatchError("Cannot submit tasks after dispatcher closing or shutdown.")
            if task.task_id in self._seen_task_ids:
                raise ValueError(f"Duplicate task_id: {task.task_id}")
            target = self._select_slot_locked(task)
            target.queue.append(_QueuedTask(task=task, owner_uuid=target.device.uuid))
            target.assigned_tasks += 1
            self._queued_count += 1
            self._seen_task_ids.add(task.task_id)
            self._cond.notify_all()
            return target.device.uuid

    def run_batch(
        self,
        tasks: list[GpuTask] | tuple[GpuTask, ...],
        *,
        shutdown_timeout: float = 10.0,
    ) -> DispatchResult:
        """Submit a batch of tasks, drain them, shut down cleanly, and return stats."""
        validated_timeout = _validate_finite_float(
            shutdown_timeout,
            "shutdown_timeout",
            min_value=0.0,
            allow_equal=True,
        )
        # Pre-validate all tasks before enqueueing or launching worker threads so
        # invalid batches never leave partial work queued.
        with self._lock:
            if self._closing or self._stopping:
                raise DispatchError("Cannot submit tasks after dispatcher closing or shutdown.")
            batch_ids: set[str] = set()
            for task in tasks:
                if task.task_id in self._seen_task_ids or task.task_id in batch_ids:
                    raise ValueError(f"Duplicate task_id: {task.task_id}")
                self._select_slot_locked(task)
                batch_ids.add(task.task_id)
            for task in tasks:
                target = self._select_slot_locked(task)
                target.queue.append(_QueuedTask(task=task, owner_uuid=target.device.uuid))
                target.assigned_tasks += 1
                self._queued_count += 1
                self._seen_task_ids.add(task.task_id)
            self._start_locked()
            if tasks:
                self._cond.notify_all()
        return self.drain(timeout=validated_timeout)

    def drain(self, *, timeout: float = 10.0) -> DispatchResult:
        """Close submissions, wait for queued and in-flight work, and join workers."""
        validated_timeout = _validate_finite_float(
            timeout,
            "timeout",
            min_value=0.0,
            allow_equal=True,
        )
        with self._lock:
            if not self._started and self._queued_count > 0:
                raise DispatchError("Cannot drain queued tasks before dispatcher.start() is called.")
            self._closing = True
            self._cond.notify_all()
        return self._join_workers(timeout=validated_timeout)

    def cancel(self) -> int:
        """Signal cooperative cancellation and drop queued (unstarted) tasks."""
        cancelled = 0
        self._cancel_event.set()
        with self._lock:
            self._closing = True
            self._stopping = True
            for slot in self._slots:
                while slot.queue:
                    item = slot.queue.popleft()
                    slot.assigned_tasks = max(0, slot.assigned_tasks - 1)
                    self._queued_count -= 1
                    slot.tasks_cancelled += 1
                    cancelled += 1
                    self._results[item.task.task_id] = TaskResult(
                        task_id=item.task.task_id,
                        status="cancelled",
                        device_uuid=slot.device.uuid,
                        cuda_ordinal=slot.device.cuda_ordinal,
                        error="Cancelled before dispatch.",
                    )
            self._cond.notify_all()
        return cancelled

    def shutdown(self, *, wait: bool = True, timeout: float = 10.0, cancel_queued: bool = True) -> DispatchResult:
        """Stop the dispatcher cleanly without deadlocking."""
        validated_timeout = _validate_finite_float(
            timeout,
            "timeout",
            min_value=0.0,
            allow_equal=True,
        )
        if cancel_queued:
            self.cancel()
        else:
            with self._lock:
                if not self._started and self._queued_count > 0:
                    raise DispatchError(
                        "Cannot shutdown(cancel_queued=False) with queued tasks before start()."
                    )
                self._closing = True
                self._cond.notify_all()
        if not wait:
            return self._snapshot_result(all_workers_stopped=all(not t.is_alive() for t in self._threads))
        return self._join_workers(timeout=validated_timeout)

    def stats(self) -> tuple[DeviceDispatchStats, ...]:
        with self._lock:
            return self._build_stats_locked()

    def _select_slot_locked(self, task: GpuTask) -> _DeviceSlot:
        if task.pinned_device_uuid is not None:
            norm = normalize_gpu_uuid(task.pinned_device_uuid)
            slot = self._slot_by_uuid.get(norm)
            if slot is None:
                raise InvalidDeviceSelectionError(
                    f"Task {task.task_id} pinned unknown or non-dispatchable GPU {task.pinned_device_uuid}."
                )
            if task.required_vram_bytes > slot.budget.usable_bytes:
                raise InsufficientVramError(
                    f"Task {task.task_id} requires {task.required_vram_bytes} bytes VRAM, "
                    f"exceeding usable cap ({slot.budget.usable_bytes} bytes) on pinned GPU {slot.device.uuid}."
                )
            return slot

        fitting = [
            slot for slot in self._slots
            if task.required_vram_bytes <= slot.budget.usable_bytes
        ]
        if not fitting:
            caps = ", ".join(
                f"{slot.device.uuid}={slot.budget.usable_bytes}" for slot in self._slots
            )
            raise InsufficientVramError(
                f"Task {task.task_id} requires {task.required_vram_bytes} bytes VRAM, "
                f"exceeding driver-safe usable caps on all GPUs ({caps})."
            )

        # Heterogeneous weighted load balancing: lowest (assigned_load), tie-break highest usable VRAM.
        return min(
            fitting,
            key=lambda slot: (slot.assigned_load, -slot.budget.usable_bytes, slot.device.index),
        )

    def _can_slot_run(self, slot: _DeviceSlot, item: _QueuedTask) -> bool:
        if item.task.pinned_device_uuid is not None:
            return normalize_gpu_uuid(item.task.pinned_device_uuid) == slot.norm_uuid
        return item.task.required_vram_bytes <= slot.budget.usable_bytes

    def _pop_next_locked(self, slot: _DeviceSlot) -> tuple[_QueuedTask, str | None] | None:
        # Pop own work from the head for locality.
        if slot.queue:
            item = slot.queue.popleft()
            self._queued_count -= 1
            return item, None

        if not self._enable_work_stealing:
            return None

        # Steal from the tail of the busiest peer that has an eligible (unpinned, fitting) task.
        peers = sorted(
            (peer for peer in self._slots if peer is not slot and peer.queue),
            key=lambda peer: len(peer.queue),
            reverse=True,
        )
        for peer in peers:
            for idx in range(len(peer.queue) - 1, -1, -1):
                candidate = peer.queue[idx]
                if self._can_slot_run(slot, candidate):
                    del peer.queue[idx]
                    peer.assigned_tasks = max(0, peer.assigned_tasks - 1)
                    slot.assigned_tasks += 1
                    self._queued_count -= 1
                    return candidate, candidate.owner_uuid
        return None

    def _evaluate_pressure(self, slot: _DeviceSlot, task: GpuTask) -> PressureAssessment:
        if self._pressure_probe is not None:
            return self._pressure_probe(slot.device, task)
        host_mem = self._host_memory_provider()
        vram_free_bytes = (
            self._vram_free_provider(slot.device)
            if self._vram_free_provider is not None
            else slot.device.vram_free_bytes
        )
        return assess_resource_pressure(
            host_memory=host_mem,
            vram_total_bytes=slot.device.vram_total_bytes,
            vram_free_bytes=vram_free_bytes,
            required_vram_bytes=task.required_vram_bytes,
            cap_ratio=self._cap_ratio,
            reserve_bytes=self._reserve_bytes,
            min_free_ram_bytes=self._min_free_ram_bytes,
            max_ram_load_percent=self._max_ram_load_percent,
            device_name=slot.device.name,
        )

    @contextmanager
    def _vram_lease(self, slot: _DeviceSlot, task: GpuTask) -> Iterator[None]:
        """Bound scheduler-accounted active VRAM and release it on every exit."""
        requested = task.required_vram_bytes
        with self._lock:
            available = slot.budget.usable_bytes - slot.leased_vram_bytes
            if requested > available:
                raise InsufficientVramError(
                    f"Task {task.task_id} requires {requested} bytes VRAM while "
                    f"{slot.leased_vram_bytes} bytes are already leased on GPU "
                    f"{slot.device.uuid} (usable cap {slot.budget.usable_bytes} bytes)."
                )
            slot.leased_vram_bytes += requested

        try:
            yield
        finally:
            with self._lock:
                if slot.leased_vram_bytes < requested:
                    raise RuntimeError(
                        f"VRAM lease accounting underflow on GPU {slot.device.uuid}."
                    )
                slot.leased_vram_bytes -= requested

    def _wait_out_backpressure(self, slot: _DeviceSlot, task: GpuTask) -> tuple[bool, float, str | None]:
        started = time.monotonic()
        waited = False
        last_reason: str | None = None
        while not self._cancel_event.is_set():
            try:
                assessment = self._evaluate_pressure(slot, task)
            except Exception as exc:
                elapsed = time.monotonic() - started if waited else 0.0
                raise _PressureProbeError(exc, elapsed) from exc
            if not assessment.under_pressure:
                elapsed = time.monotonic() - started if waited else 0.0
                return True, elapsed, None
            waited = True
            last_reason = "; ".join(assessment.reasons) or "resource pressure"
            elapsed = time.monotonic() - started
            if elapsed >= self._backpressure_timeout_seconds:
                return False, elapsed, last_reason
            remaining = max(0.0, self._backpressure_timeout_seconds - elapsed)
            sleep_for = min(self._backpressure_poll_seconds, remaining)
            self._cancel_event.wait(timeout=sleep_for)
        return False, time.monotonic() - started, "cancelled during backpressure wait"

    def _worker_loop(self, slot: _DeviceSlot) -> None:
        while True:
            with self._lock:
                if self._stopping:
                    return
                picked = self._pop_next_locked(slot)
                if picked is None:
                    if self._closing and self._queued_count == 0:
                        return
                    self._cond.wait(timeout=0.1)
                    continue
                item, stolen_from = picked
                self._in_flight += 1
                if self._queued_count == 0 and self._closing:
                    self._cond.notify_all()
                if stolen_from is not None:
                    slot.tasks_stolen += 1
                if item.task.required_vram_bytes > slot.peak_required_vram_bytes:
                    slot.peak_required_vram_bytes = item.task.required_vram_bytes

            bp_seconds = 0.0
            runtime_seconds = 0.0
            status_kind = "failed"
            result = TaskResult(
                task_id=item.task.task_id,
                status="failed",
                device_uuid=slot.device.uuid,
                cuda_ordinal=slot.device.cuda_ordinal,
                stolen_from_uuid=stolen_from,
                error="Worker terminated unexpectedly before task completed.",
            )
            try:
                if self._cancel_event.is_set():
                    result = TaskResult(
                        task_id=item.task.task_id,
                        status="cancelled",
                        device_uuid=slot.device.uuid,
                        cuda_ordinal=slot.device.cuda_ordinal,
                        stolen_from_uuid=stolen_from,
                        error="Cancelled before execution.",
                    )
                    status_kind = "cancelled"
                else:
                    try:
                        proceed, bp_seconds, bp_reason = self._wait_out_backpressure(slot, item.task)
                    except _PressureProbeError as exc:
                        bp_seconds = exc.backpressure_seconds
                        cause = exc.cause
                        status_kind = "failed"
                        result = TaskResult(
                            task_id=item.task.task_id,
                            status="failed",
                            device_uuid=slot.device.uuid,
                            cuda_ordinal=slot.device.cuda_ordinal,
                            stolen_from_uuid=stolen_from,
                            error=f"Pressure probe {type(cause).__name__}: {cause}",
                            backpressure_seconds=bp_seconds,
                        )
                    except Exception as exc:
                        status_kind = "failed"
                        result = TaskResult(
                            task_id=item.task.task_id,
                            status="failed",
                            device_uuid=slot.device.uuid,
                            cuda_ordinal=slot.device.cuda_ordinal,
                            stolen_from_uuid=stolen_from,
                            error=f"Pressure probe {type(exc).__name__}: {exc}",
                            backpressure_seconds=bp_seconds,
                        )
                    else:
                        if not proceed:
                            if self._cancel_event.is_set():
                                status_kind = "cancelled"
                                result = TaskResult(
                                    task_id=item.task.task_id,
                                    status="cancelled",
                                    device_uuid=slot.device.uuid,
                                    cuda_ordinal=slot.device.cuda_ordinal,
                                    stolen_from_uuid=stolen_from,
                                    error=bp_reason,
                                    backpressure_seconds=bp_seconds,
                                )
                            else:
                                status_kind = "pressure_timeout"
                                result = TaskResult(
                                    task_id=item.task.task_id,
                                    status="pressure_timeout",
                                    device_uuid=slot.device.uuid,
                                    cuda_ordinal=slot.device.cuda_ordinal,
                                    stolen_from_uuid=stolen_from,
                                    error=f"Backpressure timeout: {bp_reason}",
                                    backpressure_seconds=bp_seconds,
                                )
                        else:
                            exec_start = time.monotonic()
                            try:
                                with self._vram_lease(slot, item.task):
                                    value = self._handler(slot.device, item.task, self._cancel_event)
                                runtime_seconds = time.monotonic() - exec_start
                                if self._cancel_event.is_set():
                                    status_kind = "cancelled"
                                    result = TaskResult(
                                        task_id=item.task.task_id,
                                        status="cancelled",
                                        device_uuid=slot.device.uuid,
                                        cuda_ordinal=slot.device.cuda_ordinal,
                                        stolen_from_uuid=stolen_from,
                                        error="Cancelled during execution.",
                                        runtime_seconds=runtime_seconds,
                                        backpressure_seconds=bp_seconds,
                                    )
                                else:
                                    status_kind = "completed"
                                    result = TaskResult(
                                        task_id=item.task.task_id,
                                        status="completed",
                                        device_uuid=slot.device.uuid,
                                        cuda_ordinal=slot.device.cuda_ordinal,
                                        stolen_from_uuid=stolen_from,
                                        value=value,
                                        runtime_seconds=runtime_seconds,
                                        backpressure_seconds=bp_seconds,
                                    )
                            except Exception as exc:
                                runtime_seconds = time.monotonic() - exec_start
                                status_kind = "failed"
                                result = TaskResult(
                                    task_id=item.task.task_id,
                                    status="failed",
                                    device_uuid=slot.device.uuid,
                                    cuda_ordinal=slot.device.cuda_ordinal,
                                    stolen_from_uuid=stolen_from,
                                    error=f"{type(exc).__name__}: {exc}",
                                    runtime_seconds=runtime_seconds,
                                    backpressure_seconds=bp_seconds,
                                )
            finally:
                with self._lock:
                    self._in_flight -= 1
                    slot.assigned_tasks = max(0, slot.assigned_tasks - 1)
                    slot.total_runtime_seconds += runtime_seconds
                    if bp_seconds > 0:
                        slot.backpressure_waits += 1
                        slot.backpressure_seconds += bp_seconds
                    if status_kind == "completed":
                        slot.tasks_completed += 1
                    elif status_kind == "failed":
                        slot.tasks_failed += 1
                    elif status_kind == "cancelled":
                        slot.tasks_cancelled += 1
                    elif status_kind == "pressure_timeout":
                        slot.tasks_pressure_timeout += 1
                    else:
                        slot.tasks_failed += 1
                    self._results[item.task.task_id] = result
                    self._cond.notify_all()

    def _join_workers(self, *, timeout: float) -> DispatchResult:
        validated_timeout = _validate_finite_float(
            timeout,
            "timeout",
            min_value=0.0,
            allow_equal=True,
        )
        deadline = time.monotonic() + validated_timeout
        for thread in self._threads:
            remaining = max(0.0, deadline - time.monotonic())
            thread.join(timeout=remaining)
        all_stopped = all(not t.is_alive() for t in self._threads)
        return self._snapshot_result(all_workers_stopped=all_stopped)

    def _build_stats_locked(self) -> tuple[DeviceDispatchStats, ...]:
        return tuple(
            DeviceDispatchStats(
                device_uuid=slot.device.uuid,
                name=slot.device.name,
                cuda_ordinal=slot.device.cuda_ordinal,
                usable_vram_bytes=slot.budget.usable_bytes,
                tasks_completed=slot.tasks_completed,
                tasks_stolen=slot.tasks_stolen,
                tasks_failed=slot.tasks_failed,
                tasks_cancelled=slot.tasks_cancelled,
                tasks_pressure_timeout=slot.tasks_pressure_timeout,
                backpressure_waits=slot.backpressure_waits,
                backpressure_seconds=slot.backpressure_seconds,
                peak_required_vram_bytes=slot.peak_required_vram_bytes,
                total_runtime_seconds=slot.total_runtime_seconds,
            )
            for slot in self._slots
        )

    def _snapshot_result(self, *, all_workers_stopped: bool) -> DispatchResult:
        with self._lock:
            return DispatchResult(
                results=dict(self._results),
                device_stats=self._build_stats_locked(),
                all_workers_stopped=all_workers_stopped,
                cancelled=self._cancel_event.is_set(),
            )
