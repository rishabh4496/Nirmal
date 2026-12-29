"""Deterministic scheduler VRAM lease tests; these do not run GPU inference."""

from __future__ import annotations

import threading

import pytest

from nirmal.scheduler import (
    GpuDevice,
    GpuDispatcher,
    GpuTask,
    HostMemorySnapshot,
    InsufficientVramError,
)

GiB = 1024**3


def _device() -> GpuDevice:
    total = 12 * GiB
    free = 10 * GiB
    return GpuDevice(
        index=0,
        uuid="GPU-scheduler-lease-test",
        name="Synthetic scheduler test device",
        compute_capability="8.9",
        vram_total_bytes=total,
        vram_free_bytes=free,
        vram_used_bytes=total - free,
        driver_version="test",
        temperature_c=40.0,
        cuda_ordinal=0,
        available_for_dispatch=True,
    )


def _healthy_ram() -> HostMemorySnapshot:
    return HostMemorySnapshot(
        total_bytes=32 * GiB,
        available_bytes=24 * GiB,
        load_percent=25.0,
        source="deterministic_scheduler_test",
    )


def test_vram_lease_is_bounded_and_released_after_handler_failure() -> None:
    handler_entered = threading.Event()
    release_handler = threading.Event()
    observed_leases: list[tuple[str, int]] = []
    dispatcher: GpuDispatcher

    def handler(device: GpuDevice, task: GpuTask, cancel: threading.Event) -> str:
        slot = dispatcher._slots[0]
        observed_leases.append((task.task_id, slot.leased_vram_bytes))
        if task.task_id == "fails":
            handler_entered.set()
            assert release_handler.wait(timeout=2.0)
            raise RuntimeError("synthetic handler failure")
        return "completed after lease release"

    dispatcher = GpuDispatcher([_device()], handler, host_memory_provider=_healthy_ram)
    slot = dispatcher._slots[0]
    dispatcher.submit(GpuTask("fails", required_vram_bytes=2 * GiB))
    dispatcher.submit(GpuTask("runs-next", required_vram_bytes=3 * GiB))
    dispatcher.start()

    try:
        assert handler_entered.wait(timeout=2.0)
        assert slot.leased_vram_bytes == 2 * GiB
        assert slot.leased_vram_bytes <= slot.budget.usable_bytes

        # A concurrent lease request cannot overcommit the usable per-device cap.
        with pytest.raises(InsufficientVramError, match="already leased"):
            with dispatcher._vram_lease(
                slot,
                GpuTask("over-cap", required_vram_bytes=slot.budget.usable_bytes),
            ):
                pytest.fail("over-cap lease unexpectedly acquired")
        assert slot.leased_vram_bytes == 2 * GiB
    finally:
        release_handler.set()
        result = dispatcher.drain(timeout=2.0)

    assert result.all_workers_stopped is True
    assert result.results["fails"].status == "failed"
    assert "synthetic handler failure" in (result.results["fails"].error or "")
    assert result.results["runs-next"].status == "completed"
    assert observed_leases == [("fails", 2 * GiB), ("runs-next", 3 * GiB)]
    assert slot.leased_vram_bytes == 0


def test_vram_lease_remains_held_until_cancelled_handler_exits() -> None:
    handler_entered = threading.Event()
    cancellation_observed = threading.Event()
    release_handler = threading.Event()
    dispatcher: GpuDispatcher

    def handler(device: GpuDevice, task: GpuTask, cancel: threading.Event) -> str:
        handler_entered.set()
        assert cancel.wait(timeout=2.0)
        cancellation_observed.set()
        assert release_handler.wait(timeout=2.0)
        return "handler returned after cancellation request"

    dispatcher = GpuDispatcher([_device()], handler, host_memory_provider=_healthy_ram)
    slot = dispatcher._slots[0]
    dispatcher.submit(GpuTask("running", required_vram_bytes=2 * GiB))
    dispatcher.submit(GpuTask("queued", required_vram_bytes=1 * GiB))
    dispatcher.start()

    try:
        assert handler_entered.wait(timeout=2.0)
        assert slot.leased_vram_bytes == 2 * GiB
        assert dispatcher.cancel() == 1
        assert cancellation_observed.wait(timeout=2.0)
        # Cancellation requests cleanup but cannot release resources owned by a
        # handler that is still running.
        assert slot.leased_vram_bytes == 2 * GiB
    finally:
        release_handler.set()
        result = dispatcher.shutdown(wait=True, timeout=2.0)

    assert result.all_workers_stopped is True
    assert result.results["running"].status == "cancelled"
    assert result.results["queued"].status == "cancelled"
    assert slot.leased_vram_bytes == 0
