"""Unit regression tests for ``nirmal.scheduler``.

IMPORTANT: These are UNIT TESTS using synthetic/injected probes and doubles.
They verify scheduler logic, guard invariants, and concurrency safety only.
They do NOT constitute hardware verification passes on physical GPUs.
"""

from __future__ import annotations

from collections import namedtuple
import ctypes
import math
import os
from pathlib import Path
import subprocess
import threading
import time
from types import SimpleNamespace

import pytest

from nirmal.scheduler import (
    DEFAULT_VRAM_CAP_RATIO,
    LOW_RAM_THRESHOLD_BYTES,
    LOW_VRAM_THRESHOLD_BYTES,
    DispatchError,
    GpuDevice,
    GpuDispatcher,
    GpuTask,
    HostMemorySnapshot,
    InsufficientDiskSpaceError,
    InsufficientVramError,
    InvalidDeviceSelectionError,
    NoDispatchableGpuError,
    PressureAssessment,
    assess_resource_pressure,
    check_path_free_space,
    compute_vram_budget,
    evaluate_streaming_guard,
    map_cuda_ordinals,
    probe_gpu_topology,
    select_temp_drive,
)
from nirmal.scheduler import storage as storage_mod
from nirmal.scheduler import topology as topology_mod

GiB = 1024**3
MiB = 1024**2
_DiskUsage = namedtuple("usage", ["total", "used", "free"])


def _completed(stdout: str, stderr: str = "", returncode: int = 0) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=["nvidia-smi"], returncode=returncode, stdout=stdout, stderr=stderr)


def _gpu(
    index: int,
    uuid: str,
    *,
    name: str = "Test GPU",
    total_mib: int = 12288,
    free_mib: int = 11000,
    cuda_ordinal: int | None = None,
    available: bool = True,
) -> GpuDevice:
    return GpuDevice(
        index=index,
        uuid=uuid,
        name=name,
        compute_capability="8.9",
        vram_total_bytes=total_mib * MiB,
        vram_free_bytes=free_mib * MiB,
        vram_used_bytes=(total_mib - free_mib) * MiB,
        driver_version="621.47",
        temperature_c=45.0,
        cuda_ordinal=cuda_ordinal,
        available_for_dispatch=available,
    )


def _healthy_ram(total_gib: int = 32, avail_gib: int = 20, load_pct: float = 37.5) -> HostMemorySnapshot:
    return HostMemorySnapshot(
        total_bytes=total_gib * GiB,
        available_bytes=avail_gib * GiB,
        load_percent=load_pct,
        source="unit_test",
    )


# ---------------------------------------------------------------------------
# Unit tests: VRAM cap & low-VRAM / low-RAM streaming guard
# ---------------------------------------------------------------------------


def test_unit_vram_budget_preserves_safety_headroom_under_existing_usage() -> None:
    # Matches RTX 4070 class (12282 MiB total, 9907 MiB free):
    # 10% safety headroom must remain free even when existing apps use VRAM.
    budget = compute_vram_budget(12282 * MiB, 9907 * MiB, cap_ratio=DEFAULT_VRAM_CAP_RATIO)
    expected_cap = math.floor(12282 * MiB * 0.90)
    expected_headroom = 12282 * MiB - expected_cap
    assert budget.cap_bytes == expected_cap
    assert budget.safety_headroom_bytes == expected_headroom
    assert budget.usable_bytes == 9907 * MiB - expected_headroom
    assert budget.usable_bytes < 9907 * MiB
    assert budget.low_vram is False
    assert budget.free_exceeded_total is False


def test_unit_vram_budget_clamps_when_free_exceeds_total_and_handles_exhaustion() -> None:
    over = compute_vram_budget(6 * GiB, 7 * GiB, cap_ratio=0.90)
    assert over.free_exceeded_total is True
    assert over.free_bytes == 6 * GiB
    assert over.used_bytes == 0
    assert over.low_vram is True

    # If free VRAM is below the 10% safety headroom, usable budget must be 0.
    exhausted = compute_vram_budget(12 * GiB, 512 * MiB, cap_ratio=0.90)
    assert exhausted.usable_bytes == 0


@pytest.mark.parametrize("bad_ratio", [0.0, -0.5, 1.01, float("nan"), float("inf"), True])
def test_unit_vram_budget_rejects_invalid_cap_ratios(bad_ratio: float) -> None:
    with pytest.raises(ValueError):
        compute_vram_budget(12 * GiB, 10 * GiB, cap_ratio=bad_ratio)


@pytest.mark.parametrize("bad_bytes", [-1, True, 1.5])
def test_unit_vram_budget_rejects_invalid_byte_counts(bad_bytes) -> None:
    with pytest.raises(ValueError):
        compute_vram_budget(bad_bytes, 1024)


def test_unit_streaming_guard_triggers_for_6gb_gpu_and_16gb_ram() -> None:
    rtx_3060_6g = _gpu(0, "GPU-3060", name="Simulated RTX 3060 6GB", total_mib=6144, free_mib=5500)
    decision_low_vram = evaluate_streaming_guard(rtx_3060_6g, _healthy_ram(total_gib=32, avail_gib=24))
    assert decision_low_vram.low_vram is True
    assert decision_low_vram.low_ram is False
    assert decision_low_vram.streaming_required is True
    assert any("low-VRAM" in r for r in decision_low_vram.reasons)

    rtx_4070_12g = _gpu(0, "GPU-4070", name="Simulated RTX 4070 12GB", total_mib=12282, free_mib=10000)
    decision_low_ram = evaluate_streaming_guard(rtx_4070_12g, _healthy_ram(total_gib=16, avail_gib=10))
    assert decision_low_ram.low_vram is False
    assert decision_low_ram.low_ram is True
    assert decision_low_ram.streaming_required is True
    assert any("low-RAM" in r for r in decision_low_ram.reasons)

    decision_ok = evaluate_streaming_guard(rtx_4070_12g, _healthy_ram(total_gib=32, avail_gib=16))
    assert decision_ok.low_vram is False
    assert decision_ok.low_ram is False
    assert decision_ok.streaming_required is False
    assert decision_ok.reasons == ()

    # Unknown telemetry fails conservative -> streaming required.
    unknown_ram = HostMemorySnapshot(total_bytes=None, available_bytes=None)
    decision_unknown = evaluate_streaming_guard(None, unknown_ram)
    assert decision_unknown.memory_unknown is True
    assert decision_unknown.streaming_required is True
    assert LOW_VRAM_THRESHOLD_BYTES == 6 * GiB
    assert LOW_RAM_THRESHOLD_BYTES == 16 * GiB


# ---------------------------------------------------------------------------
# Unit tests: Topology probing (0-GPU, 1-GPU, 2-GPU, malformed, duplicate UUID)
# ---------------------------------------------------------------------------


def test_unit_topology_handles_missing_nvidia_smi_and_zero_gpus() -> None:
    missing = probe_gpu_topology(which=lambda _: None)
    assert missing.probe_available is False
    assert missing.device_count == 0
    assert missing.mode == "none"

    empty = probe_gpu_topology(
        which=lambda _: "nvidia-smi",
        command_runner=lambda cmd, timeout: _completed(""),
    )
    assert empty.probe_available is True
    assert empty.device_count == 0
    assert empty.mode == "none"
    assert empty.probe_reason is not None


def test_unit_topology_single_gpu_never_fabricates_second_device() -> None:
    csv_out = "0, GPU-aaaa-1111, NVIDIA GeForce RTX 4070, 8.9, 12282, 9907, 2104, 621.47, 50.70\n"
    fake_torch = SimpleNamespace(
        version=SimpleNamespace(cuda="13.0"),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            get_device_properties=lambda idx: SimpleNamespace(uuid="aaaa-1111"),
        ),
    )
    topo = probe_gpu_topology(
        which=lambda _: "nvidia-smi",
        command_runner=lambda cmd, timeout: _completed(csv_out),
        torch_module=fake_torch,
    )
    assert topo.device_count == 1
    assert topo.mode == "single"
    assert topo.devices[0].cuda_ordinal == 0
    assert topo.devices[0].cuda_device == "cuda:0"
    assert topo.devices[0].available_for_dispatch is True


def test_unit_topology_dual_gpu_and_ordinal_remapping_and_duplicate_rejection() -> None:
    csv_out = (
        "0, GPU-aaaa-1111, Sim RTX 4070, 8.9, 12282, 10000, 2282, 621.47, 48\n"
        "1, GPU-bbbb-2222, Sim RTX 3060, 8.6, 6144, 5500, 644, 621.47, 52\n"
    )
    # Reverse order in CUDA runtime to verify UUID matching rather than raw index.
    fake_torch = SimpleNamespace(
        version=SimpleNamespace(cuda="13.0"),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 2,
            get_device_properties=lambda idx: SimpleNamespace(
                uuid=("bbbb-2222", "aaaa-1111")[idx]
            ),
        ),
    )
    topo = probe_gpu_topology(
        which=lambda _: "nvidia-smi",
        command_runner=lambda cmd, timeout: _completed(csv_out),
        torch_module=fake_torch,
    )
    assert topo.device_count == 2
    assert topo.mode == "multi"
    assert topo.devices[0].cuda_ordinal == 1
    assert topo.devices[1].cuda_ordinal == 0

    dup_csv = (
        "0, GPU-dup-0001, Sim A, 8.9, 12282, 10000, 2282, 621.47, 48\n"
        "1, GPU-DUP-0001, Sim B, 8.6, 6144, 5500, 644, 621.47, 52\n"
    )
    dup_topo = probe_gpu_topology(
        which=lambda _: "nvidia-smi",
        command_runner=lambda cmd, timeout: _completed(dup_csv),
    )
    assert dup_topo.device_count == 2
    assert len(dup_topo.dispatchable_devices) == 0
    assert dup_topo.mode == "none"

    # Unmapped UUID must fail closed.
    remapped = map_cuda_ordinals((_gpu(0, "GPU-missing"),), ("GPU-other",))
    assert remapped[0].cuda_ordinal is None
    assert remapped[0].available_for_dispatch is False


# ---------------------------------------------------------------------------
# Unit tests: Temp-drive selection & exact free-space guards (using tmp_path)
# ---------------------------------------------------------------------------


def test_unit_temp_drive_skips_system_and_full_drives_and_reports_exact_bytes() -> None:
    usage_map = {
        "C:\\": _DiskUsage(total=500 * GiB, used=300 * GiB, free=200 * GiB),
        "D:\\": _DiskUsage(total=500 * GiB, used=495 * GiB, free=5 * GiB),
        "E:\\": _DiskUsage(total=500 * GiB, used=499 * GiB, free=1024),
        "F:\\": _DiskUsage(total=500 * GiB, used=100 * GiB, free=400 * GiB),
        "X:\\": _DiskUsage(total=500 * GiB, used=10 * GiB, free=490 * GiB),  # removable/non-fixed
    }
    volumes = ("C:", [("C:", "C:\\", 3), ("D:", "D:\\", 3), ("E:", "E:\\", 3), ("F:", "F:\\", 3), ("X:", "X:\\", 2)])
    selection = select_temp_drive(
        min_free_bytes=10 * GiB,
        volumes_provider=lambda: volumes,
        disk_usage_fn=lambda p: usage_map[str(p)],
    )
    assert selection.selected_drive == "F:"
    assert selection.free_bytes == 400 * GiB
    assert selection.selected_path == "F:\\NirmalTemp"
    by_drive = {c.drive: c for c in selection.candidates}
    assert by_drive["C:"].eligible is False and by_drive["C:"].is_system_drive is True
    assert by_drive["D:"].free_bytes == 5 * GiB and by_drive["D:"].eligible is False
    assert by_drive["E:"].free_bytes == 1024 and by_drive["E:"].eligible is False
    assert by_drive["X:"].is_fixed is False and by_drive["X:"].eligible is False


def test_unit_temp_drive_fails_closed_when_all_volumes_below_floor() -> None:
    usage_map = {
        "C:\\": _DiskUsage(total=500 * GiB, used=400 * GiB, free=100 * GiB),
        "D:\\": _DiskUsage(total=500 * GiB, used=499 * GiB, free=123456),
    }
    volumes = ("C:", [("C:", "C:\\", 3), ("D:", "D:\\", 3)])
    with pytest.raises(InsufficientDiskSpaceError) as exc_info:
        select_temp_drive(
            min_free_bytes=10 * GiB,
            volumes_provider=lambda: volumes,
            disk_usage_fn=lambda p: usage_map[str(p)],
        )
    assert exc_info.value.best_free_bytes == 123456
    assert "123456" in str(exc_info.value)


def test_unit_check_path_free_space_fails_closed_with_exact_bytes(tmp_path) -> None:
    target = tmp_path / "scratch"
    with pytest.raises(InsufficientDiskSpaceError) as exc_info:
        check_path_free_space(
            target,
            min_free_bytes=5000,
            disk_usage_fn=lambda _: _DiskUsage(total=10000, used=8000, free=2000),
        )
    assert exc_info.value.best_free_bytes == 2000
    assert "2000 bytes free" in str(exc_info.value)


def test_unit_preferred_temp_path_does_not_silently_redirect_when_full(tmp_path) -> None:
    preferred = tmp_path / "full-drive"
    with pytest.raises(InsufficientDiskSpaceError) as exc_info:
        select_temp_drive(
            preferred_path=preferred,
            min_free_bytes=100 * GiB,
            disk_usage_fn=lambda _: _DiskUsage(total=10 * GiB, used=9 * GiB, free=1 * GiB),
        )
    assert exc_info.value.best_free_bytes == 1 * GiB


# ---------------------------------------------------------------------------
# Unit tests: Dispatcher (0-GPU, 1-GPU, 2-GPU work-stealing, backpressure, shutdown)
# ---------------------------------------------------------------------------


def test_unit_dispatcher_rejects_zero_gpus() -> None:
    with pytest.raises(NoDispatchableGpuError):
        GpuDispatcher([], lambda d, t, c: t.payload)

    unavail = _gpu(0, "GPU-off", available=False)
    with pytest.raises(NoDispatchableGpuError):
        GpuDispatcher([unavail], lambda d, t, c: t.payload)


def test_unit_dispatcher_single_gpu_spawns_one_worker_and_enforces_vram_cap() -> None:
    g0 = _gpu(0, "GPU-4070", total_mib=12282, free_mib=9907, cuda_ordinal=0)
    dispatcher = GpuDispatcher(
        [g0],
        lambda d, t, c: (d.uuid, t.payload),
        host_memory_provider=lambda: _healthy_ram(),
    )
    assert dispatcher.worker_count == 1
    assert dispatcher.work_stealing_enabled is False

    # Requesting more than 90%-capped usable VRAM must fail closed.
    with pytest.raises(InsufficientVramError):
        dispatcher.submit(GpuTask("too-big", required_vram_bytes=9907 * MiB))

    # Pinning a non-existent 2nd GPU must fail closed.
    with pytest.raises(InvalidDeviceSelectionError):
        dispatcher.submit(GpuTask("bad-pin", pinned_device_uuid="GPU-second"))

    res = dispatcher.run_batch([GpuTask("t1", payload="a"), GpuTask("t2", payload="b")])
    assert res.all_workers_stopped is True
    assert set(res.results) == {"t1", "t2"}
    assert all(r.status == "completed" for r in res.results.values())
    assert len(res.device_stats) == 1
    assert res.device_stats[0].tasks_completed == 2


def test_unit_dispatcher_dual_gpu_heterogeneous_work_stealing_respects_vram_and_pins() -> None:
    g_big = _gpu(0, "GPU-4070", name="Sim 4070", total_mib=12288, free_mib=12000, cuda_ordinal=0)
    g_small = _gpu(1, "GPU-3060", name="Sim 3060", total_mib=6144, free_mib=5900, cuda_ordinal=1)

    g_big_started = threading.Event()
    release_g_big = threading.Event()

    def handler(device: GpuDevice, task: GpuTask, cancel: threading.Event):
        if task.task_id == "big-blocker":
            g_big_started.set()
            release_g_big.wait(timeout=2.0)
        return device.uuid

    dispatcher = GpuDispatcher(
        [g_big, g_small],
        handler,
        host_memory_provider=lambda: _healthy_ram(),
        enable_work_stealing=True,
    )
    assert dispatcher.worker_count == 2
    assert dispatcher.work_stealing_enabled is True

    # Pin blocker + pinned task to big GPU, and add stealable small tasks + one large (8 GiB) task.
    dispatcher.submit(GpuTask("big-blocker", pinned_device_uuid="GPU-4070"))
    dispatcher.submit(GpuTask("pinned-big", pinned_device_uuid="GPU-4070"))
    dispatcher.submit(GpuTask("too-big-for-3060", required_vram_bytes=8 * GiB))
    for i in range(6):
        dispatcher.submit(GpuTask(f"small-{i}", required_vram_bytes=512 * MiB))

    dispatcher.start()
    assert g_big_started.wait(timeout=2.0)
    # Give small GPU time to drain its own queue and steal eligible tasks from big GPU.
    time.sleep(0.15)
    release_g_big.set()
    res = dispatcher.drain(timeout=5.0)

    assert res.all_workers_stopped is True
    assert all(r.status == "completed" for r in res.results.values())
    # Pinned task and 8 GiB task must NEVER run on the 6 GB GPU.
    assert res.results["pinned-big"].device_uuid == "GPU-4070"
    assert res.results["too-big-for-3060"].device_uuid == "GPU-4070"
    # At least one stealable task should have been stolen by GPU-3060.
    stolen_to_small = [
        r for r in res.results.values()
        if r.device_uuid == "GPU-3060" and r.stolen_from_uuid == "GPU-4070"
    ]
    assert len(stolen_to_small) >= 1


def test_unit_dispatcher_backpressure_waits_and_times_out_cleanly() -> None:
    g0 = _gpu(0, "GPU-4070", cuda_ordinal=0)
    calls = {"count": 0}

    def recovering_probe(device: GpuDevice, task: GpuTask) -> PressureAssessment:
        calls["count"] += 1
        under = calls["count"] <= 2
        return PressureAssessment(
            under_pressure=under,
            reasons=("simulated RAM pressure",) if under else (),
            host_memory=None,
            vram_free_bytes=device.vram_free_bytes,
            vram_usable_bytes=None,
        )

    d_wait = GpuDispatcher(
        [g0],
        lambda d, t, c: "ok",
        pressure_probe=recovering_probe,
        backpressure_poll_seconds=0.01,
        backpressure_timeout_seconds=1.0,
    )
    res_wait = d_wait.run_batch([GpuTask("t-bp")])
    assert res_wait.results["t-bp"].status == "completed"
    assert res_wait.results["t-bp"].backpressure_seconds > 0
    assert res_wait.device_stats[0].backpressure_waits == 1

    def always_pressured(device: GpuDevice, task: GpuTask) -> PressureAssessment:
        return PressureAssessment(
            under_pressure=True,
            reasons=("sustained RAM exhaustion",),
            host_memory=None,
            vram_free_bytes=device.vram_free_bytes,
            vram_usable_bytes=None,
        )

    d_timeout = GpuDispatcher(
        [g0],
        lambda d, t, c: "never",
        pressure_probe=always_pressured,
        backpressure_poll_seconds=0.01,
        backpressure_timeout_seconds=0.05,
    )
    res_timeout = d_timeout.run_batch([GpuTask("t-timeout")])
    assert res_timeout.all_workers_stopped is True
    assert res_timeout.results["t-timeout"].status == "pressure_timeout"
    assert "sustained RAM exhaustion" in (res_timeout.results["t-timeout"].error or "")


def test_unit_dispatcher_cancel_and_shutdown_leave_no_zombie_threads() -> None:
    g0 = _gpu(0, "GPU-4070", cuda_ordinal=0)
    entered = threading.Event()

    def cancellable_handler(device: GpuDevice, task: GpuTask, cancel: threading.Event):
        entered.set()
        cancel.wait(timeout=5.0)
        return "exited"

    dispatcher = GpuDispatcher(
        [g0],
        cancellable_handler,
        host_memory_provider=lambda: _healthy_ram(),
    )
    dispatcher.submit(GpuTask("running"))
    dispatcher.submit(GpuTask("queued-1"))
    dispatcher.submit(GpuTask("queued-2"))
    dispatcher.start()
    assert entered.wait(timeout=2.0)

    cancelled_count = dispatcher.cancel()
    res = dispatcher.shutdown(wait=True, timeout=2.0)
    assert cancelled_count == 2
    assert res.cancelled is True
    assert res.all_workers_stopped is True
    assert res.results["queued-1"].status == "cancelled"
    assert res.results["queued-2"].status == "cancelled"
    # Idempotent shutdown.
    res2 = dispatcher.shutdown(wait=True, timeout=1.0)
    assert res2.all_workers_stopped is True


def test_unit_dispatcher_handler_exception_does_not_kill_worker() -> None:
    g0 = _gpu(0, "GPU-4070", cuda_ordinal=0)

    def flaky(device: GpuDevice, task: GpuTask, cancel: threading.Event):
        if task.task_id == "boom":
            raise RuntimeError("simulated kernel failure")
        return "survived"

    res = GpuDispatcher(
        [g0],
        flaky,
        host_memory_provider=lambda: _healthy_ram(),
    ).run_batch([GpuTask("boom"), GpuTask("after")])
    assert res.all_workers_stopped is True
    assert res.results["boom"].status == "failed"
    assert "simulated kernel failure" in (res.results["boom"].error or "")
    assert res.results["after"].status == "completed"
    assert res.results["after"].value == "survived"


def test_unit_assess_resource_pressure_flags_low_free_ram_and_vram() -> None:
    low_ram = _healthy_ram(total_gib=16, avail_gib=1, load_pct=94.0)
    verdict = assess_resource_pressure(
        host_memory=low_ram,
        vram_total_bytes=6 * GiB,
        vram_free_bytes=2 * GiB,
        required_vram_bytes=3 * GiB,
    )
    assert verdict.under_pressure is True
    assert len(verdict.reasons) == 3


# ---------------------------------------------------------------------------
# Regression tests for NIR-011 review findings
# ---------------------------------------------------------------------------


def test_unit_dispatcher_probe_exception_isolates_failure_and_keeps_worker_alive() -> None:
    g0 = _gpu(0, "GPU-4070", cuda_ordinal=0)

    def flaky_probe(device: GpuDevice, task: GpuTask) -> PressureAssessment:
        if task.task_id == "t1":
            raise RuntimeError("nvidia-smi transient crash")
        return PressureAssessment(
            under_pressure=False,
            reasons=(),
            host_memory=_healthy_ram(),
            vram_free_bytes=device.vram_free_bytes,
            vram_usable_bytes=None,
        )

    executed: list[str] = []
    dispatcher = GpuDispatcher(
        [g0],
        lambda d, t, c: (executed.append(t.task_id) or "ok"),
        pressure_probe=flaky_probe,
    )
    res = dispatcher.run_batch([GpuTask("t1"), GpuTask("t2")])
    assert res.all_workers_stopped is True
    assert res.results["t1"].status == "failed"
    assert res.results["t1"].error == "Pressure probe RuntimeError: nvidia-smi transient crash"
    assert res.results["t2"].status == "completed"
    assert res.results["t2"].value == "ok"
    assert executed == ["t2"]
    assert res.device_stats[0].tasks_failed == 1
    assert res.device_stats[0].tasks_completed == 1
    assert res.device_stats[0].tasks_pressure_timeout == 0


def test_unit_dispatcher_vram_free_provider_refreshes_live_vram() -> None:
    g0 = _gpu(0, "GPU-4070", total_mib=12288, free_mib=10000, cuda_ordinal=0)
    readings = iter([2 * GiB, 2 * GiB, 10 * GiB])  # first two too low for 3 GiB task, third recovers
    call_count = 0

    def live_vram(device: GpuDevice) -> int | None:
        nonlocal call_count
        call_count += 1
        return next(readings, 10 * GiB)

    dispatcher = GpuDispatcher(
        [g0],
        lambda d, t, c: "done",
        host_memory_provider=lambda: _healthy_ram(),
        vram_free_provider=live_vram,
        backpressure_poll_seconds=0.02,
        backpressure_timeout_seconds=1.0,
    )
    res = dispatcher.run_batch([GpuTask("live-check", required_vram_bytes=3 * GiB)])
    assert call_count == 3
    assert res.results["live-check"].status == "completed"
    assert res.results["live-check"].backpressure_seconds > 0
    assert res.device_stats[0].backpressure_waits == 1

    # Returning None from vram_free_provider fails conservative for VRAM-requiring tasks.
    d_none = GpuDispatcher(
        [g0],
        lambda d, t, c: "never",
        host_memory_provider=lambda: _healthy_ram(),
        vram_free_provider=lambda device: None,
        backpressure_poll_seconds=0.01,
        backpressure_timeout_seconds=0.03,
    )
    res_none = d_none.run_batch([GpuTask("missing-vram", required_vram_bytes=1 * GiB)])
    assert res_none.results["missing-vram"].status == "pressure_timeout"
    assert "GPU VRAM telemetry unavailable." in (res_none.results["missing-vram"].error or "")
    assert res_none.device_stats[0].tasks_pressure_timeout == 1
    assert res_none.device_stats[0].tasks_failed == 0


def test_unit_dispatcher_assigned_load_transfers_on_steal_and_resets_to_zero() -> None:
    g_big = _gpu(0, "GPU-4070", total_mib=12288, free_mib=12000, cuda_ordinal=0)
    g_small = _gpu(1, "GPU-3060", total_mib=6144, free_mib=5900, cuda_ordinal=1)

    dispatcher = GpuDispatcher(
        [g_big, g_small],
        lambda d, t, c: d.uuid,
        host_memory_provider=lambda: _healthy_ram(),
        enable_work_stealing=True,
    )
    slot_big = dispatcher._slots[0]
    slot_small = dispatcher._slots[1]

    # t1 pins big; t2 goes to small (load 0); t3 goes to big (1/w_big < 1/w_small).
    assert dispatcher.submit(GpuTask("t1", pinned_device_uuid="GPU-4070")) == "GPU-4070"
    assert dispatcher.submit(GpuTask("t2", required_vram_bytes=512 * MiB)) == "GPU-3060"
    assert dispatcher.submit(GpuTask("t3", required_vram_bytes=512 * MiB)) == "GPU-4070"
    assert slot_big.assigned_load == pytest.approx(2.0 / slot_big.weight)
    assert slot_small.assigned_load == pytest.approx(1.0 / slot_small.weight)

    # Complete t2 on slot_small manually, then verify slot_small steals t3 from slot_big.
    with dispatcher._lock:
        own_picked = dispatcher._pop_next_locked(slot_small)
        assert own_picked is not None and own_picked[0].task.task_id == "t2"
        slot_small.assigned_tasks = max(0, slot_small.assigned_tasks - 1)
        picked = dispatcher._pop_next_locked(slot_small)
    assert picked is not None
    item, owner = picked
    assert item.task.task_id == "t3"
    assert owner == "GPU-4070"
    assert slot_big.assigned_tasks == 1
    assert slot_small.assigned_tasks == 1
    assert slot_big.assigned_load == pytest.approx(1.0 / slot_big.weight)
    assert slot_small.assigned_load == pytest.approx(1.0 / slot_small.weight)

    # Put t3 back and verify full execution drains assigned_tasks and assigned_load to exact 0.0.
    with dispatcher._lock:
        slot_small.queue.append(item)
        dispatcher._queued_count += 1
    dispatcher.start()
    res = dispatcher.drain(timeout=5.0)
    assert res.all_workers_stopped is True
    assert slot_big.assigned_tasks == 0
    assert slot_small.assigned_tasks == 0
    assert slot_big.assigned_load == 0.0
    assert slot_small.assigned_load == 0.0


def test_unit_dispatcher_assigned_load_no_ieee754_drift() -> None:
    # 12 GiB * 0.90 / 1 GiB weight is non-power-of-two, so repeated +/- 1/weight floats drift.
    g0 = _gpu(0, "GPU-4070", total_mib=12282, free_mib=9907, cuda_ordinal=0)
    dispatcher = GpuDispatcher(
        [g0],
        lambda d, t, c: "ok",
        host_memory_provider=lambda: _healthy_ram(),
    )
    slot = dispatcher._slots[0]
    for i in range(50):
        dispatcher.submit(GpuTask(f"drift-{i}"))
    assert slot.assigned_tasks == 50
    assert dispatcher.cancel() == 50
    assert slot.assigned_tasks == 0
    assert slot.assigned_load == 0.0


def test_unit_dispatcher_retry_probe_exception_preserves_backpressure_wait() -> None:
    g0 = _gpu(0, "GPU-4070", cuda_ordinal=0)
    calls = {"count": 0}

    def fail_on_retry_probe(device: GpuDevice, task: GpuTask) -> PressureAssessment:
        calls["count"] += 1
        if task.task_id == "retry-boom":
            if calls["count"] == 1:
                return PressureAssessment(
                    under_pressure=True,
                    reasons=("transient RAM spike",),
                    host_memory=None,
                    vram_free_bytes=device.vram_free_bytes,
                    vram_usable_bytes=None,
                )
            raise RuntimeError("retry poll boom")
        raise RuntimeError("first poll boom")

    dispatcher = GpuDispatcher(
        [g0],
        lambda d, t, c: "never",
        pressure_probe=fail_on_retry_probe,
        backpressure_poll_seconds=0.02,
        backpressure_timeout_seconds=1.0,
    )
    res_retry = dispatcher.run_batch([GpuTask("retry-boom")])
    assert res_retry.results["retry-boom"].status == "failed"
    assert res_retry.results["retry-boom"].error == "Pressure probe RuntimeError: retry poll boom"
    assert res_retry.results["retry-boom"].backpressure_seconds > 0.0
    assert res_retry.device_stats[0].backpressure_waits == 1
    assert res_retry.device_stats[0].backpressure_seconds == pytest.approx(
        res_retry.results["retry-boom"].backpressure_seconds
    )

    # First-poll exception (never waited) must leave wait count/time at 0.
    res_first = GpuDispatcher(
        [g0],
        lambda d, t, c: "never",
        pressure_probe=fail_on_retry_probe,
        backpressure_poll_seconds=0.02,
        backpressure_timeout_seconds=1.0,
    ).run_batch([GpuTask("first-boom")])
    assert res_first.results["first-boom"].status == "failed"
    assert res_first.results["first-boom"].backpressure_seconds == 0.0
    assert res_first.device_stats[0].backpressure_waits == 0
    assert res_first.device_stats[0].backpressure_seconds == 0.0


@pytest.mark.parametrize("bad_ram", [-1, True, False, 1.5, "1024"])
def test_unit_dispatcher_rejects_invalid_min_free_ram_bytes(bad_ram) -> None:
    g0 = _gpu(0, "GPU-4070", cuda_ordinal=0)
    with pytest.raises(ValueError, match="min_free_ram_bytes"):
        GpuDispatcher([g0], lambda d, t, c: "ok", min_free_ram_bytes=bad_ram)


@pytest.mark.parametrize("bad_timeout", [-0.1, float("nan"), float("inf"), float("-inf"), True])
def test_unit_dispatcher_rejects_invalid_timeouts(bad_timeout: float) -> None:
    g0 = _gpu(0, "GPU-4070", cuda_ordinal=0)
    dispatcher = GpuDispatcher([g0], lambda d, t, c: "ok", host_memory_provider=lambda: _healthy_ram())

    with pytest.raises(ValueError, match="shutdown_timeout"):
        dispatcher.run_batch([GpuTask("t1")], shutdown_timeout=bad_timeout)
    assert dispatcher._queued_count == 0
    assert dispatcher._started is False

    with pytest.raises(ValueError, match="timeout"):
        dispatcher.drain(timeout=bad_timeout)
    assert dispatcher._closing is False

    with pytest.raises(ValueError, match="timeout"):
        dispatcher.shutdown(timeout=bad_timeout)
    assert dispatcher._stopping is False

    with pytest.raises(ValueError, match="timeout"):
        dispatcher._join_workers(timeout=bad_timeout)


def test_unit_dispatcher_run_batch_starts_under_lock(monkeypatch) -> None:
    g0 = _gpu(0, "GPU-4070", cuda_ordinal=0)
    dispatcher = GpuDispatcher([g0], lambda d, t, c: "ok", host_memory_provider=lambda: _healthy_ram())
    lock_held_during_start: list[bool] = []
    original_start_locked = dispatcher._start_locked

    def spy_start_locked() -> None:
        # Lock is non-reentrant; acquire(blocking=False) returns False iff currently held.
        acquired = dispatcher._lock.acquire(blocking=False)
        if acquired:
            dispatcher._lock.release()
        lock_held_during_start.append(not acquired)
        original_start_locked()

    monkeypatch.setattr(dispatcher, "_start_locked", spy_start_locked)
    res = dispatcher.run_batch([GpuTask("locked-start")])
    assert res.results["locked-start"].status == "completed"
    assert lock_held_during_start == [True]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"backpressure_poll_seconds": 0.0},
        {"backpressure_poll_seconds": -0.1},
        {"backpressure_poll_seconds": float("nan")},
        {"backpressure_poll_seconds": float("inf")},
        {"backpressure_poll_seconds": True},
        {"backpressure_timeout_seconds": -0.1},
        {"backpressure_timeout_seconds": float("nan")},
        {"backpressure_timeout_seconds": float("inf")},
        {"backpressure_timeout_seconds": True},
        {"max_ram_load_percent": -1.0},
        {"max_ram_load_percent": 100.1},
        {"max_ram_load_percent": float("nan")},
        {"max_ram_load_percent": float("inf")},
        {"max_ram_load_percent": True},
    ],
)
def test_unit_dispatcher_rejects_invalid_float_parameters(kwargs: dict) -> None:
    g0 = _gpu(0, "GPU-4070", cuda_ordinal=0)
    with pytest.raises(ValueError):
        GpuDispatcher([g0], lambda d, t, c: "ok", **kwargs)


@pytest.mark.parametrize("bad_pct", [-0.1, 100.1, float("nan"), float("inf"), float("-inf"), True])
def test_unit_resources_reject_invalid_max_ram_load_percent(bad_pct: float) -> None:
    g0 = _gpu(0, "GPU-4070", cuda_ordinal=0)
    with pytest.raises(ValueError):
        evaluate_streaming_guard(g0, _healthy_ram(), max_ram_load_percent=bad_pct)
    with pytest.raises(ValueError):
        assess_resource_pressure(
            host_memory=_healthy_ram(),
            vram_total_bytes=12 * GiB,
            vram_free_bytes=10 * GiB,
            max_ram_load_percent=bad_pct,
        )


def test_unit_assess_resource_pressure_fails_conservative_on_missing_vram() -> None:
    verdict_missing_free = assess_resource_pressure(
        host_memory=_healthy_ram(),
        vram_total_bytes=12 * GiB,
        vram_free_bytes=None,
        required_vram_bytes=1 * GiB,
    )
    assert verdict_missing_free.under_pressure is True
    assert "GPU VRAM telemetry unavailable." in verdict_missing_free.reasons

    verdict_missing_total = assess_resource_pressure(
        host_memory=_healthy_ram(),
        vram_total_bytes=None,
        vram_free_bytes=8 * GiB,
        required_vram_bytes=1 * GiB,
    )
    assert verdict_missing_total.under_pressure is True
    assert "GPU VRAM telemetry unavailable." in verdict_missing_total.reasons

    # Zero required VRAM does not fail on missing VRAM telemetry.
    verdict_zero = assess_resource_pressure(
        host_memory=_healthy_ram(),
        vram_total_bytes=None,
        vram_free_bytes=None,
        required_vram_bytes=0,
    )
    assert verdict_zero.under_pressure is False
    assert verdict_zero.reasons == ()


def test_unit_dispatcher_run_batch_prevalidates_and_guards_unstarted_drain() -> None:
    g0 = _gpu(0, "GPU-4070", total_mib=12288, free_mib=10000, cuda_ordinal=0)
    dispatcher = GpuDispatcher([g0], lambda d, t, c: "ok", host_memory_provider=lambda: _healthy_ram())

    with pytest.raises(InsufficientVramError):
        dispatcher.run_batch([
            GpuTask("valid-first", required_vram_bytes=1 * GiB),
            GpuTask("too-big-second", required_vram_bytes=11 * GiB),
        ])
    # First task must NOT have been left queued or recorded.
    assert dispatcher._queued_count == 0
    assert dispatcher._seen_task_ids == set()

    # Empty drain/shutdown before start succeeds cleanly.
    empty_res = GpuDispatcher([g0], lambda d, t, c: "ok").drain(timeout=0.5)
    assert empty_res.all_workers_stopped is True

    # Non-empty drain or shutdown(cancel_queued=False) before start raises DispatchError.
    dispatcher.submit(GpuTask("orphan-risk"))
    with pytest.raises(DispatchError):
        dispatcher.drain(timeout=0.5)
    with pytest.raises(DispatchError):
        dispatcher.shutdown(cancel_queued=False, timeout=0.5)
    # Explicit cancel shutdown still cleans up safely.
    cancelled_res = dispatcher.shutdown(cancel_queued=True, timeout=0.5)
    assert cancelled_res.results["orphan-risk"].status == "cancelled"


def test_unit_dispatcher_pressure_timeout_uses_dedicated_counter() -> None:
    g0 = _gpu(0, "GPU-4070", cuda_ordinal=0)
    dispatcher = GpuDispatcher(
        [g0],
        lambda d, t, c: "never",
        pressure_probe=lambda d, t: PressureAssessment(
            under_pressure=True,
            reasons=("RAM exhausted",),
            host_memory=None,
            vram_free_bytes=d.vram_free_bytes,
            vram_usable_bytes=None,
        ),
        backpressure_poll_seconds=0.01,
        backpressure_timeout_seconds=0.03,
    )
    res = dispatcher.run_batch([GpuTask("bp-timeout")])
    assert res.results["bp-timeout"].status == "pressure_timeout"
    assert res.device_stats[0].tasks_pressure_timeout == 1
    assert res.device_stats[0].tasks_failed == 0


@pytest.mark.parametrize("bad_val", ["nan", "NaN", "inf", "-inf", "Infinity"])
def test_unit_topology_rejects_non_finite_numeric_fields(bad_val: str) -> None:
    csv_out = f"0, GPU-bad-float, Sim GPU, 8.9, {bad_val}, 8000, 1000, 621.47, {bad_val}\n"
    topo = probe_gpu_topology(
        which=lambda _: "nvidia-smi",
        command_runner=lambda cmd, timeout: _completed(csv_out),
    )
    assert topo.device_count == 1
    dev = topo.devices[0]
    assert dev.vram_total_bytes is None
    assert dev.temperature_c is None
    assert dev.available_for_dispatch is False
    assert topology_mod._optional_int(bad_val) is None
    assert topology_mod._optional_float(bad_val) is None


def test_unit_topology_reports_stdout_on_error_malformed_rows_and_utf8_encoding(monkeypatch) -> None:
    err_topo = probe_gpu_topology(
        which=lambda _: "nvidia-smi",
        command_runner=lambda cmd, timeout: _completed("NVIDIA-SMI has failed", stderr="", returncode=9),
    )
    assert err_topo.probe_available is False
    assert err_topo.probe_reason == "NVIDIA-SMI has failed"

    mixed_csv = (
        "corrupt-row-without-enough-fields\n"
        "not-an-int, GPU-bad, BadIdx, 8.9, 12288, 10000, 2288, 621.47, 45\n"
        "0, GPU-good-1, Sim RTX 4070, 8.9, 12288, 10000, 2288, 621.47, 45\n"
    )
    mixed_topo = probe_gpu_topology(
        which=lambda _: "nvidia-smi",
        command_runner=lambda cmd, timeout: _completed(mixed_csv),
    )
    assert mixed_topo.device_count == 1
    assert mixed_topo.probe_reason is not None
    assert "Dropped 2 malformed" in mixed_topo.probe_reason

    captured: dict = {}

    def fake_run(command, **kwargs):
        captured.update(kwargs)
        return _completed("")

    monkeypatch.setattr(topology_mod.subprocess, "run", fake_run)
    topology_mod._default_run(["nvidia-smi"], 1.0)
    assert captured["encoding"] == "utf-8"
    assert captured["errors"] == "replace"


def test_unit_storage_relative_path_unc_normalization_tiebreak_and_zero_mask(monkeypatch, tmp_path) -> None:
    assert storage_mod._normalize_windows_drive(r"\\server\share\dir") == r"\\SERVER\SHARE"
    assert storage_mod._normalize_windows_drive("d:\\data") == "D:"
    assert storage_mod._normalize_windows_drive("e") == "E:"
    assert storage_mod._normalize_windows_drive(r"\\?\C:\foo") == "C:"
    assert storage_mod._normalize_windows_drive(r"\\?\d:\bar\baz") == "D:"
    assert storage_mod._normalize_windows_drive(r"\\?\UNC\server\share\dir") == r"\\SERVER\SHARE"

    # Existing nested directory/mount-point ancestor must be passed verbatim as probe_target.
    nested_mount = tmp_path / "mount_point"
    nested_mount.mkdir()
    missing_child = nested_mount / "nonexistent" / "scratch"
    seen_targets: list[Path] = []

    def recording_usage(p):
        seen_targets.append(Path(p))
        return _DiskUsage(total=100 * GiB, used=50 * GiB, free=50 * GiB)

    nested_report = check_path_free_space(
        missing_child,
        min_free_bytes=1024,
        disk_usage_fn=recording_usage,
    )
    assert nested_report.eligible is True
    assert seen_targets == [nested_mount.resolve()]

    # Equal free bytes: earliest drive letter (D:) must beat later letter (Z:).
    volumes = ("C:", [("Z:", "Z:\\", 3), ("D:", "D:\\", 3)])
    sel = select_temp_drive(
        min_free_bytes=1 * GiB,
        volumes_provider=lambda: volumes,
        disk_usage_fn=lambda p: _DiskUsage(total=100 * GiB, used=50 * GiB, free=50 * GiB),
    )
    assert sel.selected_drive == "D:"

    if os.name == "nt":
        # Relative path under SystemDrive must resolve and classify is_system_drive=True.
        sys_drive = storage_mod._normalize_windows_drive(os.environ.get("SystemDrive", "C:"))
        monkeypatch.chdir(f"{sys_drive}\\")
        rel_report = check_path_free_space(
            "relative_nirmal_check",
            min_free_bytes=1024,
            disk_usage_fn=lambda p: _DiskUsage(total=100 * GiB, used=50 * GiB, free=50 * GiB),
        )
        assert rel_report.drive == sys_drive
        assert rel_report.is_system_drive is True

        # UNC path check with stubbed disk_usage_fn.
        unc_report = check_path_free_space(
            r"\\server\share\nirmal_temp",
            min_free_bytes=1024,
            disk_usage_fn=lambda p: _DiskUsage(total=100 * GiB, used=50 * GiB, free=50 * GiB),
        )
        assert unc_report.drive == r"\\SERVER\SHARE"
        assert unc_report.is_system_drive is False

        # Extended-length Windows path under SystemDrive must match is_system_drive=True.
        ext_report = check_path_free_space(
            rf"\\?\{sys_drive}\nirmal_ext_check",
            min_free_bytes=1024,
            disk_usage_fn=lambda p: _DiskUsage(total=100 * GiB, used=50 * GiB, free=50 * GiB),
        )
        assert ext_report.drive == sys_drive
        assert ext_report.is_system_drive is True

        # GetLogicalDrives returning 0 raises OSError (wrapped as InsufficientDiskSpaceError).
        class FakeKernel32:
            class _GetLogicalDrives:
                argtypes = None
                restype = None

                def __call__(self):
                    return 0

            def __init__(self):
                self.GetLogicalDrives = self._GetLogicalDrives()
                self.GetDriveTypeW = self._GetLogicalDrives()

        fake_k32 = FakeKernel32()
        monkeypatch.setattr(storage_mod.ctypes, "WinDLL", lambda name, use_last_error=True: fake_k32)
        with pytest.raises(OSError, match="GetLogicalDrives failed"):
            storage_mod._list_windows_volumes()
        assert fake_k32.GetLogicalDrives.restype is ctypes.c_uint32
