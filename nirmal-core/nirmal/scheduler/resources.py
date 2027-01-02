"""Host RAM, GPU VRAM cap, streaming guard, and pressure assessment."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import math
import os
import platform
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .topology import GpuDevice

GiB = 1024 * 1024 * 1024

DEFAULT_VRAM_CAP_RATIO = 0.90
LOW_VRAM_THRESHOLD_BYTES = 6 * GiB  # RTX 3060 6 GB class (<= 6144 MiB)
LOW_RAM_THRESHOLD_BYTES = 16 * GiB
DEFAULT_MIN_FREE_RAM_BYTES = 2 * GiB
DEFAULT_MAX_RAM_LOAD_PERCENT = 92.0
DEFAULT_MIN_FREE_VRAM_BYTES = 256 * 1024 * 1024

VramTier = str
VRAM_TIER_MODEL_LIMITS: dict[str, int] = {
    "TIER_6GB_RTX3060": 1,
    "TIER_8GB": 1,
    "TIER_12GB_RTX4070": 2,
    "TIER_12GB": 2,
    "TIER_16GB": 3,
    "TIER_24GB_PLUS": 4,
}


def classify_vram_tier(total_bytes: int, device_name: str | None = None) -> VramTier:
    """Map physical VRAM capacity to canonical and legacy Nirmal tiers."""
    total = _validate_non_negative_int(total_bytes, "total_bytes")
    name = (device_name or "").casefold()
    if total <= 6 * GiB and "rtx 3060" in name:
        return "TIER_6GB_RTX3060"
    if 10 * GiB <= total <= 13 * GiB and "rtx 4070" in name:
        return "TIER_12GB_RTX4070"
    if total < 8 * GiB:
        return "TIER_8GB"
    if total < 12 * GiB:
        return "TIER_8GB"
    if total < 16 * GiB:
        return "TIER_12GB"
    if total < 24 * GiB:
        return "TIER_16GB"
    return "TIER_24GB_PLUS"


def resident_model_limit(vram_tier: VramTier) -> int:
    """Return the resident model count budget assigned to a VRAM tier."""
    try:
        return VRAM_TIER_MODEL_LIMITS[vram_tier]
    except KeyError as exc:
        raise ValueError(f"unsupported VRAM tier: {vram_tier!r}") from exc


def _validate_non_negative_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _validate_cap_ratio(cap_ratio: float) -> float:
    if (
        isinstance(cap_ratio, bool)
        or not isinstance(cap_ratio, (int, float))
        or not math.isfinite(cap_ratio)
        or not (0.0 < float(cap_ratio) <= 1.0)
    ):
        raise ValueError("cap_ratio must be a finite number in (0.0, 1.0]")
    return float(cap_ratio)


def _validate_max_ram_load_percent(value: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not (0.0 <= float(value) <= 100.0)
    ):
        raise ValueError("max_ram_load_percent must be a finite number in [0.0, 100.0]")
    return float(value)


@dataclass(frozen=True)
class HostMemorySnapshot:
    """Observed host physical RAM snapshot."""

    total_bytes: int | None
    available_bytes: int | None
    load_percent: float | None = None
    total_pagefile_bytes: int | None = None
    available_pagefile_bytes: int | None = None
    source: str = "unavailable"
    error: str | None = None

    @property
    def used_bytes(self) -> int | None:
        if self.total_bytes is None or self.available_bytes is None:
            return None
        return max(0, self.total_bytes - min(self.available_bytes, self.total_bytes))


@dataclass(frozen=True)
class VramBudget:
    """Driver-safe VRAM allocation budget for a single GPU."""

    total_bytes: int
    free_bytes: int
    used_bytes: int
    cap_ratio: float
    cap_bytes: int
    safety_headroom_bytes: int
    reserve_bytes: int
    usable_bytes: int
    low_vram: bool
    free_exceeded_total: bool = False
    vram_tier: VramTier = "TIER_8GB"
    resident_model_limit: int = 1


@dataclass(frozen=True)
class ResourceGuardDecision:
    """Streaming and memory safety decision derived from live host/GPU state."""

    low_vram: bool
    low_ram: bool
    vram_pressure: bool
    ram_pressure: bool
    memory_unknown: bool
    streaming_required: bool
    vram_budget: VramBudget | None
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class PressureAssessment:
    """Backpressure verdict before dispatching work to a GPU."""

    under_pressure: bool
    reasons: tuple[str, ...]
    host_memory: HostMemorySnapshot | None
    vram_free_bytes: int | None
    vram_usable_bytes: int | None


def probe_host_memory() -> HostMemorySnapshot:
    """Probe physical RAM using OS APIs without requiring psutil."""
    if platform.system() == "Windows":
        class MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatusEx()
        status.dwLength = ctypes.sizeof(status)
        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            global_memory_status_ex = kernel32.GlobalMemoryStatusEx
            global_memory_status_ex.argtypes = [ctypes.POINTER(MemoryStatusEx)]
            global_memory_status_ex.restype = ctypes.c_int
            if global_memory_status_ex(ctypes.byref(status)):
                return HostMemorySnapshot(
                    total_bytes=int(status.ullTotalPhys),
                    available_bytes=int(status.ullAvailPhys),
                    load_percent=float(status.dwMemoryLoad),
                    total_pagefile_bytes=int(status.ullTotalPageFile),
                    available_pagefile_bytes=int(status.ullAvailPageFile),
                    source="windows_GlobalMemoryStatusEx",
                )
            err = ctypes.get_last_error()
            return HostMemorySnapshot(
                total_bytes=None,
                available_bytes=None,
                source="windows_GlobalMemoryStatusEx",
                error=f"GlobalMemoryStatusEx returned false (last_error={err}).",
            )
        except (AttributeError, OSError) as exc:
            return HostMemorySnapshot(
                total_bytes=None,
                available_bytes=None,
                source="windows_GlobalMemoryStatusEx",
                error=str(exc),
            )

    try:
        sysconf = getattr(os, "sysconf")
        page_size = int(sysconf("SC_PAGE_SIZE"))
        total_bytes = int(sysconf("SC_PHYS_PAGES")) * page_size
        available_bytes = int(sysconf("SC_AVPHYS_PAGES")) * page_size
        load_percent = (
            ((total_bytes - min(available_bytes, total_bytes)) / total_bytes) * 100.0
            if total_bytes > 0
            else None
        )
        return HostMemorySnapshot(
            total_bytes=total_bytes,
            available_bytes=available_bytes,
            load_percent=load_percent,
            source="posix_sysconf",
        )
    except (AttributeError, OSError, ValueError) as exc:
        return HostMemorySnapshot(
            total_bytes=None,
            available_bytes=None,
            source="posix_sysconf",
            error=str(exc),
        )


def compute_vram_budget(
    total_bytes: int,
    free_bytes: int,
    *,
    cap_ratio: float = DEFAULT_VRAM_CAP_RATIO,
    reserve_bytes: int = 0,
    device_name: str | None = None,
) -> VramBudget:
    """Compute a driver-safe VRAM budget respecting both total cap and live free VRAM.

    Usable VRAM is bounded by both:
    - ``floor(total_bytes * cap_ratio)`` (the hard cap), and
    - ``free_bytes - safety_headroom_bytes - reserve_bytes`` where
      ``safety_headroom_bytes = total_bytes - cap_bytes``.

    Bounding against ``free_bytes - safety_headroom_bytes`` guarantees that
    existing desktop/driver allocations never silently eat into the safety margin.
    """
    total = _validate_non_negative_int(total_bytes, "total_bytes")
    free = _validate_non_negative_int(free_bytes, "free_bytes")
    reserve = _validate_non_negative_int(reserve_bytes, "reserve_bytes")
    ratio = _validate_cap_ratio(cap_ratio)

    free_exceeded_total = free > total
    effective_free = min(free, total)
    used = total - effective_free
    cap_bytes = int(math.floor(total * ratio))
    safety_headroom = total - cap_bytes
    usable = max(0, min(cap_bytes, effective_free - safety_headroom) - reserve)
    tier = classify_vram_tier(total, device_name)

    return VramBudget(
        total_bytes=total,
        free_bytes=effective_free,
        used_bytes=used,
        cap_ratio=ratio,
        cap_bytes=cap_bytes,
        safety_headroom_bytes=safety_headroom,
        reserve_bytes=reserve,
        usable_bytes=usable,
        low_vram=(total <= LOW_VRAM_THRESHOLD_BYTES),
        free_exceeded_total=free_exceeded_total,
        vram_tier=tier,
        resident_model_limit=resident_model_limit(tier),
    )


def evaluate_streaming_guard(
    gpu: GpuDevice | None,
    host_memory: HostMemorySnapshot,
    *,
    cap_ratio: float = DEFAULT_VRAM_CAP_RATIO,
    reserve_bytes: int = 0,
    min_free_ram_bytes: int = DEFAULT_MIN_FREE_RAM_BYTES,
    max_ram_load_percent: float = DEFAULT_MAX_RAM_LOAD_PERCENT,
    min_free_vram_bytes: int = DEFAULT_MIN_FREE_VRAM_BYTES,
) -> ResourceGuardDecision:
    """Decide whether low-VRAM/low-RAM streaming mode is required."""
    min_ram = _validate_non_negative_int(min_free_ram_bytes, "min_free_ram_bytes")
    min_vram = _validate_non_negative_int(min_free_vram_bytes, "min_free_vram_bytes")
    ratio = _validate_cap_ratio(cap_ratio)
    max_load = _validate_max_ram_load_percent(max_ram_load_percent)

    reasons: list[str] = []
    memory_unknown = False
    low_vram = False
    vram_pressure = False
    low_ram = False
    ram_pressure = False
    vram_budget: VramBudget | None = None

    if gpu is None:
        memory_unknown = True
        reasons.append("No GPU telemetry supplied; defaulting to streaming mode.")
    elif gpu.vram_total_bytes is None or gpu.vram_free_bytes is None:
        memory_unknown = True
        reasons.append(f"GPU {gpu.uuid} VRAM metrics unavailable; defaulting to streaming mode.")
    else:
        vram_budget = compute_vram_budget(
            gpu.vram_total_bytes,
            gpu.vram_free_bytes,
            cap_ratio=ratio,
            reserve_bytes=reserve_bytes,
            device_name=getattr(gpu, "name", None),
        )
        if vram_budget.low_vram:
            low_vram = True
            reasons.append(
                f"GPU {gpu.uuid} total VRAM ({vram_budget.total_bytes} bytes) "
                f"is at or below the low-VRAM threshold ({LOW_VRAM_THRESHOLD_BYTES} bytes)."
            )
        if vram_budget.usable_bytes < min_vram:
            vram_pressure = True
            reasons.append(
                f"GPU {gpu.uuid} usable VRAM after {ratio:.0%} cap ({vram_budget.usable_bytes} bytes) "
                f"is below minimum ({min_vram} bytes)."
            )
        if vram_budget.free_exceeded_total:
            reasons.append(
                f"GPU {gpu.uuid} reported free VRAM exceeding total VRAM; clamped to total."
            )

    if host_memory.total_bytes is None or host_memory.available_bytes is None:
        memory_unknown = True
        reasons.append("Host RAM telemetry unavailable; defaulting to streaming mode.")
    else:
        if host_memory.total_bytes <= LOW_RAM_THRESHOLD_BYTES:
            low_ram = True
            reasons.append(
                f"Host total RAM ({host_memory.total_bytes} bytes) "
                f"is at or below the low-RAM threshold ({LOW_RAM_THRESHOLD_BYTES} bytes)."
            )
        if host_memory.available_bytes < min_ram:
            ram_pressure = True
            reasons.append(
                f"Host available RAM ({host_memory.available_bytes} bytes) "
                f"is below minimum ({min_ram} bytes)."
            )
        if (
            host_memory.load_percent is not None
            and math.isfinite(host_memory.load_percent)
            and host_memory.load_percent >= max_load
        ):
            ram_pressure = True
            reasons.append(
                f"Host RAM load ({host_memory.load_percent:.1f}%) "
                f"is at or above ceiling ({max_load:.1f}%)."
            )

    streaming_required = low_vram or low_ram or vram_pressure or ram_pressure or memory_unknown
    return ResourceGuardDecision(
        low_vram=low_vram,
        low_ram=low_ram,
        vram_pressure=vram_pressure,
        ram_pressure=ram_pressure,
        memory_unknown=memory_unknown,
        streaming_required=streaming_required,
        vram_budget=vram_budget,
        reasons=tuple(reasons),
    )


def assess_resource_pressure(
    *,
    host_memory: HostMemorySnapshot | None,
    vram_total_bytes: int | None,
    vram_free_bytes: int | None,
    required_vram_bytes: int = 0,
    cap_ratio: float = DEFAULT_VRAM_CAP_RATIO,
    reserve_bytes: int = 0,
    min_free_ram_bytes: int = DEFAULT_MIN_FREE_RAM_BYTES,
    max_ram_load_percent: float = DEFAULT_MAX_RAM_LOAD_PERCENT,
    device_name: str | None = None,
) -> PressureAssessment:
    """Evaluate live RAM/VRAM pressure right before dispatching a task."""
    required = _validate_non_negative_int(required_vram_bytes, "required_vram_bytes")
    min_ram = _validate_non_negative_int(min_free_ram_bytes, "min_free_ram_bytes")
    ratio = _validate_cap_ratio(cap_ratio)
    max_load = _validate_max_ram_load_percent(max_ram_load_percent)
    reasons: list[str] = []

    if host_memory is None or host_memory.available_bytes is None:
        reasons.append("Host RAM telemetry unavailable.")
    else:
        if host_memory.available_bytes < min_ram:
            reasons.append(
                f"Available host RAM ({host_memory.available_bytes} bytes) "
                f"is below reserve floor ({min_ram} bytes)."
            )
        if (
            host_memory.load_percent is not None
            and math.isfinite(host_memory.load_percent)
            and host_memory.load_percent >= max_load
        ):
            reasons.append(
                f"Host RAM load ({host_memory.load_percent:.1f}%) "
                f"exceeds ceiling ({max_load:.1f}%)."
            )

    usable_bytes: int | None = None
    if vram_total_bytes is not None and vram_free_bytes is not None:
        budget = compute_vram_budget(
            vram_total_bytes,
            vram_free_bytes,
            cap_ratio=ratio,
            reserve_bytes=reserve_bytes,
            device_name=device_name,
        )
        usable_bytes = budget.usable_bytes
        if required > budget.usable_bytes:
            reasons.append(
                f"Required VRAM ({required} bytes) exceeds current driver-safe "
                f"usable VRAM ({budget.usable_bytes} bytes at {ratio:.0%} cap)."
            )
    elif required > 0:
        reasons.append("GPU VRAM telemetry unavailable.")

    return PressureAssessment(
        under_pressure=bool(reasons),
        reasons=tuple(reasons),
        host_memory=host_memory,
        vram_free_bytes=vram_free_bytes,
        vram_usable_bytes=usable_bytes,
    )
