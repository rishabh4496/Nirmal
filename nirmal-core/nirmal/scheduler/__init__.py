"""Resource-aware single-GPU and multi-GPU scheduling primitives for Nirmal.

This package uses only the Python standard library by default so importing it
has no side effects and does not import PyTorch or initialize CUDA unless a
caller explicitly passes ``probe_torch=True`` or a ``torch_module``.
"""

from .dispatcher import (
    DeviceDispatchStats,
    DispatchError,
    DispatchResult,
    GpuDispatcher,
    GpuTask,
    InsufficientVramError,
    InvalidDeviceSelectionError,
    NoDispatchableGpuError,
    ResourcePressureTimeoutError,
    TaskResult,
)
from .resources import (
    DEFAULT_MIN_FREE_RAM_BYTES,
    DEFAULT_VRAM_CAP_RATIO,
    LOW_RAM_THRESHOLD_BYTES,
    LOW_VRAM_THRESHOLD_BYTES,
    HostMemorySnapshot,
    PressureAssessment,
    ResourceGuardDecision,
    VramBudget,
    assess_resource_pressure,
    compute_vram_budget,
    evaluate_streaming_guard,
    probe_host_memory,
)
from .storage import (
    DEFAULT_MIN_TEMP_FREE_BYTES,
    DriveSpaceReport,
    InsufficientDiskSpaceError,
    TempDriveSelection,
    check_path_free_space,
    select_temp_drive,
)
from .topology import (
    GpuDevice,
    GpuTopology,
    map_cuda_ordinals,
    normalize_gpu_uuid,
    probe_gpu_topology,
)

__all__ = [
    "DEFAULT_MIN_FREE_RAM_BYTES",
    "DEFAULT_MIN_TEMP_FREE_BYTES",
    "DEFAULT_VRAM_CAP_RATIO",
    "DeviceDispatchStats",
    "DispatchError",
    "DispatchResult",
    "DriveSpaceReport",
    "GpuDevice",
    "GpuDispatcher",
    "GpuTask",
    "GpuTopology",
    "HostMemorySnapshot",
    "InsufficientDiskSpaceError",
    "InsufficientVramError",
    "InvalidDeviceSelectionError",
    "LOW_RAM_THRESHOLD_BYTES",
    "LOW_VRAM_THRESHOLD_BYTES",
    "NoDispatchableGpuError",
    "PressureAssessment",
    "ResourceGuardDecision",
    "ResourcePressureTimeoutError",
    "TaskResult",
    "TempDriveSelection",
    "VramBudget",
    "assess_resource_pressure",
    "check_path_free_space",
    "compute_vram_budget",
    "evaluate_streaming_guard",
    "map_cuda_ordinals",
    "normalize_gpu_uuid",
    "probe_gpu_topology",
    "probe_host_memory",
    "select_temp_drive",
]
