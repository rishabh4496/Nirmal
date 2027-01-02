"""NVIDIA GPU preflight and safe acceleration-rung selection.

Probing is deliberately best-effort: optional CUDA packages are imported only
when queried, and a missing GPU runtime never turns into an implicit CPU choice
on a machine that has an NVIDIA GPU.
"""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from dataclasses import dataclass
from importlib.machinery import PathFinder
from pathlib import Path
from typing import Any, Literal, TypedDict

GpuAccelerationRung = Literal[
    "RUNG_1_TENSORRT_RTX",
    "RUNG_2_TORCH_COMPILE_OR_ORT_CUDA",
    "RUNG_3_PYTORCH_CUDA_FP16",
    "RUNG_4_DIAGNOSTIC_CPU",
]
VramTier = Literal[
    "TIER_12GB_RTX4070",
    "TIER_6GB_RTX3060",
    "TIER_8GB",
    "TIER_12GB",
    "TIER_16GB",
    "TIER_24GB_PLUS",
]

RUNG_1: GpuAccelerationRung = "RUNG_1_TENSORRT_RTX"
RUNG_2: GpuAccelerationRung = "RUNG_2_TORCH_COMPILE_OR_ORT_CUDA"
RUNG_3: GpuAccelerationRung = "RUNG_3_PYTORCH_CUDA_FP16"
RUNG_4: GpuAccelerationRung = "RUNG_4_DIAGNOSTIC_CPU"
_DIAGNOSTIC_CPU_ENV = "NIRMAL_ALLOW_DIAGNOSTIC_CPU"
_DLL_DIRECTORY_HANDLES: list[Any] = []
_REGISTERED_DLL_PATHS: set[str] = set()


class GpuPreflightStatus(TypedDict):
    """Runtime-shaped mirror of the frozen pipeline contract."""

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


class GpuRungError(RuntimeError):
    """Raised when a requested rung would silently move CUDA work to CPU."""

    code = "GPU_RUNG_BLOCKED"

    def __init__(self, message: str, *, rung: str = RUNG_4) -> None:
        super().__init__(message)
        self.rung = rung


@dataclass(frozen=True, slots=True)
class _Probe:
    nvidia_gpu_detected: bool = False
    cuda_available: bool = False
    device_name: str | None = None
    driver_version: str | None = None
    vram_total_mb: float | None = None
    vram_free_mb: float | None = None
    compute_capability: tuple[int, int] | None = None
    wddm_mode: str | None = None
    tensorrt_available: bool = False
    trt_rtx_available: bool | None = None
    ort_cuda_available: bool = False
    torch_compile_available: bool = False
    torch_sdpa_available: bool = False
    pynv_codec_available: bool = False
    tensorrt_installed: bool = False
    trt_rtx_installed: bool = False


def diagnostic_cpu_fallback_allowed(value: bool | None = None) -> bool:
    """Resolve explicit preference or the opt-in environment variable."""
    if value is not None:
        return bool(value)
    return os.environ.get(_DIAGNOSTIC_CPU_ENV, "").strip().casefold() in {"1", "true", "yes", "on"}


def _has_custom_cuda_visible_devices() -> bool:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return False
    value = raw.strip()
    if not value:
        return False
    return value.split(",", 1)[0].strip() != "0"


def _run_nvidia_smi(fields: str) -> str | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=2.0,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return next((line.strip() for line in result.stdout.splitlines() if line.strip()), None)


def _available_module(module_name: str) -> bool:
    try:
        # PathFinder avoids coupling this runtime probe to unrelated test seams
        # that patch importlib.util.find_spec for capability catalog entries.
        return PathFinder.find_spec(module_name) is not None
    except (ImportError, ValueError, AttributeError):
        return False


def _probe_trt_rtx_runtime() -> tuple[bool, bool]:
    """Return TensorRT-RTX install presence separately from a usable runtime probe."""
    installed = _available_module("tensorrt_rtx")
    if not installed:
        return False, False
    try:
        runtime = importlib.import_module("tensorrt_rtx")
        logger_type = getattr(runtime, "Logger", None)
        runtime_type = getattr(runtime, "Runtime", None)
        builder_type = getattr(runtime, "Builder", None)
        if callable(runtime_type):
            if callable(logger_type):
                logger = logger_type(getattr(logger_type, "ERROR", 0))
                runtime_type(logger)
            else:
                runtime_type()
        elif callable(builder_type):
            if callable(logger_type):
                logger = logger_type(getattr(logger_type, "ERROR", 0))
                builder_type(logger)
            else:
                builder_type()
        else:
            return True, False
    except Exception:  # noqa: BLE001 - a load/init failure is not runtime capability
        return True, False
    return True, True


def _probe() -> _Probe:
    device_name: str | None = None
    driver_version: str | None = None
    total: float | None = None
    free: float | None = None
    cuda_available = False
    compute_capability: tuple[int, int] | None = None
    torch_compile_available = False
    torch_sdpa_available = False
    try:
        import torch

        cuda = getattr(torch, "cuda", None)
        cuda_available = bool(cuda and cuda.is_available())
        torch_compile_available = callable(getattr(torch, "compile", None))
        functional = getattr(getattr(torch, "nn", None), "functional", None)
        torch_sdpa_available = callable(getattr(functional, "scaled_dot_product_attention", None))
        if cuda_available:
            properties = cuda.get_device_properties(0)
            device_name = str(getattr(properties, "name", "NVIDIA CUDA device"))
            total = float(getattr(properties, "total_memory", 0)) / (1024.0 * 1024.0) or None
            compute_capability = (int(properties.major), int(properties.minor))
            try:
                free_bytes, total_bytes = cuda.mem_get_info(0)
                free = float(free_bytes) / (1024.0 * 1024.0)
                total = float(total_bytes) / (1024.0 * 1024.0)
            except Exception:
                pass
    except Exception:
        pass

    custom_visible_devices = _has_custom_cuda_visible_devices()
    smi = _run_nvidia_smi("name,driver_version,memory.total,memory.free")
    if smi:
        fields = [item.strip() for item in smi.split(",")]
        if len(fields) >= 4:
            driver_version = fields[1] or driver_version
            if not (cuda_available and custom_visible_devices):
                device_name = fields[0] or device_name
                try:
                    total = float(fields[2])
                    free = float(fields[3])
                except ValueError:
                    pass
    wddm_mode = None
    if os.name == "nt":
        mode_row = _run_nvidia_smi("driver_model.current")
        if mode_row:
            mode = mode_row.split(",", 1)[0].strip()
            wddm_mode = mode if mode and mode.upper() not in {"N/A", "[N/A]"} else None

    ort_cuda = False
    try:
        if _available_module("onnxruntime"):
            ort = importlib.import_module("onnxruntime")
            providers = ort.get_available_providers()
            ort_cuda = "CUDAExecutionProvider" in providers
    except Exception:
        pass

    trt_rtx_installed, trt_rtx_available = _probe_trt_rtx_runtime()
    tensorrt_installed = trt_rtx_installed or any(
        _available_module(name)
        for name in ("tensorrt", "torch_tensorrt")
    )
    tensorrt_available = tensorrt_installed or trt_rtx_available
    if not tensorrt_available:
        try:
            if _available_module("onnxruntime"):
                ort = importlib.import_module("onnxruntime")
                tensorrt_available = "TensorrtExecutionProvider" in ort.get_available_providers()
        except Exception:
            pass

    return _Probe(
        nvidia_gpu_detected=bool(device_name) or cuda_available,
        cuda_available=cuda_available,
        device_name=device_name,
        driver_version=driver_version,
        vram_total_mb=total,
        vram_free_mb=free,
        compute_capability=compute_capability,
        wddm_mode=wddm_mode,
        tensorrt_available=tensorrt_available,
        trt_rtx_available=trt_rtx_available,
        tensorrt_installed=tensorrt_installed,
        trt_rtx_installed=trt_rtx_installed,
        ort_cuda_available=ort_cuda,
        torch_compile_available=torch_compile_available,
        torch_sdpa_available=torch_sdpa_available,
        pynv_codec_available=_available_module("PyNvVideoCodec"),
    )


def vram_tier_for(total_mb: float | int | None, device_name: str | None = None) -> VramTier | None:
    if total_mb is None or total_mb <= 0:
        return None
    gib = float(total_mb) / 1024.0
    name = (device_name or "").casefold()
    if "rtx 3060" in name and gib <= 8:
        return "TIER_6GB_RTX3060"
    if "rtx 4070" in name and 10 <= gib <= 14:
        return "TIER_12GB_RTX4070"
    if gib <= 8:
        return "TIER_8GB"
    if gib <= 12:
        return "TIER_12GB"
    if gib <= 16:
        return "TIER_16GB"
    return "TIER_24GB_PLUS"


def probe_gpu_preflight(*, allow_diagnostic_cpu_fallback: bool | None = None) -> GpuPreflightStatus:
    """Return the highest observed, safe rung without initializing inference."""
    probe = _probe()
    allowed = diagnostic_cpu_fallback_allowed(allow_diagnostic_cpu_fallback)
    gpu_present = probe.nvidia_gpu_detected or probe.cuda_available
    trt_rtx_ready = probe.cuda_available and (
        probe.tensorrt_available if probe.trt_rtx_available is None else probe.trt_rtx_available
    )
    ort_ready = probe.cuda_available and probe.ort_cuda_available and probe.torch_sdpa_available
    compile_ready = probe.cuda_available and probe.torch_compile_available

    if trt_rtx_ready:
        rung = RUNG_1
    elif ort_ready or compile_ready:
        rung = RUNG_2
    elif probe.cuda_available:
        rung = RUNG_3
    elif not gpu_present or allowed:
        rung = RUNG_4
    else:
        # Report the required GPU rung and a degraded reason; never represent an
        # unapproved CPU fallback as active on a CUDA-capable host.
        rung = RUNG_3

    degraded_reason: str | None = None
    if gpu_present and not probe.cuda_available:
        degraded_reason = "NVIDIA GPU detected, but PyTorch CUDA is unavailable. CPU fallback remains blocked."
        if allowed:
            degraded_reason = "NVIDIA GPU detected, but PyTorch CUDA is unavailable; diagnostic CPU fallback is enabled."
    elif rung == RUNG_4 and not gpu_present:
        degraded_reason = "No NVIDIA GPU detected; diagnostic CPU mode is active."
    elif rung == RUNG_4:
        degraded_reason = "Diagnostic CPU fallback was explicitly enabled."

    return GpuPreflightStatus(
        active_rung=rung,
        preferred_rung=rung,
        cuda_available=probe.cuda_available,
        diagnostic_cpu_fallback_allowed=allowed,
        diagnostic_cpu_active=rung == RUNG_4,
        device_name=probe.device_name,
        driver_version=probe.driver_version,
        vram_total_mb=probe.vram_total_mb,
        vram_free_mb=probe.vram_free_mb,
        vram_tier=vram_tier_for(probe.vram_total_mb, probe.device_name),
        wddm_mode=probe.wddm_mode,
        trt_rtx_available=trt_rtx_ready,
        ort_cuda_available=ort_ready,
        pynv_codec_available=probe.pynv_codec_available,
        degraded_reason=degraded_reason,
    )


def enforce_gpu_rung_or_raise(
    requested_rung: GpuAccelerationRung | str,
    *,
    cuda_present: bool | None = None,
    allow_diagnostic_cpu_fallback: bool | None = None,
) -> None:
    """Reject Rung 4 on an NVIDIA host unless the explicit opt-in is active."""
    if requested_rung != RUNG_4:
        return
    if cuda_present is None:
        probe = _probe()
        cuda_present = probe.nvidia_gpu_detected or probe.cuda_available
    allowed = diagnostic_cpu_fallback_allowed(allow_diagnostic_cpu_fallback)
    if cuda_present and not allowed:
        raise GpuRungError(
            "Diagnostic CPU fallback is blocked because an NVIDIA GPU is present. "
            "Enable allow_diagnostic_cpu_fallback explicitly to continue.",
            rung=str(requested_rung),
        )


def supported_gpu_precisions(compute_capability: tuple[int, int] | None) -> tuple[str, ...]:
    """Return hardware-safe TRT precision candidates, without claiming calibration."""
    precisions = ["fp16", "bf16"]
    if compute_capability is not None and compute_capability >= (8, 9):
        precisions.append("fp8")
    return tuple(precisions)


def compile_for_static_shapes(model: Any, **kwargs: Any) -> Any:
    """Compile a bucket-padded model with graph capture and static shapes."""
    torch = importlib.import_module("torch")
    if not torch.cuda.is_available():
        raise GpuRungError("torch.compile GPU mode requires an available CUDA device", rung=RUNG_2)
    if "mode" in kwargs or "dynamic" in kwargs:
        raise ValueError("mode and dynamic are fixed for the static GPU ladder")
    return torch.compile(model, mode="reduce-overhead", dynamic=False, **kwargs)


def configure_pytorch_cuda(dtype: Literal["float16", "bfloat16"] = "float16") -> Any:
    """Enable cuDNN benchmarking and return the required CUDA autocast context."""
    torch = importlib.import_module("torch")
    if not torch.cuda.is_available():
        raise GpuRungError("PyTorch CUDA rung requires an available CUDA device", rung=RUNG_3)
    torch.backends.cudnn.benchmark = True
    torch_dtype = torch.float16 if dtype == "float16" else torch.bfloat16
    return torch.amp.autocast("cuda", dtype=torch_dtype)


def move_tensor_to_cuda(tensor: Any) -> Any:
    """Move a tensor to CUDA and use channels-last layout for 4D CNN inputs."""
    torch = importlib.import_module("torch")
    if not torch.cuda.is_available():
        raise GpuRungError("PyTorch CUDA rung requires an available CUDA device", rung=RUNG_3)
    if getattr(tensor, "ndim", None) == 4:
        return tensor.to(device="cuda", memory_format=torch.channels_last)
    return tensor.to(device="cuda")


def _dll_candidates() -> list[Path]:
    candidates: list[Path] = []
    for name in ("CUDA_PATH", "CUDNN_PATH", "TENSORRT_HOME", "TENSORRT_ROOT", "TRT_ROOT", "TRT_PATH"):
        value = os.environ.get(name)
        if value:
            root = Path(value).expanduser()
            candidates.extend((root, root / "bin", root / "lib"))
    for name, value in os.environ.items():
        if name.upper().startswith("CUDA_PATH_") and value:
            root = Path(value).expanduser()
            candidates.extend((root / "bin", root))

    program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    cuda_root = Path(program_files) / "NVIDIA GPU Computing Toolkit" / "CUDA"
    if cuda_root.is_dir():
        candidates.extend(path / "bin" for path in cuda_root.glob("v*") if path.is_dir())
    nvidia_site = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if not nvidia_site.is_dir():
        nvidia_site = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages" / "nvidia"
    if nvidia_site.is_dir():
        candidates.extend(path / "bin" for path in nvidia_site.iterdir() if path.is_dir())
    for base in (Path(sys.prefix) / "Lib" / "site-packages", Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"):
        for package in ("torch", "tensorrt", "tensorrt_rtx", "onnxruntime"):
            candidates.extend((base / package / "lib", base / package / "bin"))

    package_root = Path(__file__).resolve().parents[1]
    for base in (package_root / "runtime", package_root.parent / "runtime", package_root.parent.parent / "runtime", package_root / "bundled" / "runtime"):
        candidates.extend((base / "bin", base))
    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve(strict=False)
        except OSError:
            continue
        key = os.path.normcase(str(resolved))
        if key not in seen and resolved.is_dir():
            seen.add(key)
            unique.append(resolved)
    return unique


def cuda_dll_directories() -> tuple[str, ...]:
    """Return existing CUDA, cuDNN, TensorRT and bundled runtime DLL folders."""
    return tuple(str(path) for path in _dll_candidates())


def register_cuda_dll_directories(paths: list[str | Path] | tuple[str | Path, ...] | None = None) -> tuple[str, ...]:
    """Register discovered DLL search directories on Windows, retaining handles."""
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return ()
    registered: list[str] = []
    for value in paths if paths is not None else _dll_candidates():
        try:
            path = Path(value).expanduser().resolve(strict=True)
            if not path.is_dir():
                continue
            key = os.path.normcase(str(path))
            if key in _REGISTERED_DLL_PATHS:
                continue
            handle = os.add_dll_directory(str(path))
        except (OSError, ValueError):
            continue
        _REGISTERED_DLL_PATHS.add(key)
        _DLL_DIRECTORY_HANDLES.append(handle)
        registered.append(str(path))
    return tuple(registered)


@dataclass(frozen=True, slots=True)
class ShapePadding:
    original_shape: tuple[int, ...]
    padded_shape: tuple[int, ...]
    bucket: int


class StaticShapeBuckets:
    """Square spatial buckets used to avoid per-frame compilation variants."""

    BUCKETS = (256, 512, 768, 1024)

    @classmethod
    def bucket_for(cls, size: int) -> int:
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ValueError("spatial size must be a positive integer")
        for bucket in cls.BUCKETS:
            if size <= bucket:
                return bucket
        raise ValueError(f"spatial size {size} exceeds the largest static bucket ({cls.BUCKETS[-1]})")

    @classmethod
    def padded_shape(cls, shape: tuple[int, ...], spatial_dims: tuple[int, int] = (-2, -1)) -> ShapePadding:
        if len(shape) < 2:
            raise ValueError("shape must include height and width dimensions")
        h_dim, w_dim = (index if index >= 0 else len(shape) + index for index in spatial_dims)
        if h_dim == w_dim or min(h_dim, w_dim) < 0 or max(h_dim, w_dim) >= len(shape):
            raise ValueError("spatial_dims must identify two distinct shape dimensions")
        height, width = int(shape[h_dim]), int(shape[w_dim])
        bucket = cls.bucket_for(max(height, width))
        padded = list(shape)
        padded[h_dim] = bucket
        padded[w_dim] = bucket
        return ShapePadding(tuple(int(item) for item in shape), tuple(padded), bucket)

    @classmethod
    def pad(cls, tensor: Any, *, value: float = 0.0) -> tuple[Any, ShapePadding]:
        """Pad the last two dimensions to their smallest shared static bucket."""
        shape = tuple(int(item) for item in tensor.shape)
        padding = cls.padded_shape(shape)
        height, width = shape[-2:]
        right, bottom = padding.bucket - width, padding.bucket - height
        if right == 0 and bottom == 0:
            return tensor, padding
        functional = importlib.import_module("torch.nn.functional")
        return functional.pad(tensor, (0, right, 0, bottom), value=value), padding

    @classmethod
    def unpad(cls, tensor: Any, padding: ShapePadding | tuple[int, ...]) -> Any:
        """Crop a padded tensor back to its original shape."""
        original_shape = padding.original_shape if isinstance(padding, ShapePadding) else tuple(padding)
        if len(original_shape) != len(tensor.shape):
            raise ValueError("original shape rank does not match tensor rank")
        return tensor[tuple(slice(0, int(size)) for size in original_shape)]


def _cuda_oom_type() -> type[BaseException] | None:
    try:
        torch = importlib.import_module("torch")
        error_type = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
        return error_type if isinstance(error_type, type) else None
    except Exception:
        return None


def run_with_oom_tile_stepdown(fn: Any, initial_tile: int = 1024) -> Any:
    """Retry only CUDA OOMs at smaller GPU tiles; never reroute work to CPU."""
    if isinstance(initial_tile, bool) or not isinstance(initial_tile, int):
        raise ValueError("initial_tile must be an integer static bucket")
    if initial_tile < StaticShapeBuckets.BUCKETS[0]:
        raise ValueError(f"initial_tile must be at least {StaticShapeBuckets.BUCKETS[0]}")
    first = max(tile for tile in StaticShapeBuckets.BUCKETS if tile <= initial_tile)
    tiles = tuple(tile for tile in reversed(StaticShapeBuckets.BUCKETS) if tile <= first)
    oom_type = _cuda_oom_type()
    last_error: BaseException | None = None
    for tile in tiles:
        try:
            return fn(tile)
        except Exception as exc:
            if oom_type is None or not isinstance(exc, oom_type):
                raise
            last_error = exc
            torch = importlib.import_module("torch")
            torch.cuda.empty_cache()
    if last_error is not None:
        raise last_error
    raise RuntimeError("no GPU tile bucket was attempted")
