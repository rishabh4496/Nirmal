"""Short, observed capability probes kept off the asyncio event loop."""

from __future__ import annotations

import asyncio
import ctypes
from dataclasses import dataclass
import importlib.util
import platform
import shutil
import subprocess
import time
from typing import Any

PROBE_TIMEOUT_SECONDS = 1.5
CACHE_SECONDS = 5.0


@dataclass(frozen=True)
class BackendSpec:
    module: str | None
    supported_systems: tuple[str, ...] | None = None
    label: str | None = None
    sdk_managed: bool = False


OPTIONAL_BACKEND_SPECS: dict[str, BackendSpec] = {
    "torch": BackendSpec(module="torch", label="PyTorch"),
    "tensorrt": BackendSpec(
        module="tensorrt",
        supported_systems=("Windows", "Linux"),
        label="TensorRT",
    ),
    "tensorrt_rtx": BackendSpec(
        module="tensorrt_rtx",
        supported_systems=("Windows", "Linux"),
        label="TensorRT-RTX",
    ),
    "PyNvVideoCodec": BackendSpec(
        module="PyNvVideoCodec",
        supported_systems=("Windows", "Linux"),
        label="PyNvVideoCodec",
    ),
    "rfdetr": BackendSpec(module="rfdetr", label="RF-DETR"),
    "ltx": BackendSpec(module="ltx_core", label="LTX"),
    "openvino": BackendSpec(module="openvino", label="OpenVINO"),
    "nncf": BackendSpec(module="nncf", label="NNCF"),
    "optimum": BackendSpec(module="optimum", label="Optimum"),
    "modelopt": BackendSpec(
        module="modelopt",
        supported_systems=("Windows", "Linux"),
        label="NVIDIA Model Optimizer",
    ),
    "rtx_video_sdk": BackendSpec(
        module=None,
        supported_systems=("Windows",),
        label="RTX Video SDK",
        sdk_managed=True,
    ),
}

# Python-probed top-level modules only; SDK-managed backends without a first-party module are excluded.
OPTIONAL_BACKENDS: dict[str, str] = {
    name: spec.module for name, spec in OPTIONAL_BACKEND_SPECS.items() if spec.module is not None
}


def _run(command: list[str], timeout: float = PROBE_TIMEOUT_SECONDS) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            shell=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def _host_memory() -> dict[str, int | None]:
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
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return {"total_bytes": int(status.ullTotalPhys), "available_bytes": int(status.ullAvailPhys)}
        except (AttributeError, OSError):
            pass
    else:
        try:
            import os

            sysconf = getattr(os, "sysconf")  # noqa: B009 — Windows type stubs omit POSIX-only sysconf.
            page_size = sysconf("SC_PAGE_SIZE")
            return {
                "total_bytes": int(sysconf("SC_PHYS_PAGES") * page_size),
                "available_bytes": int(sysconf("SC_AVPHYS_PAGES") * page_size),
            }
        except (AttributeError, OSError, ValueError):
            pass
    return {"total_bytes": None, "available_bytes": None}


def _gpu_probe() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return [], {"available": False, "reason": "nvidia-smi was not found on PATH."}
    # These properties were checked against `nvidia-smi --help-query-gpu`.
    result = _run([
        executable,
        "--query-gpu=uuid,name,compute_cap,memory.total,memory.free",
        "--format=csv,noheader,nounits",
    ])
    if result is None or result.returncode != 0:
        return [], {"available": False, "reason": "The nvidia-smi query failed or timed out."}
    records: list[dict[str, Any]] = []
    for line in result.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 5 or not fields[0] or fields[0].casefold() == "n/a":
            continue
        def number(value: str) -> int | float | None:
            try:
                return float(value) if "." in value else int(value)
            except ValueError:
                return None

        total_mib = number(fields[3])
        free_mib = number(fields[4])
        records.append({
            "capability_id": fields[0],
            "name": fields[1],
            "compute_capability": fields[2] if fields[2].casefold() not in {"n/a", "[n/a]"} else None,
            "vram_total_bytes": int(total_mib * 1024 * 1024) if total_mib is not None else None,
            "vram_free_bytes": int(free_mib * 1024 * 1024) if free_mib is not None else None,
            "decode_encode_paths": {
                "decode": [],
                "encode": [],
                "reason": "No device-specific decode or encode path has been verified.",
            },
        })
    return records, {"available": True, "reason": None}


def _tool_version(name: str) -> dict[str, Any]:
    executable = shutil.which(name)
    if executable is None:
        return {"available": False, "path": None, "version": None, "reason": f"{name} was not found on PATH."}
    result = _run([executable, "-version"])
    version = result.stdout.splitlines()[0] if result and result.returncode == 0 and result.stdout else None
    return {
        "available": version is not None,
        "path": executable,
        "version": version,
        "reason": None if version is not None else f"{name} was found but its version probe failed.",
    }


def _optional_backend(
    module: str | None,
    *,
    supported_systems: tuple[str, ...] | None = None,
    label: str | None = None,
    sdk_managed: bool = False,
    system: str | None = None,
) -> dict[str, Any]:
    """Report read-only optional backend presence without importing or initializing it."""
    current_system = platform.system() if system is None else system
    display_name = label or module or "backend"

    if supported_systems is not None and current_system not in supported_systems:
        host_label = current_system or "unknown"
        targets = ", ".join(supported_systems)
        if sdk_managed and module is None:
            reason = (
                f"{display_name} is SDK-managed with no first-party Python module "
                f"and only targets {targets} (host: {host_label})."
            )
        else:
            reason = f"{display_name} is only supported on {targets} (host: {host_label})."
        return {
            "available": False,
            "state": "unsupported_platform",
            "installed": None,
            "verified": False,
            "module": module,
            "probe_method": "platform_check",
            "platform_supported": False,
            "reason": reason,
        }

    if module is None:
        return {
            "available": False,
            "state": "unprobed",
            "installed": None,
            "verified": False,
            "module": None,
            "probe_method": "sdk_managed" if sdk_managed else "none",
            "platform_supported": True,
            "reason": (
                f"{display_name} is SDK-managed and has no first-party Python module; "
                "it is not probed or verified by this build."
                if sdk_managed
                else f"{display_name} has no configured Python module probe."
            ),
        }

    # Only top-level module names are safe with find_spec; dotted names would import parents.
    if "." in module:
        return {
            "available": False,
            "state": "unprobed",
            "installed": None,
            "verified": False,
            "module": module,
            "probe_method": "none",
            "platform_supported": True,
            "reason": f"{display_name} probe skipped because dotted module lookup may import parent packages.",
        }

    try:
        installed = importlib.util.find_spec(module) is not None
    except (ImportError, ValueError, AttributeError, OSError):
        installed = False

    if installed:
        return {
            "available": False,
            "state": "installed, not verified",
            "installed": True,
            "verified": False,
            "module": module,
            "probe_method": "find_spec",
            "platform_supported": True,
            "reason": (
                f"The {display_name} package ({module}) is present, "
                "but this build does not import or verify optional inference backends."
            ),
        }
    return {
        "available": False,
        "state": "unavailable",
        "installed": False,
        "verified": False,
        "module": module,
        "probe_method": "find_spec",
        "platform_supported": True,
        "reason": f"The {display_name} package ({module}) is not installed.",
    }


def probe_capabilities() -> dict[str, Any]:
    current_system = platform.system()
    ffmpeg = _tool_version("ffmpeg")
    ffprobe = _tool_version("ffprobe")
    gpus, gpu_probe = _gpu_probe()
    ffmpeg_features: dict[str, Any] = {
        "hwaccels": [],
        "video_encoders": [],
        "nvenc_encoders": [],
        "verified": False,
    }
    if ffmpeg["available"] and ffmpeg["path"]:
        hwaccels = _run([str(ffmpeg["path"]), "-hide_banner", "-hwaccels"])
        encoders = _run([str(ffmpeg["path"]), "-hide_banner", "-encoders"])
        if hwaccels and hwaccels.returncode == 0:
            ffmpeg_features["hwaccels"] = [line.strip() for line in hwaccels.stdout.splitlines() if line.strip() and not line.startswith("Hardware acceleration methods:")]
        if encoders and encoders.returncode == 0:
            video_encoders: list[str] = []
            for line in encoders.stdout.splitlines():
                fields = line.split()
                # FFmpeg's encoder listing starts video rows with a V flag. Keep
                # the observed executable names, not guessed availability by GPU.
                if len(fields) >= 2 and len(fields[0]) == 6 and fields[0][0] == "V":
                    video_encoders.append(fields[1])
            ffmpeg_features["video_encoders"] = sorted(set(video_encoders))
            ffmpeg_features["nvenc_encoders"] = [
                encoder for encoder in ffmpeg_features["video_encoders"]
                if encoder.endswith("_nvenc")
            ]
        ffmpeg_features["verified"] = bool(hwaccels and hwaccels.returncode == 0 and encoders and encoders.returncode == 0)

    return {
        "host": {"platform": platform.platform(), "python": platform.python_version(), "memory": _host_memory()},
        "gpu_probe": gpu_probe,
        "gpus": gpus,
        "media_tools": {"ffmpeg": ffmpeg, "ffprobe": ffprobe, "ffmpeg_features": ffmpeg_features},
        "optional_backends": {
            name: _optional_backend(
                spec.module,
                supported_systems=spec.supported_systems,
                label=spec.label,
                sdk_managed=spec.sdk_managed,
                system=current_system,
            )
            for name, spec in OPTIONAL_BACKEND_SPECS.items()
        },
        "pipeline": _pipeline_readiness(),
    }


def _pipeline_readiness() -> dict[str, Any]:
    """Describe which production v2 job operations have complete bindings.

    This is an architectural readiness report, not a claim that locally
    configured optional workers or weights are absent. The status for each
    component separates code that exists from an executable v2 binding.
    """
    components: dict[str, dict[str, Any]] = {
        "executor": {
            "implemented": True,
            "v2_bound": True,
            "ready": True,
            "reason_code": "subtitle_only_executor",
            "reason": (
                "A production v2 executor binds generated subtitle-only jobs to the pinned "
                "local subtitle engine and verified subtitle muxer. It does not implement "
                "restoration, upscale, or combined video jobs."
            ),
        },
        "scanner": {
            "implemented": True,
            "v2_bound": False,
            "ready": False,
            "reason_code": "v1_request_schema_only",
            "reason": (
                "The real scanner runs through ScanJobDispatcher using v1 JobStore requests "
                "(input and settings); no v2 request-to-scan binding exists. The RF-DETR "
                "loader also requires verified local detector artifacts."
            ),
        },
        "restore": {
            "implemented": True,
            "v2_bound": False,
            "ready": False,
            "reason_code": "v1_restore_binding_only",
            "reason": (
                "The restore stage and isolated LTX client are called by the v1 scan dispatcher, "
                "not by a v2 executor. The LTX worker separately requires a configured worker "
                "interpreter and matching read-only weights."
            ),
        },
        "upscale": {
            "implemented": True,
            "v2_bound": False,
            "ready": False,
            "reason_code": "no_verified_selectable_model",
            "reason": (
                "The Spandrel adapter and media path exist, but the current registry has no "
                "verified selectable model. The Real-ESRGAN candidate lacks pinned artifact "
                "identity and its .pth file is refused by the loader."
            ),
        },
        "subtitles": {
            "implemented": True,
            "v2_bound": True,
            "ready": False,
            "reason_code": "subtitle_runtime_and_checkpoint_required",
            "reason": (
                "Standalone subtitle-only jobs use the real v2 executor, but each selected "
                "job still requires the pinned local checkpoint, compatible faster-whisper "
                "runtime, media dependencies, and requested device to pass preflight."
            ),
        },
        "verifier": {
            "implemented": True,
            "v2_bound": False,
            "ready": False,
            "reason_code": "verification_thresholds_uncalibrated",
            "reason": (
                "The verification stage and RF-DETR residual adapter exist, but verification "
                "reports thresholds_calibrated=false and requires a verified detector; it is "
                "not an evidence-backed production acceptance gate."
            ),
        },
        "muxer": {
            "implemented": True,
            "v2_bound": True,
            "ready": False,
            "reason_code": "subtitle_mux_runtime_required",
            "reason": (
                "The v2 subtitle-only path uses the existing stream-copy muxer, which needs "
                "FFmpeg and ffprobe on the host. Verified frame assembly for restoration and "
                "upscale outputs is still not connected to a v2 executor."
            ),
        },
        "scheduler": {
            "implemented": True,
            "v2_bound": False,
            "ready": False,
            "reason_code": "scheduler_not_connected_to_v2",
            "reason": (
                "GPU scheduler and v1 GPU reservation primitives exist, but no v2 stage "
                "handlers are registered with a production executor."
            ),
        },
        "ltx_worker": {
            "implemented": True,
            "v2_bound": False,
            "ready": False,
            "reason_code": "isolated_runtime_and_weights_required",
            "reason": (
                "The isolated LTX subprocess boundary is implemented, but it is opt-in and "
                "requires NIRMAL_LTX_WORKER_PYTHON plus the matching external read-only "
                "weights tree; the v2 API does not bind it."
            ),
        },
    }
    return {
        "available": False,
        "reason_code": "v2_video_workers_unavailable",
        "reason": (
            "Generated subtitle-only jobs have a production v2 executor binding and run only "
            "when their selected local engine passes preflight. Video processing remains "
            "unavailable: Stage 1 detector scans run through the v1 job API, and v2 processing "
            "submissions are rejected for video jobs because restoration and verification do "
            "not have complete verified v2 bindings and the upscaler registry has no verified "
            "selectable model. Combined modes restore_then_upscale and "
            "restore_then_upscale_and_subtitle remain unavailable. See components for the "
            "stage-specific blockers."
        ),
        "components": components,
        "blocking_components": [name for name, component in components.items() if not component["ready"]],
    }


class CapabilityCache:
    def __init__(self, ttl_seconds: float = CACHE_SECONDS) -> None:
        self._ttl = ttl_seconds
        self._expires_at = 0.0
        self._value: dict[str, Any] | None = None
        self._lock = asyncio.Lock()

    async def get(self, huggingface_token_configured: bool) -> dict[str, Any]:
        async with self._lock:
            now = time.monotonic()
            if self._value is None or now >= self._expires_at:
                self._value = await asyncio.to_thread(probe_capabilities)
                self._expires_at = time.monotonic() + self._ttl
            result = dict(self._value)
            result["credentials"] = {"huggingface_token_configured": huggingface_token_configured}
            return result
