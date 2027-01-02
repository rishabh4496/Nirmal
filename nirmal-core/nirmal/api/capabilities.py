"""Short, observed capability probes kept off the asyncio event loop."""

from __future__ import annotations

import asyncio
import ctypes
from dataclasses import dataclass
import importlib.util
import inspect
import platform
import shutil
import subprocess
import time
from typing import Any

from nirmal.core.gpu_preflight import GpuPreflightStatus, probe_gpu_preflight
from nirmal.core.media_tools import resolve_media_tool
from nirmal.engines.trt_cache import probe_trt_runtime


SUBTITLE_CHECKPOINTS = [
    "faster-whisper-tiny",
    "faster-whisper-base",
    "faster-whisper-small",
    "faster-whisper-medium",
    "faster-whisper-large-v3-turbo",
]

CONVERTER_ENCODERS = {
    "libsvtav1", "av1_nvenc", "hevc_nvenc", "h264_nvenc", "libx265", "libx264",
    "libopenh264", "h264_mf",
}
CONVERTER_AUDIO_ENCODERS = {"libopus", "aac"}
CONVERTER_FILTERS = {"libvmaf", "xpsnr", "deband", "nlmeans_vulkan"}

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
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
            shell=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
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
    executable = resolve_media_tool(name) if name in {"ffmpeg", "ffprobe"} else shutil.which(name)
    if executable is None:
        return {
            "available": False,
            "path": None,
            "version": None,
            "reason": f"{name} was not found on PATH or in managed tool directories.",
        }
    result = _run([executable, "-version"])
    version = result.stdout.splitlines()[0] if result and result.returncode == 0 and result.stdout else None
    return {
        "available": version is not None,
        "path": executable,
        "version": version,
        "reason": None if version is not None else f"{name} was found but its version probe failed.",
    }


def _onnx_cuda_ep() -> dict[str, Any]:
    installed = False
    verified = False
    try:
        runtime = importlib.import_module("onnxruntime")
        installed = True
        providers = runtime.get_available_providers()
        observed = sorted({str(provider) for provider in providers if isinstance(provider, str)})
        verified = True
    except Exception:  # noqa: BLE001 - provider probe is read-only and fail-closed
        observed = []
    available = "CUDAExecutionProvider" in observed
    return {
        "installed": installed,
        "verified": verified,
        "available": available,
        "ready": available,
        "providers": observed,
        "reason_code": None if available else "onnx_cuda_provider_unavailable",
    }


def _specialist_readiness(runtime: Any | None) -> tuple[dict[str, Any], dict[str, Any]]:
    from .registry import SPECIALIST_MODELS, specialist_artifact_candidates, verify_specialist_artifact

    try:
        roots = list(runtime.restoration_roots()) if runtime is not None else []
    except Exception:  # noqa: BLE001 - readiness is fail-closed
        roots = []
    try:
        module = importlib.import_module("nirmal.restore.multi_specialist")
        adapter_ready = callable(getattr(module, "restore_frames_to_sink", None)) or callable(
            getattr(getattr(module, "MultiSpecialistOrchestrator", None), "restore_frames_to_sink", None)
        )
    except Exception:  # noqa: BLE001 - optional adapter import must fail closed
        adapter_ready = False

    artifacts: dict[str, dict[str, Any]] = {}
    for model in SPECIALIST_MODELS:
        installed = any(
            len(model.artifacts) == 1
            and any(candidate.is_file() for candidate in specialist_artifact_candidates(root, model.artifacts[0].relative_path))
            for root in roots
        )
        verified = any(verify_specialist_artifact(model.model_id, root) for root in roots)
        ready = verified and adapter_ready
        artifacts[model.model_id] = {
            "installed": installed,
            "verified": verified,
            "ready": ready,
            "available": ready,
            "reason_code": None if ready else "specialist_weights_unverified" if not verified else "specialist_adapter_unavailable",
        }

    face_models = {name: artifacts[name] for name in ("codeformer-face", "gfpgan-v1.4") if name in artifacts}
    identity_models: dict[str, dict[str, Any]] = {}
    for name in ("yunet-2023mar", "arcface-w600k-r50", "hyperswap-1a-256", "xseg-3"):
        registered_name = name
        if name == "yunet-2023mar" and registered_name not in artifacts:
            registered_name = "yunet-face-router"
        if registered_name in artifacts:
            identity_models[name] = artifacts[registered_name]
    face_enhancement = {
        "installed": any(item["installed"] for item in face_models.values()),
        "verified": any(item["verified"] for item in face_models.values()),
        "ready": any(item["ready"] for item in face_models.values()),
        "available": any(item["ready"] for item in face_models.values()),
        "backends": face_models,
        "reason_code": None if any(item["ready"] for item in face_models.values()) else "face_specialist_not_ready",
    }
    identity_ready = bool(identity_models) and all(item["ready"] for item in identity_models.values())
    face_identity_lock = {
        "installed": bool(identity_models) and all(item["installed"] for item in identity_models.values()),
        "verified": bool(identity_models) and all(item["verified"] for item in identity_models.values()),
        "ready": identity_ready,
        "available": identity_ready,
        "models": identity_models,
        "reason_code": None if identity_ready else "identity_specialists_not_ready",
    }
    return face_enhancement, face_identity_lock


def _trt_cache_ready() -> tuple[bool, bool]:
    """Return whether TensorRT is installed and verified CUDA engines are cached."""
    try:
        runtime = probe_trt_runtime()
    except Exception:  # noqa: BLE001 - optional runtime probe must fail closed
        return False, False
    if not isinstance(runtime, dict):
        return False, False
    installed = runtime.get("tensorrt_installed") is True
    cuda_ready = isinstance(runtime.get("cuda_arch"), str) and bool(runtime["cuda_arch"])
    fast_restorer_ready = runtime.get("prebuilt_sm89_basicvsr_available") is True
    detector_ready = runtime.get("prebuilt_sm89_rfdetr_available") is True
    return installed, installed and cuda_ready and fast_restorer_ready and detector_ready


def _performance_mode_readiness(
    pipeline: dict[str, Any], optional_backends: dict[str, Any],
) -> dict[str, Any]:
    executor_ready = bool(pipeline.get("available"))
    trt_cache_installed, trt_cache_ready = _trt_cache_ready()
    trt_backend = optional_backends.get("tensorrt", {})
    turbo_ready = executor_ready and trt_cache_installed and trt_cache_ready and trt_backend.get("installed") is True
    return {
        "turbo_trt": {
            "ready": turbo_ready,
            "available": turbo_ready,
            "reason_code": None if turbo_ready else "tensorrt_or_verified_cache_unavailable",
        },
        "balanced": {"ready": executor_ready, "available": executor_ready, "reason_code": None if executor_ready else "processing_workers_unavailable"},
        "cinema": {"ready": executor_ready, "available": executor_ready, "reason_code": None if executor_ready else "processing_workers_unavailable"},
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


def probe_capabilities(
    runtime: Any | None = None,
    *,
    executor_bound: bool = True,
    allow_diagnostic_cpu_fallback: bool | None = None,
) -> dict[str, Any]:
    if runtime is None:
        from .model_hub import LocalRuntime

        runtime = LocalRuntime()
    current_system = platform.system()
    ffmpeg = _tool_version("ffmpeg")
    ffprobe = _tool_version("ffprobe")
    gpus, gpu_probe = _gpu_probe()
    ffmpeg_features: dict[str, Any] = {
        "hwaccels": [],
        "video_encoders": [],
        "nvenc_encoders": [],
        "converter_encoders": [],
        "converter_audio_encoders": [],
        "converter_filters": [],
        "converter_ready": False,
        "verified": False,
    }
    if ffmpeg["available"] and ffmpeg["path"]:
        hwaccels = _run([str(ffmpeg["path"]), "-hide_banner", "-hwaccels"])
        encoders = _run([str(ffmpeg["path"]), "-hide_banner", "-encoders"])
        filters = _run([str(ffmpeg["path"]), "-hide_banner", "-filters"])
        if hwaccels and hwaccels.returncode == 0:
            ffmpeg_features["hwaccels"] = [line.strip() for line in hwaccels.stdout.splitlines() if line.strip() and not line.startswith("Hardware acceleration methods:")]
        if encoders and encoders.returncode == 0:
            video_encoders: list[str] = []
            audio_encoders: list[str] = []
            for line in encoders.stdout.splitlines():
                fields = line.split()
                # FFmpeg's encoder listing starts video rows with a V flag. Keep
                # the observed executable names, not guessed availability by GPU.
                if len(fields) >= 2 and len(fields[0]) == 6 and fields[0][0] == "V":
                    video_encoders.append(fields[1])
                elif len(fields) >= 2 and len(fields[0]) == 6 and fields[0][0] == "A":
                    audio_encoders.append(fields[1])
            ffmpeg_features["video_encoders"] = sorted(set(video_encoders))
            ffmpeg_features["nvenc_encoders"] = [
                encoder for encoder in ffmpeg_features["video_encoders"]
                if encoder.endswith("_nvenc")
            ]
            ffmpeg_features["converter_encoders"] = sorted(set(video_encoders) & CONVERTER_ENCODERS)
            ffmpeg_features["converter_audio_encoders"] = sorted(set(audio_encoders) & CONVERTER_AUDIO_ENCODERS)
        if filters and filters.returncode == 0:
            observed_filters = set()
            for line in filters.stdout.splitlines():
                fields = line.split()
                if len(fields) >= 2 and len(fields[0]) == 3:
                    observed_filters.add(fields[1])
            ffmpeg_features["converter_filters"] = sorted(observed_filters & CONVERTER_FILTERS)
        ffmpeg_features["converter_ready"] = bool(
            ffmpeg["available"] and ffprobe["available"] and ffmpeg_features["converter_encoders"]
        )
        ffmpeg_features["verified"] = bool(hwaccels and hwaccels.returncode == 0 and encoders and encoders.returncode == 0)

    optional_backends = {
        name: _optional_backend(
            spec.module,
            supported_systems=spec.supported_systems,
            label=spec.label,
            sdk_managed=spec.sdk_managed,
            system=current_system,
        )
        for name, spec in OPTIONAL_BACKEND_SPECS.items()
    }
    pipeline = _pipeline_readiness(runtime, executor_bound=executor_bound)
    face_enhancement, face_identity_lock = _specialist_readiness(runtime)
    onnx_cuda_ep = _onnx_cuda_ep()
    gpu_preflight: GpuPreflightStatus = probe_gpu_preflight(
        allow_diagnostic_cpu_fallback=allow_diagnostic_cpu_fallback
    )
    return {
        "host": {"platform": platform.platform(), "python": platform.python_version(), "memory": _host_memory()},
        "gpu_probe": gpu_probe,
        "gpu_preflight": gpu_preflight,
        "gpus": gpus,
        "media_tools": {"ffmpeg": ffmpeg, "ffprobe": ffprobe, "ffmpeg_features": ffmpeg_features},
        "nvenc_available": bool(ffmpeg_features["nvenc_encoders"]),
        "subtitle_checkpoints": list(SUBTITLE_CHECKPOINTS),
        "subtitle_checkpoint_availability": _subtitle_checkpoint_availability_or_unknown(runtime),
        "optional_backends": optional_backends,
        "pipeline": pipeline,
        "face_enhancement": face_enhancement,
        "face_identity_lock": face_identity_lock,
        "onnx_cuda_ep": onnx_cuda_ep,
        "performance_modes": _performance_mode_readiness(pipeline, optional_backends),
    }


def _safe_reason(value: Any, default: str) -> str:
    import re

    return value if isinstance(value, str) and re.fullmatch(r"[a-z0-9_.-]{1,80}", value) else default


_DEFAULT_SUBTITLE_CHECKPOINT = "faster-whisper-small"


def _accepts_keyword(function: Any, name: str) -> bool:
    try:
        parameters = inspect.signature(function).parameters
    except (TypeError, ValueError):
        return False
    return name in parameters or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values())


def _subtitle_checkpoint_availability(runtime: Any) -> dict[str, dict[str, Any]]:
    """Probe every supported Faster-Whisper checkpoint; each one fails closed on its own.

    A runtime whose ``subtitle_status`` takes no ``checkpoint`` argument is probed once
    for the default checkpoint only, so no other checkpoint is reported from that result.
    """
    per_checkpoint = _accepts_keyword(runtime.subtitle_status, "checkpoint")
    names = list(SUBTITLE_CHECKPOINTS) if per_checkpoint else [_DEFAULT_SUBTITLE_CHECKPOINT]
    report: dict[str, dict[str, Any]] = {}
    for checkpoint in names:
        try:
            status = runtime.subtitle_status(checkpoint=checkpoint) if per_checkpoint else runtime.subtitle_status()
            available = bool(status.available)
            reason = None if available else _safe_reason(status.reason_code, "subtitle_engine_unavailable")
        except Exception:  # noqa: BLE001 - readiness must not leak engine detail
            available, reason = False, "subtitle_engine_unavailable"
        report[checkpoint] = {"available": available, "reason_code": reason}
    return report


def _subtitle_checkpoint_availability_or_unknown(runtime: Any) -> dict[str, dict[str, Any]]:
    try:
        return _subtitle_checkpoint_availability(runtime)
    except Exception:  # noqa: BLE001 - a broken probe reports every checkpoint unavailable
        return {
            name: {"available": False, "reason_code": "subtitle_engine_unavailable"}
            for name in SUBTITLE_CHECKPOINTS
        }


def _readiness_inputs(runtime: Any) -> dict[str, Any]:
    """Gather live, fail-closed stage readiness facts from a ``LocalRuntime``-like object."""
    facts: dict[str, Any] = {
        "subtitle_ready": False,
        "subtitle_reason": "subtitle_engine_unavailable",
        "upscale_models": [],
        "upscale_reason": "no_verified_selectable_model",
        "restore_ready": False,
        "restore_reason": "restoration_engine_unavailable",
        "ltx_ready": False,
        "v4_ready": False,
        "restoration_models_ready": [],
        "detector_ready": False,
        "detector_reason": "detector_missing",
        "ffmpeg": resolve_media_tool("ffmpeg") is not None,
        "ffprobe": resolve_media_tool("ffprobe") is not None,
        "spandrel": False,
    }
    try:
        facts["spandrel"] = importlib.util.find_spec("spandrel") is not None
    except (ImportError, ValueError, AttributeError, OSError):
        facts["spandrel"] = False
    try:
        availability = _subtitle_checkpoint_availability(runtime)
        ready_checkpoints = [name for name, item in availability.items() if item["available"]]
        facts["subtitle_ready"] = bool(ready_checkpoints)
        facts["subtitle_reason"] = None if ready_checkpoints else next(
            (item["reason_code"] for item in availability.values() if item["reason_code"]),
            "subtitle_engine_unavailable",
        )
    except Exception:  # noqa: BLE001 - readiness is fail-closed
        pass
    try:
        models = list(runtime.verified_upscale_models())
        facts["upscale_models"] = models
        if models:
            facts["upscale_reason"] = None
        elif not facts["spandrel"]:
            facts["upscale_reason"] = "spandrel_runtime_missing"
    except Exception:  # noqa: BLE001
        pass
    try:
        restoration = runtime.restoration_status()
        facts["restore_ready"] = bool(restoration.ready)
        facts["restore_reason"] = None if restoration.ready else _safe_reason(restoration.reason_code, "restoration_engine_unavailable")
        facts["ltx_ready"] = bool(restoration.ltx_ready)
        facts["v4_ready"] = bool(getattr(restoration, "v4_ready", False))
        # A combined restoration stack can be ready through Kiyo v4 even when
        # the separate LTX worker is unavailable. Keep each selectable model's
        # readiness tied to the LTX probe itself.
        ltx_model_ready = bool(
            facts["ltx_ready"]
            and getattr(restoration, "ltx_model_ready", facts["ltx_ready"])
        )
        facts["restoration_models_ready"] = [
            model_id
            for model_id, ready in (("kiyo-v4", facts["v4_ready"]), ("kiyo-ltx-v1.2", ltx_model_ready))
            if ready
        ]
    except Exception:  # noqa: BLE001
        pass
    try:
        from .model_hub import detector_reason_for_root

        reasons = [detector_reason_for_root(root) for root in runtime.restoration_roots()]
        if any(reason is None for reason in reasons):
            facts["detector_ready"], facts["detector_reason"] = True, None
        elif reasons:
            facts["detector_reason"] = _safe_reason(reasons[0], "detector_unverified")
    except Exception:  # noqa: BLE001
        pass
    return facts


def _pipeline_readiness(runtime: Any | None = None, *, executor_bound: bool = True) -> dict[str, Any]:
    """Describe live production v2 readiness on this machine.

    Every component reports whether code exists (``implemented``), whether the
    production v2 executor binds it (``v2_bound``), and whether its runtime and
    verified weights are present right now (``ready``). Stages fail closed
    independently; ``available`` is true only when the executor is bound, the
    muxer runtime exists, and at least one verified video model (upscaler or
    restorer) is genuinely ready.
    """
    if runtime is None:
        from .model_hub import LocalRuntime

        runtime = LocalRuntime()
    facts = _readiness_inputs(runtime)
    muxer_ready = bool(facts["ffmpeg"] and facts["ffprobe"])
    upscale_ready = bool(facts["upscale_models"])
    restore_ready = bool(facts["restore_ready"]) and muxer_ready
    subtitle_ready = bool(facts["subtitle_ready"]) and muxer_ready

    def component(ready: bool, reason_code: str | None, reason: str, *, required: bool = True, bound: bool = True) -> dict[str, Any]:
        return {
            "implemented": True,
            "v2_bound": bool(executor_bound and bound),
            "ready": bool(executor_bound and ready),
            "required": required,
            "reason_code": "ready" if executor_bound and ready else (reason_code or "executor_not_bound"),
            "reason": reason,
        }

    components: dict[str, dict[str, Any]] = {
        "executor": component(
            True,
            None if executor_bound else "executor_not_bound",
            "The production v2 executor binds all nine modes: subtitle_only, restore_only, upscale_only, "
            "restore_only_and_subtitle, upscale_only_and_subtitle, restore_then_upscale, and "
            "restore_then_upscale_and_subtitle, convert_only, and convert_and_subtitle. "
            "Each mode still runs only when its stage runtimes are ready.",
        ),
        "scanner": component(
            bool(facts["detector_ready"]),
            facts["detector_reason"],
            "Stage 1 uses the real RF-DETR scanner and requires a registry-licensed detector artifact in a configured or adopted weights root.",
        ),
        "restore": component(
            restore_ready,
            facts["restore_reason"] if facts["restore_reason"] else ("muxer_runtime_missing" if not muxer_ready else None),
            "Stage 2 restores detected spans through the ready local restoration model(s): "
            + (", ".join(facts["restoration_models_ready"]) if facts["restoration_models_ready"] else "none")
            + ". Kiyo v4 uses the native in-process PyTorch worker; Kiyo LTX v1.2 uses the isolated LTX worker.",
        ),
        "upscale": component(
            upscale_ready,
            facts["upscale_reason"],
            "Upscaling runs verified Spandrel .safetensors models over PyAV decode/encode; the registry must pin artifact size, SHA-256, revision, and licenses.",
        ),
        "subtitles": component(
            subtitle_ready,
            facts["subtitle_reason"] if facts["subtitle_reason"] else ("muxer_runtime_missing" if not muxer_ready else None),
            "Subtitle generation uses the pinned local faster-whisper checkpoint and the verified subtitle muxer.",
            required=False,
        ),
        "verifier": component(
            bool(facts["detector_ready"]),
            facts["detector_reason"],
            "Stage 3 verifies restored spans with the RF-DETR residual detector; verification thresholds remain provisional (thresholds_calibrated=false) and are reported with each result.",
        ),
        "muxer": component(
            muxer_ready,
            None if muxer_ready else "muxer_runtime_missing",
            "Stage 4 verified assembly and final muxing require FFmpeg and ffprobe; audio is stream-copied and verified bit-exact.",
        ),
        "scheduler": component(
            False,
            "scheduler_not_connected_to_v2",
            "v2 video jobs are serialized through the process GPU work gate shared with v1 scans and LoRA training; the multi-GPU scheduler is not used by v2.",
            required=False,
            bound=False,
        ),
        "ltx_worker": component(
            bool(facts["ltx_ready"]),
            facts["restore_reason"] if not facts["ltx_ready"] and not facts["v4_ready"] else ("native_kiyo_v4_ready" if facts["v4_ready"] and not facts["ltx_ready"] else None),
            "The isolated LTX subprocess needs NIRMAL_LTX_WORKER_PYTHON (or an adopted Kukkiri interpreter) and the matching read-only ltx-v1.2 weights.",
            required=not facts["v4_ready"],
        ),
    }
    if upscale_ready:
        components["upscale"]["verified_models"] = list(facts["upscale_models"])

    def mode(*needs: str) -> dict[str, Any]:
        blocking = [name for name in ("executor", "muxer", *needs) if not components[name]["ready"]]
        return {"available": not blocking, "blocking_components": blocking}

    restore_worker_requirement = () if facts["v4_ready"] else ("ltx_worker",)

    def restore_mode(*other_needs: str) -> dict[str, Any]:
        result = mode(*other_needs, *restore_worker_requirement)
        result["restoration_models_ready"] = list(facts["restoration_models_ready"])
        return result

    modes = {
        "subtitle_only": mode("subtitles"),
        "restore_only": restore_mode("scanner", "restore", "verifier"),
        "upscale_only": mode("upscale"),
        "restore_only_and_subtitle": restore_mode("scanner", "restore", "verifier", "subtitles"),
        "upscale_only_and_subtitle": mode("upscale", "subtitles"),
        "restore_then_upscale": restore_mode("scanner", "restore", "verifier", "upscale"),
        "restore_then_upscale_and_subtitle": restore_mode("scanner", "restore", "verifier", "upscale", "subtitles"),
        "convert_only": mode(),
        "convert_and_subtitle": mode("subtitles"),
    }
    available = bool(executor_bound and muxer_ready and (upscale_ready or restore_ready))
    if available:
        reason_code = "v2_video_workers_ready"
        ready_video = [name for name, ready in (("upscale", upscale_ready), ("restore", restore_ready)) if ready]
        reason = (
            "The production v2 executor is bound and verified video stages are ready: "
            + ", ".join(ready_video)
            + ". Modes whose other stages are not ready stay unavailable; see modes."
        )
    else:
        reason_code = "v2_video_workers_unavailable" if executor_bound else "executor_not_bound"
        reason = (
            "No verified video model is ready on this machine: the upscaler registry has no verified, loadable "
            "artifact in a configured root and/or the restoration stack (licensed detector, LTX worker, weights) "
            "is not ready. Subtitle-only jobs can still run when the subtitle engine is ready. See components."
        )
    return {
        "available": available,
        "reason_code": reason_code,
        "reason": reason,
        "components": components,
        "modes": modes,
        "blocking_components": [
            name for name, item in components.items() if item["required"] and not item["ready"]
        ],
    }


class CapabilityCache:
    def __init__(
        self,
        ttl_seconds: float = CACHE_SECONDS,
        *,
        runtime: Any | None = None,
        executor_bound: bool = True,
    ) -> None:
        self._ttl = ttl_seconds
        self._expires_at = 0.0
        self._value: dict[str, Any] | None = None
        self._lock = asyncio.Lock()
        self._runtime = runtime
        self._executor_bound = executor_bound

    def invalidate(self) -> None:
        self._expires_at = 0.0

    async def get(self, huggingface_token_configured: bool) -> dict[str, Any]:
        async with self._lock:
            now = time.monotonic()
            if self._value is None or now >= self._expires_at:
                self._value = await asyncio.to_thread(
                    probe_capabilities,
                    self._runtime,
                    executor_bound=self._executor_bound,
                )
                self._expires_at = time.monotonic() + self._ttl
            result = dict(self._value)
            result["credentials"] = {"huggingface_token_configured": huggingface_token_configured}
            return result
