"""Short, observed capability probes kept off the asyncio event loop."""

from __future__ import annotations

import asyncio
import ctypes
import importlib.util
import platform
import shutil
import subprocess
import time
from typing import Any

PROBE_TIMEOUT_SECONDS = 1.5
CACHE_SECONDS = 5.0
OPTIONAL_BACKENDS = {
    "torch": "torch",
    "tensorrt": "tensorrt",
    "PyNvVideoCodec": "PyNvVideoCodec",
    "rfdetr": "rfdetr",
    "ltx": "ltx_core",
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


def _optional_backend(module: str) -> dict[str, Any]:
    try:
        installed = importlib.util.find_spec(module) is not None
    except (ImportError, ValueError, AttributeError):
        installed = False
    if installed:
        return {
            "available": False,
            "state": "installed, not verified",
            "reason": "The package is present, but this build does not import or verify optional inference backends.",
        }
    return {"available": False, "state": "unavailable", "reason": "The package is not installed."}


def probe_capabilities() -> dict[str, Any]:
    ffmpeg = _tool_version("ffmpeg")
    ffprobe = _tool_version("ffprobe")
    gpus, gpu_probe = _gpu_probe()
    ffmpeg_features: dict[str, Any] = {"hwaccels": [], "nvenc_encoders": [], "verified": False}
    if ffmpeg["available"] and ffmpeg["path"]:
        hwaccels = _run([str(ffmpeg["path"]), "-hide_banner", "-hwaccels"])
        encoders = _run([str(ffmpeg["path"]), "-hide_banner", "-encoders"])
        if hwaccels and hwaccels.returncode == 0:
            ffmpeg_features["hwaccels"] = [line.strip() for line in hwaccels.stdout.splitlines() if line.strip() and not line.startswith("Hardware acceleration methods:")]
        if encoders and encoders.returncode == 0:
            ffmpeg_features["nvenc_encoders"] = [
                line.split()[1] for line in encoders.stdout.splitlines()
                if len(line.split()) >= 2 and line.split()[1].endswith("_nvenc")
            ]
        ffmpeg_features["verified"] = bool(hwaccels and hwaccels.returncode == 0 and encoders and encoders.returncode == 0)

    return {
        "host": {"platform": platform.platform(), "python": platform.python_version(), "memory": _host_memory()},
        "gpu_probe": gpu_probe,
        "gpus": gpus,
        "media_tools": {"ffmpeg": ffmpeg, "ffprobe": ffprobe, "ffmpeg_features": ffmpeg_features},
        "optional_backends": {name: _optional_backend(module) for name, module in OPTIONAL_BACKENDS.items()},
        "pipeline": {
            "available": False,
            "reason": "No stage worker is implemented in this build; accepted jobs remain queued.",
        },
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
