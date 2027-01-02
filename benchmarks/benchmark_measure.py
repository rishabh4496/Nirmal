"""Measurement helpers for Nirmal benchmark runs (pure standard library).

This module captures real host hardware, runtime versions, artifact hashes,
process wall time, best-effort peak memory, and disk footprint. It never runs
inference itself and always records unavailable measurements explicitly instead
of substituting estimates.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

PROBE_PACKAGES = (
    "nirmal-core",
    "torch",
    "torchvision",
    "rfdetr",
    "safetensors",
    "av",
    "numpy",
    "pydantic",
    "spandrel",
)

NVIDIA_SMI_GPU_QUERY = (
    "nvidia-smi",
    "--query-gpu=index,name,driver_version,memory.total,memory.used,compute_cap",
    "--format=csv,noheader,nounits",
)
NVIDIA_SMI_APPS_QUERY = (
    "nvidia-smi",
    "--query-compute-apps=pid,used_memory",
    "--format=csv,noheader,nounits",
)
NVIDIA_SMI_GPU_METHOD = " ".join(NVIDIA_SMI_GPU_QUERY)
NVIDIA_SMI_APPS_METHOD = " ".join(NVIDIA_SMI_APPS_QUERY)

MIB = 1024 * 1024


class BenchmarkMeasurementError(RuntimeError):
    """Raised when a measurement cannot be captured honestly."""


_SENSITIVE_COMMAND_FLAGS = frozenset(
    {"--token", "--session-token", "--api-key", "--secret", "--password", "--key"}
)


def redact_command_args(command: Sequence[str]) -> list[str]:
    """Return a display-safe command vector with secret flag values removed."""
    redacted: list[str] = []
    redact_next = False
    for raw_part in command:
        part = str(raw_part)
        folded = part.casefold()
        if redact_next:
            redacted.append("<redacted>")
            redact_next = False
            continue
        flag, separator, _value = part.partition("=")
        if separator and flag.casefold() in _SENSITIVE_COMMAND_FLAGS:
            redacted.append(f"{flag}=<redacted>")
            continue
        if separator and folded.startswith("--key="):
            redacted.append(f"{part[:part.index('=')]}=<redacted>")
            continue
        redacted.append(part)
        if folded in _SENSITIVE_COMMAND_FLAGS:
            redact_next = True
    return redacted


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _first_line(text: str, *, maximum: int = 240) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped[:maximum]
    return ""


def sha256_file(path: str | Path, *, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    if chunk_bytes < 1:
        raise ValueError("chunk_bytes must be positive")
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def file_identity(path: str | Path, *, role: str) -> dict[str, Any]:
    resolved = Path(path).expanduser().resolve(strict=True)
    if not resolved.is_file():
        raise BenchmarkMeasurementError(f"artifact is not a regular file: {resolved}")
    before = resolved.stat()
    digest = sha256_file(resolved)
    after = resolved.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise BenchmarkMeasurementError(f"artifact changed while its SHA-256 was being computed: {resolved}")
    return {
        "role": role,
        "path": str(resolved),
        "size_bytes": after.st_size,
        "sha256": digest,
    }


def file_stat_signature(path: str | Path) -> tuple[int, int]:
    resolved = Path(path).expanduser().resolve(strict=True)
    stat = resolved.stat()
    return (stat.st_size, stat.st_mtime_ns)


def package_versions(packages: Sequence[str] = PROBE_PACKAGES) -> dict[str, str]:
    versions: dict[str, str] = {}
    for distribution in packages:
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def _parse_version_output(text: str) -> str | None:
    line = _first_line(text)
    return line or None


def probe_tool_versions() -> dict[str, str]:
    tools: dict[str, str] = {}
    for name, args in (
        ("ffmpeg", ["-version"]),
        ("ffprobe", ["-version"]),
    ):
        executable = shutil.which(name)
        if executable is None:
            continue
        try:
            completed = subprocess.run(
                [executable, *args],
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
                shell=False,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        version = _parse_version_output(completed.stdout or completed.stderr)
        if version:
            tools[name] = version
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is not None:
        try:
            completed = subprocess.run(
                [nvidia_smi, "--query-gpu=driver_version", "--format=csv,noheader"],
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
                shell=False,
            )
        except (OSError, subprocess.SubprocessError):
            completed = None
        if completed is not None and completed.returncode == 0:
            version = _parse_version_output(completed.stdout)
            if version:
                tools["nvidia-smi-driver"] = version
    return tools


def parse_nvidia_smi_gpus(text: str) -> list[dict[str, Any]]:
    """Parse ``nvidia-smi --query-gpu=... --format=csv,noheader,nounits`` output."""

    gpus: list[dict[str, Any]] = []
    seen_indexes: set[int] = set()
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 6:
            raise ValueError(
                f"nvidia-smi GPU line {line_number} must have 6 comma-separated fields"
            )
        index_text, name, driver, total_mib_text, _used_mib_text, compute_cap = fields
        try:
            index = int(index_text)
        except ValueError as exc:
            raise ValueError(f"nvidia-smi GPU line {line_number} has invalid index") from exc
        if index < 0:
            raise ValueError(f"nvidia-smi GPU line {line_number} has negative index")
        if index in seen_indexes:
            raise ValueError(f"nvidia-smi GPU line {line_number} repeats GPU index {index}")
        seen_indexes.add(index)
        if not name:
            raise ValueError(f"nvidia-smi GPU line {line_number} has an empty name")
        try:
            total_mib = int(total_mib_text)
        except ValueError as exc:
            raise ValueError(f"nvidia-smi GPU line {line_number} has invalid memory.total") from exc
        if total_mib <= 0:
            raise ValueError(f"nvidia-smi GPU line {line_number} has non-positive memory.total")
        gpus.append({
            "index": index,
            "name": name,
            "driver_version": None if driver in {"", "[N/A]", "N/A"} else driver,
            "total_vram_bytes": total_mib * MIB,
            "compute_capability": None if compute_cap in {"", "[N/A]", "N/A"} else compute_cap,
        })
    return gpus


def parse_nvidia_smi_compute_apps(text: str) -> dict[int, int | None]:
    """Parse per-process ``used_memory`` rows; ``None`` means nvidia-smi reported N/A."""

    apps: dict[int, int | None] = {}
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if "no running processes" in line.casefold():
            continue
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 2:
            raise ValueError(
                f"nvidia-smi compute-apps line {line_number} must have 2 comma-separated fields"
            )
        try:
            pid = int(fields[0])
        except ValueError as exc:
            raise ValueError(f"nvidia-smi compute-apps line {line_number} has invalid pid") from exc
        if pid <= 0:
            raise ValueError(f"nvidia-smi compute-apps line {line_number} has non-positive pid")
        memory_text = fields[1]
        if memory_text in {"", "[N/A]", "N/A", "[Not Supported]", "Not Supported"}:
            value: int | None = None
        else:
            try:
                memory_mib = int(memory_text)
            except ValueError as exc:
                raise ValueError(
                    f"nvidia-smi compute-apps line {line_number} has invalid used_memory"
                ) from exc
            if memory_mib < 0:
                raise ValueError(
                    f"nvidia-smi compute-apps line {line_number} has negative used_memory"
                )
            value = memory_mib * MIB
        previous = apps.get(pid)
        if previous is None:
            apps[pid] = value
        elif value is not None:
            apps[pid] = max(previous, value)
    return apps


def _windows_total_ram() -> dict[str, Any]:
    class _MemoryStatusEx(ctypes.Structure):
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

    try:
        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return {
                "value": None,
                "method": "windows.GlobalMemoryStatusEx",
                "reason": "GlobalMemoryStatusEx returned failure",
            }
        return {
            "value": int(status.ullTotalPhys),
            "method": "windows.GlobalMemoryStatusEx",
            "reason": None,
        }
    except Exception as exc:  # pragma: no cover - platform-specific failure path
        return {
            "value": None,
            "method": None,
            "reason": f"windows.GlobalMemoryStatusEx failed: {type(exc).__name__}",
        }


def _linux_total_ram() -> dict[str, Any]:
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    value = int(parts[1]) * 1024
                    return {"value": value, "method": "linux /proc/meminfo MemTotal", "reason": None}
    except (OSError, ValueError, IndexError):
        pass
    return {
        "value": None,
        "method": "linux /proc/meminfo MemTotal",
        "reason": "MemTotal was not readable from /proc/meminfo",
    }


def _cpu_model() -> str:
    if os.name == "nt":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                text = str(value).strip()
                if text:
                    return text
        except OSError:
            pass
    text = platform.processor().strip()
    if text:
        return text
    return platform.machine().strip() or "unknown"


def capture_hardware() -> dict[str, Any]:
    """Capture host hardware and GPU identity via read-only probes."""

    if os.name == "nt":
        ram_total = _windows_total_ram()
    elif sys.platform.startswith("linux"):
        ram_total = _linux_total_ram()
    else:
        ram_total = {
            "value": None,
            "method": None,
            "reason": "total RAM probe is unsupported on this platform",
        }

    gpus: list[dict[str, Any]] = []
    gpu_probe: dict[str, Any]
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        gpu_probe = {
            "available": False,
            "method": NVIDIA_SMI_GPU_METHOD,
            "reason": "nvidia-smi was not found on PATH",
        }
    else:
        try:
            completed = subprocess.run(
                [nvidia_smi, *NVIDIA_SMI_GPU_QUERY[1:]],
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
                shell=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            gpu_probe = {
                "available": False,
                "method": NVIDIA_SMI_GPU_METHOD,
                "reason": f"nvidia-smi probe failed: {type(exc).__name__}",
            }
        else:
            if completed.returncode != 0:
                detail = _first_line(completed.stderr) or f"exit code {completed.returncode}"
                gpu_probe = {
                    "available": False,
                    "method": NVIDIA_SMI_GPU_METHOD,
                    "reason": f"nvidia-smi failed: {detail}",
                }
            elif not completed.stdout.strip():
                gpu_probe = {
                    "available": False,
                    "method": NVIDIA_SMI_GPU_METHOD,
                    "reason": "nvidia-smi returned no GPU rows",
                }
            else:
                try:
                    gpus = parse_nvidia_smi_gpus(completed.stdout)
                except ValueError as exc:
                    gpu_probe = {
                        "available": False,
                        "method": NVIDIA_SMI_GPU_METHOD,
                        "reason": f"nvidia-smi output could not be parsed: {exc}",
                    }
                else:
                    if gpus:
                        gpu_probe = {"available": True, "method": NVIDIA_SMI_GPU_METHOD, "reason": None}
                    else:
                        gpu_probe = {
                            "available": False,
                            "method": NVIDIA_SMI_GPU_METHOD,
                            "reason": "nvidia-smi returned no GPU rows",
                        }

    return {
        "platform": platform.platform(),
        "os": f"{platform.system()} {platform.release()}".strip(),
        "cpu_model": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "ram_total": ram_total,
        "gpus": gpus,
        "gpu_probe": gpu_probe,
    }


_RUNTIME_PROBE_SCRIPT = r"""
import importlib.metadata, json, platform, sys
names = %r
packages = {}
for name in names:
    try:
        packages[name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        pass
print(json.dumps({
    "python": platform.python_version(),
    "implementation": platform.python_implementation(),
    "executable": sys.executable,
    "packages": packages,
}))
""" % (PROBE_PACKAGES,)


def probe_runtime_executable(executable: str | Path) -> dict[str, Any]:
    resolved = Path(executable).expanduser().resolve(strict=True)
    if not resolved.is_file():
        raise BenchmarkMeasurementError(f"runtime executable is not a file: {resolved}")
    try:
        completed = subprocess.run(
            [str(resolved), "-c", _RUNTIME_PROBE_SCRIPT],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
            shell=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise BenchmarkMeasurementError(
            f"runtime probe for {resolved} failed: {type(exc).__name__}: {exc}"
        ) from exc
    if completed.returncode != 0:
        detail = _first_line(completed.stderr) or f"exit code {completed.returncode}"
        raise BenchmarkMeasurementError(f"runtime probe for {resolved} failed: {detail}")
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise BenchmarkMeasurementError("runtime probe returned invalid JSON") from exc
    if not isinstance(payload, dict):
        raise BenchmarkMeasurementError("runtime probe returned a non-object payload")
    python = payload.get("python")
    implementation = payload.get("implementation")
    executable_value = payload.get("executable")
    packages = payload.get("packages")
    if not isinstance(python, str) or not python.strip():
        raise BenchmarkMeasurementError("runtime probe did not report a Python version")
    if implementation is not None and not isinstance(implementation, str):
        raise BenchmarkMeasurementError("runtime probe reported an invalid implementation")
    if executable_value is not None and not isinstance(executable_value, str):
        raise BenchmarkMeasurementError("runtime probe reported an invalid executable")
    if not isinstance(packages, dict) or any(
        not isinstance(key, str) or not isinstance(value, str) for key, value in packages.items()
    ):
        raise BenchmarkMeasurementError("runtime probe reported invalid package versions")
    return {
        "source": "runtime_exe_probe",
        "python": python,
        "implementation": implementation,
        "executable": executable_value,
        "packages": dict(packages),
        "tools": probe_tool_versions(),
    }


def probe_wrapper_runtime() -> dict[str, Any]:
    return {
        "source": "wrapper_environment",
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "executable": str(Path(sys.executable).resolve()),
        "packages": package_versions(),
        "tools": probe_tool_versions(),
    }


def resolve_runtime(
    reported_software: Mapping[str, Any],
    *,
    runtime_executable: str | Path | None = None,
    tools: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Choose the benchmark runtime identity without filling gaps by guesswork."""

    python = reported_software.get("python")
    implementation = reported_software.get("implementation")
    packages = reported_software.get("packages") or {}
    if isinstance(python, str) and python.strip():
        return {
            "source": "stage_payload",
            "python": python,
            "implementation": implementation if isinstance(implementation, str) and implementation.strip() else None,
            "executable": None,
            "packages": {str(k): str(v) for k, v in packages.items()},
            "tools": dict(tools or probe_tool_versions()),
        }
    if packages:
        raise BenchmarkMeasurementError(
            "stage payload reported package versions without a Python version"
        )
    if runtime_executable is not None:
        runtime = probe_runtime_executable(runtime_executable)
        if tools is not None:
            runtime["tools"] = dict(tools)
        return runtime
    runtime = probe_wrapper_runtime()
    if tools is not None:
        runtime["tools"] = dict(tools)
    return runtime


def _probe_vram_support() -> dict[str, Any]:
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return {
            "supported": False,
            "method": NVIDIA_SMI_APPS_METHOD,
            "reason": "nvidia-smi was not found on PATH; per-process VRAM was not sampled",
        }
    try:
        completed = subprocess.run(
            [nvidia_smi, *NVIDIA_SMI_APPS_QUERY[1:]],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
            shell=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "supported": False,
            "method": NVIDIA_SMI_APPS_METHOD,
            "reason": f"nvidia-smi compute-apps probe failed: {type(exc).__name__}",
        }
    if completed.returncode != 0 and not completed.stdout.strip():
        detail = _first_line(completed.stderr) or f"exit code {completed.returncode}"
        if "[N/A]" in (completed.stdout + completed.stderr) or "not supported" in (
            completed.stdout + completed.stderr
        ).casefold():
            detail = "per-process used_memory is reported as [N/A] on this host"
        return {
            "supported": False,
            "method": NVIDIA_SMI_APPS_METHOD,
            "reason": f"nvidia-smi compute-apps query is unavailable ({detail}); per-process VRAM was not sampled",
        }
    try:
        apps = parse_nvidia_smi_compute_apps(completed.stdout)
    except ValueError as exc:
        return {
            "supported": False,
            "method": NVIDIA_SMI_APPS_METHOD,
            "reason": f"nvidia-smi compute-apps output could not be parsed ({exc}); per-process VRAM was not sampled",
        }
    if apps and all(value is None for value in apps.values()):
        return {
            "supported": False,
            "method": NVIDIA_SMI_APPS_METHOD,
            "reason": "nvidia-smi reports per-process used_memory as [N/A] on this host; per-process VRAM was not sampled",
        }
    return {"supported": True, "method": NVIDIA_SMI_APPS_METHOD, "reason": None}


class _WindowsProcessMemory:
    def __init__(self, pid: int) -> None:
        self._handle = None
        self._psapi = None
        self._error: str | None = None
        try:
            class _ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            self._counters_type = _ProcessMemoryCounters
            kernel32 = ctypes.windll.kernel32
            process_query_information = 0x0400
            process_vm_read = 0x0010
            handle = kernel32.OpenProcess(process_query_information | process_vm_read, False, pid)
            if not handle:
                handle = kernel32.OpenProcess(0x1000 | process_vm_read, False, pid)
            if not handle:
                self._error = f"OpenProcess failed for pid {pid}"
                return
            self._handle = handle
            psapi = ctypes.windll.psapi
            psapi.GetProcessMemoryInfo.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_ProcessMemoryCounters),
                ctypes.c_ulong,
            ]
            psapi.GetProcessMemoryInfo.restype = ctypes.c_int
            self._psapi = psapi
        except Exception as exc:  # pragma: no cover - Windows API failure
            self._error = f"GetProcessMemoryInfo setup failed: {type(exc).__name__}"

    def sample(self) -> tuple[int | None, int | None]:
        if self._handle is None or self._psapi is None:
            return (None, None)
        counters = self._counters_type()
        counters.cb = ctypes.sizeof(self._counters_type)
        try:
            ok = self._psapi.GetProcessMemoryInfo(self._handle, ctypes.byref(counters), counters.cb)
        except Exception:
            return (None, None)
        if not ok:
            return (None, None)
        working = int(counters.WorkingSetSize)
        peak = int(counters.PeakWorkingSetSize)
        return (working if working > 0 else None, peak if peak > 0 else None)

    def close(self) -> None:
        if self._handle is not None:
            try:
                ctypes.windll.kernel32.CloseHandle(self._handle)
            except Exception:
                pass
            self._handle = None

    @property
    def error(self) -> str | None:
        return self._error


def _linux_process_memory(pid: int) -> tuple[int | None, int | None]:
    try:
        with open(f"/proc/{pid}/status", encoding="utf-8") as handle:
            current = None
            peak = None
            for line in handle:
                if line.startswith("VmRSS:"):
                    current = int(line.split()[1]) * 1024
                elif line.startswith("VmHWM:"):
                    peak = int(line.split()[1]) * 1024
            return (current, peak)
    except (OSError, ValueError, IndexError):
        return (None, None)


def run_measured_command(
    command: Sequence[str],
    *,
    stdout: Any = None,
    stderr: Any = None,
    env: Mapping[str, str] | None = None,
    cwd: str | Path | None = None,
    temp_dir: str | Path | None = None,
    timeout_seconds: float | None = None,
    sample_interval_seconds: float = 0.05,
) -> dict[str, Any]:
    """Execute a real benchmark command without a shell and sample its resources."""

    if isinstance(command, (str, bytes)) or not command:
        raise ValueError("command must be a non-empty sequence of arguments")
    argv = [str(part) for part in command]
    for index, part in enumerate(argv):
        if not part or "\x00" in part:
            raise ValueError(f"command[{index}] must be a non-empty argument without NUL bytes")
    if not math.isfinite(sample_interval_seconds) or sample_interval_seconds <= 0:
        raise ValueError("sample_interval_seconds must be a positive finite number")
    if timeout_seconds is not None and (
        not math.isfinite(timeout_seconds) or timeout_seconds <= 0
    ):
        raise ValueError("timeout_seconds must be a positive finite number")

    temp_root: Path | None = None
    temp_probe_error: str | None = None
    if temp_dir is not None:
        temp_root = Path(temp_dir).expanduser().resolve(strict=True)
        if not temp_root.is_dir():
            raise ValueError(f"temp_dir is not a directory: {temp_root}")

    vram_support = _probe_vram_support()
    started_at = _utc_now()
    started = time.perf_counter()
    try:
        process = subprocess.Popen(
            argv,
            shell=False,
            stdout=stdout,
            stderr=stderr,
            env=dict(env) if env is not None else None,
            cwd=str(cwd) if cwd is not None else None,
        )
    except OSError as exc:
        raise BenchmarkMeasurementError(
            f"could not start benchmark command: {type(exc).__name__}: {exc}"
        ) from exc

    psutil_process = None
    psutil_error: str | None = None
    try:
        import psutil  # type: ignore

        try:
            psutil_process = psutil.Process(process.pid)
        except Exception as exc:
            psutil_error = f"psutil could not attach to pid {process.pid}: {type(exc).__name__}"
    except ImportError:
        psutil = None  # type: ignore

    windows_memory: _WindowsProcessMemory | None = None
    if psutil_process is None and os.name == "nt":
        windows_memory = _WindowsProcessMemory(process.pid)

    if psutil_process is not None:
        ram_method = (
            f"psutil process-tree working set (RSS) sampled every {sample_interval_seconds:g} s"
        )
    elif windows_memory is not None:
        ram_method = (
            "windows.GetProcessMemoryInfo PeakWorkingSetSize for the root process, "
            f"sampled every {sample_interval_seconds:g} s (child processes not included)"
        )
    elif sys.platform.startswith("linux"):
        ram_method = (
            f"linux /proc/<pid>/status VmHWM for the root process, "
            f"sampled every {sample_interval_seconds:g} s (child processes not included)"
        )
    else:
        ram_method = None

    peak_ram: int | None = None
    peak_vram: int | None = None
    peak_temp_dir_bytes: int | None = None
    last_vram_probe = 0.0
    vram_probe_interval = max(sample_interval_seconds, 0.25)
    timed_out = False
    exit_code: int | None = None

    def sample_ram() -> None:
        nonlocal peak_ram
        if psutil_process is not None:
            try:
                processes = [psutil_process, *psutil_process.children(recursive=True)]
            except Exception:
                processes = [psutil_process]
            total = 0
            observed = False
            for item in processes:
                try:
                    total += int(item.memory_info().rss)
                    observed = True
                except Exception:
                    continue
            if observed:
                peak_ram = total if peak_ram is None else max(peak_ram, total)
        elif windows_memory is not None:
            working, peak = windows_memory.sample()
            candidate = peak if peak is not None else working
            if candidate is not None:
                peak_ram = candidate if peak_ram is None else max(peak_ram, candidate)
        elif sys.platform.startswith("linux"):
            working, peak = _linux_process_memory(process.pid)
            candidate = peak if peak is not None else working
            if candidate is not None:
                peak_ram = candidate if peak_ram is None else max(peak_ram, candidate)

    def sample_vram() -> None:
        nonlocal peak_vram, last_vram_probe
        if not vram_support["supported"]:
            return
        now = time.perf_counter()
        if now - last_vram_probe < vram_probe_interval:
            return
        last_vram_probe = now
        nvidia_smi = shutil.which("nvidia-smi")
        if nvidia_smi is None:
            return
        tracked_pids = {process.pid}
        if psutil_process is not None:
            try:
                tracked_pids.update(child.pid for child in psutil_process.children(recursive=True))
            except Exception:
                pass
        try:
            completed = subprocess.run(
                [nvidia_smi, *NVIDIA_SMI_APPS_QUERY[1:]],
                check=False,
                capture_output=True,
                text=True,
                timeout=3,
                shell=False,
            )
        except (OSError, subprocess.SubprocessError):
            return
        if completed.returncode != 0 and not completed.stdout.strip():
            return
        try:
            apps = parse_nvidia_smi_compute_apps(completed.stdout)
        except ValueError:
            return
        observed = 0
        saw_value = False
        for pid in tracked_pids:
            if pid in apps:
                observed += 1
                value = apps[pid]
                if value is not None:
                    saw_value = True
                    peak_vram = value if peak_vram is None else max(peak_vram, value)
        if observed and not saw_value:
            return

    def sample_temp_dir() -> None:
        nonlocal peak_temp_dir_bytes, temp_probe_error
        if temp_root is None:
            return
        try:
            current = directory_size_bytes(temp_root)
        except OSError as exc:
            temp_probe_error = f"temp directory could not be sampled: {type(exc).__name__}"
            return
        peak_temp_dir_bytes = current if peak_temp_dir_bytes is None else max(peak_temp_dir_bytes, current)

    try:
        while True:
            sample_ram()
            sample_vram()
            sample_temp_dir()
            exit_code = process.poll()
            if exit_code is not None:
                break
            elapsed = time.perf_counter() - started
            if timeout_seconds is not None and elapsed >= timeout_seconds:
                timed_out = True
                children = []
                if psutil_process is not None:
                    try:
                        children = psutil_process.children(recursive=True)
                    except Exception:
                        children = []
                    for child in reversed(children):
                        try:
                            child.terminate()
                        except Exception:
                            pass
                    if children and psutil is not None:
                        try:
                            _gone, alive = psutil.wait_procs(children, timeout=2)
                        except Exception:
                            alive = children
                        for child in alive:
                            try:
                                child.kill()
                            except Exception:
                                pass
                process.kill()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
                exit_code = process.returncode
                break
            time.sleep(sample_interval_seconds)
        # One last read before closing handles can capture a final working-set peak.
        sample_ram()
        sample_temp_dir()
    finally:
        if windows_memory is not None:
            windows_memory.close()

    wall_seconds = time.perf_counter() - started
    completed_at = _utc_now()
    if timed_out:
        raise BenchmarkMeasurementError(
            f"benchmark command exceeded timeout of {timeout_seconds} s"
        )

    if peak_ram is not None and ram_method is not None:
        peak_ram_measurement: dict[str, Any] = {
            "value": peak_ram,
            "method": ram_method,
            "reason": None,
        }
    elif os.name == "nt" and windows_memory is not None and windows_memory.error:
        peak_ram_measurement = {
            "value": None,
            "method": ram_method,
            "reason": windows_memory.error,
        }
    elif psutil_error is not None:
        peak_ram_measurement = {
            "value": None,
            "method": ram_method,
            "reason": psutil_error,
        }
    else:
        peak_ram_measurement = {
            "value": None,
            "method": ram_method,
            "reason": "process working set could not be sampled during the run",
        }

    if peak_vram is not None:
        peak_vram_measurement: dict[str, Any] = {
            "value": peak_vram,
            "method": (
                f"{vram_support['method']} sampled every >= {vram_probe_interval:g} s "
                "(external query adds sampling overhead; root process only without psutil)"
            ),
            "reason": None,
        }
    elif vram_support["supported"]:
        peak_vram_measurement = {
            "value": None,
            "method": vram_support["method"],
            "reason": "no per-process used_memory sample was observed for the benchmark process",
        }
    else:
        peak_vram_measurement = {
            "value": None,
            "method": vram_support["method"],
            "reason": vram_support["reason"],
        }

    if temp_root is None:
        peak_temp_dir_measurement: dict[str, Any] = {
            "value": None,
            "method": "recursive regular-file size sampled during the command",
            "reason": "no --temp-dir was supplied; temporary-directory footprint was not sampled",
        }
    elif peak_temp_dir_bytes is not None:
        peak_temp_dir_measurement = {
            "value": peak_temp_dir_bytes,
            "method": f"recursive regular-file size under {temp_root}, sampled every {sample_interval_seconds:g} s",
            "reason": None,
        }
    else:
        peak_temp_dir_measurement = {
            "value": None,
            "method": f"recursive regular-file size under {temp_root}",
            "reason": temp_probe_error or "temp directory footprint could not be sampled",
        }

    return {
        "exit_code": int(exit_code) if exit_code is not None else None,
        "wall_seconds": wall_seconds,
        "started_at": started_at,
        "completed_at": completed_at,
        "memory": {
            "peak_ram": peak_ram_measurement,
            "peak_vram": peak_vram_measurement,
        },
        "peak_temp_dir": peak_temp_dir_measurement,
    }


def _same_path(left: Path, right: Path) -> bool:
    left_resolved = left.expanduser().resolve(strict=False)
    right_resolved = right.expanduser().resolve(strict=False)
    return os.path.normcase(str(left_resolved)) == os.path.normcase(str(right_resolved))


def is_within(path: str | Path, root: str | Path) -> bool:
    resolved_path = Path(path).expanduser().resolve(strict=False)
    resolved_root = Path(root).expanduser().resolve(strict=False)
    try:
        common = os.path.commonpath([
            os.path.normcase(str(resolved_path)),
            os.path.normcase(str(resolved_root)),
        ])
    except ValueError:
        return False
    return common == os.path.normcase(str(resolved_root))


def validate_output_path(
    output: str | Path,
    *,
    force: bool,
    protected_paths: Sequence[str | Path] = (),
    read_only_roots: Sequence[str | Path] = (),
) -> Path:
    resolved = Path(output).expanduser().resolve(strict=False)
    for protected in protected_paths:
        if _same_path(resolved, Path(protected)):
            raise ValueError(f"output path must not replace a read-only input or result file: {resolved}")
    for root in read_only_roots:
        if is_within(resolved, root):
            raise ValueError(f"output path must be outside read-only root {root}: {resolved}")
    if resolved.exists():
        if not resolved.is_file():
            raise ValueError(f"output path exists but is not a regular file: {resolved}")
        if not force:
            raise FileExistsError(f"output already exists (pass --force to replace it): {resolved}")
    return resolved


def validate_fresh_path(
    path: str | Path,
    *,
    label: str,
    protected_paths: Sequence[str | Path] = (),
    read_only_roots: Sequence[str | Path] = (),
) -> Path:
    resolved = Path(path).expanduser().resolve(strict=False)
    for protected in protected_paths:
        if _same_path(resolved, Path(protected)):
            raise ValueError(f"{label} path must not equal another input or output path: {resolved}")
    for root in read_only_roots:
        if is_within(resolved, root):
            raise ValueError(f"{label} path must be outside read-only root {root}: {resolved}")
    if resolved.exists():
        raise FileExistsError(
            f"{label} already exists; choose a fresh path so the measurement cannot parse stale output: {resolved}"
        )
    if resolved.parent.exists() and not resolved.parent.is_dir():
        raise ValueError(f"{label} parent is not a directory: {resolved.parent}")
    return resolved


def validate_fresh_result_path(
    result_json: str | Path,
    *,
    protected_paths: Sequence[str | Path] = (),
    read_only_roots: Sequence[str | Path] = (),
) -> Path:
    return validate_fresh_path(
        result_json,
        label="stage result JSON",
        protected_paths=protected_paths,
        read_only_roots=read_only_roots,
    )


def publish_json(output: Path, payload: Any, *, force: bool) -> None:
    output = Path(output)
    if not force and output.exists():
        raise FileExistsError(f"output already exists (pass --force to replace it): {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(rendered)
            handle.flush()
            os.fsync(handle.fileno())
        if force:
            os.replace(temporary_path, output)
        else:
            os.rename(temporary_path, output)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def build_disk_footprint(
    artifacts: Sequence[Mapping[str, Any]],
    *,
    peak_temp_dir: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    input_bytes = sum(int(a["size_bytes"]) for a in artifacts if a["role"] == "input")
    model_bytes = sum(
        int(a["size_bytes"]) for a in artifacts if a["role"] in ("model", "model_metadata")
    )
    output_bytes = sum(int(a["size_bytes"]) for a in artifacts if a["role"] == "output")
    return {
        "input_bytes": input_bytes,
        "model_bytes": model_bytes,
        "output_bytes": output_bytes,
        "total_bytes": input_bytes + model_bytes + output_bytes,
        "peak_temp_dir": dict(peak_temp_dir) if peak_temp_dir is not None else {
            "value": None,
            "method": "recursive regular-file size sampled during the command",
            "reason": "no --temp-dir was supplied; temporary-directory footprint was not sampled",
        },
        "method": (
            "sum of hashed artifact sizes: input + model/model_metadata + output; "
            "the stage result JSON (role=result) is provenance and excluded from footprint totals"
        ),
    }


def directory_size_bytes(root: str | Path) -> int:
    """Return the current size of regular files below a directory, not following symlinks."""

    path = Path(root)
    total = 0
    pending = [path]
    while pending:
        current = pending.pop()
        with os.scandir(current) as entries:
            for entry in entries:
                try:
                    if entry.is_symlink():
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        pending.append(Path(entry.path))
                    elif entry.is_file(follow_symlinks=False):
                        total += entry.stat(follow_symlinks=False).st_size
                except FileNotFoundError:
                    # A temp file can disappear between listing and stat while the
                    # benchmark command is cleaning up; it contributes zero bytes.
                    continue
    return total


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"non-finite JSON constant is not allowed: {value}")


def load_json_file(path: str | Path) -> Any:
    resolved = Path(path).expanduser().resolve(strict=True)
    if not resolved.is_file():
        raise BenchmarkMeasurementError(f"JSON path is not a regular file: {resolved}")
    try:
        return json.loads(
            resolved.read_text(encoding="utf-8"),
            parse_constant=_reject_json_constant,
        )
    except (OSError, ValueError) as exc:
        raise BenchmarkMeasurementError(f"could not read JSON file {resolved}: {exc}") from exc


def load_settings_json(path: str | Path) -> dict[str, Any]:
    payload = load_json_file(path)
    if not isinstance(payload, dict):
        raise BenchmarkMeasurementError("settings JSON must contain a JSON object")
    return payload


@dataclass(frozen=True)
class PendingInput:
    role: str
    path: str
    identity: dict[str, Any]
    stat_signature: tuple[int, int]


def hash_input_artifacts(entries: Sequence[tuple[str, str | Path]]) -> list[PendingInput]:
    pending: list[PendingInput] = []
    for role, path in entries:
        identity = file_identity(path, role=role)
        pending.append(
            PendingInput(
                role=role,
                path=identity["path"],
                identity=identity,
                stat_signature=file_stat_signature(identity["path"]),
            )
        )
    return pending


def verify_inputs_unchanged(pending: Sequence[PendingInput]) -> None:
    for item in pending:
        signature = file_stat_signature(item.path)
        current = file_identity(item.path, role=item.role)
        if signature != item.stat_signature or (
            current["size_bytes"] != item.identity["size_bytes"]
            or current["sha256"] != item.identity["sha256"]
        ):
            raise BenchmarkMeasurementError(
                f"input or model artifact changed during the run: {item.path}"
            )
