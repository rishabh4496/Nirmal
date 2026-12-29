"""NVIDIA GPU topology probing and exact UUID-to-CUDA-ordinal mapping."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import shutil
import subprocess
from typing import Any, Callable

DEFAULT_PROBE_TIMEOUT_SECONDS = 2.0
_NVIDIA_SMI_QUERY = (
    "--query-gpu=index,uuid,name,compute_cap,memory.total,memory.free,"
    "memory.used,driver_version,temperature.gpu"
)
_NA_TOKENS = {"", "n/a", "[n/a]", "[not supported]", "not supported"}

CommandRunner = Callable[[list[str], float], subprocess.CompletedProcess[str] | None]
WhichFn = Callable[[str], str | None]


def normalize_gpu_uuid(value: str) -> str:
    """Normalize an NVIDIA GPU UUID (with or without ``GPU-`` prefix)."""
    normalized = value.strip().casefold()
    if normalized.startswith("gpu-"):
        normalized = normalized[4:]
    return normalized


def _optional_text(value: str) -> str | None:
    cleaned = value.strip()
    if cleaned.casefold() in _NA_TOKENS:
        return None
    return cleaned


def _optional_float(value: str) -> float | None:
    cleaned = _optional_text(value)
    if cleaned is None:
        return None
    try:
        parsed = float(cleaned)
    except ValueError:
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def _optional_int(value: str) -> int | None:
    cleaned = _optional_text(value)
    if cleaned is None:
        return None
    try:
        return int(cleaned)
    except ValueError:
        try:
            parsed = float(cleaned)
        except ValueError:
            return None
        if not math.isfinite(parsed):
            return None
        return int(round(parsed))


def _mib_to_bytes(value: str) -> int | None:
    mib = _optional_float(value)
    if mib is None or mib < 0:
        return None
    return int(round(mib * 1024 * 1024))


def _default_run(command: list[str], timeout: float) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
            shell=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None


@dataclass(frozen=True)
class GpuDevice:
    """Observed metadata for a single physical NVIDIA GPU."""

    index: int
    uuid: str
    name: str
    compute_capability: str | None
    vram_total_bytes: int | None
    vram_free_bytes: int | None
    vram_used_bytes: int | None
    driver_version: str | None = None
    temperature_c: float | None = None
    cuda_ordinal: int | None = None
    available_for_dispatch: bool = True
    unavailable_reason: str | None = None

    @property
    def cuda_device(self) -> str | None:
        if self.cuda_ordinal is None:
            return None
        return f"cuda:{self.cuda_ordinal}"

    @property
    def weight_hint(self) -> float:
        """Relative scheduling weight derived from observed total VRAM (in GiB)."""
        if self.vram_total_bytes is None or self.vram_total_bytes <= 0:
            return 1.0
        return max(0.5, self.vram_total_bytes / (1024 * 1024 * 1024))


@dataclass(frozen=True)
class GpuTopology:
    """Observed GPU topology; never fabricates devices."""

    devices: tuple[GpuDevice, ...]
    probe_available: bool
    probe_source: str
    probe_reason: str | None = None
    torch_cuda_available: bool | None = None
    torch_device_count: int | None = None
    torch_cuda_version: str | None = None

    @property
    def device_count(self) -> int:
        return len(self.devices)

    @property
    def dispatchable_devices(self) -> tuple[GpuDevice, ...]:
        return tuple(device for device in self.devices if device.available_for_dispatch)

    @property
    def mode(self) -> str:
        count = len(self.dispatchable_devices)
        if count == 0:
            return "none"
        if count == 1:
            return "single"
        return "multi"


def map_cuda_ordinals(
    devices: tuple[GpuDevice, ...],
    visible_cuda_uuids: tuple[str, ...],
) -> tuple[GpuDevice, ...]:
    """Attach exact PyTorch CUDA ordinals by UUID, failing closed on mismatch/ambiguity."""
    uuid_to_ordinals: dict[str, list[int]] = {}
    for ordinal, raw_uuid in enumerate(visible_cuda_uuids):
        key = normalize_gpu_uuid(raw_uuid)
        if not key:
            continue
        uuid_to_ordinals.setdefault(key, []).append(ordinal)

    mapped: list[GpuDevice] = []
    seen_device_uuids: dict[str, int] = {}
    for device in devices:
        norm = normalize_gpu_uuid(device.uuid)
        seen_device_uuids[norm] = seen_device_uuids.get(norm, 0) + 1

    for device in devices:
        norm = normalize_gpu_uuid(device.uuid)
        if seen_device_uuids.get(norm, 0) > 1:
            mapped.append(
                replace(
                    device,
                    cuda_ordinal=None,
                    available_for_dispatch=False,
                    unavailable_reason="Duplicate GPU UUID reported by probe.",
                )
            )
            continue
        matches = uuid_to_ordinals.get(norm, [])
        if len(matches) == 1:
            mapped.append(
                replace(
                    device,
                    cuda_ordinal=matches[0],
                    available_for_dispatch=device.available_for_dispatch,
                    unavailable_reason=device.unavailable_reason,
                )
            )
        elif len(matches) == 0:
            mapped.append(
                replace(
                    device,
                    cuda_ordinal=None,
                    available_for_dispatch=False,
                    unavailable_reason=(
                        f"GPU UUID {device.uuid} is not visible in the CUDA runtime."
                    ),
                )
            )
        else:
            mapped.append(
                replace(
                    device,
                    cuda_ordinal=None,
                    available_for_dispatch=False,
                    unavailable_reason=(
                        f"GPU UUID {device.uuid} matched multiple CUDA ordinals ({matches})."
                    ),
                )
            )
    return tuple(mapped)


def _probe_torch_cuda(torch_module: Any) -> tuple[bool, int, str | None, tuple[str, ...] | None, str | None]:
    try:
        available = bool(torch_module.cuda.is_available())
    except Exception as exc:
        return False, 0, None, None, f"torch.cuda.is_available() failed: {exc}"
    cuda_version = getattr(getattr(torch_module, "version", None), "cuda", None)
    if not available:
        return False, 0, cuda_version, (), "torch.cuda.is_available() returned False."
    try:
        count = int(torch_module.cuda.device_count())
        uuids: list[str] = []
        for ordinal in range(count):
            props = torch_module.cuda.get_device_properties(ordinal)
            device_uuid = getattr(props, "uuid", None)
            if device_uuid is None:
                return (
                    True,
                    count,
                    cuda_version,
                    None,
                    f"CUDA runtime did not expose a UUID for device ordinal {ordinal}.",
                )
            uuids.append(str(device_uuid))
        return True, count, cuda_version, tuple(uuids), None
    except Exception as exc:
        return True, 0, cuda_version, None, f"CUDA device enumeration failed: {exc}"


def probe_gpu_topology(
    *,
    command_runner: CommandRunner | None = None,
    which: WhichFn | None = None,
    torch_module: Any | None = None,
    probe_torch: bool = False,
    timeout: float = DEFAULT_PROBE_TIMEOUT_SECONDS,
) -> GpuTopology:
    """Detect NVIDIA GPUs via ``nvidia-smi`` without fabricating missing devices.

    ``torch`` is NOT imported unless ``probe_torch=True`` or ``torch_module`` is
    explicitly supplied.
    """
    run = command_runner or _default_run
    locate = which or shutil.which
    executable = locate("nvidia-smi")
    if executable is None:
        return GpuTopology(
            devices=(),
            probe_available=False,
            probe_source="nvidia-smi",
            probe_reason="nvidia-smi was not found on PATH.",
        )

    result = run([executable, _NVIDIA_SMI_QUERY, "--format=csv,noheader,nounits"], timeout)
    if result is None or result.returncode != 0:
        err_text = ""
        if result is not None:
            if result.stderr and result.stderr.strip():
                err_text = result.stderr.strip().splitlines()[0]
            elif result.stdout and result.stdout.strip():
                err_text = result.stdout.strip().splitlines()[0]
        return GpuTopology(
            devices=(),
            probe_available=False,
            probe_source="nvidia-smi",
            probe_reason=err_text or "nvidia-smi query failed or timed out.",
        )

    parsed: list[GpuDevice] = []
    seen_uuids: dict[str, int] = {}
    malformed_rows = 0
    for raw_line in result.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 9:
            malformed_rows += 1
            continue
        index = _optional_int(fields[0])
        uuid = _optional_text(fields[1])
        if index is None or index < 0 or uuid is None:
            malformed_rows += 1
            continue
        name = _optional_text(fields[2]) or "Unknown NVIDIA GPU"
        compute_cap = _optional_text(fields[3])
        total_bytes = _mib_to_bytes(fields[4])
        free_bytes = _mib_to_bytes(fields[5])
        used_bytes = _mib_to_bytes(fields[6])
        driver_version = _optional_text(fields[7])
        temperature_c = _optional_float(fields[8])

        norm_uuid = normalize_gpu_uuid(uuid)
        seen_uuids[norm_uuid] = seen_uuids.get(norm_uuid, 0) + 1

        available = True
        reason: str | None = None
        if total_bytes is None or free_bytes is None:
            available = False
            reason = "GPU VRAM metrics are missing or unreadable."
        elif total_bytes <= 0:
            available = False
            reason = "GPU reported zero total VRAM."

        parsed.append(
            GpuDevice(
                index=index,
                uuid=uuid,
                name=name,
                compute_capability=compute_cap,
                vram_total_bytes=total_bytes,
                vram_free_bytes=free_bytes,
                vram_used_bytes=used_bytes,
                driver_version=driver_version,
                temperature_c=temperature_c,
                available_for_dispatch=available,
                unavailable_reason=reason,
            )
        )

    # Mark duplicate UUIDs non-dispatchable even without torch.
    devices: list[GpuDevice] = []
    for device in parsed:
        norm = normalize_gpu_uuid(device.uuid)
        if seen_uuids.get(norm, 0) > 1:
            devices.append(
                replace(
                    device,
                    available_for_dispatch=False,
                    unavailable_reason="Duplicate GPU UUID reported by nvidia-smi.",
                )
            )
        else:
            devices.append(device)

    device_tuple = tuple(devices)
    reason_parts: list[str] = []
    if not device_tuple:
        reason_parts.append("nvidia-smi did not report any usable NVIDIA GPUs.")
    if malformed_rows > 0:
        reason_parts.append(f"Dropped {malformed_rows} malformed nvidia-smi CSV row(s).")
    probe_reason: str | None = " ".join(reason_parts) if reason_parts else None

    active_torch = torch_module
    if active_torch is None and probe_torch:
        try:
            import torch as imported_torch

            active_torch = imported_torch
        except ImportError:
            return GpuTopology(
                devices=device_tuple,
                probe_available=True,
                probe_source="nvidia-smi",
                probe_reason=probe_reason or "PyTorch is not installed; CUDA ordinals were not mapped.",
                torch_cuda_available=None,
                torch_device_count=None,
                torch_cuda_version=None,
            )

    if active_torch is not None:
        cuda_avail, cuda_count, cuda_ver, visible_uuids, torch_err = _probe_torch_cuda(active_torch)
        if visible_uuids is not None:
            device_tuple = map_cuda_ordinals(device_tuple, visible_uuids)
        else:
            device_tuple = tuple(
                replace(
                    d,
                    cuda_ordinal=None,
                    available_for_dispatch=False,
                    unavailable_reason=torch_err or "CUDA UUID enumeration failed.",
                )
                for d in device_tuple
            )
        combined_reason = " ".join(part for part in (probe_reason, torch_err) if part) or None
        return GpuTopology(
            devices=device_tuple,
            probe_available=True,
            probe_source="nvidia-smi+torch",
            probe_reason=combined_reason,
            torch_cuda_available=cuda_avail,
            torch_device_count=cuda_count,
            torch_cuda_version=cuda_ver,
        )

    return GpuTopology(
        devices=device_tuple,
        probe_available=True,
        probe_source="nvidia-smi",
        probe_reason=probe_reason,
    )
