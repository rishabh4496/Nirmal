"""Temp-drive selection and exact free-space guards."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import os
from pathlib import Path, PureWindowsPath
import shutil
import string
import tempfile
from typing import Callable

DRIVE_FIXED = 3
DEFAULT_MIN_TEMP_FREE_BYTES = 1024 * 1024 * 1024  # 1 GiB minimum guard


def _validate_min_free_bytes(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("min_free_bytes must be a non-negative integer")
    return value


@dataclass(frozen=True)
class DriveSpaceReport:
    """Observed disk usage and eligibility for a single candidate volume."""

    path: str
    drive: str
    is_system_drive: bool
    is_fixed: bool
    free_bytes: int | None
    total_bytes: int | None
    used_bytes: int | None
    eligible: bool
    rejection_reason: str | None = None


@dataclass(frozen=True)
class TempDriveSelection:
    """Selected temp directory and exact observed free-space diagnostics."""

    selected_path: str
    selected_drive: str
    free_bytes: int
    total_bytes: int
    required_free_bytes: int
    candidates: tuple[DriveSpaceReport, ...]


class InsufficientDiskSpaceError(RuntimeError):
    """Raised when no eligible volume meets the required free-space floor."""

    def __init__(
        self,
        message: str,
        *,
        required_free_bytes: int,
        best_free_bytes: int | None = None,
        reports: tuple[DriveSpaceReport, ...] = (),
    ) -> None:
        super().__init__(message)
        self.required_free_bytes = required_free_bytes
        self.best_free_bytes = best_free_bytes
        self.reports = reports


def _normalize_windows_drive(raw: str) -> str:
    candidate = raw.strip()
    if candidate.startswith("\\\\?\\"):
        rest = candidate[4:]
        if rest[:4].upper() == "UNC\\":
            candidate = "\\\\" + rest[4:]
        elif len(rest) >= 2 and rest[0].upper() in string.ascii_uppercase and rest[1] == ":":
            candidate = rest
    drive = PureWindowsPath(candidate).drive
    if drive:
        cleaned = drive.rstrip("\\/").upper()
        if len(cleaned) == 2 and cleaned[1] == ":":
            return cleaned
        return cleaned
    stripped = candidate.rstrip("\\/").upper()
    if len(stripped) == 1 and stripped in string.ascii_uppercase:
        return f"{stripped}:"
    return stripped


def _windows_root_for_path(path: Path) -> str:
    drive = PureWindowsPath(str(path)).drive
    if drive:
        normalized = drive.rstrip("\\/")
        if len(normalized) == 2 and normalized[1] == ":":
            return normalized.upper() + "\\"
        return normalized + "\\"
    return str(path.anchor or path)


def _existing_probe_target(path: Path) -> Path:
    current = path
    while not current.exists():
        parent = current.parent
        if parent == current:
            break
        current = parent
    return current


def check_path_free_space(
    path: str | Path,
    *,
    min_free_bytes: int = DEFAULT_MIN_TEMP_FREE_BYTES,
    disk_usage_fn: Callable[[str | os.PathLike[str]], shutil._ntuple_diskusage] = shutil.disk_usage,
) -> DriveSpaceReport:
    """Inspect free space for ``path`` and fail closed with exact free bytes if low."""
    required = _validate_min_free_bytes(min_free_bytes)
    target = Path(path).resolve(strict=False)
    if os.name == "nt":
        existing = _existing_probe_target(target)
        # Preserve existing ancestor directory so mount points/junctions report
        # the mounted volume's free space; fall back to the drive/UNC root otherwise.
        probe_target = existing if existing.exists() else Path(_windows_root_for_path(target))
        drive_label = _normalize_windows_drive(str(target))
    else:
        probe_target = _existing_probe_target(target)
        drive_label = str(probe_target.anchor or "/")
    is_system = False
    if os.name == "nt":
        system_raw = os.environ.get("SystemDrive") or Path.home().drive or "C:"
        is_system = drive_label == _normalize_windows_drive(system_raw)
    try:
        usage = disk_usage_fn(probe_target)
    except OSError as exc:
        report = DriveSpaceReport(
            path=str(target),
            drive=drive_label,
            is_system_drive=is_system,
            is_fixed=False,
            free_bytes=None,
            total_bytes=None,
            used_bytes=None,
            eligible=False,
            rejection_reason=f"Unable to query disk usage for {probe_target}: {exc}",
        )
        raise InsufficientDiskSpaceError(
            f"Cannot verify free space for {target} (required {required} bytes): {exc}",
            required_free_bytes=required,
            best_free_bytes=None,
            reports=(report,),
        ) from exc

    free = int(usage.free)
    total = int(usage.total)
    used = int(usage.used)
    if free < required:
        report = DriveSpaceReport(
            path=str(target),
            drive=drive_label,
            is_system_drive=is_system,
            is_fixed=True,
            free_bytes=free,
            total_bytes=total,
            used_bytes=used,
            eligible=False,
            rejection_reason=f"free_bytes ({free}) is below required ({required}).",
        )
        raise InsufficientDiskSpaceError(
            f"Insufficient free disk space on {drive_label} ({target}): "
            f"{free} bytes free, {required} bytes required.",
            required_free_bytes=required,
            best_free_bytes=free,
            reports=(report,),
        )

    return DriveSpaceReport(
        path=str(target),
        drive=drive_label,
        is_system_drive=is_system,
        is_fixed=True,
        free_bytes=free,
        total_bytes=total,
        used_bytes=used,
        eligible=True,
    )


def _list_windows_volumes() -> tuple[str, list[tuple[str, str, int]]]:
    system_raw = os.environ.get("SystemDrive") or Path.home().drive or "C:"
    system_drive = _normalize_windows_drive(system_raw)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    get_logical_drives = kernel32.GetLogicalDrives
    get_logical_drives.argtypes = []
    get_logical_drives.restype = ctypes.c_uint32
    drive_mask = int(get_logical_drives())
    if drive_mask == 0:
        err = ctypes.get_last_error()
        raise OSError(f"GetLogicalDrives failed (last_error={err}).")
    get_drive_type = kernel32.GetDriveTypeW
    get_drive_type.argtypes = [ctypes.c_wchar_p]
    get_drive_type.restype = ctypes.c_uint

    volumes: list[tuple[str, str, int]] = []
    for index, letter in enumerate(string.ascii_uppercase):
        if not (drive_mask & (1 << index)):
            continue
        drive = f"{letter}:"
        root = f"{drive}\\"
        drive_type = int(get_drive_type(root))
        volumes.append((drive, root, drive_type))
    return system_drive, volumes


def select_temp_drive(
    *,
    min_free_bytes: int = DEFAULT_MIN_TEMP_FREE_BYTES,
    preferred_path: str | Path | None = None,
    subdir: str = "NirmalTemp",
    allow_system_drive: bool = False,
    volumes_provider: Callable[[], tuple[str, list[tuple[str, str, int]]]] | None = None,
    disk_usage_fn: Callable[[str | os.PathLike[str]], shutil._ntuple_diskusage] = shutil.disk_usage,
) -> TempDriveSelection:
    """Select an eligible temp volume meeting ``min_free_bytes``.

    - If ``preferred_path`` is specified, checks that exact path and fails closed
      with exact free bytes instead of silently redirecting to another drive.
    - On Windows, inspects fixed local volumes and skips the system drive unless
      ``allow_system_drive=True``.
    - Never silently picks a volume with less than ``min_free_bytes`` free.
    """
    required = _validate_min_free_bytes(min_free_bytes)

    if preferred_path is not None:
        checked = check_path_free_space(
            preferred_path,
            min_free_bytes=required,
            disk_usage_fn=disk_usage_fn,
        )
        return TempDriveSelection(
            selected_path=str(Path(preferred_path)),
            selected_drive=checked.drive,
            free_bytes=int(checked.free_bytes or 0),
            total_bytes=int(checked.total_bytes or 0),
            required_free_bytes=required,
            candidates=(checked,),
        )

    if volumes_provider is None and os.name != "nt":
        target = Path(tempfile.gettempdir()).resolve() / subdir
        checked = check_path_free_space(
            target,
            min_free_bytes=required,
            disk_usage_fn=disk_usage_fn,
        )
        return TempDriveSelection(
            selected_path=str(target),
            selected_drive=checked.drive,
            free_bytes=int(checked.free_bytes or 0),
            total_bytes=int(checked.total_bytes or 0),
            required_free_bytes=required,
            candidates=(checked,),
        )

    provider = volumes_provider or _list_windows_volumes
    try:
        system_drive_raw, volumes = provider()
    except (AttributeError, OSError) as exc:
        raise InsufficientDiskSpaceError(
            f"Unable to enumerate local volumes for temporary storage "
            f"(required {required} bytes): {exc}",
            required_free_bytes=required,
            best_free_bytes=None,
            reports=(),
        ) from exc

    system_drive = _normalize_windows_drive(system_drive_raw)
    reports: list[DriveSpaceReport] = []
    eligible: list[DriveSpaceReport] = []
    best_seen_free: int | None = None

    for raw_drive, root, drive_type in volumes:
        drive = _normalize_windows_drive(raw_drive)
        is_system = drive == system_drive
        is_fixed = drive_type == DRIVE_FIXED
        try:
            usage = disk_usage_fn(root)
            free: int | None = int(usage.free)
            total: int | None = int(usage.total)
            used: int | None = int(usage.used)
            query_error: str | None = None
        except OSError as exc:
            free = None
            total = None
            used = None
            query_error = str(exc)

        reason: str | None = None
        if query_error is not None:
            reason = f"disk_usage failed: {query_error}"
        elif not is_fixed:
            reason = f"non-fixed volume (drive_type={drive_type})"
        elif is_system and not allow_system_drive:
            reason = "system drive excluded"
        elif free is not None:
            if best_seen_free is None or free > best_seen_free:
                best_seen_free = free
            if free < required:
                reason = f"free_bytes ({free}) < required ({required})"

        report = DriveSpaceReport(
            path=str(Path(root) / subdir),
            drive=drive,
            is_system_drive=is_system,
            is_fixed=is_fixed,
            free_bytes=free,
            total_bytes=total,
            used_bytes=used,
            eligible=(reason is None),
            rejection_reason=reason,
        )
        reports.append(report)
        if report.eligible:
            eligible.append(report)

    if not eligible:
        detail = ", ".join(
            f"{r.drive}={r.free_bytes if r.free_bytes is not None else 'unreadable'}"
            for r in reports
        ) or "none"
        raise InsufficientDiskSpaceError(
            f"No eligible temp volume has at least {required} bytes free "
            f"(best eligible-type free={best_seen_free}; inspected: {detail}).",
            required_free_bytes=required,
            best_free_bytes=best_seen_free,
            reports=tuple(reports),
        )

    # Pick the eligible volume with the most free bytes; tie-break deterministically by earliest drive letter.
    chosen = min(eligible, key=lambda r: (-(r.free_bytes or 0), r.drive))
    return TempDriveSelection(
        selected_path=chosen.path,
        selected_drive=chosen.drive,
        free_bytes=int(chosen.free_bytes or 0),
        total_bytes=int(chosen.total_bytes or 0),
        required_free_bytes=required,
        candidates=tuple(reports),
    )
