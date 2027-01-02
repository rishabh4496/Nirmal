"""Local filesystem validation kept outside the request models."""

from __future__ import annotations

import ctypes
import logging
import os
import re
import shutil
import string
import tempfile
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING

from .errors import PrerequisiteUnavailableError, ValidationFailure

if TYPE_CHECKING:
    from .models import JobCreateRequest

logger = logging.getLogger(__name__)

TEMP_ROOT_ENV = "NIRMAL_TEMP_ROOT"
_UNSAFE_WINDOWS_LOCAL_PREFIXES = ("\\/", "/\\", "\\\\?\\", "\\\\.\\", "\\\\", "//")


def is_safe_local_path(value: str) -> bool:
    """Return whether ``value`` is absolute and cannot name a Windows share/device path.

    Check the raw text before callers construct, resolve, or stat a ``Path``.
    ``PureWindowsPath`` recognizes mixed slash UNC forms even on POSIX hosts.
    """
    if not isinstance(value, str) or not value or "\x00" in value:
        return False
    windows = PureWindowsPath(value)
    if value.startswith(_UNSAFE_WINDOWS_LOCAL_PREFIXES) or windows.drive.startswith("\\"):
        return False
    if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", value):
        return False
    # POSIX-rooted paths are used for container mount metadata even when the
    # host application itself runs on Windows. A single leading slash is a
    # local rooted path; the double-slash UNC form was rejected above.
    return windows.is_absolute() or value.startswith("/") or Path(value).is_absolute()


def _local_absolute(value: str) -> bool:
    return is_safe_local_path(value)


def _fail(field: str, message: str) -> None:
    raise ValidationFailure(message, details={"field": field})


def _readable_file(value: str, field: str) -> Path:
    if not _local_absolute(value):
        _fail(field, "Path must be an absolute local path")
    path = Path(value)
    try:
        if not path.is_file():
            _fail(field, "Path must be an existing readable local file")
        with path.open("rb") as handle:
            handle.read(1)
    except ValidationFailure:
        raise
    except OSError as exc:
        _fail(field, f"Path must be an existing readable local file: {exc}")
    return path


def _canonical(path: Path) -> str:
    try:
        return os.path.normcase(str(path.resolve(strict=False))).casefold()
    except OSError:
        return os.path.normcase(os.path.abspath(str(path))).casefold()


def validate_job_paths(request: JobCreateRequest) -> None:
    """Validate local input/output, configured directories, and LoRA files.

    The output directory itself may not exist yet. No path is created or modified.
    """
    input_path = _readable_file(request.input, "input")
    if not _local_absolute(request.output):
        _fail("output", "Output must be an absolute local path")
    output_path = Path(request.output)
    collision = _canonical(input_path) == _canonical(output_path)
    if not collision and output_path.exists():
        try:
            collision = os.path.samefile(input_path, output_path)
        except OSError:
            collision = False
    if collision:
        _fail("output", "Output path must not collide with input")

    for field in ("weights_root", "output_root"):
        value = getattr(request.settings, field)
        if value is None:
            _fail(f"settings.{field}", f"{field} is required: no default location is assumed")
        if not _local_absolute(value):
            _fail(f"settings.{field}", "Directory must be an absolute local path")
    if request.settings.temp_root is not None and not _local_absolute(request.settings.temp_root):
        _fail("settings.temp_root", "Directory must be an absolute local path or null")
    for index, value in enumerate(request.settings.lora_paths):
        _readable_file(value, f"settings.lora_paths.{index}")


def _is_windows() -> bool:
    return os.name == "nt"


def _local_appdata_temp_root() -> str:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return str(Path(base) / "Nirmal" / "temp")


def resolve_temp_root() -> str:
    """Choose a writable local temporary directory.

    An absolute ``NIRMAL_TEMP_ROOT`` is honored first. On Windows, the fixed
    non-system volume with the most free space is used (``<drive>\\NirmalTemp``).
    A Windows machine with no such volume (C:-only) falls back to
    ``%LOCALAPPDATA%\\Nirmal\\temp`` with a warning. Other hosts use
    ``<tempdir>/nirmal-temp``.
    """
    override = os.environ.get(TEMP_ROOT_ENV, "").strip()
    if override:
        if _local_absolute(override):
            return str(Path(override))
        logger.warning("Ignoring %s: the value must be an absolute local path.", TEMP_ROOT_ENV)

    if not _is_windows():
        return str(Path(tempfile.gettempdir()).resolve() / "nirmal-temp")

    system_drive = PureWindowsPath(os.environ.get("SystemDrive", Path.home().drive)).drive.upper()
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        drive_mask = int(kernel32.GetLogicalDrives())
        get_drive_type = kernel32.GetDriveTypeW
        get_drive_type.argtypes = [ctypes.c_wchar_p]
        get_drive_type.restype = ctypes.c_uint
    except (AttributeError, OSError) as exc:
        raise PrerequisiteUnavailableError(
            "Unable to inspect local volumes for a temporary directory",
            details={"field": "settings.temp_root"},
        ) from exc

    candidates: list[tuple[int, str]] = []
    for index, letter in enumerate(string.ascii_uppercase):
        if not drive_mask & (1 << index):
            continue
        drive = f"{letter}:"
        root = f"{drive}\\"
        if drive == system_drive or get_drive_type(root) != 3:  # DRIVE_FIXED
            continue
        try:
            free_bytes = shutil.disk_usage(root).free
        except OSError:
            continue
        if free_bytes > 0:
            candidates.append((free_bytes, root))
    if not candidates:
        fallback = _local_appdata_temp_root()
        logger.warning(
            "No non-system fixed local volume is available for temporary files; using %s. "
            "Set %s to choose another location.",
            fallback,
            TEMP_ROOT_ENV,
        )
        return fallback
    _, root = max(candidates)
    return str(Path(root) / "NirmalTemp")
