"""Unified discovery for local FFmpeg and ffprobe executables.

This module intentionally imports only Python standard library modules so
callers can resolve media tools without pulling in numpy, torch, or other
heavy runtime dependencies.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

MediaToolName = Literal["ffmpeg", "ffprobe"]

_TOOL_ENV_VARS: dict[str, str] = {
    "ffmpeg": "NIRMAL_FFMPEG",
    "ffprobe": "NIRMAL_FFPROBE",
}
_FFMPEG_DIR_ENV_VAR = "NIRMAL_FFMPEG_DIR"
_LEGACY_WINDOWS_BIN_DIRS: tuple[Path, ...] = (
    Path(r"C:\ffmpeg\bin"),
    Path(r"D:\ffmpeg\bin"),
)


def managed_ffmpeg_bin_dirs(env: Mapping[str, str] | None = None) -> tuple[Path, ...]:
    """Return Nirmal Studio's managed standalone FFmpeg ``bin`` directories."""
    source = os.environ if env is None else env
    candidates: list[Path] = []
    local_app_data = (source.get("LOCALAPPDATA") or "").strip()
    if local_app_data:
        candidates.append(Path(local_app_data) / "Nirmal Studio" / "tools" / "ffmpeg" / "bin")
    app_data = (source.get("APPDATA") or "").strip()
    if app_data:
        candidates.append(Path(app_data) / "app.nirmal.studio" / "tools" / "ffmpeg" / "bin")

    seen: set[str] = set()
    unique: list[Path] = []
    for candidate in candidates:
        key = os.path.normcase(str(candidate))
        if key not in seen:
            seen.add(key)
            unique.append(candidate)
    return tuple(unique)


def _existing_file(path: Path) -> str | None:
    try:
        if path.is_file():
            return str(path)
    except OSError:
        return None
    return None


def _tool_candidates(directory: Path, tool: MediaToolName) -> tuple[Path, ...]:
    if os.name == "nt":
        return (directory / f"{tool}.exe", directory / tool)
    return (directory / tool, directory / f"{tool}.exe")


def _find_in_dir(directory: Path, tool: MediaToolName) -> str | None:
    for candidate in _tool_candidates(directory, tool):
        resolved = _existing_file(candidate)
        if resolved is not None:
            return resolved
    return None


def resolve_media_tool(
    tool: MediaToolName,
    *,
    env: Mapping[str, str] | None = None,
) -> str | None:
    """Resolve ``ffmpeg`` or ``ffprobe`` using Nirmal's unified lookup order.

    Precedence:
    1. Explicit environment override (``NIRMAL_FFMPEG`` / ``NIRMAL_FFPROBE``).
    2. ``NIRMAL_FFMPEG_DIR`` directory override.
    3. Nirmal Studio managed standalone tool directories under ``LOCALAPPDATA`` / ``APPDATA``.
    4. System ``PATH`` lookup via ``shutil.which``.
    5. Legacy Windows install paths (``C:\\ffmpeg\\bin``, ``D:\\ffmpeg\\bin``).
    """
    env_var = _TOOL_ENV_VARS.get(tool)
    if env_var is None:
        raise ValueError(f"Unsupported media tool: {tool!r}")

    source = os.environ if env is None else env

    explicit = (source.get(env_var) or "").strip()
    if explicit:
        resolved = _existing_file(Path(explicit))
        if resolved is not None:
            return resolved

    ffmpeg_dir = (source.get(_FFMPEG_DIR_ENV_VAR) or "").strip()
    if ffmpeg_dir:
        resolved = _find_in_dir(Path(ffmpeg_dir), tool)
        if resolved is not None:
            return resolved

    for bin_dir in managed_ffmpeg_bin_dirs(source):
        resolved = _find_in_dir(bin_dir, tool)
        if resolved is not None:
            return resolved

    which_result = shutil.which(tool) if env is None else shutil.which(tool, path=env.get("PATH", ""))
    if which_result:
        return which_result

    if os.name == "nt":
        for legacy_dir in _LEGACY_WINDOWS_BIN_DIRS:
            resolved = _existing_file(legacy_dir / f"{tool}.exe")
            if resolved is not None:
                return resolved

    return None
