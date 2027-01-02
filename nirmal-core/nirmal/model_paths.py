"""Where downloaded model weights live.

One answer for the Model Hub, the subtitle engine and the scanners, so a
download made by one launch of the core is still found by the next.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

CORE_ROOT = Path(__file__).resolve().parents[1]


def models_path_root(environ: Mapping[str, str] | None = None) -> Path | None:
    """Read the legacy per-user model-root pointer when it targets a local directory."""
    env = os.environ if environ is None else environ
    local_app_data = env.get("LOCALAPPDATA", "").strip()
    if not local_app_data:
        return None
    pointer = Path(local_app_data) / "Nirmal" / "models.path"
    try:
        value = pointer.read_text(encoding="utf-8-sig").strip().strip('"')
    except OSError:
        return None
    if not value:
        return None
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = pointer.parent / candidate
    try:
        return candidate if candidate.is_dir() else None
    except OSError:
        return None


def default_models_root(core_root: Path = CORE_ROOT, environ: Mapping[str, str] | None = None) -> Path:
    """Use explicit config, then a valid legacy pointer, then the standard local root."""
    env = os.environ if environ is None else environ
    configured = env.get("NIRMAL_MODELS_ROOT", "").strip()
    if configured:
        return Path(configured)
    pointed = models_path_root(env)
    if pointed is not None:
        return pointed
    # The installed app also runs this source tree (pyproject.toml included), from a
    # packaged payload inside an install folder that every update replaces.
    installed = "site-packages" in core_root.parts or (core_root.parent / "stage-manifest.json").is_file()
    if not installed and (core_root / "pyproject.toml").is_file():
        return core_root / "models"
    local_app_data = env.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        return Path(local_app_data) / "Nirmal" / "models"
    return Path.home() / ".nirmal" / "models"
