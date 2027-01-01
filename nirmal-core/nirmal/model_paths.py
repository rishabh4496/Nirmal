"""Where downloaded model weights live.

One answer for the Model Hub, the subtitle engine and the scanners, so a
download made by one launch of the core is still found by the next.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

CORE_ROOT = Path(__file__).resolve().parents[1]


def default_models_root(core_root: Path = CORE_ROOT, environ: Mapping[str, str] | None = None) -> Path:
    """``NIRMAL_MODELS_ROOT``, else a source checkout's tree, else per-user app data."""
    env = os.environ if environ is None else environ
    configured = env.get("NIRMAL_MODELS_ROOT", "").strip()
    if configured:
        return Path(configured)
    # The installed app also runs this source tree (pyproject.toml included), from a
    # packaged payload inside an install folder that every update replaces.
    installed = "site-packages" in core_root.parts or (core_root.parent / "stage-manifest.json").is_file()
    if not installed and (core_root / "pyproject.toml").is_file():
        return core_root / "models"
    local_app_data = env.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        return Path(local_app_data) / "Nirmal" / "models"
    return Path.home() / ".nirmal" / "models"
