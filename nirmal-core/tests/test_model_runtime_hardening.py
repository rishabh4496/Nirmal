from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from nirmal.engines import LtxWorkerClient, LtxWorkerConfig, LtxWorkerErrorCode


def _write_placeholder_layout(weights_root: Path) -> None:
    """Satisfy read-only layout checks without presenting model weights."""
    version = "ltx-v1.2"
    version_dir = weights_root / version
    shared_dir = weights_root / "shared" / "ltx-2.5-22b-distilled"
    version_dir.mkdir(parents=True)
    shared_dir.mkdir(parents=True)
    for path in (
        shared_dir / "ltx-transformer.safetensors",
        shared_dir / "ltx-vae.safetensors",
        shared_dir / "ltx-prompt.safetensors",
        version_dir / f"{version}-lora.safetensors",
    ):
        path.write_bytes(b"placeholder-layout-only")


def test_ltx_readiness_rejects_interpreter_without_runtime_import(tmp_path: Path) -> None:
    if importlib.util.find_spec("kukkiri") is not None:
        pytest.skip("The current interpreter has Kukkiri; use an interpreter without it for this regression.")

    weights_root = tmp_path / "weights"
    _write_placeholder_layout(weights_root)
    client = LtxWorkerClient(
        LtxWorkerConfig(
            enabled=True,
            python_executable=sys.executable,
            weights_root=weights_root,
            cache_root=tmp_path / "cache",
            temp_root=tmp_path / "temp",
        )
    )

    availability = client.check_availability()

    assert availability.available is False
    assert availability.code == LtxWorkerErrorCode.RUNTIME_UNAVAILABLE.value
    assert "No module named 'kukkiri'" in (availability.reason or "")
    assert availability.weights_dir == str(weights_root / "ltx-v1.2")
    assert list((tmp_path / "temp").glob("ltx_*")) == []

