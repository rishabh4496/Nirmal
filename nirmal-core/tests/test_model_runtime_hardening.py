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


def _client_for_entrypoint(tmp_path: Path, entrypoint: str, *, timeout: float = 2.0) -> LtxWorkerClient:
    weights_root = tmp_path / "weights"
    _write_placeholder_layout(weights_root)
    script = tmp_path / "runtime_entry.py"
    script.write_text(entrypoint, encoding="utf-8")
    return LtxWorkerClient(
        LtxWorkerConfig(
            enabled=True,
            python_executable=sys.executable,
            entry_script=script,
            weights_root=weights_root,
            cache_root=tmp_path / "cache",
            temp_root=tmp_path / "temp",
            runtime_probe_timeout_seconds=timeout,
            kill_grace_seconds=0.1,
        )
    )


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


def test_runtime_readiness_requires_success_marker_from_configured_entrypoint(tmp_path: Path) -> None:
    client = _client_for_entrypoint(
        tmp_path,
        "import sys\nprint('NIRMAL_LTX_RUNTIME_READY')\n",
    )

    availability = client.check_availability()

    assert availability.available is True
    assert availability.code is None
    assert availability.reason is None
    assert list((tmp_path / "temp").glob("ltx_probe_*")) == []


def test_zero_exit_without_success_marker_is_not_ready(tmp_path: Path) -> None:
    client = _client_for_entrypoint(tmp_path, "print('import check did not run')\n")

    availability = client.check_availability()

    assert availability.available is False
    assert availability.code == LtxWorkerErrorCode.RUNTIME_UNAVAILABLE.value
    assert "without its readiness marker" in (availability.reason or "")
    assert list((tmp_path / "temp").glob("ltx_probe_*")) == []


def test_runtime_probe_timeout_is_bounded_and_cleans_private_temp_dir(tmp_path: Path) -> None:
    client = _client_for_entrypoint(tmp_path, "import time\ntime.sleep(20)\n", timeout=0.2)

    availability = client.check_availability()

    assert availability.available is False
    assert availability.code == LtxWorkerErrorCode.RUNTIME_UNAVAILABLE.value
    assert "timed out after 0.20 seconds" in (availability.reason or "")
    assert list((tmp_path / "temp").glob("ltx_probe_*")) == []

