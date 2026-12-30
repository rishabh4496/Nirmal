from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import nirmal.engines.kiyo_v4_engine as kiyo_v4
from nirmal.engines.ltx_protocol import LtxWorkerError


def test_module_import_is_lazy_for_torch_and_numpy() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    code = (
        "import sys; import nirmal.engines.kiyo_v4_engine; "
        "print(','.join(sorted(name for name in ('torch', 'numpy', 'safetensors') if name in sys.modules)))"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root / "nirmal-core")
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == ""


def test_registry_pinned_weights_fail_closed_when_missing_or_corrupt(tmp_path: Path) -> None:
    missing = kiyo_v4.check_kiyo_v4_availability(tmp_path / "missing")
    assert not missing.available
    assert missing.code == "weights_unavailable"

    weights = tmp_path / "v4" / "restorer.safetensors"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"not a verified checkpoint")
    corrupt = kiyo_v4.check_kiyo_v4_availability(tmp_path)
    assert not corrupt.available
    assert corrupt.code == "weights_unavailable"
    assert "byte-size mismatch" in (corrupt.reason or "")

    request = bytes(3 * 8 * 8)
    for path in (tmp_path / "missing" / "v4" / "restorer.safetensors", weights):
        client = kiyo_v4.KiyoV4WorkerClient(weights_path=path, device="cpu")
        with pytest.raises(LtxWorkerError) as exc_info:
            client.restore(request, crops_shape=(1, 8, 8, 3), crops_dtype="uint8")
        assert exc_info.value.code == "weights_unavailable"


def _small_verified_checkpoint(monkeypatch: pytest.MonkeyPatch, path: Path) -> None:
    import torch
    from safetensors.torch import save_file

    model = kiyo_v4.BasicVSRPlusPlusNet(mid_channels=16, num_blocks=1, is_low_res_input=False)
    state = {key: value.detach().cpu().contiguous() for key, value in model.state_dict().items()}
    save_file(state, str(path))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(
        kiyo_v4,
        "_restorer_artifact",
        lambda: SimpleNamespace(
            expected_bytes=path.stat().st_size,
            sha256=digest,
            relative_path="v4/restorer.safetensors",
        ),
    )
    del state, model, torch


def test_worker_client_restores_tiny_real_state_dict_on_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    weights = tmp_path / "v4" / "restorer.safetensors"
    weights.parent.mkdir(parents=True)
    _small_verified_checkpoint(monkeypatch, weights)
    crops = np.zeros((1, 256, 256, 3), dtype=np.uint8)
    crops[0, :, :, 0] = np.arange(256, dtype=np.uint8)[None, :]
    client = kiyo_v4.KiyoV4WorkerClient(
        weights_path=weights,
        device="cpu",
        model_config={"mid_channels": 16, "num_blocks": 1, "is_low_res_input": False},
        chunk_frames=1,
        overlap_frames=0,
    )

    result = client.restore(
        crops.tobytes(),
        crops_shape=tuple(crops.shape),
        crops_dtype="uint8",
        input_color_order="RGB",
        output_color_order="RGB",
        strength=1.0,
    )

    assert result.shape == tuple(crops.shape)
    assert result.dtype == "uint8"
    assert result.color_order == "RGB"
    assert len(result.data) == crops.size
    assert result.sha256 == hashlib.sha256(result.data).hexdigest()
    assert result.runtime["engine"] == "kiyo-v4-basicvsrpp-native"
    assert result.runtime["device"] == "cpu"
    assert result.runtime["checkpoint_sha256"] == hashlib.sha256(weights.read_bytes()).hexdigest()


def test_real_v4_weights_strict_load_and_forward_when_present() -> None:
    weights = Path(r"F:\Nirmal\nirmal-core\models\restoration\v4\restorer.safetensors")
    if not weights.is_file():
        pytest.skip("verified local Kiyo v4 restorer checkpoint is not present")

    import numpy as np

    crops = np.zeros((1, 256, 256, 3), dtype=np.uint8)
    client = kiyo_v4.KiyoV4WorkerClient(
        weights_path=weights,
        device="cpu",
        chunk_frames=1,
        overlap_frames=0,
    )
    result = client.restore(
        crops,
        crops_shape=tuple(crops.shape),
        crops_dtype="uint8",
        input_color_order="RGB",
        output_color_order="RGB",
    )
    assert result.shape == tuple(crops.shape)
    assert result.sha256 == hashlib.sha256(result.data).hexdigest()


def test_setup_script_parses_in_windows_powershell_51() -> None:
    if os.name != "nt":
        pytest.skip("Windows PowerShell 5.1 parser validation runs on Windows")
    powershell = shutil.which("powershell.exe")
    assert powershell is not None, "Windows PowerShell 5.1 is required for this parser check"
    repo_root = Path(__file__).resolve().parents[2]
    script = (repo_root / "scripts" / "setup_ltx_worker.ps1").resolve()
    command = (
        "$tokens=$null; $errors=$null; "
        "[System.Management.Automation.Language.Parser]::ParseFile($env:NIRMAL_SCRIPT_PATH, "
        "[ref]$tokens, [ref]$errors) | Out-Null; "
        "if ($errors.Count -gt 0) { $errors | ForEach-Object { Write-Error $_ }; exit 1 }; "
        "Write-Output 'PowerShell parse OK'"
    )
    env = dict(os.environ)
    env["NIRMAL_SCRIPT_PATH"] = str(script)
    result = subprocess.run(
        [powershell, "-NoProfile", "-NonInteractive", "-Command", command],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    assert "PowerShell parse OK" in result.stdout
