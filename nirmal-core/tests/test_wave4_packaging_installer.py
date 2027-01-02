from __future__ import annotations

import json
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
PACKAGING = ROOT / "packaging"
BOOTSTRAPPER = PACKAGING / "bootstrapper"
ISS_PATH = PACKAGING / "windows" / "nirmal.iss"
LICENSE_PATH = ROOT / "licenses" / "INSTALLER_LICENSE.txt"
README_PATH = PACKAGING / "README.md"
VALIDATOR_PATH = PACKAGING / "validate_windows_assets.ps1"
PREVIEWS_DIR = PACKAGING / "windows" / "art" / "previews"
POWERSHELL = shutil.which("powershell.exe") or shutil.which("powershell")
ISCC = Path(r"C:\Users\rishr\AppData\Local\Programs\Antigravity IDE\resources\app\node_modules\innosetup\bin\ISCC.exe")


def test_w4_ins_01_and_05_readiness_tensorrt_rtx_and_runtime_config_merge() -> None:
    text = (BOOTSTRAPPER / "Readiness.cs").read_text(encoding="utf-8")
    for token in (
        '"tensorrt_rtx"',
        '"tensorrt_rtx_libs"',
        '"tensorrt_libs"',
        '"tensorrt"',
        "ConnectStudioConfig",
        "pythonExecutable",
        "weightsRoots",
        "ltxWorkerPython",
    ):
        assert token in text, f"Missing {token} in Readiness.cs"


def test_w4_ins_02_and_12_program_mutex_unhandled_logging_and_options_focus() -> None:
    program = (BOOTSTRAPPER / "Program.cs").read_text(encoding="utf-8")
    assert r'Local\NirmalOnlineSetup' in program
    assert "DispatcherUnhandledException" in program
    assert "LogSetupFailure" in program
    assert "Console.Error.WriteLine" in program
    assert "setup.log" in program
    assert "!demo" in program

    setup_window = (BOOTSTRAPPER / "ui" / "SetupWindow.cs").read_text(encoding="utf-8")
    assert 'Part("Install").IsEnabled ? "Install" : "Starter"' in setup_window


def test_w4_ins_04_catalog_honesty_and_no_fake_hashes() -> None:
    runtime = json.loads((BOOTSTRAPPER / "runtime-assets.json").read_text(encoding="utf-8"))
    models = json.loads((BOOTSTRAPPER / "model-assets.json").read_text(encoding="utf-8"))
    sha_re = re.compile(r"^[0-9a-f]{64}$")
    for asset in runtime["assets"] + models["assets"]:
        assert sha_re.fullmatch(asset["sha256"]), asset["id"]
        assert asset["sha256"] != "0" * 64
    manifest_cs = (BOOTSTRAPPER / "AssetManifest.cs").read_text(encoding="utf-8")
    assert "runtime extra" in manifest_cs.casefold()


def test_w4_ins_06_08_15_inno_dark_contrast_uninstall_and_patch_checks() -> None:
    iss = ISS_PATH.read_text(encoding="utf-8")
    for control in (
        "WizardForm.LicenseMemo.Color := $001C1512;",
        "WizardForm.ReadyMemo.Color := $001C1512;",
        "WizardForm.InfoBeforeMemo.Color := $001C1512;",
        "WizardForm.InfoAfterMemo.Color := $001C1512;",
        "WizardForm.DirEdit.Color := $001C1512;",
        "WizardForm.GroupEdit.Color := $001C1512;",
        "WizardForm.LicenseMemo.Font.Color := clWhite;",
        "WizardForm.ReadyMemo.Font.Color := clWhite;",
        "WizardForm.InfoBeforeMemo.Font.Color := clWhite;",
        "WizardForm.InfoAfterMemo.Font.Color := clWhite;",
    ):
        assert control in iss, f"Missing dark contrast rule: {control}"
    assert "bootstrap-state.json.*.tmp" in iss
    assert "RegQueryStringValue(HKLM, Key, 'InstallLocation'" in iss
    assert "Invalid /MODELDIR path" in iss
    assert "IsSafeCacheDeletePath" in iss
    assert "CustomModels := ReadModelPath;" in iss
    assert "DeleteFile(DataDir + '\\models.path');" in iss
    assert "DeleteFile(DataDir + '\\initial-model-picks.txt');" in iss
    assert "DeleteFile(DataDir + '\\bootstrap-state.json');" in iss
    assert "DeleteMatchingFiles(DataDir, 'bootstrap-state.json.*.tmp');" in iss


def test_w4_ins_07_09_10_11_13_14_16_installer_polish_and_docs() -> None:
    installer = (BOOTSTRAPPER / "BootstrapInstaller.cs").read_text(encoding="utf-8")
    assert "UniqueBytes(" in installer
    assert "QuarantineCorrupt(" in installer
    assert "Move the mismatched cache file before retrying" not in installer
    assert "The selected cache contains another pack" not in installer

    transfer = (BOOTSTRAPPER / "Transfer.cs").read_text(encoding="utf-8")
    assert "SmoothSpeed(" in transfer

    form = (BOOTSTRAPPER / "OpticalPrismForm.cs").read_text(encoding="utf-8")
    assert "ThemeAccents" in form
    assert "Key.Escape" in form
    assert "backgroundVoid ??" not in form
    assert "#090a0d" in form.casefold() and "#22d3ee" in form.casefold()

    xaml = (BOOTSTRAPPER / "ui" / "SetupWindow.xaml").read_text(encoding="utf-8")
    assert 'GlassFrameThickness="0,0,0,1"' in xaml
    assert 'CaptionHeight="40"' in xaml
    assert 'WindowStyle="None"' not in xaml

    options_cs = (BOOTSTRAPPER / "ui" / "Options.cs").read_text(encoding="utf-8")
    assert '+ " models"' in options_cs

    license_txt = LICENSE_PATH.read_text(encoding="utf-8")
    assert "LGPL shared build" in license_txt
    assert "NVIDIA TensorRT-RTX" in license_txt
    assert "offline installer bundles may stage selected model" in license_txt
    assert "Gyan.dev release-essentials" not in license_txt

    validator = VALIDATOR_PATH.read_text(encoding="utf-8")
    assert "UseWPF" in validator and "UseWindowsForms" in validator

    readme = README_PATH.read_text(encoding="utf-8")
    assert "1.7.1" in readme
    assert "tensorrt_rtx" in readme

    csproj = ET.parse(BOOTSTRAPPER / "NirmalBootstrapper.csproj").getroot()
    assert csproj.findtext("PropertyGroup/UseWPF") == "true"


def test_w4_previews_present_and_valid_png() -> None:
    for name in ("01-welcome", "02-options", "03-options-extras", "05-installing", "10-finished"):
        path = PREVIEWS_DIR / f"{name}@100.png"
        data = path.read_bytes()
        assert data.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(data) > 4096
        assert int.from_bytes(data[16:20], "big") >= 760
        assert int.from_bytes(data[20:24], "big") >= 480


@pytest.mark.skipif(not ISCC.is_file(), reason="Inno Setup ISCC.exe not available")
def test_w4_inno_setup_compiles_cleanly(tmp_path: Path) -> None:
    stage_dir = tmp_path / "stage"
    core_dir = tmp_path / "core"
    out_dir = tmp_path / "out"
    stage_dir.mkdir()
    core_dir.mkdir()
    out_dir.mkdir()
    (stage_dir / "NirmalBootstrapper.exe").write_bytes(b"MZ" + b"\x00" * 1024)
    studio_exe = tmp_path / "nirmal-studio.exe"
    studio_exe.write_bytes(b"MZ" + b"\x00" * 1024)
    (core_dir / "stage-manifest.json").write_text('{"schema_version":2}', encoding="utf-8")

    result = subprocess.run(
        [
            str(ISCC),
            "/Q",
            f"/O{out_dir}",
            f"/DStageDir={stage_dir}",
            f"/DStudioExe={studio_exe}",
            f"/DCoreStage={core_dir}",
            str(ISS_PATH),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
