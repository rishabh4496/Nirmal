from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
PACKAGING = ROOT / "packaging"
POWERSHELL = shutil.which("powershell.exe") or shutil.which("powershell")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_asset_manifest(path: Path, expected_kind: str) -> dict:
    manifest = _read_json(path)
    assert set(manifest) == {"schema_version", "platform", "minimum_free_bytes", "assets"}
    assert manifest["schema_version"] == 1
    assert manifest["platform"] == "windows-x64"
    assert isinstance(manifest["minimum_free_bytes"], int)
    assert manifest["minimum_free_bytes"] > 0
    assert isinstance(manifest["assets"], list) and manifest["assets"]

    seen: set[str] = set()
    required_asset_keys = {
        "id",
        "kind",
        "version",
        "file_name",
        "url",
        "sha256",
        "size_bytes",
        "target_path",
        "archive_format",
        "required",
        "requires_acceptance",
    }
    optional_asset_keys = {"license_name", "license_url", "model_id"}
    for asset in manifest["assets"]:
        assert required_asset_keys <= set(asset)
        assert set(asset) <= required_asset_keys | optional_asset_keys
        assert asset["id"] not in seen
        seen.add(asset["id"])
        assert asset["kind"] == expected_kind
        assert isinstance(asset["version"], str) and asset["version"]
        assert Path(asset["file_name"]).name == asset["file_name"]
        assert isinstance(asset["url"], str) and asset["url"].startswith("https://")
        assert SHA256_RE.fullmatch(asset["sha256"])
        assert isinstance(asset["size_bytes"], int) and asset["size_bytes"] > 0
        assert ".." not in Path(asset["target_path"]).parts
        assert not Path(asset["target_path"]).is_absolute()
        assert asset["archive_format"] in {"zip", "wheel", "file"}
        assert isinstance(asset["required"], bool)
        assert isinstance(asset["requires_acceptance"], bool)
        if asset["requires_acceptance"]:
            assert asset.get("license_name")
            assert asset.get("license_url", "").startswith("https://")
    return manifest


def test_runtime_and_model_manifests_are_pinned_strict_https_catalogs() -> None:
    runtime = _validate_asset_manifest(PACKAGING / "bootstrapper" / "runtime-assets.json", "runtime")
    models = _validate_asset_manifest(PACKAGING / "bootstrapper" / "model-assets.json", "model")

    runtime_ids = {asset["id"] for asset in runtime["assets"]}
    assert {"python312-runtime", "tensorrt-rtx-cu13-libs", "ffmpeg-nvenc"} <= runtime_ids
    model_ids = {asset["model_id"] for asset in models["assets"]}
    assert {"yunet-face-router", "restormer-motion"} <= model_ids
    serialized_models = json.dumps(models, sort_keys=True).casefold()
    assert "recast" not in serialized_models


def test_bootstrapper_project_and_sources_cover_three_install_modes_and_preflight() -> None:
    bootstrapper = PACKAGING / "bootstrapper"
    project_path = bootstrapper / "NirmalBootstrapper.csproj"
    project = ET.parse(project_path).getroot()
    assert project.findtext("PropertyGroup/TargetFramework") == "net8.0-windows"
    assert project.findtext("PropertyGroup/UseWindowsForms") == "true"

    source = {path.name: path.read_text(encoding="utf-8") for path in bootstrapper.glob("*.cs")}
    assert {"Program.cs", "PreflightChecker.cs", "AssetManifest.cs", "BootstrapInstaller.cs", "OpticalPrismForm.cs"} <= source.keys()
    combined = "\n".join(source.values())
    for token in ("HttpRequestMessage", "Range", "SHA256", "payloads", "Patch", "reuse", "eta"):
        assert token.casefold() in combined.casefold()
    for token in ("nvidia-smi", "driver_model", "WDDM", "WebView2", "AvailableFreeSpace"):
        assert token.casefold() in source["PreflightChecker.cs"].casefold()
    form = source["OpticalPrismForm.cs"].casefold()
    assert "#090a0d" in form and "#22d3ee" in form and "bootstrapper-theme.json" in form
    for path in bootstrapper.glob("*.cs"):
        text = path.read_text(encoding="utf-8")
        assert text.count("{") == text.count("}"), f"unbalanced braces: {path.name}"


def test_inno_script_declares_dark_signed_x64_setup_and_cache_retention_prompt() -> None:
    script = (PACKAGING / "windows" / "nirmal.iss").read_text(encoding="utf-8")
    sections = re.findall(r"^\[([^]]+)\]", script, flags=re.MULTILINE)
    assert {"Setup", "Files", "Icons", "Run", "Code", "UninstallDelete"} <= set(sections)
    for token in (
        "Compression=lzma2/ultra64",
        "SolidCompression=yes",
        "x64compatible",
        "#090A0D",
        "SignToolCommand",
        "--mode=auto",
        "--mode=offline",
        "--mode=patch",
        "CurUninstallStepChanged",
        "trt_cache",
        "MsgBox",
    ):
        assert token.casefold() in script.casefold()


def _run_powershell(script: Path, *args: str) -> subprocess.CompletedProcess[str]:
    assert POWERSHELL, "Windows PowerShell is required for packaging script integration tests"
    return subprocess.run(
        [POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@pytest.mark.skipif(not POWERSHELL, reason="Windows PowerShell is not available")
def test_all_packaging_powershell_scripts_parse_with_zero_ast_errors() -> None:
    escaped_dir = str(PACKAGING).replace("'", "''")
    command = (
        "$files = @(Get-ChildItem -LiteralPath '"
        + escaped_dir
        + "' -Filter '*.ps1' -File); $errors = @(); "
        "foreach ($file in $files) { $tokens=$null; $parseErrors=$null; "
        "[void][System.Management.Automation.Language.Parser]::ParseFile($file.FullName, [ref]$tokens, [ref]$parseErrors); "
        "if ($parseErrors.Count) { $errors += $parseErrors | ForEach-Object { \"$($file.Name): $($_.Message)\" } } }; "
        "if ($errors.Count) { $errors; exit 1 }; Write-Output (\"Parsed {0} PowerShell scripts with 0 errors\" -f $files.Count); exit 0"
    )
    result = subprocess.run(
        [POWERSHELL, "-NoProfile", "-Command", command],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "0 errors" in result.stdout


@pytest.mark.skipif(not POWERSHELL, reason="Windows PowerShell is not available")
def test_manifest_generation_emits_app_schema_and_bootstrapper_reuse_sidecar(tmp_path: Path) -> None:
    release_dir = tmp_path / "release-assets"
    release_dir.mkdir()
    payload = release_dir / "release.zip"
    payload.write_bytes(b"stage4 release fixture")
    app_manifest = tmp_path / "update-manifest.json"
    bootstrapper_manifest = tmp_path / "update-manifest.bootstrapper.json"
    runtime_path = PACKAGING / "bootstrapper" / "runtime-assets.json"
    model_path = PACKAGING / "bootstrapper" / "model-assets.json"

    result = _run_powershell(
        PACKAGING / "generate_update_manifest.ps1",
        "-Version",
        "1.7.1",
        "-PublishedAt",
        "2027-01-02T00:00:00Z",
        "-OutputPath",
        str(app_manifest),
        "-PortableZipPath",
        str(payload),
        "-PortableZipUrl",
        "https://updates.example.test/nirmal-core.zip",
        "-BootstrapperMetadataPath",
        str(bootstrapper_manifest),
        "-RuntimeAssetsManifestPath",
        str(runtime_path),
        "-ModelAssetsManifestPath",
        str(model_path),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    app_json = _read_json(app_manifest)
    assert set(app_json) == {"schema_version", "version", "published_at", "release_notes", "min_supported_version", "assets"}
    sidecar = _read_json(bootstrapper_manifest)
    assert sidecar["schema_version"] == 1
    assert sidecar["reuse_if_verified"] is True
    assert {asset["id"] for asset in sidecar["assets"]} == {
        asset["id"] for path in (runtime_path, model_path) for asset in _read_json(path)["assets"]
    }


@pytest.mark.skipif(not POWERSHELL, reason="Windows PowerShell is not available")
def test_offline_stager_validates_dry_run_and_creates_manifest_sums(tmp_path: Path) -> None:
    payload_dir = tmp_path / "source-payloads"
    payload_dir.mkdir()
    payload = payload_dir / "fixture.zip"
    payload.write_bytes(b"offline payload fixture")
    digest = hashlib.sha256(payload.read_bytes()).hexdigest()
    manifest_template = {
        "schema_version": 1,
        "platform": "windows-x64",
        "minimum_free_bytes": 128,
        "assets": [
            {
                "id": "fixture-runtime",
                "kind": "runtime",
                "version": "1.0",
                "file_name": payload.name,
                "url": "https://assets.example.test/fixture.zip",
                "sha256": digest,
                "size_bytes": payload.stat().st_size,
                "target_path": "runtime/fixture",
                "archive_format": "zip",
                "required": True,
                "requires_acceptance": False,
            }
        ],
    }
    runtime_manifest = tmp_path / "runtime-assets.json"
    model_manifest = tmp_path / "model-assets.json"
    runtime_manifest.write_text(json.dumps(manifest_template), encoding="utf-8")
    model_manifest.write_text(
        json.dumps({**manifest_template, "assets": [{**manifest_template["assets"][0], "id": "fixture-model", "kind": "model", "model_id": "fixture-model"}]}),
        encoding="utf-8",
    )
    destination = tmp_path / "offline-bundle"
    args = (
        "-PayloadDirectory",
        str(payload_dir),
        "-OutputDirectory",
        str(destination),
        "-RuntimeManifestPath",
        str(runtime_manifest),
        "-ModelManifestPath",
        str(model_manifest),
    )

    dry_run = _run_powershell(PACKAGING / "stage_offline_bundle.ps1", *args, "-DryRun")
    assert dry_run.returncode == 0, dry_run.stdout + dry_run.stderr
    assert not destination.exists()

    validate_only = _run_powershell(PACKAGING / "stage_offline_bundle.ps1", *args, "-ValidateOnly")
    assert validate_only.returncode == 0, validate_only.stdout + validate_only.stderr
    assert not destination.exists()

    staged = _run_powershell(PACKAGING / "stage_offline_bundle.ps1", *args)
    assert staged.returncode == 0, staged.stdout + staged.stderr
    assert (destination / "payloads" / payload.name).read_bytes() == payload.read_bytes()
    assert (destination / "runtime-assets.json").is_file()
    assert (destination / "model-assets.json").is_file()
    sums = (destination / "SHA256SUMS").read_text(encoding="utf-8")
    assert f"{digest}  payloads/{payload.name}" in sums


def test_optical_prism_pack_catalog_and_runtime_dependencies_are_pinned() -> None:
    path = PACKAGING / "bootstrapper"
    models = _validate_asset_manifest(path / "model-assets.json", "model")["assets"]
    runtime = _validate_asset_manifest(path / "runtime-assets.json", "runtime")["assets"]
    assert len({item["file_name"].casefold() for item in runtime + models}) == len(runtime + models)
    assert len({item["target_path"].casefold() for item in models}) == len(models)
    assert all(item["target_path"].startswith("models/") for item in models)
    assert {a["model_id"] for a in models} >= {
        "kiyo-v4", "rfdetr-seg-medium", "fast.span", "kiyo-ltx-v1.2", "restormer-motion",
        "fast.realplksr", "codeformer-face", "gfpgan-v1.4", "faster-whisper-small", "fast.realesrgan-x4plus",
    }
    assert {a["model_id"] for a in models if a["requires_acceptance"]} == {
        "codeformer-face", "gfpgan-v1.4", "kiyo-ltx-v1.2",
    }
    assert sum(a["model_id"] == "faster-whisper-small" for a in models) == 5
    assert sum(a["model_id"] == "kiyo-ltx-v1.2" for a in models) == 8
    assert {a["id"] for a in runtime} >= {"wheel-onnxruntime-gpu", "wheel-fastapi", "wheel-spandrel", "torch-cu130"}
    lock = (ROOT / "nirmal-core" / "uv.lock").read_text(encoding="utf-8")
    for asset in runtime:
        if asset["id"].startswith("wheel-"):
            assert asset["url"] in lock and asset["sha256"] in lock
    source = ROOT / "nirmal-core" / "nirmal"
    pins = "\n".join(
        (source / name).read_text(encoding="utf-8")
        for name in ("api/registry.py", "upscale/registry.py", "subtitles/engine.py")
    )
    for asset in models:
        assert asset["sha256"] in pins, asset["id"]


def test_wpf_window_resources_installer_modes_and_preview_exports() -> None:
    path = PACKAGING / "bootstrapper"
    assert ET.parse(path / "NirmalBootstrapper.csproj").findtext("PropertyGroup/UseWPF") == "true"
    xaml = ET.parse(path / "ui" / "SetupWindow.xaml")
    ET.parse(path / "ui" / "Theme.xaml")
    names = {e.get("{http://schemas.microsoft.com/winfx/2006/xaml}Name") for e in xaml.iter()}
    assert names >= {
        "WelcomeSlot", "OptionsSlot", "InstallSlot", "FailedSlot", "FinishedSlot", "Dialog", "Prism",
        "StageList", "DownloadList", "Terminal", "Graph", "Pause", "Limit", "AdoptPath", "Restricted",
        "Starter", "Pro", "Full", "Custom", "KeepCache", "Mirror", "Readiness", "WelcomeGpu", "OptionsGpu",
    }
    for name in ("compile_bootstrapper.ps1", "build.ps1", "tests/run.ps1"):
        assert (path / name).is_file()
    script = (PACKAGING / "windows" / "nirmal.iss").read_text(encoding="utf-8")
    for token in ("IncludeRuntime", "IncludeOfflineModels", "IsPatch", "IsBootstrapMode", "param:MODELDIR",
                  "Utf8Encode", "models.path", "initial-model-picks.txt", "nirmal-core-runtime"):
        assert token in script
    for screen in ("01-welcome", "02-options", "03-options-extras", "05-installing", "10-finished"):
        preview = PACKAGING / "windows" / "art" / "previews" / f"{screen}@100.png"
        data = preview.read_bytes()
        assert data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) > 4096
        assert int.from_bytes(data[16:20], "big") >= 760 and int.from_bytes(data[20:24], "big") >= 480
