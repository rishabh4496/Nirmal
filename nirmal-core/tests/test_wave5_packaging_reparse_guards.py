from __future__ import annotations

import ctypes
import json
import os
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import pytest


ROOT = Path(__file__).resolve().parents[2]
PACKAGING = ROOT / "packaging"
STAGE_SCRIPT = PACKAGING / "stage_core_bundle.ps1"
MANIFEST_SCRIPT = PACKAGING / "generate_update_manifest.ps1"
POWERSHELL = shutil.which("powershell.exe") or shutil.which("powershell")
IS_WINDOWS = os.name == "nt"


def _run_ps(script: Path, *args: str, cwd: Path = ROOT) -> subprocess.CompletedProcess[str]:
    assert POWERSHELL, "Windows PowerShell is required for packaging reparse guard tests"
    return subprocess.run(
        [POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@contextmanager
def _ntfs_junction(link_path: Path, target_path: Path) -> Iterator[Path]:
    assert IS_WINDOWS, "NTFS junctions require Windows"
    assert not link_path.exists(), f"Junction path already exists: {link_path}"
    mk = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link_path), str(target_path)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert mk.returncode == 0, f"mklink /J failed: {mk.stdout}\n{mk.stderr}"
    try:
        yield link_path
    finally:
        if os.path.lexists(link_path):
            subprocess.run(
                ["cmd", "/c", "rmdir", str(link_path)],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )


def _get_short_path(path: Path) -> str | None:
    if not IS_WINDOWS:
        return None
    buf = ctypes.create_unicode_buffer(1024)
    rc = ctypes.windll.kernel32.GetShortPathNameW(str(path), buf, len(buf))
    if rc == 0 or rc >= len(buf):
        return None
    short = buf.value
    if os.path.normcase(short) == os.path.normcase(str(path)):
        return None
    return short


def _build_minimal_fake_repo(base: Path) -> tuple[Path, Path, Path]:
    """Create a minimal repo layout suitable for running stage_core_bundle.ps1."""
    repo = base / "repo"
    (repo / "packaging").mkdir(parents=True)
    shutil.copy2(STAGE_SCRIPT, repo / "packaging" / "stage_core_bundle.ps1")
    shutil.copy2(PACKAGING / "validate_windows_assets.ps1", repo / "packaging" / "validate_windows_assets.ps1")
    (repo / "LICENSE").write_text("GPL-3.0-only\n", encoding="utf-8")
    (repo / "NOTICE.md").write_text("Notice\n", encoding="utf-8")

    scripts_dir = repo / "scripts"
    scripts_dir.mkdir()
    (scripts_dir / "setup_core.ps1").write_text("# setup\n", encoding="utf-8")
    (scripts_dir / "smoke_core_bootstrap.py").write_text("print('ok')\n", encoding="utf-8")

    core_dir = repo / "nirmal-core"
    models_dir = core_dir / "nirmal" / "models"
    models_dir.mkdir(parents=True)
    (core_dir / "pyproject.toml").write_text('[project]\nname = "nirmal-core"\nversion = "1.7.1"\n', encoding="utf-8")
    (core_dir / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    (core_dir / "README.md").write_text("# core\n", encoding="utf-8")
    (core_dir / "nirmal" / "__init__.py").write_text('__version__ = "1.7.1"\n', encoding="utf-8")
    (models_dir / "__init__.py").write_text("", encoding="utf-8")
    (models_dir / "downloader.py").write_text("", encoding="utf-8")
    (models_dir / "kukkiri_weights.py").write_text("", encoding="utf-8")

    return repo, core_dir, scripts_dir


@pytest.mark.skipif(not POWERSHELL, reason="Windows PowerShell is not available")
def test_w5_packaging_scripts_parse_cleanly_in_ps51() -> None:
    targets = [str(STAGE_SCRIPT).replace("'", "''"), str(MANIFEST_SCRIPT).replace("'", "''")]
    ps_list = ", ".join(f"'{t}'" for t in targets)
    cmd = (
        f"$errors = @(); foreach ($p in @({ps_list})) {{ "
        "$tokens = $null; $parseErrors = $null; "
        "[void][System.Management.Automation.Language.Parser]::ParseFile($p, [ref]$tokens, [ref]$parseErrors); "
        "if ($parseErrors.Count) { $errors += $parseErrors | ForEach-Object { \"${p}: $($_.Message)\" } } }; "
        "if ($errors.Count) { $errors; exit 1 }; Write-Output 'AST_OK'; exit 0"
    )
    res = subprocess.run(
        [POWERSHELL, "-NoProfile", "-Command", cmd],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert "AST_OK" in res.stdout


@pytest.mark.skipif(not (IS_WINDOWS and POWERSHELL), reason="Requires Windows NTFS junctions and PowerShell")
def test_w5_sec01_stage_core_rejects_output_dir_under_ancestor_junction(tmp_path: Path) -> None:
    target = tmp_path / "junction-target"
    nested_stage = target / "nested" / "nirmal-core-stage"
    nested_stage.mkdir(parents=True)
    sentinel = nested_stage / "keep.txt"
    sentinel.write_text("must not be deleted", encoding="utf-8")

    with _ntfs_junction(tmp_path / "out-junction", target) as junc:
        res_nested = _run_ps(STAGE_SCRIPT, "-OutputDir", str(junc / "nested"))
        assert res_nested.returncode != 0, "Expected staging under ancestor junction to fail"
        combined = res_nested.stdout + res_nested.stderr
        assert "reparse" in combined.casefold() or "junction" in combined.casefold(), combined
        assert sentinel.read_text(encoding="utf-8") == "must not be deleted"

        res_direct = _run_ps(STAGE_SCRIPT, "-OutputDir", str(junc))
        assert res_direct.returncode != 0, "Expected staging directly into junction to fail"
        assert "reparse" in (res_direct.stdout + res_direct.stderr).casefold()
        assert sentinel.read_text(encoding="utf-8") == "must not be deleted"


@pytest.mark.skipif(not (IS_WINDOWS and POWERSHELL), reason="Requires Windows NTFS junctions and PowerShell")
def test_w5_sec01_stage_core_rejects_stage_dir_junction_before_delete(tmp_path: Path) -> None:
    out_base = tmp_path / "out-base"
    out_base.mkdir()
    target = tmp_path / "victim-dir"
    target.mkdir()
    sentinel = target / "do-not-wipe.txt"
    sentinel.write_text("precious data", encoding="utf-8")

    with _ntfs_junction(out_base / "nirmal-core-stage", target):
        res = _run_ps(STAGE_SCRIPT, "-OutputDir", str(out_base))
        assert res.returncode != 0, "Expected stageDir junction to be rejected before Remove-Item -Recurse"
        assert "reparse" in (res.stdout + res.stderr).casefold()
        assert sentinel.exists() and sentinel.read_text(encoding="utf-8") == "precious data"


@pytest.mark.skipif(not (IS_WINDOWS and POWERSHELL), reason="Requires Windows NTFS junctions and PowerShell")
def test_w5_sec01_stage_core_rejects_dotdot_traversal_through_junction(tmp_path: Path) -> None:
    target = tmp_path / "jtarget"
    target.mkdir()
    safe_out = tmp_path / "safe-out"
    safe_out.mkdir()

    with _ntfs_junction(tmp_path / "jlink", target) as junc:
        traversal = f"{junc}\\..\\safe-out"
        res = _run_ps(STAGE_SCRIPT, "-OutputDir", traversal)
        assert res.returncode != 0, "Expected '..' traversal through junction to fail"
        assert "reparse" in (res.stdout + res.stderr).casefold()
        assert not (safe_out / "nirmal-core-stage").exists()


@pytest.mark.skipif(not (IS_WINDOWS and POWERSHELL), reason="Requires Windows NTFS junctions and PowerShell")
def test_w5_sec02_stage_core_rejects_junctioned_scripts_and_core_metadata(tmp_path: Path) -> None:
    repo, core_dir, scripts_dir = _build_minimal_fake_repo(tmp_path)
    fake_stage = repo / "packaging" / "stage_core_bundle.ps1"
    out_dir = tmp_path / "stage-out"

    # Case 1: scripts/ is an NTFS junction pointing outside the repo.
    external_scripts = tmp_path / "external-scripts"
    shutil.move(str(scripts_dir), str(external_scripts))
    with _ntfs_junction(scripts_dir, external_scripts):
        res = _run_ps(fake_stage, "-OutputDir", str(out_dir), cwd=repo)
        assert res.returncode != 0, "Expected junctioned scripts/ directory to be rejected"
        assert "reparse" in (res.stdout + res.stderr).casefold(), res.stdout + res.stderr
    shutil.move(str(external_scripts), str(scripts_dir))

    # Case 2: nirmal-core/ is an NTFS junction pointing outside the repo.
    external_core = tmp_path / "external-core"
    shutil.move(str(core_dir), str(external_core))
    with _ntfs_junction(core_dir, external_core):
        res = _run_ps(fake_stage, "-OutputDir", str(out_dir), cwd=repo)
        assert res.returncode != 0, "Expected junctioned nirmal-core/ directory to be rejected"
        assert "reparse" in (res.stdout + res.stderr).casefold(), res.stdout + res.stderr
    shutil.move(str(external_core), str(core_dir))


@pytest.mark.skipif(not (IS_WINDOWS and POWERSHELL), reason="Requires Windows PowerShell")
def test_w5_stage_core_succeeds_for_clean_non_junction_output(tmp_path: Path) -> None:
    out_dir = tmp_path / "clean-stage-out"
    res = _run_ps(STAGE_SCRIPT, "-OutputDir", str(out_dir))
    assert res.returncode == 0, res.stdout + res.stderr
    stage_dir = out_dir / "nirmal-core-stage"
    assert (stage_dir / "stage-manifest.json").is_file()
    assert (stage_dir / "nirmal-core" / "pyproject.toml").is_file()
    assert (stage_dir / "LICENSE").is_file()
    assert (stage_dir / "scripts" / "setup_core.ps1").is_file()
    assert (out_dir / "nirmal-core-stage.sha256").is_file()


@pytest.mark.skipif(not (IS_WINDOWS and POWERSHELL), reason="Requires Windows NTFS junctions and PowerShell")
def test_w5_sec03_manifest_rejects_output_under_ancestor_junction_into_assets(tmp_path: Path) -> None:
    assets_dir = tmp_path / "release-assets"
    assets_dir.mkdir()
    payload = assets_dir / "release.zip"
    payload.write_bytes(b"wave5 release fixture")

    with _ntfs_junction(tmp_path / "assets-alias", assets_dir) as junc:
        out_path = junc / "nested" / "update-manifest.json"
        res = _run_ps(
            MANIFEST_SCRIPT,
            "-Version",
            "1.7.1",
            "-PublishedAt",
            "2027-01-02T00:00:00Z",
            "-OutputPath",
            str(out_path),
            "-PortableZipPath",
            str(payload),
            "-PortableZipUrl",
            "https://updates.example.test/release.zip",
        )
        assert res.returncode != 0, "Expected manifest output under junction into assets dir to fail"
        assert "reparse" in (res.stdout + res.stderr).casefold(), res.stdout + res.stderr
        assert not (assets_dir / "nested").exists()
        assert not (assets_dir / "update-manifest.json").exists()


@pytest.mark.skipif(not (IS_WINDOWS and POWERSHELL), reason="Requires Windows NTFS junctions and PowerShell")
def test_w5_sec03_manifest_rejects_output_under_unrelated_junction(tmp_path: Path) -> None:
    assets_dir = tmp_path / "release-assets"
    assets_dir.mkdir()
    payload = assets_dir / "release.zip"
    payload.write_bytes(b"wave5 release fixture")
    other_target = tmp_path / "unrelated-out"
    other_target.mkdir()

    with _ntfs_junction(tmp_path / "other-junction", other_target) as junc:
        res = _run_ps(
            MANIFEST_SCRIPT,
            "-Version",
            "1.7.1",
            "-PublishedAt",
            "2027-01-02T00:00:00Z",
            "-OutputPath",
            str(junc / "update-manifest.json"),
            "-PortableZipPath",
            str(payload),
            "-PortableZipUrl",
            "https://updates.example.test/release.zip",
        )
        assert res.returncode != 0, "Expected manifest output under any ancestor junction to fail"
        assert "reparse" in (res.stdout + res.stderr).casefold(), res.stdout + res.stderr
        assert not (other_target / "update-manifest.json").exists()


@pytest.mark.skipif(not (IS_WINDOWS and POWERSHELL), reason="Requires Windows NTFS junctions and PowerShell")
def test_w5_sec03_manifest_rejects_assets_dir_under_ancestor_junction(tmp_path: Path) -> None:
    real_assets = tmp_path / "real-assets"
    real_assets.mkdir()
    payload = real_assets / "release.zip"
    payload.write_bytes(b"wave5 release fixture")
    out_path = tmp_path / "clean-out" / "update-manifest.json"

    with _ntfs_junction(tmp_path / "assets-junction", real_assets) as junc:
        res = _run_ps(
            MANIFEST_SCRIPT,
            "-Version",
            "1.7.1",
            "-PublishedAt",
            "2027-01-02T00:00:00Z",
            "-OutputPath",
            str(out_path),
            "-PortableZipPath",
            str(junc / "release.zip"),
            "-PortableZipUrl",
            "https://updates.example.test/release.zip",
        )
        assert res.returncode != 0, "Expected release asset under ancestor junction to fail"
        assert "reparse" in (res.stdout + res.stderr).casefold(), res.stdout + res.stderr
        assert not out_path.exists()


@pytest.mark.skipif(not (IS_WINDOWS and POWERSHELL), reason="Requires Windows NTFS junctions and PowerShell")
def test_w5_sec03_manifest_rejects_bootstrapper_metadata_under_ancestor_junction(tmp_path: Path) -> None:
    assets_dir = tmp_path / "release-assets"
    assets_dir.mkdir()
    payload = assets_dir / "release.zip"
    payload.write_bytes(b"wave5 release fixture")
    out_path = tmp_path / "clean-out" / "update-manifest.json"

    with _ntfs_junction(tmp_path / "meta-junction", assets_dir) as junc:
        meta_path = junc / "bootstrapper.json"
        res = _run_ps(
            MANIFEST_SCRIPT,
            "-Version",
            "1.7.1",
            "-PublishedAt",
            "2027-01-02T00:00:00Z",
            "-OutputPath",
            str(out_path),
            "-PortableZipPath",
            str(payload),
            "-PortableZipUrl",
            "https://updates.example.test/release.zip",
            "-BootstrapperMetadataPath",
            str(meta_path),
            "-RuntimeAssetsManifestPath",
            str(PACKAGING / "bootstrapper" / "runtime-assets.json"),
            "-ModelAssetsManifestPath",
            str(PACKAGING / "bootstrapper" / "model-assets.json"),
        )
        assert res.returncode != 0, "Expected bootstrapper metadata under junction to fail"
        assert "reparse" in (res.stdout + res.stderr).casefold(), res.stdout + res.stderr
        assert not (assets_dir / "bootstrapper.json").exists()


@pytest.mark.skipif(not (IS_WINDOWS and POWERSHELL), reason="Requires Windows NTFS junctions and PowerShell")
def test_w5_sec03_manifest_rejects_dotdot_traversal_through_junction(tmp_path: Path) -> None:
    assets_dir = tmp_path / "release-assets"
    assets_dir.mkdir()
    payload = assets_dir / "release.zip"
    payload.write_bytes(b"wave5 release fixture")
    out_dir = tmp_path / "clean-out"
    out_dir.mkdir()

    with _ntfs_junction(tmp_path / "assets-link", assets_dir) as junc:
        traversal = f"{junc}\\..\\clean-out\\update-manifest.json"
        res = _run_ps(
            MANIFEST_SCRIPT,
            "-Version",
            "1.7.1",
            "-PublishedAt",
            "2027-01-02T00:00:00Z",
            "-OutputPath",
            traversal,
            "-PortableZipPath",
            str(payload),
            "-PortableZipUrl",
            "https://updates.example.test/release.zip",
        )
        assert res.returncode != 0, "Expected '..' traversal through junction to fail"
        assert "reparse" in (res.stdout + res.stderr).casefold(), res.stdout + res.stderr
        assert not (out_dir / "update-manifest.json").exists()


@pytest.mark.skipif(not (IS_WINDOWS and POWERSHELL), reason="Requires Windows PowerShell")
def test_w5_sec03_manifest_rejects_direct_output_inside_assets_dir(tmp_path: Path) -> None:
    assets_dir = tmp_path / "release-assets-long-name"
    assets_dir.mkdir()
    payload = assets_dir / "release.zip"
    payload.write_bytes(b"wave5 release fixture")

    res = _run_ps(
        MANIFEST_SCRIPT,
        "-Version",
        "1.7.1",
        "-PublishedAt",
        "2027-01-02T00:00:00Z",
        "-OutputPath",
        str(assets_dir / "sub" / "update-manifest.json"),
        "-PortableZipPath",
        str(payload),
        "-PortableZipUrl",
        "https://updates.example.test/release.zip",
    )
    assert res.returncode != 0, "Expected manifest inside release-assets dir to fail"
    assert "outside the validated release asset folder" in (res.stdout + res.stderr).casefold()
    assert not (assets_dir / "sub").exists()

    short = _get_short_path(assets_dir)
    if short is not None:
        res_short = _run_ps(
            MANIFEST_SCRIPT,
            "-Version",
            "1.7.1",
            "-PublishedAt",
            "2027-01-02T00:00:00Z",
            "-OutputPath",
            f"{short}\\update-manifest.json",
            "-PortableZipPath",
            str(payload),
            "-PortableZipUrl",
            "https://updates.example.test/release.zip",
        )
        assert res_short.returncode != 0, "Expected 8.3 alias inside release-assets dir to fail"
        assert "outside the validated release asset folder" in (res_short.stdout + res_short.stderr).casefold()


@pytest.mark.skipif(not (IS_WINDOWS and POWERSHELL), reason="Requires Windows PowerShell")
def test_w5_sec03_manifest_succeeds_for_clean_non_junction_paths(tmp_path: Path) -> None:
    assets_dir = tmp_path / "release-assets"
    assets_dir.mkdir()
    payload = assets_dir / "release.zip"
    payload.write_bytes(b"wave5 release fixture")
    out_path = tmp_path / "manifest-out" / "update-manifest.json"

    res = _run_ps(
        MANIFEST_SCRIPT,
        "-Version",
        "1.7.1",
        "-PublishedAt",
        "2027-01-02T00:00:00Z",
        "-OutputPath",
        str(out_path),
        "-PortableZipPath",
        str(payload),
        "-PortableZipUrl",
        "https://updates.example.test/release.zip",
    )
    assert res.returncode == 0, res.stdout + res.stderr
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["schema_version"] == 1
    assert data["version"] == "1.7.1"
    assert set(data["assets"]) == {"portable_zip"}
