# Wave 5 Packaging Staging & Update-Manifest Security Hardening (`W5-SEC-01`..`W5-SEC-03`)

Branch: `t3/wave-5-fix-packaging-staging-update`  
Role: `W5-FIX-HELIUM-1`

## Summary of Changes

- **`W5-SEC-01`** (`packaging/stage_core_bundle.ps1`):
  - Added `Assert-NoReparseInLineage` which walks every existing path component from the drive root down to the target (including raw un-collapsed segments when a rooted path contains `..`) and checks both `(Get-Item -LiteralPath $step -Force).Attributes` and `[System.IO.File]::GetAttributes($step)` for `[System.IO.FileAttributes]::ReparsePoint`.
  - Called `Assert-NoReparseInLineage` on `$OutputDir` (when non-empty), `$stageBase`, and `$stageDir` before any `Remove-Item -LiteralPath $stageDir -Recurse -Force` or `New-Item` call (and re-checked `$stageDir` immediately before `Remove-Item`, plus `$zipDir` / `$zipPath` in `-CreateZip`).
- **`W5-SEC-02`** (`packaging/stage_core_bundle.ps1`):
  - Added `Assert-NoReparseWithinRoot` which verifies a source path resolves inside the repository root, checks the root itself with `Assert-NotReparsePoint`, and inspects every path component inside the repository down to the leaf file for `[System.IO.FileAttributes]::ReparsePoint`.
  - Applied `Assert-NoReparseWithinRoot` to `$coreDir`, `$initFile`, all allowlisted core metadata files (`pyproject.toml`, `uv.lock`, `README.md`), legal files (`LICENSE`, `NOTICE.md`), bootstrap scripts (`setup_core.ps1`, `smoke_core_bootstrap.py`), `$packageSrc` (`nirmal-core/nirmal`), and `$modelsSrc` (`nirmal-core/nirmal/models`) before reading or copying them.
- **`W5-SEC-03`** (`packaging/generate_update_manifest.ps1`):
  - Added `Assert-NoReparseInLineage` and checked raw and resolved paths for release asset files (`-NsisPath`, `-PortableZipPath`), their parent asset directories, bootstrapper asset manifest inputs (`-RuntimeAssetsManifestPath`, `-ModelAssetsManifestPath`), `-OutputPath` / `$outDir`, and `-BootstrapperMetadataPath` / `$metadataDir` (including post-`New-Item` re-checks before writing).
  - Added `Resolve-PhysicalPath` (Win32 `CreateFileW` + `GetFinalPathNameByHandleW` with `FILE_FLAG_BACKUP_SEMANTICS`, walking up to the nearest existing ancestor when the leaf does not exist yet and safely preserving drive-root `X:\` syntax) and `Assert-OutsideAssetDirectories` to enforce physical path containment for both `OutputPath` and `BootstrapperMetadataPath`, plus physical path equality comparison between the two outputs.
- **Tests** (`nirmal-core/tests/test_wave5_packaging_reparse_guards.py`):
  - Added 13 tests exercising real Windows NTFS junctions (`cmd /c mklink /J`, removed with `cmd /c rmdir` in `finally`), `..` traversal through junctions, ancestor and leaf junctions on `stage_core_bundle.ps1` and `generate_update_manifest.ps1`, junctioned `scripts/` and `nirmal-core/` allowlist source directories in a minimal fake repo, direct containment (and 8.3 short-path check when enabled on the temp volume), PowerShell 5.1 AST parsing, and clean non-junction staging and manifest generation success.

## Changed Files

- `packaging/stage_core_bundle.ps1`
- `packaging/generate_update_manifest.ps1`
- `nirmal-core/tests/test_wave5_packaging_reparse_guards.py` (new)
- `docs/handoffs/s6-wave5-packaging-security-fixes.md` (new)

## Verification Results

1. PowerShell 5.1 AST parse check on `packaging\stage_core_bundle.ps1` and `packaging\generate_update_manifest.ps1` — **exit 0**:
   - `AST OK: packaging\stage_core_bundle.ps1 (0 errors)`
   - `AST OK: packaging\generate_update_manifest.ps1 (0 errors)`
2. `F:\Nirmal\.venv\Scripts\python.exe -m pytest -q nirmal-core/tests/test_packaging_stage4.py nirmal-core/tests/test_wave4_packaging_installer.py nirmal-core/tests/test_wave5_packaging_reparse_guards.py` — **exit 0**:
   - `28 passed in 12.01s`
3. `git diff --check` — **exit 0** (no whitespace or conflict-marker errors).
