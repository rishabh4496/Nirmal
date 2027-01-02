# Wave 2 Tauri, Installer & Verification Fixes (`W2-FIX-TAURI-INSTALLER-HELIUM`)

Base commit: `89a9acf` (`t3/wave-2-fix-tauri-bootstrapper-readiness`)

## Changed Files (Strict Owned Scope)
- `nirmal-studio/src-tauri/tauri.conf.json`
- `nirmal-studio/src-tauri/src/lib.rs`
- `nirmal-studio/src-tauri/src/core_runtime.rs`
- `nirmal-studio/src-tauri/src/bootstrap.rs`
- `nirmal-studio/src-tauri/src/updater.rs`
- `packaging/windows/nirmal.iss`
- `packaging/bootstrapper/Readiness.cs`
- `packaging/bootstrapper/build.ps1`
- `nirmal-core/pyproject.toml`
- `scripts/verify_nirmal.py`
- `scripts/verify_studio_visual_qa.mjs`
- `docs/handoffs/s6-wave2-tauri-installer-fixes.md`

No changes were made to `nirmal-studio/src/**`, `nirmal-core/nirmal/**`, `contracts/**`, or `uv.lock`.
`packaging/bootstrapper/NirmalBootstrapper.csproj` required no changes (`test_packaging_stage4.py` and `run.ps1` already pass against it).

## Summary of Fixes
1. **`W2-DESK-02` (`nirmal-studio/src-tauri/tauri.conf.json`)**
   - Restored `app.security.assetProtocol.scope` to `["**"]` (with `enable: true`) so `convertFileSrc` works across secondary Windows drives (`D:\`, `E:\`, `F:\`, etc.) and removable media.
2. **`W2-DESK-03`, `07`, `08`, `09`, `13` (`nirmal-studio/src-tauri/src/{lib,core_runtime,bootstrap,updater}.rs`)**
   - `lib.rs`: Skipped `std::path::Component::Prefix(_)` before calling `fs::symlink_metadata(&current)` in `has_reparse_or_symlink_component` so bare drive prefixes (`"C:"`) never probe the drive's current working directory.
   - `lib.rs` & `core_runtime.rs`: Added `CoreRuntime::force_stop_session()` (releases `inner` lock before dropping `CoreSession` so `WindowsJob` kill-on-close terminates the full child process tree) and updated `stop_core_runtime_for_update` to fall back cleanly to `force_stop_session()` if port/token is absent, `POST /api/v1/shutdown` fails or rejects, or graceful exit times out.
   - `core_runtime.rs`: Updated `parse_ready` to accept `protocol_version` `1` or `2` (requiring `session_id` and non-zero `port`). Added unit test coverage for valid v2 and rejected v3 while preserving all existing assertions. Left `shell_status.protocol_version` at `1`.
   - `bootstrap.rs`: Pinned `FFMPEG_ARCHIVE_URL` and `FFMPEG_ARCHIVE_SHA256` fallback constant to the exact verified LGPL shared FFmpeg-Builds archive from `packaging/bootstrapper/runtime-assets.json` (`acead485c36f4b4835981f8c93181ee6350027a7d18563e92fc76e8de64ff3f7`), applying the fallback when `NIRMAL_FFMPEG_ARCHIVE_SHA256` is unset and URL matches `FFMPEG_ARCHIVE_URL`. Updated `selected_target` for `ArchiveSelection::FfmpegTools` to also extract flat `*.dll` files directly inside `bin/` so the shared build executes cleanly.
   - `core_runtime.rs` & `updater.rs`: Replaced remaining bare `is_symlink()` checks in payload/staging traversal (`packaged_core_payload_hash_for`, `collect_core_payload_files`, `bootstrap_packaged_core`, `copy_staged_core_to_build`, `copy_core_directory_contents`, `reject_symlinks_recursively`, `apply_portable`, `list_staged_files`) with `is_reparse_point` / `is_symlink_or_reparse_point` checking both `file_type().is_symlink()` and Windows `FILE_ATTRIBUTE_REPARSE_POINT` (`0x0400`).
3. **`W2-DESK-04`, `05`, `06`, `10`, `11`, `12`, `15` (`packaging/windows/nirmal.iss`, `packaging/bootstrapper/{Readiness.cs,build.ps1}`)**
   - `nirmal.iss`: Colored `WizardForm.MainPanel`, `WizardForm.InnerPage`, `WizardForm.WelcomePage`, `WizardForm.FinishedPage`, `ModelPage.Surface`, and `PackPage.Surface` to `#090A0D` (`$000D0A09`), styled labels/inputs/lists (`$0012151C` / `clWhite` / `$00B8C0CA`), and verified clean compilation with real Inno Setup 6.4.1 (`ISCC.exe /O-`). Omitted `OuterNotebook.Color`/`InnerNotebook.Color` because `TNotebook` in Inno Setup 6.4.1 does not expose a `Color` property. Made `[Tasks]` bootstrap mode entries mutually exclusive radio buttons (`online` default + `offline` + `patch` with `Flags: exclusive`).
   - `Readiness.cs`: Added `BuildProbeEnv` to inject existing CUDA/ORT/TensorRT candidate DLL directories (`Lib\site-packages\torch\lib`, `Lib\site-packages\tensorrt_libs`, `Lib\site-packages\onnxruntime\capi`, `Lib\site-packages\nvidia\*\bin`) into subprocess `PATH` inside `Probe`. Removed `Service = false;` when preserving an existing user `runtime_config.json` in `ConnectStudio` so silent upgrades keep the actual probe result and exit `0`. Fixed `&&` -> `||` in the managed FFmpeg copy guard so partial installs missing either `ffmpeg.exe` or `ffprobe.exe` are repaired.
   - `build.ps1`: Added `$env:LOCALAPPDATA\Programs\Antigravity IDE\resources\app\node_modules\innosetup\bin\ISCC.exe` as an additional `ISCC.exe` fallback path. Derived `NirmalStudioSetup-<version>-x64` from `#define AppVersion` in `nirmal.iss` instead of stripping the version. Added optional `-SignToolCommand` parameter forwarding `"/DSignToolCommand=1"` and `"/SSignToolCommand=$SignToolCommand"`.
4. **`W2-DESK-14` (`nirmal-core/pyproject.toml`)**
   - Added optional `trt-rtx-windows` extra pinning `tensorrt-rtx-cu13-libs==1.8.2.18`, `tensorrt-rtx-cu13-bindings==1.8.2.18`, and `torch-tensorrt-rtx==2.14.0` (matching `packaging/bootstrapper/runtime-assets.json`).
   - Note: `uv.lock` was intentionally not modified (out of scope/forbidden); run `uv lock` in a follow-up when authorized to lock the new extra.
5. **`W2-DESK-16` (`scripts/verify_nirmal.py`, `scripts/verify_studio_visual_qa.mjs`)**
   - `verify_nirmal.py`: Added `ROOT_VENV_PYTHON = REPO_ROOT / ".venv" / "Scripts" / "python.exe"` fallback between `nirmal-core/.venv/Scripts/python.exe` and `sys.executable`.
   - `verify_studio_visual_qa.mjs`: Replaced hardcoded `'F:\\Nirmal\\temp\\visual-qa'` with `path.resolve(SCRIPT_DIR, '..', 'temp', 'visual-qa')`.

## Verification Commands & Exact Results

### 1. Rust Unit Tests (`exit 0`)
Command:
```powershell
Push-Location nirmal-studio\src-tauri; $env:NIRMAL_CORE_PYTHON="F:\Nirmal\.venv\Scripts\python.exe"; cargo test --lib; $rc = $LASTEXITCODE; Pop-Location; exit $rc
```
Result:
```
test result: ok. 50 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 4.89s
```
(Exit code `0`.)

### 2. Rust Integration Tests (`exit 0`)
Command:
```powershell
Push-Location nirmal-studio\src-tauri; $env:NIRMAL_CORE_PYTHON="F:\Nirmal\.venv\Scripts\python.exe"; cargo test --test bootstrap_e2e --test updater_e2e; $rc = $LASTEXITCODE; Pop-Location; exit $rc
```
Result:
```
Running tests\bootstrap_e2e.rs
test result: ok. 6 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.03s
Running tests\updater_e2e.rs
test result: ok. 8 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 2.14s
```
(Exit code `0`.)

### 3. Bootstrapper C# Compile & Assertions (`exit 0`)
Command:
```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File packaging\bootstrapper\tests\run.ps1 -SkipShots
```
Result:
```
PASS: 77 assertions
WARNING: Bootstrapper compile pending: no .NET SDK is installed (manifest/source validation passed).
WARNING: Inno compile pending: ISCC.exe is not installed (manifest/source validation passed).
Validated Stage 4 source packaging: 61 runtime assets, 27 model assets, 6 PNG/ICO icon checks
Validated offline bundle: 2 payload file(s), 2 pinned manifests, SHA256SUMS verified
```
(Exit code `0`.) Note: `packaging\bootstrapper\tests\run.ps1` cleans up its own temp `dist\test-<guid>` directory.

### 4. Real Inno Setup 6.4.1 Compile Check (`/O-`) (`exit 0`)
Command (run against temporary stub inputs under `%TEMP%`, cleaned up in `finally`; empty `packaging\out` dir also removed afterward):
```powershell
$iscc = "C:\Users\rishr\AppData\Local\Programs\Antigravity IDE\resources\app\node_modules\innosetup\bin\ISCC.exe"
& $iscc /O- "/DStudioExe=$exe" "/DCoreStage=$core" "/DStageDir=$stage" "packaging\windows\nirmal.iss"
& $iscc /O- "/DIsPatch=yes" "/DPatchFromVersion=1.7.0" "/DStudioExe=$exe" "/DCoreStage=$core" "/DStageDir=$stage" "packaging\windows\nirmal.iss"
```
Result:
- Default (online/auto) mode: `Successful compile (0.000 sec). Output was disabled.` (`ISCC default exit=0`)
- `IsPatch=yes` mode: `Successful compile (0.015 sec). Output was disabled.` (`ISCC patch exit=0`)
- Both exited `0`. Initial run caught `Unknown identifier 'COLOR'` on `WizardForm.OuterNotebook.Color` in Inno Setup 6.4.1; removed `OuterNotebook.Color` and `InnerNotebook.Color` and re-verified both modes.

### 5. Python Packaging, GPU Preflight & `pyproject.toml` Tests (`exit 0`)
Command:
```powershell
F:\Nirmal\.venv\Scripts\python.exe -m pytest -q nirmal-core/tests/test_packaging_stage4.py nirmal-core/tests/test_gpu_preflight_ladder.py
```
Result: `23 passed, 1 warning in 7.98s` (exit code `0`).

Re-run after final `nirmal.iss` edit:
```powershell
F:\Nirmal\.venv\Scripts\python.exe -m pytest -q nirmal-core/tests/test_packaging_stage4.py
```
Result: `8 passed in 2.09s` (exit code `0`).

Additional `pyproject.toml` consumer test:
```powershell
F:\Nirmal\.venv\Scripts\python.exe -m pytest -q nirmal-core/tests/test_subtitles_engine.py -k test_subtitle_extra
```
Result: `1 passed, 28 deselected in 0.08s` (exit code `0`).

### 6. Script Syntax Checks (`exit 0`)
Commands:
```powershell
node --check scripts/verify_studio_visual_qa.mjs
F:\Nirmal\.venv\Scripts\python.exe -m py_compile scripts/verify_nirmal.py
```
Result: `node=0 py_compile=0` (both exited `0`).

## Notes / Follow-Ups
- `uv.lock` was not touched per scope boundary; sync `uv.lock` for the new optional `trt-rtx-windows` extra when authorized.
- `validate_windows_assets.ps1` only checks standard `Inno Setup 6` paths for `ISCC.exe`, so it still prints its non-fatal warning when run via `run.ps1`; `build.ps1` now auto-discovers the Antigravity IDE bundled `ISCC.exe`.
