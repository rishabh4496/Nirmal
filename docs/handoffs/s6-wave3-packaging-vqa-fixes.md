# Stage 6 Wave-3 Packaging, WPF UI & Visual QA Fixes

Branch: `t3/wave-3-fix-packaging-utf8-ordinal-wpf` (cut from `main` `23693ec`)  
Role: `W3-FIX-PACKAGING-HELIUM`

## Changed Files (strictly within owned boundaries)
- `packaging/bootstrapper/Transfer.cs`
- `packaging/bootstrapper/BootstrapInstaller.cs`
- `packaging/bootstrapper/build.ps1`
- `packaging/bootstrapper/ui/SetupWindow.cs`
- `packaging/bootstrapper/ui/Options.cs`
- `packaging/windows/nirmal.iss`
- `packaging/validate_windows_assets.ps1`
- `packaging/stage_offline_bundle.ps1`
- `packaging/generate_update_manifest.ps1`
- `scripts/verify_studio_visual_qa.mjs`
- `docs/handoffs/s6-wave3-packaging-vqa-fixes.md`

No files under `nirmal-core/**`, `nirmal-studio/src/**`, `nirmal-studio/src-tauri/**`, or `contracts/**` were modified.

## Fixes Applied

### 1. Transfer Cancellation, Timeout Translation & Post-Pause Throughput (`W3-PKG-01`)
- `packaging/bootstrapper/Transfer.cs`:
  - `TransferControl.Wait(int bytes, CancellationToken token)` now returns `bool` indicating whether it actually blocked while paused (race-free under `sync` lock).
  - Both `Wait(...)` call sites in `Transfer.Fetch` reset `sample = received; clock.Restart();` when resuming from pause so throughput calculations are not diluted by pause duration.
  - Caught `ObjectDisposedException` and `IOException` around `input.ReadAsync` (C# 5 compatible) and translated them to `new OperationCanceledException(token)` when `token.IsCancellationRequested`, or `new TimeoutException("Timed out downloading " + asset.FileName)` when `timeout.IsCancellationRequested`.

### 2. Asset Validation, Staging, Manifest UTF-8, Ordinal Ordering & Discovery (`W3-PKG-02`, `03`, `04`, `07`, `08`, `11`)
- `packaging/validate_windows_assets.ps1`:
  - Added fallback `ISCC.exe` discovery checking `$env:LOCALAPPDATA` (when non-empty) for `Programs\Inno Setup 6\ISCC.exe` and `Programs\Antigravity IDE\resources\app\node_modules\innosetup\bin\ISCC.exe`, plus `ProgramFilesX86` and `$env:ProgramFiles`.
  - Added `-Encoding UTF8` to `Get-Content` calls for manifests, `SHA256SUMS`, `nirmal.iss`, csproj, splash HTML, and `stage-manifest.json`.
  - Sorted expected `SHA256SUMS` lines with `[System.StringComparer]::Ordinal`.
  - Checked `size_bytes` in addition to `sha256` on duplicate `file_name` records (`W3-PKG-07`).
  - Allowed 0-byte `__init__.py` when `$isCorePortable` is true in `Get-ZipEntryIssue`, including in `release` mode (`W3-PKG-08`).
- `packaging/stage_offline_bundle.ps1`:
  - Routed `$PayloadDirectory` and `$OutputDirectory` through `Resolve-InputPath` (`W3-PKG-03`).
  - Added `-Encoding UTF8` to manifest `Get-Content` and sorted `SHA256SUMS` entries with `[System.StringComparer]::Ordinal` (`W3-PKG-04`).
  - Also checked `size_bytes` on duplicate `file_name` records for parity with `validate_windows_assets.ps1`.
- `packaging/generate_update_manifest.ps1`:
  - Added `-Encoding UTF8` to `Get-Content` calls for bootstrapper manifests and `tauri.conf.json`.
- `packaging/bootstrapper/BootstrapInstaller.cs`:
  - Changed `SaveBundle` `SHA256SUMS` ordering from `StringComparer.InvariantCulture` to `StringComparer.Ordinal`.
- `packaging/bootstrapper/build.ps1`:
  - Guarded `$env:LOCALAPPDATA`, `ProgramFilesX86`, and `$env:ProgramFiles` when building `ISCC.exe` search paths (`W3-PKG-11`).
  - Added `-Encoding UTF8` to `Get-Content` for asset manifests and `nirmal.iss`.

### 3. WPF Bootstrapper Lifecycle & Inno Setup (`W3-PKG-05`, `06`, `09`, `10`, `11`)
- `packaging/bootstrapper/ui/SetupWindow.cs`:
  - Checked `slot.ActualHeight > 1` alongside `slot.ActualWidth > 1` in `MovePrism`.
  - Moved `Application.Current.SessionEnding` handler to `OnSessionEnding`, unsubscribed it on `window.Closed`, and guarded `source.Cancel()` against `ObjectDisposedException` (C# 5 safe).
  - Checked `if (lifetime.IsCancellationRequested) return;` after `await Task.Run(...)` in `RefreshDrives` (in both `catch` and post-`await` path).
- `packaging/bootstrapper/ui/Options.cs`:
  - Checked `if (lifetime.IsCancellationRequested) return;` after `await Task.Run(...)` in `window.Loaded`.
  - Normalized empty/whitespace `--bundle=` to `null` before resolving `bundle` and gating maintenance auto-selection.
  - Wrapped adjacent `model-assets.json` parse in `try/catch`, storing the error in `bundleProblem` so it persists through `RefreshOptions()` / `QueueScan()` and surfaces via `ShowProblem` instead of crashing before window render (cleared automatically when switching mode out of `Auto`/`Offline`).
- `packaging/windows/nirmal.iss`:
  - Used conditional `#if (IncludeRuntime == "yes") && (IncludeOfflineModels == "yes")` description on the default exclusive mode radio `[Tasks]` entry (`"Offline full bundle mode (use bundled runtime and models)"` vs `"Online/automatic mode (download missing runtime and models)"`).

### 4. Visual QA Active-Inference / Optical Pause 0-RAF Check
- `scripts/verify_studio_visual_qa.mjs`:
  - Added self-contained `readRenderingState()` helper reading `data-rendering`, `data-calm`, `data-optical-paused`, and backdrop canvas mount state.
  - Strengthened `reference-obsidian` `scene-zero-gpu-autopause` and `scene-zero-gpu-autopause-reduced-motion` checks to assert `data-optical-paused === 'true'` alongside `rafCalls === 0`.
  - On animated themes, checked `scene-active-inference-zero-raf` directly when `data-rendering` is present (live active inference: `data-optical-paused === 'true'` and `rafCalls === 0`); otherwise kept `scene-raf-live` (also asserting `data-optical-paused === 'false'`) and added `scene-active-pause-zero-raf` on `prism-caustics` exercising `prefers-reduced-motion: reduce` with the WebGL canvas mounted (`data-optical-paused === 'true'`, `canvasMounted === true`, `rafCalls === 0`) as the static-preview proxy for `shouldPauseOpticalScene`.

## Verification Results (actual commands & exit codes)
1. **Bootstrapper tests + offline-bundle validation (`run.ps1 -SkipShots`)**
   - Command: `powershell.exe -NoProfile -ExecutionPolicy Bypass -File packaging\bootstrapper\tests\run.ps1 -SkipShots`
   - Exit code: `0`
   - Result: `PASS: 77 assertions`, `Validated Stage 4 source packaging: 61 runtime assets, 27 model assets, 6 PNG/ICO icon checks`, `Validated offline bundle: 2 payload file(s), 2 pinned manifests, SHA256SUMS verified`. `Inno compile pending` warning no longer appears (discovered `ISCC.exe` under `%LOCALAPPDATA%\Programs\Antigravity IDE\resources\app\node_modules\innosetup\bin\ISCC.exe`).
   - Note: `WARNING: Bootstrapper compile pending: no .NET SDK is installed` remains expected on this host (no .NET SDK; `csc.exe` Framework compiler succeeded).
2. **Inno Setup compile checks (`ISCC.exe /O-`)**
   - Compiler: `C:\Users\rishr\AppData\Local\Programs\Antigravity IDE\resources\app\node_modules\innosetup\bin\ISCC.exe` (Inno Setup 6.4.1)
   - Exit code: `0` for all three variants:
     - Default (`IncludeRuntime=no`, `IncludeOfflineModels=no`): `Successful compile (0.016 sec). Output was disabled.` (line 78 selected)
     - Offline full (`IncludeRuntime=yes`, `IncludeOfflineModels=yes`): `Successful compile (0.016 sec). Output was disabled.` (line 76 selected)
     - Patch (`IsPatch=yes`, `PatchFromVersion=1.7.0`): `Successful compile (0.016 sec). Output was disabled.`
   - Empty `packaging\out\installer` directory created by `ISCC.exe /O-` and all temp stub directories were removed.
3. **PowerShell 5.1 parser check (`packaging/*.ps1` and `packaging/bootstrapper/*.ps1`)**
   - Exit code: `0`
   - Result: `Total PS files: 9, parse errors: 0`
4. **Node syntax check (`scripts/verify_studio_visual_qa.mjs`)**
   - Command: `node --check scripts/verify_studio_visual_qa.mjs`
   - Exit code: `0`
5. **Targeted edge-case checks**
   - `W3-PKG-08`: 0-byte `__init__.py` inside a core portable ZIP passed `validate_windows_assets.ps1 -Mode release`.
   - `W3-PKG-07`: duplicate `file_name` with matching `sha256` and mismatched `size_bytes` rejected (`Two offline asset records disagree about payload same.bin.`).
   - `W3-PKG-03`: `stage_offline_bundle.ps1` invoked from a separate temp CWD resolved relative `-PayloadDirectory` and `-OutputDirectory` against the repo root and validated the staged bundle (exit `0`).
