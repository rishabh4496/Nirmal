# Wave 4 Installer & Bootstrapper Fixes Handoff (`W4-INS-01`..`W4-INS-16`)

Branch: `t3/wave-4-fix-recast-wpf-bootstrapper`  
Role: `W4-FIX-HELIUM-2`

## Summary of Changes

- **`W4-INS-01` & `W4-INS-05`** (`packaging/bootstrapper/Readiness.cs`):
  - `BuildProbeEnv` now prepends `tensorrt_rtx`, `tensorrt_rtx/{lib,bin}`, `tensorrt_rtx_libs`, `tensorrt_rtx_libs/{lib,bin}`, `tensorrt`, `tensorrt/{lib,bin}` alongside `tensorrt_libs`, `torch/lib`, `onnxruntime/capi`, and `nvidia/*/bin`.
  - `ConnectStudioConfig` merges the installed/adopted `modelsDir` into `weightsRoots` while preserving existing `pythonExecutable` and `ltxWorkerPython` in `%APPDATA%\app.nirmal.studio\runtime_config.json` (strict camelCase matching Rust `UserRuntimeConfig` with `deny_unknown_fields`). Unreadable/corrupt JSON is preserved untouched with a warning.
- **`W4-INS-02` & `W4-INS-12`** (`packaging/bootstrapper/Program.cs`, `packaging/bootstrapper/ui/SetupWindow.cs`):
  - Guarded `Main` with a single-instance mutex (`Local\NirmalOnlineSetup`); skipped only for `--ui-shots`, `--ui-demo`, and `--help` so parallel preview capture works cleanly.
  - Registered `app.DispatcherUnhandledException` to log to `%LOCALAPPDATA%\Nirmal\data\logs\setup.log` and show a dark WPF error dialog (`OpticalPrismForm.ShowError`).
  - `--silent` failures now write the exact reason (`SetupWindow.LastError`) to both `Console.Error` and `%LOCALAPPDATA%\Nirmal\data\logs\setup.log` before exiting `1`.
  - Navigating to `Screen.Options` with `Install` disabled focuses `Starter` instead of the disabled button.
- **`W4-INS-04`** (`packaging/bootstrapper/AssetManifest.cs`, `packaging/bootstrapper/ui/SetupWindow.xaml`):
  - Kept all `runtime-assets.json` (61) and `model-assets.json` (27) entries strictly SHA-256-verified with zero fabricated hashes.
  - Clarified `Faster-Whisper` tile role (`Subtitles (weights · runtime extra)`) and `Full Cinema & Identity` description to honestly note that `faster-whisper` and `PyNvVideoCodec` runtimes are optional post-install extras.
- **`W4-INS-06`, `W4-INS-08`, `W4-INS-15`** (`packaging/windows/nirmal.iss`):
  - Updated `CurUninstallStepChanged(usUninstall)` to call `ReadModelPath`, display the resolved custom and default model paths in the confirmation prompt, and delete the custom model folder (guarded by `IsSafeCacheDeletePath` so drive roots, `{app}`, `{app}` parent, `{localappdata}`, `{userappdata}`, `{userprofile}`, `{win}`, and `{sys}` are never deleted) plus `models.path`, `initial-model-picks.txt`, `bootstrap-state.json`, and `bootstrap-state.json.*.tmp` when the user declines cache retention.
  - Styled `LicenseMemo`, `ReadyMemo`, `InfoBeforeMemo`, `InfoAfterMemo`, `DirEdit`, `GroupEdit`, `TasksList`, `ComponentsList`, `ModelPage.Edits[0]`, and `PackPage.CheckListBox` with true dark BGR `$001C1512` (`#12151C`) and `clWhite` text, plus white/muted labels on dark wizard pages.
  - Added `bootstrap-state.json.*.tmp` to `[UninstallDelete]`, checked both `HKCU` and `HKLM` for existing patch installs, and added a `SuppressibleMsgBox` error when `IsBootstrapMode` receives an invalid `/MODELDIR`.
- **`W4-INS-07` & `W4-INS-16`** (`packaging/bootstrapper/BootstrapInstaller.cs`, `packaging/bootstrapper/Transfer.cs`, `packaging/bootstrapper/Bootstrapper.Core.cs`, `packaging/bootstrapper/ui/Runner.cs`):
  - Deduplicated planned download bytes by `Sha256` via `UniqueBytes` (and tracked `countedBytes` / `ItemProgress.Sha256`) so `Options`, `Installing`, and `Demo` totals match.
  - Quarantined mismatched cached files cleanly (`QuarantineCorrupt`) on retry instead of aborting with `"Move the mismatched cache file before retrying"`.
  - Updated `SaveBundle` to validate and export only manifest-listed files into `runtime-assets.json`, `model-assets.json`, and `SHA256SUMS` without failing on unrelated files in the cache directory.
  - Added continuous-time ~2-second EWMA speed smoothing (`Transfer.SmoothSpeed`) to stabilize live speed and ETA readouts.
- **`W4-INS-09`, `W4-INS-10`, `W4-INS-11`, `W4-INS-13`, `W4-INS-14`, `W4-INS-16`**:
  - `OpticalPrismForm.cs`: parsed nested `bootstrapper-theme.json` tokens (`accents.demosaic`), stopped `backgroundVoid` from overwriting `Theme.xaml`'s translucent `#C0111724` `Panel` brush, and added Escape-to-close + dark padding on `ShowTerms` (plus dark `ShowError`).
  - `SetupWindow.xaml`: removed redundant `WindowStyle="None"` alongside `WindowChrome` (`GlassFrameThickness="0,0,0,1"`, `CaptionHeight="40"`) to match ReCast.
  - `AssetManifest.cs` / `SetupWindow.cs` / `Options.cs`: prefixed duplicate subfolder basenames with model id (e.g., `kiyo-v4 · detector.safetensors`, `kiyo-ltx-v1.2 · detector.safetensors`, `rfdetr-seg-medium · detector.safetensors`), locked `PercentText` and terminal `LiveText` updates together on every percent change, labeled pack sizes with `" models"`, and showed live deduplicated `CustomSize`.
  - `licenses/INSTALLER_LICENSE.txt`: updated Section 4 to reflect the FFmpeg win64 LGPL shared build, added NVIDIA TensorRT-RTX, listed `faster-whisper` and `PyNvVideoCodec` as optional post-install extras, and clarified offline bundles may stage selected weights.
  - `packaging/validate_windows_assets.ps1`: accepted `UseWPF` or `UseWindowsForms`.
  - `packaging/README.md`: refreshed to `1.7.1`.
  - Regenerated `packaging/windows/art/previews/{01-welcome,02-options,03-options-extras,05-installing,10-finished}@100.png` and visually verified all 5 screens.

## Changed Files

- `packaging/bootstrapper/AssetManifest.cs`
- `packaging/bootstrapper/BootstrapInstaller.cs`
- `packaging/bootstrapper/Bootstrapper.Core.cs`
- `packaging/bootstrapper/OpticalPrismForm.cs`
- `packaging/bootstrapper/Program.cs`
- `packaging/bootstrapper/Readiness.cs`
- `packaging/bootstrapper/Transfer.cs`
- `packaging/bootstrapper/ui/Options.cs`
- `packaging/bootstrapper/ui/Runner.cs`
- `packaging/bootstrapper/ui/SetupWindow.cs`
- `packaging/bootstrapper/ui/SetupWindow.xaml`
- `packaging/bootstrapper/tests/Bootstrapper.Tests.cs`
- `packaging/bootstrapper/tests/Bootstrapper.UiTests.cs`
- `packaging/windows/nirmal.iss`
- `packaging/windows/art/previews/01-welcome@100.png`
- `packaging/windows/art/previews/02-options@100.png`
- `packaging/windows/art/previews/03-options-extras@100.png`
- `packaging/windows/art/previews/05-installing@100.png`
- `packaging/windows/art/previews/10-finished@100.png`
- `packaging/validate_windows_assets.ps1`
- `packaging/README.md`
- `licenses/INSTALLER_LICENSE.txt`
- `nirmal-core/tests/test_wave4_packaging_installer.py`
- `docs/handoffs/s6-wave4-installer-fixes.md`

## Verification Results

1. `powershell -NoProfile -ExecutionPolicy Bypass -File packaging\bootstrapper\tests\run.ps1 -SkipShots` — **exit 0** (`PASS: 102 assertions`, `Validated Stage 4 source packaging: 61 runtime assets, 27 model assets, 6 PNG/ICO icon checks`, `Validated offline bundle: 2 payload file(s), 2 pinned manifests, SHA256SUMS verified`).
2. `powershell -NoProfile -ExecutionPolicy Bypass -File packaging\validate_windows_assets.ps1 -Mode release -StagingDirectory <temp> -ExpectedExtensions .exe` — **exit 0**.
3. `ISCC.exe /Q /O- /DStageDir=... /DStudioExe=... /DCoreStage=... packaging\windows\nirmal.iss` (standard and `/DIsPatch=yes /DPatchFromVersion=1.7.0`) — **exit 0** for both.
4. `F:\Nirmal\.venv\Scripts\python.exe -m pytest -q nirmal-core/tests/test_packaging_stage4.py nirmal-core/tests/test_wave4_packaging_installer.py` — **exit 0** (`15 passed in 4.47s`).
   *(Note: the requested filename `test_stage4_packaging_bootstrapper.py` does not exist in this repo; the existing Stage 4 packaging suite is `nirmal-core/tests/test_packaging_stage4.py`.)*
5. Built `NirmalBootstrapper.exe` (`369664 bytes`) via `compile_bootstrapper.ps1 -SkipInno` and regenerated all 5 `@100.png` previews via `--ui-shots` — **exit 0**. Visually inspected all 5 PNGs:
   - Zero white titlebar border or clipping.
   - `02-options@100.png`: `456 MB models`, `16.7 GB models`, `18.0 GB models`, `456 MB models` on Custom card.
   - `03-options-extras@100.png`: `Faster-Whisper` reads `Subtitles (weights · runtime extra) · 486 MB`.
   - `05-installing@100.png`: header `31%` matches terminal `Total` `31%`; duplicate basenames prefixed (`kiyo-ltx-v1.2 · ltx-v1.2-lora.safetensors`, `rfdetr-seg-medium · detector.safetensors`, `kiyo-v4 · detector.safetensors`, `rfdetr-seg-medium · detector.json`, `kiyo-v4 · detector.json`).
   - `10-finished@100.png`: clean dark-glass `OFFLINE READINESS` card and `19.3 GB` total matching installing view.
