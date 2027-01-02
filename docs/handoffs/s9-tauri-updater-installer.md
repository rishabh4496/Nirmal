# Wave 9 FIX-2 Handoff: Tauri Updater, Graceful Exit, Splash & Installer Hardening

Branch: `t3/wave-9-fix-2-tauri-updater-graceful-exit` (base `0bd0396`)

## Summary of Fixes

- **W9-PKG-02** ([updater.rs](file:///F:/T3-worktrees/Nirmal/t3-2c6ae5b7-51754ce09ae3f5cd/nirmal-studio/src-tauri/src/updater.rs)): Added `select_update_asset` to prefer `nsis_exe` over `portable_zip` on Windows when both are present (keeping portable-only manifests and non-Windows preference intact). Added `validate_portable_payload_layout` in `apply_portable` to reject core-only archives lacking `nirmal-studio.exe` unless all entries stay strictly inside `nirmal-core-runtime/`.
- **W9-PKG-03 & W9-PKG-17** ([generate_update_manifest.ps1](file:///F:/T3-worktrees/Nirmal/t3-2c6ae5b7-51754ce09ae3f5cd/packaging/generate_update_manifest.ps1)): Added PE header + streaming Latin-1 marker verification (`Assert-BootstrapperWrapper`) requiring `Nirmal.Bootstrapper` and `app-setup.exe` for `-NsisPath` by default, with an explicit `-AllowRawInno` switch for raw Inno Setup executables or mock fixtures. Upgraded version validation and comparison (`Parse-SemVer` / `Compare-SemVer`) to full SemVer 2.0.0 prerelease and build metadata matching `updater.rs::parse_version`.
- **W9-PKG-05** ([BootstrapInstaller.cs](file:///F:/T3-worktrees/Nirmal/t3-2c6ae5b7-51754ce09ae3f5cd/packaging/bootstrapper/BootstrapInstaller.cs), [Readiness.cs](file:///F:/T3-worktrees/Nirmal/t3-2c6ae5b7-51754ce09ae3f5cd/packaging/bootstrapper/Readiness.cs)):
  - Rejected ZIP entries carrying Windows `FILE_ATTRIBUTE_REPARSE_POINT` (`ExternalAttributes & 0x0400 != 0`) alongside Unix symlinks (`0xA000`), checked before skipping directory entries.
  - Added `BootstrapInstaller.PruneSupersededFiles` to remove files recorded in the prior `state.Assets[id].Files` that are absent from the new extracted archive (bounded to `dest`, skipping reparse points, pruning empty parent directories).
  - Added `InstallReport.SyncManagedFfmpegBin` to mirror stale `.dll`/`.exe` cleanup inside `%LOCALAPPDATA%\Nirmal Studio\tools\ffmpeg\bin` while skipping reparse points.
- **W9-PKG-06 & W9-PKG-07** ([nirmal.iss](file:///F:/T3-worktrees/Nirmal/t3-2c6ae5b7-51754ce09ae3f5cd/packaging/windows/nirmal.iss)):
  - Added `DecodeTextFileContent` (UTF-16 LE BOM, UTF-16 BE BOM, UTF-8 BOM, and UTF-8), updated `ReadModelPath` to pick the first non-blank valid line, and added `BuildUpdatedModelsPathContent` so `CurStepChanged` preserves trailing lines (and leading blank/comment lines) when updating `models.path`.
  - Added `IsSameOrAncestorPath` and strengthened `IsSafeCacheDeletePath` to reject any path equal to or an ancestor of `{app}`, `{localappdata}`, `{userappdata}`, `{userprofile}`, `{win}`, or `{sys}`.
- **W9-PKG-08** ([lib.rs](file:///F:/T3-worktrees/Nirmal/t3-2c6ae5b7-51754ce09ae3f5cd/nirmal-studio/src-tauri/src/lib.rs), [updater.rs](file:///F:/T3-worktrees/Nirmal/t3-2c6ae5b7-51754ce09ae3f5cd/nirmal-studio/src-tauri/src/updater.rs)): Exposed `updater::ensure_install_dir_writable` and called it in `apply_staged_update` before `stop_core_runtime_for_update` so read-only install directories fail without tearing down a live core session.
- **W9-PKG-09** ([Program.cs](file:///F:/T3-worktrees/Nirmal/t3-2c6ae5b7-51754ce09ae3f5cd/packaging/bootstrapper/Program.cs), [updater.rs](file:///F:/T3-worktrees/Nirmal/t3-2c6ae5b7-51754ce09ae3f5cd/nirmal-studio/src-tauri/src/updater.rs), [lib.rs](file:///F:/T3-worktrees/Nirmal/t3-2c6ae5b7-51754ce09ae3f5cd/nirmal-studio/src-tauri/src/lib.rs)): Passed `--update-version=<ver>` from `apply_nsis`, relaunched intact builds with `--update-failed=<ver>` on in-place update failure (`ResolveFailedVersionArg` sanitizes characters), added `last_error: Option<UpdateError>` to `UpdateState`, and added `record_launch_update_status_from_args` / `handle_update_failed_arg` called during Tauri setup to clear stale `pending_applied_version` and record `last_error`.
- **W9-PKG-10** ([updater.rs](file:///F:/T3-worktrees/Nirmal/t3-2c6ae5b7-51754ce09ae3f5cd/nirmal-studio/src-tauri/src/updater.rs), [updater_e2e.rs](file:///F:/T3-worktrees/Nirmal/t3-2c6ae5b7-51754ce09ae3f5cd/nirmal-studio/src-tauri/tests/updater_e2e.rs)): Sent `Cache-Control: no-cache` and `Pragma: no-cache` headers on manifest fetch (and redirect hops) via `get_following_redirects_with_headers`; verified in `updater_e2e.rs`.
- **W9-PKG-12** ([updater.rs](file:///F:/T3-worktrees/Nirmal/t3-2c6ae5b7-51754ce09ae3f5cd/nirmal-studio/src-tauri/src/updater.rs)): Added `prune_superseded_staging_dirs` (enforcing `is_path_within`, `reject_reparse_point_lineage`, and recursive `dir_contains_reparse_point`) called on `reconcile_pending_applied_version` and after successful `apply_portable`.
- **W9-PKG-13** ([splash.ts](file:///F:/T3-worktrees/Nirmal/t3-2c6ae5b7-51754ce09ae3f5cd/nirmal-studio/splash/splash.ts)): Reset the 25s idle fallback timer (`FALLBACK_IDLE_MS`) on both `core-startup-milestone` (non-terminal phases) and `bootstrap-progress` events, capped at a 10-minute total bootstrap ceiling (`MAX_BOOTSTRAP_WAIT_MS`).
- **W9-PKG-14** ([lib.rs](file:///F:/T3-worktrees/Nirmal/t3-2c6ae5b7-51754ce09ae3f5cd/nirmal-studio/src-tauri/src/lib.rs)): Switched `run()` to `.build(...).run(...)`, added idempotent `ShutdownGuard` + `run_graceful_shutdown_once`, and invoked bounded graceful shutdown (`POST /api/v1/shutdown` with `<=3s` budget) on `main` `CloseRequested`, `splash` exit-on-close, `RunEvent::ExitRequested`, and `RunEvent::Exit`.
- **W9-PKG-15** ([main.rs](file:///F:/T3-worktrees/Nirmal/t3-2c6ae5b7-51754ce09ae3f5cd/nirmal-studio/src-tauri/src/main.rs), [Program.cs](file:///F:/T3-worktrees/Nirmal/t3-2c6ae5b7-51754ce09ae3f5cd/packaging/bootstrapper/Program.cs)): Acquired per-user named Win32 mutex `Local\NirmalStudioInstance` via `windows-sys` (`CreateMutexW` / `ReleaseMutex` / `CloseHandle`, zero new crate dependencies) in `main.rs` for the lifetime of `run()`, and waited briefly (10s, handling `AbandonedMutexException`) on it inside `Program.cs::RunInPlaceUpdate` alongside `--wait-pid`, releasing it before relaunch.

## Verification Results

1. **Rust tests** (`$env:NIRMAL_CORE_PYTHON="F:\Nirmal\.venv\Scripts\python.exe"; Push-Location nirmal-studio\src-tauri; cargo test; Pop-Location`):
   - Exit code `0`
   - `nirmal_studio_lib` unit tests: `72 passed; 0 failed; 1 ignored` (6.20s)
   - `nirmal-studio` bin tests: `0 passed; 0 failed`
   - `bootstrap_e2e.rs`: `6 passed; 0 failed` (0.03s)
   - `updater_e2e.rs`: `8 passed; 0 failed` (0.13s)
   - Doc-tests: `0 passed; 0 failed`
   - New unit tests in `updater.rs`: `select_update_asset_prefers_nsis_on_windows`, `portable_layout_rejects_core_only_archive_polluting_root`, `prune_superseded_staging_dirs_keeps_newer_and_non_version_entries`, `handle_update_failed_arg_clears_pending_and_records_last_error`.
2. **Bootstrapper compile & self-tests** (`compile_bootstrapper.ps1 -SkipInno` + `packaging\bootstrapper\tests\run.ps1 -SkipShots`):
   - Exit code `0`
   - Compiled `NirmalBootstrapper.exe` (376320 bytes) and `Bootstrapper.Tests.exe` (396800 bytes)
   - `PASS: 102 assertions`
   - `Validated offline bundle: 2 payload file(s), 2 pinned manifests, SHA256SUMS verified`
3. **Inno Setup syntax check** (`ISCC.exe` 6.4.1 on `packaging\windows\nirmal.iss`):
   - Exit code `0` — `Successful compile (0.531 sec)` (0 errors; only pre-existing unused-var hints for `#if IsPatch == "yes"`-gated code).
4. **Manifest generator verification** (`packaging\generate_update_manifest.ps1`):
   - Accepted real compiled `NirmalBootstrapper.exe` with `-Version 2.0.6-rc.1+build.4 -MinSupportedVersion 2.0.0-alpha.1` (exit `0`).
   - Rejected raw mock exe and real non-wrapper PE (`ISCC.exe`) without `-AllowRawInno` (exit `1`).
   - Accepted real non-wrapper PE (`ISCC.exe`) with `-Version 2.0.6-beta.2 -AllowRawInno` (exit `0`).
5. **Packaging Python tests** (`F:\Nirmal\.venv\Scripts\python.exe -m pytest nirmal-core\tests\test_packaging_stage4.py nirmal-core\tests\test_wave5_packaging_reparse_guards.py -q`):
   - Exit code `0` — `21 passed in 18.72s`.
6. **Studio splash/updater tests & typecheck** (temporary junction to `F:\Nirmal\nirmal-studio\node_modules`, removed via `cmd /c rmdir` in `finally`):
   - `node --test tests/installerArtAndSplash.test.ts tests/updaterUi.test.ts`: exit `0` — `71 passed, 0 failed`.
   - `npx tsc --noEmit`: exit `0`.

## Changed Files

- `nirmal-studio/src-tauri/src/lib.rs`
- `nirmal-studio/src-tauri/src/main.rs`
- `nirmal-studio/src-tauri/src/updater.rs`
- `nirmal-studio/src-tauri/tests/updater_e2e.rs`
- `nirmal-studio/splash/splash.ts`
- `packaging/windows/nirmal.iss`
- `packaging/bootstrapper/Program.cs`
- `packaging/bootstrapper/BootstrapInstaller.cs`
- `packaging/bootstrapper/Readiness.cs`
- `packaging/generate_update_manifest.ps1`
- `docs/handoffs/s9-tauri-updater-installer.md`

## Notes / Follow-ups

- `packaging/bootstrapper/tests/Bootstrapper.Tests.cs` was outside this task's exclusive file scope; unit tests for `PruneSupersededFiles`, `SyncManagedFfmpegBin`, Windows `0x0400` ZIP entry rejection, and `ResolveFailedVersionArg` can be added there in a follow-up if desired.
- Frozen contracts were untouched. No ports (`4789`, `1420`, `9831`) were touched.
