# Wave 8 FIX-3 — Critical `--in-place-update` Fix & Updater/Tauri Security Hardening

Branch: `t3/wave-8-fix-3-critical-in-place-self`
Base: `7ad1802` (`release(v2.0.4)`)

## Changed Files (Exclusive Scope)
1. `packaging/windows/nirmal.iss`
2. `packaging/bootstrapper/Program.cs`
3. `packaging/bootstrapper/Readiness.cs`
4. `packaging/bootstrapper/ui/Preflight.cs`
5. `nirmal-studio/src-tauri/src/updater.rs`
6. `nirmal-studio/src-tauri/src/lib.rs`
7. `nirmal-studio/src-tauri/src/core_runtime.rs`
8. `nirmal-studio/src-tauri/src/bootstrap.rs`
9. `docs/handoffs/s8-updater-installer-security.md` (this file)

No files under `nirmal-core/`, `nirmal-studio/src/`, or frozen contracts were modified. Ports 4789/1420/4420 were not touched.

## Summary of Fixes

### `W8-PKG-01` [CRITICAL] — `--in-place-update` silent abort fix
- **`packaging/windows/nirmal.iss`**:
  - Added `IsInPlaceMode` (`ExpandConstant('{param:INPLACE|0}') = '1'`).
  - `[Run]` entries skip launching `NirmalBootstrapper.exe` when `IsInPlaceMode` is true.
  - `InitializeSetup` skips `/MODELDIR` validation when `IsInPlaceMode` is true.
  - `ShouldSkipPage` skips `ModelPage` and `PackPage` for `IsBootstrapMode or IsInPlaceMode`.
  - `PrepareToInstall` skips model folder creation/validation for `IsInPlaceMode`.
  - `CurStepChanged` exits early for `IsInPlaceMode` so existing multi-line `%LOCALAPPDATA%\Nirmal\models.path` is preserved untouched.
  - Added `HasReparsePointInPath` (checks `FILE_ATTRIBUTE_REPARSE_POINT` / `$00000400` along the path lineage via `FindFirst`) and enforced it in `SafeDeleteDir` before `DelTree`.
- **`packaging/bootstrapper/Program.cs`**:
  - `BuildInPlaceUpdateArguments` passes `/VERYSILENT /SUPPRESSMSGBOXES /NORESTART /INPLACE=1` with `/DIR=...` quoted via `ProcessRunner.QuoteArgument` (safe for spaces and trailing backslashes), and appends `/MODELDIR=...` quoted via `ProcessRunner.QuoteArgument` when `Preflight.SavedModelPath()` returns an existing directory.

### `W8-PKG-02` & `W8-PKG-06` [HIGH] — Atomic self-update, mutex, bounded waits & failure recovery
- **`packaging/bootstrapper/Program.cs`**:
  - Checks `proc.WaitForExit(20000)` return boolean (ignores already-exited `ArgumentException`/`InvalidOperationException`), throws `TimeoutException` if parent Studio does not exit, and sets `parentExited = false` so a second Studio instance is not launched on timeout.
  - Acquires `Local\NirmalOnlineSetup` mutex with a bounded 30 s wait (`AbandonedMutexException` handled as acquired) and releases/disposes it in `finally`.
  - Bounds `setupProc.WaitForExit(300000)` (5 min); kills the installer child process tree via `taskkill /PID <pid> /T /F` + `process.Kill()` on timeout.
  - On installer failure (`exitCode != 0` / timeout / exception), logs to `setup.log`, notifies the user, and relaunches the existing intact `nirmal-studio.exe` when `--relaunch` was requested and `parentExited` is true.
- **`nirmal-studio/src-tauri/src/updater.rs`**:
  - Added `ensure_install_dir_writable` probe (create/write/delete probe file; rejects missing or reparse-point `install_dir`) before launching the detached NSIS installer.
  - Added `pending_applied_version: Option<String>` to `UpdateState` (`#[serde(rename_all = "camelCase", default)]`).
  - `apply_nsis` records `pending_applied_version` instead of prematurely writing `last_applied_version` before the detached installer finishes.
  - `reconcile_pending_applied_version` promotes `pending_applied_version` -> `last_applied_version` when the updated build launches (`current_version >= pending_applied_version`).
  - `apply_portable` continues setting `last_applied_version` synchronously upon completion, preserving all 8 `updater_e2e` tests.
- **`nirmal-studio/src-tauri/src/lib.rs`**:
  - In `apply_staged_update`, if `stop_core_runtime_for_update` or `updater::apply_staged_update_verified` returns `Err` after stopping the runtime, restarts the core runtime cleanly via `runtime.spawn_startup()` so the session is not left dead.

### `W8-PKG-03`, `W8-PKG-04`, `W8-PKG-05` [HIGH] — SemVer, downgrade, `min_supported_version`, URL & path hardening
- **`nirmal-studio/src-tauri/src/updater.rs`**:
  - Implemented SemVer 2.0.0 `SemVer` / `PreReleaseId` ordering in `parse_version` (`2.0.4 > 2.0.4-rc.1`, numeric vs alphanumeric rules, leading-zero rejection, build metadata ignored).
  - Enforced `staged_ver > current_ver` in `validate_staged_metadata_and_version` (called by `verify_staged_update_payload`, `apply_staged_update`, and `apply_staged_update_verified`) returning `downgrade_blocked`.
  - Enforced `current_ver >= min_supported_version` in both `check_for_updates_with_manifest` and `download_and_stage_update` returning `unsupported_version`.
  - Hardened `validate_url` using `tauri::Url::parse` (rejects control chars, whitespace, backslashes, fragments, credentials, port `0`, non-loopback HTTP, and loopback HTTP without explicit port).
  - Persists `custom_manifest_url` only after URL validation, manifest fetch, manifest schema validation, and `min_supported_version` check succeed (blank override still clears & persists).
  - Hardened `is_path_within` via `has_relative_components` (checks both `Path::components()` and raw `\`/`/` segments so middle `.` segments cannot slip through) and added `reject_reparse_point_lineage` along the lineage before verifying/applying `payload_path` and `extracted_dir`.
  - Eliminated 3× redundant synchronous hashing of `NsisExe`: `lib.rs` hashes once in `verify_staged_update_payload` before stopping the core runtime, then calls `apply_staged_update_verified` which does not re-hash `NsisExe`. `apply_nsis` no longer performs a third redundant `verify_file_hash`.

### `W8-PKG-08`, `W8-PKG-09`, `W8-PKG-11` & `W8-UI-02` [MED] — `core_runtime.rs`, `bootstrap.rs`, `Preflight.cs`, `Readiness.cs`
- **`nirmal-studio/src-tauri/src/core_runtime.rs`**:
  - `load_runtime_config_file_with_warnings` / `validate_runtime_config_for_startup` prunes missing/unplugged/invalid `weightsRoots` entries with a warning instead of discarding valid `pythonExecutable` and `ltxWorkerPython`. `save_runtime_config` continues using strict `validate_user_runtime_config`.
  - `read_local_models_paths_fallback` checks the `Nirmal` parent directory for reparse points and decodes UTF-16 LE BOM, UTF-16 BE BOM, and UTF-8 BOM via `decode_models_path_bytes`.
  - **`W8-UI-02`**: `classify_log_line` now classifies `Traceback (most recent call last):` and `  File "...", line ...` traceback frame lines as `("info", false)` while keeping `in_traceback` tracking intact, so 1 Python exception counts as 1 error in the TopBar Terminal badge.
- **`nirmal-studio/src-tauri/src/bootstrap.rs`**:
  - Added `resolve_archive_sha256` to fail closed unless a valid 64-hex `NIRMAL_UV_ARCHIVE_SHA256` / `NIRMAL_FFMPEG_ARCHIVE_SHA256` is supplied whenever `NIRMAL_UV_ARCHIVE_URL` or `NIRMAL_FFMPEG_ARCHIVE_URL` is overridden.
  - `ensure_uv` checks `is_symlink_or_reparse_point` on `paths.uv_executable` and its parent directory before reusing a managed binary.
- **`packaging/bootstrapper/ui/Preflight.cs`**:
  - `SavedModelPath` enables BOM auto-detection (`new StreamReader(file, Encoding.UTF8, true)`) and skips leading blank lines before returning the first valid path.
- **`packaging/bootstrapper/Readiness.cs`**:
  - `ConnectStudioConfig` normalizes trailing slashes (`NormalizeRootKey`) before deduplicating `weightsRoots`.
  - `InstallReport.Verify` refreshes managed FFmpeg/ffprobe binaries atomically whenever destination is missing, file size differs, or SHA-256 differs (`NeedsBinaryRefresh`), checking source paths with `Files.CheckPath`.

## Verification Commands & Results

### 1. Rust test suite (`cargo test`)
Command:
```powershell
$env:NIRMAL_CORE_PYTHON = "F:\Nirmal\.venv\Scripts\python.exe"
Push-Location nirmal-studio\src-tauri
try { cargo test } finally { Pop-Location }
```
Exit code: `0`
Results:
- `src\lib.rs`: `test result: ok. 68 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 4.98s`
- `src\main.rs`: `test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s`
- `tests\bootstrap_e2e.rs`: `test result: ok. 6 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.04s`
- `tests\updater_e2e.rs`: `test result: ok. 8 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.14s`
- Doc-tests `nirmal_studio_lib`: `test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s`

New Rust unit tests added & passing:
- `updater::tests::strict_versions_compare_numeric_triplets_and_prerelease_precedence`
- `updater::tests::url_policy_only_allows_loopback_http_and_rejects_fragments_and_controls`
- `updater::tests::path_within_rejects_parent_and_cur_dir_components`
- `updater::tests::invalid_manifest_override_is_not_persisted`
- `updater::tests::apply_staged_update_blocks_downgrade_and_equal_version`
- `updater::tests::pending_applied_version_reconciles_on_matching_launch`
- `core_runtime::tests::startup_config_prunes_missing_weights_roots_without_dropping_valid_fields`
- `core_runtime::tests::models_path_fallback_decodes_utf16_le_and_be_boms`
- `bootstrap::tests::archive_url_override_requires_valid_sha256`

Updated unit test:
- `core_runtime::tests::classifies_syntax_errors_tracebacks_errors_warnings_and_info` (asserts `Traceback` header and `  File ...` frame classify as `("info", false)` while maintaining `in_traceback == true`).

### 2. WPF Bootstrapper compile & tests
Command:
```powershell
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File packaging\bootstrapper\tests\run.ps1 -SkipShots
```
Exit code: `0`
Output:
```text
Compiled ...\Bootstrapper.Tests.exe (394240 bytes)
...
PASS: 102 assertions
WARNING: Bootstrapper compile pending: no .NET SDK is installed (manifest/source validation passed).
Validated Stage 4 source packaging: 61 runtime assets, 27 model assets, 6 PNG/ICO icon checks
Validated offline bundle: 2 payload file(s), 2 pinned manifests, SHA256SUMS verified
```

### 3. Inno Setup (`nirmal.iss`) syntax/compile check
Compiler: `ISCC.exe` (Inno Setup 6.4.1, output redirected to temporary scratch dir and deleted).
Exit code: `0`
Output: `Successful compile (0.594 sec).` (0 errors; only pre-existing unused-variable hints for `#if IsPatch == "yes"` branches).

### 4. Wave 8 C# behavioral verification (`Wave8Verify.exe` compiled against `packaging/bootstrapper/*.cs` & `ui/*.cs` in scratch dir)
Exit code: `0`
Output: `PASS Wave 8 C# verification (all assertions)`
Verified:
- `Program.BuildInPlaceUpdateArguments` includes `/INPLACE=1`, omits `/BOOTSTRAP=1`, escapes trailing backslashes and spaces in `/DIR=...`, quotes valid existing `/MODELDIR=...`, and omits nonexistent `/MODELDIR=`.
- `Preflight.SavedModelPath` skips leading blank lines and decodes UTF-16 LE BOM.
- `InstallReport.ConnectStudioConfig` deduplicates trailing slashes (`\` vs `/`).
- `InstallReport.NeedsBinaryRefresh` detects missing destination, identical file (false), same-size hash mismatch (true), and size mismatch (true).
