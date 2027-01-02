# Wave 7 FIX-4: Tauri Runtime Discovery (`NIRMAL_LTX_WORKER_PYTHON` & `models.path`)

- **Branch:** `t3/wave-7-fix-4-tauri-runtime-auto`
- **Exclusive file scope:**
  - `nirmal-studio/src-tauri/src/core_runtime.rs`
  - `docs/handoffs/s7-tauri-runtime-discovery.md`

## Root Cause
1. `PACKAGED_ENV_DENYLIST` strips inherited `NIRMAL_LTX_WORKER_PYTHON` (preserved for packaged isolation safety), and previously both `runtime_location()` and `packaged_runtime_location()` only populated `RuntimeLocation.ltx_worker_python` from `runtime_config.json`. When no `runtime_config.json` existed, `NIRMAL_LTX_WORKER_PYTHON` was never injected into the Core child process, causing `kiyo-ltx-v1.2` to fail at runtime in the installed desktop app.
2. `read_local_models_path_fallback()` previously only parsed a single trimmed value from `%LOCALAPPDATA%\Nirmal\models.path`; multi-line files failed `validate_local_path`, and `resolve_weights_roots()` did not deduplicate repeated configured entries.
3. `RuntimeConfigSnapshot` did not expose the resolved active LTX worker Python path for diagnostics or UI inspection.

## Changes in `nirmal-studio/src-tauri/src/core_runtime.rs`
1. **Added `discover_ltx_worker_python()` (and deterministic `discover_ltx_worker_python_with_env()` + `is_safe_regular_file()`):**
   - Exact signature: `discover_ltx_worker_python(configured: Option<&Path>, app_local_data_dir: Option<&Path>, weights_roots: &[PathBuf], packaged: bool) -> Option<PathBuf>`.
   - Priority order (every candidate checked via `validate_local_path(..., LocalPathKind::File, ...)` — absolute local path, no relative components, no symlink/reparse-point traversal, regular file):
     1. Explicit `configured` path from `runtime_config.json`.
     2. In dev mode only (`!packaged`), `env::var_os("NIRMAL_LTX_WORKER_PYTHON")`.
     3. Managed bootstrapper LTX worker venv under `app_local_data_dir` and `%LOCALAPPDATA%\Nirmal Studio` (matching `BootstrapPaths::default()` in `bootstrap.rs`): `tools/ltx-worker-venv/Scripts/python.exe`, `ltx-worker-venv/Scripts/python.exe`, `ltx-worker/Scripts/python.exe`, `ltx_worker/Scripts/python.exe`.
     4. For each configured/adopted weight root (including `models.path` roots): sibling `<root>/python.exe`, then parent `<root>/../python.exe` (via `root.parent()`, no `..` component).
     5. Standard local Kukkiri install: `%LOCALAPPDATA%\Kukkiri\python.exe` and (on Windows) `F:\kukkiri\python.exe`.
   - Wired into both `runtime_location()` (dev) and both branches of `packaged_runtime_location()` (packaged).
   - `start_session()` logs and injects `NIRMAL_LTX_WORKER_PYTHON` whenever `runtime.ltx_worker_python` is `Some(...)`, strictly after `configure_packaged_environment(&mut command)` so packaged isolation still strips untrusted ambient env vars while always supplying the resolved interpreter.
2. **Upgraded `models.path` root merging in `read_local_models_paths_fallback()` & `resolve_weights_roots()`:**
   - Parses every non-empty valid directory line from `%LOCALAPPDATA%\Nirmal\models.path` (stripping optional UTF-8 BOM, ignoring blank/semicolon/NUL/invalid/non-directory/reparse lines).
   - Merges `config.weights_roots` first, then valid `models.path` lines, deduplicated case-insensitively with trailing slashes trimmed while preserving priority order.
   - Used in both `runtime_location()` and `packaged_runtime_location()` before constructing `NIRMAL_WEIGHTS_ROOTS` in `start_session()`.
3. **Exposed `active_ltx_worker_python` on `RuntimeConfigSnapshot`:**
   - Added `pub active_ltx_worker_python: Option<String>` (serialized as `activeLtxWorkerPython` via `#[serde(rename_all = "camelCase")]`).
   - Added `active_ltx_worker_python: Option<PathBuf>` to `RuntimeInner`, initialized to `None`, set on `Ok` in `install_session()`, cleared on `Err`, and surfaced by `runtime_config_snapshot()`.
4. **Added unit tests in `core_runtime::tests`:**
   - `resolve_weights_roots_merges_multiline_models_path_and_deduplicates`
   - `discover_ltx_worker_python_respects_priority_order`
   - `discover_ltx_worker_python_rejects_reparse_point_candidate` (`#[cfg(windows)]`)
   - `runtime_config_snapshot_serializes_active_ltx_worker_python`

## Verification Commands & Results

1. Initial `cargo test` in `nirmal-studio\src-tauri` (without `NIRMAL_CORE_PYTHON` in isolated worktree):
   - Command: `Set-Location "nirmal-studio\src-tauri"; cargo test`
   - Result: exit `1` — `60 passed; 1 failed; 1 ignored` (only `core_runtime::tests::launches_authenticated_python_core_and_terminates_its_job_on_drop` failed with `No Python 3.12 interpreter with the nirmal-core service dependencies was found. Set NIRMAL_CORE_PYTHON or repair the isolated environment.`).

2. Full `cargo test` with existing local venv `F:\Nirmal\.venv\Scripts\python.exe` and `git diff --check`:
   - Command:
     ```powershell
     $env:NIRMAL_CORE_PYTHON = "F:\Nirmal\.venv\Scripts\python.exe"
     Set-Location "nirmal-studio\src-tauri"
     cargo test -- --nocapture 2>&1 | Select-Object -Last 80
     Set-Location "..\.."
     git diff --check
     ```
   - Exit codes: `CARGO_EXIT=0`, `DIFF_CHECK_EXIT=0`
   - Measured test results:
     - `unittests src\lib.rs`: `ok. 61 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 5.47s`
     - `unittests src\main.rs`: `ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s`
     - `tests\bootstrap_e2e.rs`: `ok. 6 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.02s`
     - `tests\updater_e2e.rs`: `ok. 8 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.13s`
     - `Doc-tests nirmal_studio_lib`: `ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s`
   - Total: `75 passed; 0 failed; 1 ignored`.

## Notes
- `PACKAGED_ENV_DENYLIST` intentionally keeps `"NIRMAL_LTX_WORKER_PYTHON"` so ambient/untrusted overrides remain stripped before the explicitly resolved value is injected.
- Ports 4789/1420/11642 were untouched. External folders were not modified.
- `nirmal-studio/src/lib/` TypeScript types were outside this task's exclusive file scope; the Rust field serializes cleanly as `activeLtxWorkerPython` with no breaking changes to existing fields.
