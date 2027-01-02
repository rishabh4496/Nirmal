# Wave 4 Tauri v2 Splash, Runtime DLL/Models, Security & Scripts Handoff

Branch: `t3/wave-4-fix-tauri-v2-splash-acl-session`
Worker: `W4-FIX-HELIUM-1`
Base commit: `9ead313`

## Scope and changes

All edits stayed strictly within the exclusive owned file scope:

1. **`W4-TAU-01` — Splash window capability ACL** (`nirmal-studio/src-tauri/capabilities/default.json`)
   - Updated `"windows"` from `["main"]` to `["main", "splash"]` and updated `"description"` so the splash window is allowed `core:default` permissions (including `listen('core-startup-milestone')` and `invoke('complete_splash_transition')`).

2. **`W4-TAU-02` — Terminal startup milestone ordering** (`nirmal-studio/src-tauri/src/core_runtime.rs`)
   - Stored `processing_workers_ready` and `active_gpu_rung` on `CoreSession` instead of emitting `ready` / `degraded_ready` inside `start_session()`.
   - Added `ready_milestone_copy()` and moved emission of terminal `ready` / `degraded_ready` milestones into `install_session()`, strictly after `inner.session` / state updates are committed for the winning `generation`, replaced/discarded sessions are dropped, and the mutex is released. Superseded generations do not emit a stale milestone.
   - Added unit test `install_session_emits_ready_only_for_winning_generation_after_commit`.

3. **`W4-TAU-03` — Splash close exits when main window is hidden** (`nirmal-studio/src-tauri/src/lib.rs`)
   - Attached `.on_window_event(...)` on `tauri::Builder::default()` so closing `"splash"` (`CloseRequested`) while `"main"` is not visible exits cleanly via `window.app_handle().exit(0)`.
   - Confirmed `complete_splash_transition` shows and focuses `"main"` before closing `"splash"`, so normal splash completion does not exit the app.
   - Added unit test `splash_close_exits_only_when_main_window_is_not_visible` using a pure helper `should_exit_on_splash_close`.

4. **`W4-INS-01` & `W4-INS-05` — Embeddable Python / `tensorrt_rtx` DLL paths and `models.path` fallback** (`nirmal-studio/src-tauri/src/core_runtime.rs`)
   - Updated `runtime_dll_path_candidates()` to probe both `scripts_dir` (embeddable Python root such as `runtime/python312/python.exe`) and `scripts_dir.parent()` (standard venv `Scripts/python.exe`) for `Library/bin`, `Lib/site-packages/...`, and `nvidia/*/bin`, deduplicating paths case-insensitively.
   - Added `tensorrt_rtx`, `tensorrt_rtx/lib`, `tensorrt_rtx/bin`, `tensorrt_rtx_libs`, `tensorrt_rtx_libs/lib`, and `tensorrt_rtx_libs/bin` alongside `tensorrt_libs` and `tensorrt`.
   - Added `read_local_models_path_fallback()` and `resolve_weights_roots()` so `%LOCALAPPDATA%\Nirmal\models.path` (when a regular non-reparse file pointing to an existing, absolute, local, non-reparse directory without `;`, `\0`, `.`, `..`, or UNC prefix) is appended to `weights_roots` and `NIRMAL_WEIGHTS_ROOTS` if not already present (case-insensitive, trailing-slash-normalized deduplication).
   - Added unit tests `runtime_dll_candidates_support_venv_and_embeddable_python_with_tensorrt_rtx` and `resolve_weights_roots_includes_valid_models_path_fallback_and_rejects_invalid`.

5. **`W4-TAU-06` — Bounded ZIP extraction** (`nirmal-studio/src-tauri/src/updater.rs`, `nirmal-studio/src-tauri/src/bootstrap.rs`)
   - Wrapped entry readers with `Read::take(copy_limit.saturating_add(1))` before `io::copy` (`copy_limit = declared_size.min(remaining)`), removing the partial target file and failing immediately if copied bytes exceed either the declared entry size or cumulative extraction budget (`MAX_EXTRACTED_BYTES` = 4 GiB in `updater.rs`, 2 GiB in `bootstrap.rs`).
   - Added unit test `updater::tests::bounded_zip_copy_stops_at_cap_plus_one`.

6. **`W4-TAU-07` — Dangling symlink/junction rejection** (`nirmal-studio/src-tauri/src/updater.rs`)
   - Replaced `if target.exists()` in `apply_portable()` with direct `match fs::symlink_metadata(&target)` handling `ErrorKind::NotFound` cleanly so dangling symlinks/junctions are caught and rejected as `target_conflict`.
   - Also changed duplicate entry detection in `extract_portable_zip()` from `target.exists()` to `fs::symlink_metadata(&target).is_ok()`.

7. **`W4-TAU-10` — Download URL validation** (`nirmal-studio/src-tauri/src/bootstrap.rs`)
   - Hardened `validate_download_url()` to reject whitespace, backslashes, fragments (`#`) globally, URL userinfo (`@`), and non-443 ports on HTTPS URLs (using `tauri::Url::parse`), while keeping loopback HTTP test server URLs with explicit non-zero port (`localhost` / `127.0.0.1`) allowed for `bootstrap_e2e`.
   - Added unit test `bootstrap::tests::validate_download_url_rejects_userinfo_fragments_and_non_443_https_ports`.

8. **`W4-TAU-14` — Thread resume race tolerance** (`nirmal-studio/src-tauri/src/job_object.rs`)
   - Extracted `evaluate_resume_outcome()` so `resume_suspended_process()` succeeds when at least one thread was resumed even if another thread failed to open/resume concurrently.
   - In `JobObject::spawn()`, if `resume_suspended_process()` returns an error because no thread remained, tolerate it when `matches!(child.try_wait(), Ok(Some(_)))`.
   - Added unit test `resume_outcome_tolerates_concurrent_thread_or_process_exit`.

9. **`W4-TAU-05`, `W4-TAU-09`, `W4-TAU-11`, `W4-TAU-12` — Proof, Visual QA, and setup scripts**
   - `scripts/proof/face_gate.py`: added `sys.path.insert(0, str(Path(__file__).resolve().parents[1]))` inside `except ImportError:` before retrying the existing `from proof import ...` imports. (Note: `scripts/proof` exposes `proof/__init__.py` directly, not `proof._common`.)
   - `scripts/proof/compare_three_way.py`: replaced full-clip `_load_video_frames()` RAM buffering with two-pass lockstep streaming via `_iter_video_frames()` (Pass 1 computes metrics and counts `frames_original`/`frames_mosaic`/`frames_restored`/`frames_aligned_compared`; Pass 2 captures only the deterministic `<= 8` keyframes for `three_way_sheet.png`).
   - `scripts/verify_studio_visual_qa.mjs`: updated `SPLASH_VIEWPORT` (and doc comment) from `640x400` to `520x320` to match `nirmal-studio/src-tauri/tauri.conf.json`.
   - `scripts/setup_ltx_worker.ps1`: changed default `-VenvDir` to `(Join-Path (Split-Path -Parent $PSScriptRoot) 'nirmal-core\.ltx-venv')`.

## Verification commands and results

| Command | Exit code | Result |
| --- | --- | --- |
| `cargo test --manifest-path F:/T3-worktrees/Nirmal/t3-b4cc2e19-a7155c67a171a181/nirmal-studio/src-tauri/Cargo.toml --lib` (`NIRMAL_PYTHON`/`NIRMAL_CORE_PYTHON` = `F:\Nirmal\.venv\Scripts\python.exe`) | `0` | `57 passed; 0 failed; 1 ignored` (6.27s) |
| `cargo test --manifest-path F:/T3-worktrees/Nirmal/t3-b4cc2e19-a7155c67a171a181/nirmal-studio/src-tauri/Cargo.toml --test bootstrap_e2e` | `0` | `6 passed; 0 failed; 0 ignored` (0.03s) |
| `cargo test --manifest-path F:/T3-worktrees/Nirmal/t3-b4cc2e19-a7155c67a171a181/nirmal-studio/src-tauri/Cargo.toml --test updater_e2e` | `0` | `8 passed; 0 failed; 0 ignored` (0.18s) |
| `F:\Nirmal\.venv\Scripts\python.exe scripts/proof/face_gate.py --help` (repo root) | `0` | Printed CLI help |
| `F:\Nirmal\.venv\Scripts\python.exe <worktree>/scripts/proof/face_gate.py --help` (from `$env:TEMP`) | `0` | Direct script import fallback succeeded |
| `F:\Nirmal\.venv\Scripts\python.exe scripts/proof/compare_three_way.py --help` | `0` | Printed CLI help |
| `F:\Nirmal\.venv\Scripts\python.exe -m py_compile scripts/proof/face_gate.py scripts/proof/compare_three_way.py` | `0` | Clean compile |
| Synthetic streaming smoke test of `proof.compare_three_way.evaluate_three_way` (12/10/11-frame clips, `compute_vmaf=False`) | `0` | `STREAMING_SMOKE_OK`: counts 12/10/11, aligned 10, keyframes `[0, 1, 3, 4, 5, 6, 8, 9]`, PSNR gain `16.3484` dB, PNG + JSON written |
| `node --check scripts/verify_studio_visual_qa.mjs` | `0` | Clean syntax check |
| `[System.Management.Automation.Language.Parser]::ParseFile('scripts/setup_ltx_worker.ps1', ...)` | `0` | 0 parse errors; default `VenvDir` confirmed `(Join-Path (Split-Path -Parent $PSScriptRoot) 'nirmal-core\.ltx-venv')` |
| `git diff --check` | `0` | Clean |

Note: No `updater::tests::strict_versions_compare_numeric_triplets_and_ignore_suffixes` or `--protocol-version` flags were modified. No ports (`4789`, `1420`, `9240`) were bound or stopped.
