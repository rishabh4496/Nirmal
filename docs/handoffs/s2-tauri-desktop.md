# Stage 2 Tauri Desktop Handoff

**Task:** `s2-tauri-desktop`
**Worker:** SA-08-CODEX2B
**Branch:** `t3/sa-08-codex2b-stage-2-tauri-win32-job`
**Host:** Windows, RTX 4070
**State:** Implementation and requested Rust/Vite verification complete.

## Changes

- Added `nirmal-studio/src-tauri/src/job_object.rs`. Windows subprocesses start suspended, are assigned by their raw process handle to a `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` job, and resume after assignment. Closing the job explicitly terminates the process tree. Non-Windows builds have a no-op process wrapper. The Windows test launches a real child and grandchild, drops the job, and checks both processes exited.
- Updated `core_runtime.rs` to preserve the existing API v1 readiness message, authentication token, bearer header, CORS origin, and `get_core_connection` command while adding ordered startup milestone events and a queryable state. The final milestone reports service and processing-worker readiness separately. Core child `PATH` now prepends discovered Python, CUDA/cuDNN, TensorRT, FFmpeg, and runtime bin directories while preserving inherited entries.
- Added `get_startup_milestone` and `complete_splash_transition` Tauri commands. Main is initially hidden; the splash can reveal it when the service is ready or after its 25-second fallback.
- Expanded `pick_upscale_files` filters to include video plus PNG, JPG, JPEG, WEBP, BMP, and TIFF images. Existing command signatures remain intact.
- Added the frameless Optical Prism splash page and Vite multi-page input. The splash uses an external module script, and the progress beam animates with transforms and opacity.
- Reviewed `updater.rs`; its URL, redirect, archive, rollback, and user-data preservation coverage already passed. No updater source change was needed.

## Changed files

- `nirmal-studio/src-tauri/src/job_object.rs` (new)
- `nirmal-studio/src-tauri/src/core_runtime.rs`
- `nirmal-studio/src-tauri/src/lib.rs`
- `nirmal-studio/src-tauri/src/upscale_picker.rs`
- `nirmal-studio/src-tauri/tauri.conf.json`
- `nirmal-studio/splash/index.html` (new)
- `nirmal-studio/splash/splash.ts` (new)
- `nirmal-studio/vite.config.ts`
- `docs/handoffs/s2-tauri-desktop.md` (new)

`updater.rs` and the Windows config overlays were reviewed and remain unchanged.

## Verification

Commands ran from `nirmal-studio/src-tauri` unless noted.

| Command | Exit | Result |
| --- | ---: | --- |
| `rustfmt --edition 2021 src/job_object.rs src/core_runtime.rs src/lib.rs src/upscale_picker.rs` | 0 | Formatted the Rust files in scope. |
| `cargo check --tests` | 0 | Finished the dev profile successfully (0.88 s). |
| `$env:NIRMAL_CORE_PYTHON='F:\Nirmal\.venv\Scripts\python.exe'; cargo test` | 0 | 45 unit tests passed, 1 download-heavy test ignored; bootstrap e2e 6/6; updater e2e 8/8; doc tests 0. The real Windows Job Object child-tree test passed. |
| `npm run build` from `nirmal-studio` | 0 | Vite transformed 526 modules and emitted `dist/index.html` and `dist/splash/index.html`. It reported one non-failing bundle-size warning for the main JavaScript chunk (1,003.82 kB; 550 kB configured threshold). |
| `git diff --check` | 0 | No whitespace errors. |

The first baseline `cargo test` without `NIRMAL_CORE_PYTHON` had one expected environment failure because the isolated worktree does not contain Python 3.12. Re-running with the verified interpreter path from `docs/REVAMP_STATE.json` passed the full suite.

For Vite, a temporary junction to `F:\Nirmal\nirmal-studio\node_modules` was created, used for the build, and removed. The target directory remained present. No dependency directory was committed.
