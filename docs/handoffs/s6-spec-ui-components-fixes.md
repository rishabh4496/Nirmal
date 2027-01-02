# S6 SPEC-UI Components & Proof Scripts Fixes (`SA-FIX-COMPONENTS-SPEC-UI`)

Branch: `t3/fix-30-spec-component-progress-bar`

## Summary of Changes

1. **`SPEC-UI-01` & `SPEC-UI-02`** ([upscale.css](file:///F:/T3-worktrees/Nirmal/t3-c3a07228-586521f9c63ad174/nirmal-studio/src/components/upscale/upscale.css))
   - Updated `.nirmal-v2-track-fill` to `inset: 0; width: 100%; transform-origin: left center;` so `scaleX(ratio)` renders visible determinate progress.
   - Removed `display: none` from `.nirmal-v2-track-indeterminate` and animated it via compositor-only `transform: translate3d(...)` (`@keyframes nirmal-v2-indeterminate`), respecting reduced-motion and lite/GPU-saver modes.
2. **`SPEC-UI-03` & `SPEC-UI-30`** ([TopBarGpuPill.tsx](file:///F:/T3-worktrees/Nirmal/t3-c3a07228-586521f9c63ad174/nirmal-studio/src/components/TopBarGpuPill.tsx))
   - Changed VRAM denominator fallback from `gpu.freeBytes` to `gpu.totalBytes` (`used / total GB`).
   - Added `useId()` `aria-controls` / `id`, focus movement to the close button on open, and focus restoration to the trigger button on Escape/Close (outside pointer-down leaves focus where the user clicked).
   - **Scope note / follow-up for Lead:** `nirmal-studio/tests/topBarWidgets.test.ts` lines 98–109 still assert the pre-fix buggy denominator `'RTX 3060 · 4.0 / 8.0 GB'` (with `total=12 GB`, `free=8 GB`, `used=4 GB`). That file is outside this sub-agent's exclusive file scope and was left untouched. Updating those two assertions to `'RTX 3060 · 4.0 / 12.0 GB'` will restore `npm test` to 433/433 green.
3. **`SPEC-UI-04` & `SPEC-UI-26`** ([tokens.css](file:///F:/T3-worktrees/Nirmal/t3-c3a07228-586521f9c63ad174/nirmal-studio/src/styles/tokens.css), [compare.css](file:///F:/T3-worktrees/Nirmal/t3-c3a07228-586521f9c63ad174/nirmal-studio/src/styles/compare.css), [paint.css](file:///F:/T3-worktrees/Nirmal/t3-c3a07228-586521f9c63ad174/nirmal-studio/src/styles/paint.css))
   - Added `--op-compare-stroke` (`#f8fafc` in dark, `#0b1220` in `frosted-silica` / `paper`) and explicitly declared `--op-on-accent: #05070a;` in `frosted-silica` / `paper` while keeping `--op-grain-tile` untouched.
   - Wired `.op-divider::before`, `.op-split-divider::before`, `.op-split-handle`, `.op-loupe`, and `.op-brush-ring[data-erase='true']` to `var(--op-compare-stroke)`.
4. **`SPEC-UI-05`** ([V2ProgressBar.tsx](file:///F:/T3-worktrees/Nirmal/t3-c3a07228-586521f9c63ad174/nirmal-studio/src/components/upscale/V2ProgressBar.tsx))
   - Set `ITEM_STATE_DISPLAY.cancelling.label` to `'Cancelling'`, reserving `'Stopping'` strictly for non-destructive `stopping`.
5. **`SPEC-UI-06`** ([v2QueueState.ts](file:///F:/T3-worktrees/Nirmal/t3-c3a07228-586521f9c63ad174/nirmal-studio/src/components/upscale/v2QueueState.ts))
   - Included `paused`, `stopping`, `stopped`, `cancelling`, and `skipped` in `countsFromItems` `accepted` sum.
6. **`SPEC-UI-07`, `08`, `09`, `10`, `28`** ([outputPathValidation.ts](file:///F:/T3-worktrees/Nirmal/t3-c3a07228-586521f9c63ad174/nirmal-studio/src/components/upscale/outputPathValidation.ts), [MediaDropzone.tsx](file:///F:/T3-worktrees/Nirmal/t3-c3a07228-586521f9c63ad174/nirmal-studio/src/components/MediaDropzone.tsx))
   - Expanded `ALLOWED_MEDIA_EXTENSIONS` with `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tif`, `.tiff`, `.mpg`, `.mpeg`, `.vob`, `.flv`, and updated the rejection message to say "media file extension".
   - Updated `deriveDefaultOutputPath` to preserve the source image extension when `isLikelyImagePath(trimmed)` is true, keeping `-restored.mkv` for videos.
   - Updated `handleManualSubmit` to use `isLikelyMediaPath(trimmed)` so dotted folder names (`F:\Videos\v1.2-clips`) are not misclassified as files.
   - Guarded `handleDragLeave` with `event.relatedTarget instanceof Node && event.currentTarget.contains(related)` to prevent child-crossing flicker.
7. **`SPEC-UI-11`** ([gpu_preflight.py](file:///F:/T3-worktrees/Nirmal/t3-c3a07228-586521f9c63ad174/nirmal-core/nirmal/core/gpu_preflight.py))
   - Tracked `trt_rtx_available: bool | None = None` separately from generic `tensorrt_available` (`tensorrt`, `torch_tensorrt`, ORT `TensorrtExecutionProvider`) so real probes only report `trt_rtx_available=True` when `tensorrt_rtx` is installed, while preserving compatibility with existing synthetic `_Probe(tensorrt_available=True)` unit tests.
8. **`SPEC-UI-12`, `19`, `32`, `34`** ([face_gate.py](file:///F:/T3-worktrees/Nirmal/t3-c3a07228-586521f9c63ad174/scripts/proof/face_gate.py), [compare_three_way.py](file:///F:/T3-worktrees/Nirmal/t3-c3a07228-586521f9c63ad174/scripts/proof/compare_three_way.py), [flicker_audit.py](file:///F:/T3-worktrees/Nirmal/t3-c3a07228-586521f9c63ad174/scripts/proof/flicker_audit.py))
   - `face_gate.py`: selected `primary_index` by largest face bounding-box area instead of `fi == 0`, and updated stale `(CPU onnxruntime)` comments to `(CUDA onnxruntime)`.
   - `compare_three_way.py`: probed source FPS via PyAV (`_probe_fps`) and passed it into `_render_three_way_sheet` (default `24.0` retained for backward compatibility) and report JSON.
   - `flicker_audit.py`: validated `infos["before"]["fps"]` against reference `fps` when `--before` is provided.
9. **`SPEC-UI-17`, `18`, `22`, `23`, `24`, `25`, `31`, `33`**
   - [main.tsx](file:///F:/T3-worktrees/Nirmal/t3-c3a07228-586521f9c63ad174/nirmal-studio/src/main.tsx): removed the 8 duplicate `./styles/*.css` imports (already imported via `index.css`).
   - [UpdateNotificationBanner.tsx](file:///F:/T3-worktrees/Nirmal/t3-c3a07228-586521f9c63ad174/nirmal-studio/src/components/UpdateNotificationBanner.tsx) & [app.css](file:///F:/T3-worktrees/Nirmal/t3-c3a07228-586521f9c63ad174/nirmal-studio/src/styles/app.css): replaced hardcoded `'1.4.0'` with `CURRENT_APP_VERSION`, switched determinate fill to compositor-only `transform: scaleX(...)`, and added Optical Prism frosted-glass styles + reduced-motion handling for `.nrm-update-banner*`.
   - [ExecutionPlanPanel.tsx](file:///F:/T3-worktrees/Nirmal/t3-c3a07228-586521f9c63ad174/nirmal-studio/src/components/upscale/ExecutionPlanPanel.tsx): made the Workflow summary profile row mode-aware and displayed `output.splice_mode` in the Part plan section.
   - [StudioPreferencesPanel.tsx](file:///F:/T3-worktrees/Nirmal/t3-c3a07228-586521f9c63ad174/nirmal-studio/src/components/StudioPreferencesPanel.tsx): added `variant` to the external event listener `useEffect` dependency array and removed the stale `preferences` closure in `updatePreferences` via `preferencesRef` + functional `setPreferences`.
   - [splash.ts](file:///F:/T3-worktrees/Nirmal/t3-c3a07228-586521f9c63ad174/nirmal-studio/splash/splash.ts): tracked and cleared both startup timers, guarded against duplicate milestone timers / late listener attachment, and called `unlistenMilestones()` after `await invoke('complete_splash_transition')` succeeds.
   - [StudioIcons.tsx](file:///F:/T3-worktrees/Nirmal/t3-c3a07228-586521f9c63ad174/nirmal-studio/src/components/StudioIcons.tsx): replaced off-center `IconSettings` gear path with a symmetric path (`bbox: 2.5..21.5`, exact center `(12.0, 12.0)`, `close dist: 0.0`).
   - [bootstrap_cuda_env.ps1](file:///F:/T3-worktrees/Nirmal/t3-c3a07228-586521f9c63ad174/scripts/bootstrap_cuda_env.ps1): added `[switch]$RecreateVenv` and gated `uv venv --clear` behind it; existing `.venv` is reused when `-RecreateVenv` is omitted.
   - `nirmal-studio/tests/overnightQueueDrawer.test.ts`: line 225 already asserts `'request_system_sleep'`; no change needed.
   - Added [specUiBugfixes.test.ts](file:///F:/T3-worktrees/Nirmal/t3-c3a07228-586521f9c63ad174/nirmal-studio/tests/specUiBugfixes.test.ts) (7 tests).

## Verification Results

All commands executed on Windows in worktree `F:\T3-worktrees\Nirmal\t3-c3a07228-586521f9c63ad174`:

| Command | Exit Code | Result |
| --- | --- | --- |
| `F:\Nirmal\.venv\Scripts\python.exe -m py_compile nirmal-core\nirmal\core\gpu_preflight.py scripts\proof\face_gate.py scripts\proof\compare_three_way.py scripts\proof\flicker_audit.py` | `0` | Clean |
| `F:\Nirmal\.venv\Scripts\python.exe -m pytest nirmal-core\tests\test_gpu_preflight_ladder.py -q` | `0` | `15 passed, 1 warning in 2.64s` |
| Python behavior probe (`gpu_preflight`, `face_gate._face_rows`, `compare_three_way._probe_fps`, `flicker_audit.run`) | `0` | `python behavior checks OK` |
| PowerShell `Parser::ParseFile` on `scripts/bootstrap_cuda_env.ps1` | `0` | `ps1 parse OK (0 errors)` |
| `npm run typecheck` (`tsc --noEmit`) | `0` | Clean |
| `npm run build` (`vite build`) | `0` | Built in `452ms` (558 modules transformed) |
| `npm test` (with temporary `node_modules` junction) | `1` | `432 pass / 1 fail` — sole failure is `tests/topBarWidgets.test.ts:98` asserting pre-fix `'RTX 3060 · 4.0 / 8.0 GB'` instead of `'RTX 3060 · 4.0 / 12.0 GB'` (outside exclusive file scope) |
| `node --test tests/specUiBugfixes.test.ts` | `0` | `7 pass / 0 fail` |

Temporary `nirmal-studio\node_modules` junction (removed with `cmd /c rmdir`) and `nirmal-studio\dist` were cleaned up prior to commit.
