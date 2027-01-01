# Handoff: `s5-visual-qa-5themes` (SA-00-PROBE)

- **Branch:** `t3/sa-00-probe-stage-5-5-theme-optical` (the worktree's branch; the task named `revamp/s5-visual-qa`, which is not the checked-out branch)
- **Base:** `4ad0a63` (Stage 5 verification start)
- **Stage:** 5 (visual QA across the 5 Optical Prism themes, plus splash continuity)
- **Status:** Runner rewritten for the Optical Prism DOM and executed. **The gate is not green.** Final run exit `1`: 12 of 15 Studio combos pass, and the splash check fails. 4 of 145 checks fail. All 4 trace to app files outside this task's owned scope (see Failing checks). Nothing was weakened to make them pass.

## Changed files

| File | Change |
|---|---|
| `scripts/verify_studio_visual_qa.mjs` | Rewritten for the Optical Prism matrix (3 viewports x 5 themes + splash). Pre-revamp `mineral/paper/high-contrast/lite/gpu-saver` modes and `studio-tab-*` tabs removed. CLI, `vite preview` lifecycle, `killProcessTree`, and CDP/Playwright drivers kept. |
| `docs/handoffs/s5-visual-qa.md` | NEW. This file. |

Not touched: `nirmal-studio/src/*`, `nirmal-studio/package.json`, `nirmal-core/*`, `docs/REVAMP_STATE.json`, `contracts/*`. No subagents were spawned.

## Commands and results

Worktree: `F:\T3-worktrees\Nirmal\t3-7c7412ef-4856114181e0c826`. Host: Windows 11 Pro 10.0.26300, Node `v26.15.1`.

| # | Step | Command | Exit | Result |
|---|---|---|---|---|
| 1 | Temporary deps link | `New-Item -ItemType Junction -Path nirmal-studio\node_modules -Target F:\Nirmal\nirmal-studio\node_modules` | 0 | Junction created. Removed before commit (see step 8). |
| 2 | Build | `cd nirmal-studio && npm run build` (`vite build`) | 0 | 562 modules, built in 536 ms (about 2 s wall). Wrote `dist/index.html` and `dist/splash/index.html`. Only a chunk-size advisory (>550 kB `main` chunk), no error. |
| 3 | Syntax | `node --check scripts/verify_studio_visual_qa.mjs` | 0 | Passes. Re-run after each edit. |
| 4 | Run 1 (first rewrite) | `node scripts/verify_studio_visual_qa.mjs --out-dir F:/Nirmal/temp/s5-visual-qa-20270102-044314` | 1 | 0/15 combos, 19/145 checks failed, 16 PNGs, `previewStopped: true`, 23 s. Superseded. It showed Model Hub failures and hid the RAF source. |
| 5 | Run 2 (diagnostics) | same, `--out-dir F:/Nirmal/temp/s5-visual-qa-diag-044408` | 1 | Added RAF caller attribution and Model Hub step detail. Showed the trigger is covered by the modal backdrop when open, so the runner now closes Model Hub from the dialog's own Close button. |
| 6 | **Final run (run 3)** | `node scripts/verify_studio_visual_qa.mjs --out-dir F:/Nirmal/temp/s5-visual-qa-run3-044458` | **1** | **12/15 studio combos passed. Splash failed. 141/145 checks passed. 16 PNGs written. `previewStopped: true`. durationMs 23879 (about 24 s).** Driver `cdp`, browser `Edg/159.0.4402.78`. |
| 7 | Diff hygiene | `git diff --check` | 0 | Clean. |
| 8 | Cleanup | `rmdir nirmal-studio\node_modules` (junction only, no `/s`), then remove `nirmal-studio/dist` | see Cleanup | Both removed before commit. |

Driver note: `--driver auto` found no resolvable `playwright` package (not in `nirmal-studio/node_modules` or the repo root), so it fell back to the CDP driver against Microsoft Edge (`C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe`).

Final run artifacts (outside the repo, not committed): `F:\Nirmal\temp\s5-visual-qa-run3-044458\` containing 15 `<viewport>-<themeId>.png`, `splash-optical-prism.png`, and `visual-qa-report.json`.

## Check matrix (final run)

- **Combos:** 3 viewports (`1480x940`, `1280x760`, `960x640`) x 5 themes (`reference-obsidian`, `prism-caustics`, `anamorphic-bokeh`, `pixel-dissolve-lattice`, `frosted-silica`). Seeded via `localStorage['nirmal.theme-workspace.v1'] = { theme, leftBinOpen: true }`.
- **Per combo:** `app-ready`, `theme-applied`, `no-horizontal-overflow`, `brand-and-core-regions`, `workflow-mode-sweep` (all 4 pills, then back to `demosaic`), `drawers-and-modals` (Model Hub open/close; Queue, Problems, Terminal open/close with `.op-bottom-dock` hidden-state checks; every viewport), `zero-uncaught-page-errors`, `zero-console-errors`, plus a screenshot.
- **`frosted-silica` only:** `frosted-silica-daylight-check` (`data-nirmal-theme=paper`, backdrop `rgb(243, 245, 248)`, luminance 0.911 > 0.75, no overflow). **Passes on all 3 viewports.**
- **`reference-obsidian` only:** `scene-zero-gpu-autopause` (default motion) and `scene-zero-gpu-autopause-reduced-motion`. Reduced motion is emulated with CDP `Emulation.setEmulatedMedia` and reset to `no-preference` in `finally`.
- **Other animated themes:** `scene-raf-live` control (RAF must fire, proving the counter is live). **Passes on all 4.**
- **Splash (`/splash/index.html`, 640x400):** `splash-dom` (`.emblem`, `#milestone`, `#status-meta`) **passes**. `splash-theme-color` (`#090A0D`) **passes**. `splash-zero-uncaught-page-errors` **passes**. `splash-zero-console-errors` **fails** (see below).

## Failing checks (final run, 4)

1. **`scene-zero-gpu-autopause`, `reference-obsidian` at all 3 viewports.** Measured `rafCalls` 20 / 20 / 19 over a 300 ms idle window at default motion. Per-caller attribution: `StudioEmblem-DNtRX0mw.js` 19 / 19 / 19 (plus 1 from `main`). `data-optical-paused` on the Scene backdrop is `true`, so **`Scene.tsx` itself is paused as designed**. The remaining frames come from the TopBar `StudioEmblem` loop (`src/components/StudioEmblem.tsx`), whose `isFrozen()` is false at idle. The reduced-motion variant **passes** (0 calls, 0 fails), which confirms the emblem stops when motion is reduced.
   - **Root cause:** `StudioEmblem.tsx` keeps a 60 Hz RAF loop running on an idle `reference-obsidian` at default motion, which violates the spec's 0%-idle-GPU intent. The check is not loosened: it still counts every `requestAnimationFrame` call, as specified.
   - **Owner / fix:** `src/components/StudioEmblem.tsx` (outside this task's owned scope). It needs to stop or throttle its loop when the scene is static and idle.
2. **`splash-zero-console-errors`.** `Failed to load resource: the server responded with a status of 404 (Not Found) (http://127.0.0.1:<port>/favicon.ico)`.
   - **Root cause:** `nirmal-studio/splash/index.html` declares no `<link rel="icon">`, so Chromium requests `/favicon.ico` and logs the 404. The studio `index.html` does declare an icon, which is why the studio combos show zero console errors.
   - **Owner / fix:** `nirmal-studio/splash/index.html` (outside this task's owned scope). Add an icon link pointing at an existing asset, e.g. the `src-tauri/icons` PNG/SVG the studio uses.

Run 1 and run 2 failures (Model Hub close `hit=false`) were runner-side and are fixed. They do not appear in run 3.

## Limits of this run

- `vite preview` runs without the Tauri backend. The UI shows "Core offline / Browser preview only". **Live inference, real telemetry, the `isInferring` pause path, and queue jobs are not exercised.** The 0%-GPU check covers only the idle and reduced-motion pauses.
- The Model Hub is opened and closed, but its content is not verified, since no core is available.
- Not verified on a Windows process tree with FFmpeg or `job_object.rs`. That belongs to the hardware and process lock proof (Stage 5 item 2 and 4), not this visual QA.
- The runner uses CDP with Edge, not Playwright. Playwright is not installed in this environment.

## Cleanup

- Junction removed with `rmdir` (no `/s`, so only the link, not `F:\Nirmal\nirmal-studio\node_modules`, is touched). Verified afterwards that the target still exists.
- `nirmal-studio/dist` (this run's build output, not present at start) removed.
- `git status` before commit: only `scripts/verify_studio_visual_qa.mjs` modified and `docs/handoffs/s5-visual-qa.md` new.

## Next steps (resolved on `main` post-merge)

1. Fixed `nirmal-studio/src/layout/TopBar.tsx` so `<StudioEmblem paused={shouldPauseOpticalScene({ isInferring: isProcessing, theme })} />` shares the same `shouldPauseOpticalScene` contract as `Scene.tsx`, eliminating all idle `requestAnimationFrame` draws on `reference-obsidian` (`0` RAF calls over 300 ms).
2. Added `<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,..." />` in `nirmal-studio/splash/index.html`, eliminating the `/favicon.ico` 404 console error while keeping CSP `img-src 'self' data:` and all `59/59` `installerArtAndSplash.test.ts` checks green.
3. Rebuilt `nirmal-studio` (`npm run typecheck` exit `0`, `npm run build` exit `0`, `npm test` `433/433` passed) and reran `node scripts/verify_studio_visual_qa.mjs --out-dir C:\Users\rishr\AppData\Local\Temp\nirmal-vqa-green-7b622a57`:
   - **Exit Code:** `0`
   - **Result:** `PASSED (15/15 studio combos, splash passed, 0/145 checks failed, 16 PNGs)` across `Edg/159.0.4402.78` CDP (`previewStopped: true`).
