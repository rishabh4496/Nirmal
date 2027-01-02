# Handoff: `s6-wave2-frontend-fixes` (Sub-Agent W2-FIX-FRONTEND-HAIKU)

- **Worktree / branch:** `F:\T3-worktrees\Nirmal\t3-81773efb-f5f9a2c359e450c8` on `t3/wave-2-fix-fe-webgl-browser-upload-all`
- **Base:** `main` @ `89a9acf`
- **Status:** PARTIAL. Most Wave 2 frontend fixes are done and verified. Two items are held for a lead decision (see "Held items"). Two more items are deliberately unchanged because their premise does not hold.
- **Phase gate reading:** `docs/REVAMP_STATE.json` reports `current_stage: COMPLETED`. The dispatch from the lead was treated as gate clearance. No contract file was touched: `contracts/**`, `nirmal-studio/src/lib/telemetry_types.ts`, and `package.json` are unchanged.

## Changed files

Modified (18):

| File | What changed |
| --- | --- |
| `nirmal-studio/src/scene/threeEffects.ts` | Split. Keeps Prism Crystals, Spectral Aurora (ribbons), and the `createThreeSceneEffect` factory. 716 to 286 LOC. Re-exports `ThreeEffectHandle` and `ThreeSceneFrameInput`. |
| `nirmal-studio/src/scene/Scene.tsx` | W2-FE-01: canvas `key` is `${activeEffect}-${liteMode ? 'lite' : 'gl'}`. W2-FE-03: `lastW`/`lastH` cache, so `setSize` and `updateProjectionMatrix` run only on a real size change. 315 to 330 LOC. |
| `nirmal-studio/src/components/StudioEmblem.tsx` | W2-FE-02: `renderer?.forceContextLoss()` before `renderer?.dispose()` on both cleanup paths. |
| `nirmal-studio/src/layout/TopBar.tsx` | W2-FE-02: `suspendWebgl={liteMode}`. Inference pauses the loop through `paused`, and the WebGL context survives the job. |
| `nirmal-studio/src/editor/TimelineStrip.tsx` | W2-FE-04: `if (event.defaultPrevented) return` at the top of the window `keydown` handler. |
| `nirmal-studio/src/stage/OpticalStage.tsx` | W2-INT-02/08/11: browser picks and drops go through `stageBrowserFiles`. The picker `accept` list gains `.ts .m4v .mpg .mpeg .vob .flv`. 386 to 341 LOC. |
| `nirmal-studio/src/components/MediaDropzone.tsx` | W2-INT-02: new `onPickBrowserFiles?: (files: File[]) => void`. Used for picks and drops in the browser. `MEDIA_ACCEPT` gains `.mpg .mpeg .vob`. See "Known limits". |
| `nirmal-studio/src/layout/MediaBinSidebar.tsx` | W2-INT-02/11: wires `onPickBrowserFiles`. Probe effect skips `blob:`/`data:` paths. Errors and in-flight probes are keyed by `${item.id}:${item.path}`, so a `patchMedia` path swap is probed afresh. 340 to 349 LOC. |
| `nirmal-studio/src/stage/useInstantFrameBridge.ts` | W2-INT-04 (partial): `sensitivity`, `restore_general_enabled`, and `performance_mode` are serialized on the Instant Frame request. |
| `nirmal-studio/src/deck/deckModel.tsx` | W2-INT-08: `readBuildContext(licenseAcceptedNow, stage)` takes an optional stage snapshot and sets `cropBox: cropCornersToRoiBox(stage.cropBox)`. New `useLicenseAccepted()` hook. |
| `nirmal-studio/src/deck/SpecialistDeck.tsx` | W2-FE-10: one shallow-compared stage slice (`manualStrokes`, `propagateMode`, `cropBox`). Uses `useLicenseAccepted()`. 349 to 347 LOC. |
| `nirmal-studio/src/deck/deckSubmit.tsx` | W2-INT-08: still-image request sends `roi_box: cropCornersToRoiBox(cropBox)`. |
| `nirmal-studio/src/lib/upscaleApiV2.ts` | W2-INT-08: `StillImageRestoreRequestV2` gains the ten optional fields (`restoration_model_id`, `blur_rescue_enabled`, `blur_backend`, `upscale_enabled`, `upscale_model_id`, `scale_factor`, `roi_box`, `lora_modules`, `reference_face_path`, `face_fidelity`). `roi_box` is validated locally before any network call. |
| `nirmal-studio/src/deck/FaceIdentitySection.tsx` | W2-FE-11: inline warning when the lock is on with neither a reference image nor a reference frame. |
| `nirmal-studio/src/drawers/LiveTerminalDrawer.tsx` | W2-FE-08: guards `navigator.clipboard?.writeText`, and reports "Clipboard is unavailable in this window" instead of throwing. |
| `nirmal-studio/src/drawers/ProblemFinderDrawer.tsx` | W2-FE-09: selects only the diagnostic telemetry fields with `shallowEqual`, instead of the whole heartbeat. |
| `nirmal-studio/src/stores/themeStore.ts` | W2-FE-12: `reset()` keeps `modelHubOpen` and `preferencesOpen`. |
| `nirmal-studio/src/styles/tokens.css` | W2-FE-07: Frosted Silica `--op-accent-ink-mix: 52%` becomes `46%`. |

Added (3):

| File | What it is |
| --- | --- |
| `nirmal-studio/src/scene/threeShaderEffects.ts` | Shared helpers (`mulberry32`, `GLSL_NOISE`, `syncBlending`, the two handle interfaces) and the Optical Tunnel, Mosaic Plaza, and particle (Helix, Aperture Nebula) builders. 447 LOC. |
| `nirmal-studio/src/stage/browserStaging.ts` | `browserMediaKind` (extension first, then MIME), `isBrowserOnlyPath`, `canStageOnCore`, `stageBrowserFiles`. 86 LOC. |
| `nirmal-studio/tests/wave2FrontendIntegrationFixes.test.ts` | 24 tests. Behavior tests run against the real modules. Source guards cover the wiring in the large components. |

## Fixed items, by ID

- **W2-FE-01 and W2-FE-03** (`Scene.tsx`): canvas key per effect and Lite mode, and size caching.
- **W2-FE-02** (`StudioEmblem.tsx`, `TopBar.tsx`): `forceContextLoss` before `dispose`, and `suspendWebgl={liteMode}`.
- **W2-FE-04** (`TimelineStrip.tsx`): `defaultPrevented` guard.
- **W2-INT-02, W2-INT-08 (= W2-FE-05), W2-INT-11** (`browserStaging.ts`, `MediaDropzone.tsx`, `MediaBinSidebar.tsx`, `OpticalStage.tsx`): browser `File` staging with extension detection. Blob URL first, then `uploadBrowserMediaToCore`, then `patchMedia`. The sidebar probes the staged path once it replaces the blob.
- **W2-INT-04** (partial): sensitivity, general restoration, and performance mode are serialized.
- **W2-INT-08** (`deckModel.tsx`, `deckSubmit.tsx`, `upscaleApiV2.ts`): crop to `roi_box` on the build context and the still-image route. Extended `restoreStillImageV2` fields.
- **W2-FE-07 to W2-FE-13**: tokens, terminal clipboard, problem finder selector, specialist deck subscription and license refresh, face identity note, theme reset. Six items cover seven IDs, so one ID has no separate item in the brief.

## Held items (not done)

1. **W2-INT-04 convert branch of `buildInstantFrameRequest`: not implemented.** The brief asks that `convert_subtitles` emit `render_mode: 'convert'`. The existing test `tests/feStagePlaybackAndInstantFixes.test.ts:635` asserts `buildInstantFrameRequest('convert_subtitles', [1]) === null`. Its default state has `convertEnabled: true` (`src/stores/queueStore.ts:66`), so any honest implementation returns a request and breaks that assertion. That test is outside this brief's owned files, and CLAUDE.md forbids weakening tests. **Decision needed:** the lead either authorizes updating that one assertion in a file owned by the lead, or keeps the current null behavior.

2. **W2-INT-06 multi-LoRA: not done, because the premise does not hold.** The brief says the worker and preview support multi-LoRA strengths. The core says otherwise:
   - `nirmal-core/nirmal/api/v2_executor.py:2386` rejects any LoRA strength other than 1.0 (`lora_strength_unsupported`).
   - `nirmal-core/nirmal/api/v2_executor.py:2395` rejects more than one selected adapter (`lora_stacking_unsupported`).
   - `nirmal-core/nirmal/api/preview.py:1068` raises "LTX preview currently supports one verified LoRA adapter at a time."

   The single-adapter guard in `LoraSection.tsx` (`enabledAdapters > 1`) and the deck's `lora-count` blocker in `deckModel.tsx` match the core, so both are kept. Removing the frontend guard would let a run through that the core then refuses. `tests/specialistDeck.test.ts` was read and is unchanged.

3. **Same-tab license refresh is partial.** `storeLicenseChoice` is called from `src/drawers/ModelHubDrawer.tsx:145`, which is outside this brief's owned files. `useLicenseAccepted()` refreshes on cross-tab `storage` events and whenever the Model Hub opens or closes. That covers the normal same-tab flow. A custom event would need `licenseAcceptance.ts` to dispatch it, which is out of scope.

## Known limits

- **`MediaDropzone.tsx` is 683 LOC against the 350 shell cap.** It was already at 669 before this change. Almost all of it is the inline `DROPZONE_THEME_CSS` string. Moving it needs a new stylesheet module, and the owned-file list does not include one. Left for the lead to place.
- **`upscaleApiV2.ts` is 3955 LOC.** It was 3941 before this change. It is a library file, not a shell, and it was already large.
- **Still images send only `roi_box` from the deck.** Specialist model, LoRA, and reference selections are still not sent for images. The existing deck warning for that case still applies.
- **`sensitivity` comes from `queue.sensitivity`** (top-level queue state). The brief named `queue.restoration.sensitivity`, which does not exist.
- **The build warns about chunk size** (rolldown, "larger than 550 kB"). This is a warning, and the build exits 0.

## Verification (exact commands and exit codes)

Run from `F:\T3-worktrees\Nirmal\t3-81773efb-f5f9a2c359e450c8\nirmal-studio`, after `New-Item -ItemType Junction -Path node_modules -Target F:\Nirmal\nirmal-studio\node_modules`. Logs were written to `%TEMP%\wave2-verify`.

| Command | Exit | Result |
| --- | --- | --- |
| `npm run typecheck` | 0 | `tsc --noEmit`, no errors |
| `npm run build` | 0 | `vite build` built in 432 ms. Chunk-size warning only. |
| `npm test` | 0 | `tests 509`, `pass 509`, `fail 0`, `cancelled 0`, `skipped 0` |
| `node --test tests/wave2FrontendIntegrationFixes.test.ts` | 0 | `tests 24`, `pass 24`, `fail 0` |

Two earlier failures were fixed before the final run, and both were test-side:
- The MediaBinSidebar line-cap assertion counted the trailing newline. The helper now counts physical lines.
- The face-identity SSR test set the store in a different module instance from the one the Vite SSR render reads. It now loads the store through the same server.

No source assertion was weakened to pass.

## Cleanup pass

- Junction `nirmal-studio\node_modules` is removed with `cmd /c rmdir`, and its target `F:\Nirmal\nirmal-studio\node_modules` is confirmed intact.
- `nirmal-studio\dist` is removed with `Remove-Item -Recurse -Force`, after the build.
- `git status` was checked after the cleanup.
