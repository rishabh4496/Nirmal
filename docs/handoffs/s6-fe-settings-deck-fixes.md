# S6 handoff: FE settings and deck fixes (SA-FIX-FE-SETTINGS-AND-DECK)

Branch: `t3/fix-36-fe-settings-deck-controls-webgl`
Base: `114609e`
Worktree: `F:\T3-worktrees\Nirmal\t3-a96aa246-5b952068c39c999d`

## Phase gates

- **Phase 0 (pickup):** Worked in the provisioned worktree on the branch above, based on `114609e`. No formal Phase 0 gate record was produced for this fix pass. Nothing here claims one exists.
- **Phase 1 (read-only audit):** Code was read before each edit. No separate audit artifact was written.
- **Phase 1.5 (contracts frozen):** Not touched. `git status` shows no changes under `contracts/**`, `nirmal-studio/src/lib/telemetry_types.ts`, or any other forbidden path. Backend `nirmal-core/**` was not edited either.

## Changed files

All changes are inside the brief's exclusive scope.

| File | Change |
|---|---|
| `nirmal-studio/vite.config.ts` | Dev-only `nirmalDevCorePlugin` serving `GET /__nirmal_dev_core` from the core handshake file. Exports `DEV_CORE_ROUTE`, `DEV_CORE_DEFAULT_FILE`, `readDevCoreHandshake`. Honors `NIRMAL_DEV_CORE_FILE`. |
| `nirmal-studio/src/lib/coreClient.ts` | Browser-preview bridge read (`readDevCoreBridge`, 800 ms timeout, strict validation). Scan-stream reconnect cap `SCAN_RECONNECT_ATTEMPT_LIMIT = 8`, then a terminal `failed` status. Existing exports kept. |
| `nirmal-studio/src/App.tsx` | Core poll every 3 s while disconnected. `allowDiagnosticCpuFallback` is read from and written to `telemetryStore` only, with persistence. |
| `nirmal-studio/src/stores/queueStore.ts` | `blur_backend` is `off` outside deblur, and `auto` when deblur is on with `off` selected. Optional `cropBox` in build context, not forwarded (see blocked items). New `resetSettings()` keeps batches, overnight, drawer, and output roots. `reset()` unchanged. |
| `nirmal-studio/src/lib/upscaleApiV2.ts` | `roi_box` type, serializer, and validator (`isNormalizedRoiBox`), dormant until Core accepts it. |
| `nirmal-studio/src/deck/deckModel.tsx` | `joinPath` (mixed separators), `pickerFailureMessage`, `tabStepTarget`, `cropCornersToRoiBox` (export only), identity-reference preflight check `still-identity-reference`. `readBuildContext` returns `cropBox: null`. |
| `nirmal-studio/src/deck/deckSubmit.tsx` | Image + identity lock without a reference face is refused before any network call. Non-commercial license must be recorded by Core before a job starts. Queue sources ignore a stale frame reference unless face work is on. |
| `nirmal-studio/src/deck/RestorationPanels.tsx` | Adds `RestorationTuningSection` (LTX strength, window, rescue mode, blur backend) and `UpscaleTuningSection` (scale, quality, tile size). |
| `nirmal-studio/src/deck/SpecialistDeck.tsx` | Tabs get `aria-controls` and roving focus with arrow/Home/End keys. Reset calls `resetSettings()`. Uses the new tuning sections. Bare `manualStrokes` subscription. 349 lines (limit < 350). |
| `nirmal-studio/src/deck/LoraSection.tsx` | Rejects a manifest that enables more than one adapter. Uses `pickerFailureMessage`. |
| `nirmal-studio/src/deck/useDeckRuntime.tsx` | Stops OR-ing CPU preflight into the telemetry flag. |
| `nirmal-studio/src/stores/telemetryStore.ts` | `setGpuPreflight` no longer writes the CPU-fallback flag. |
| `nirmal-studio/src/layout/MediaBinSidebar.tsx` | Clip switch clears `reference_frame_index`. Probe keeps user trim, clamped to measured length. |
| `nirmal-studio/src/layout/Studio.tsx` | Bottom dock stays visible during an overnight countdown (`isBottomDockHidden`). Telemetry projection from batches (`telemetryFrameFromBatches`, `syncTelemetryFromBatches`). Drawer height capped to half the viewport. |
| `nirmal-studio/src/drawers/OvernightQueueDrawer.tsx` | Countdown commits on blur or Enter (`parseCountdownDraft`). An empty queue projects to `IDLE`. |
| `nirmal-studio/src/drawers/ModelHubDrawer.tsx` | Accept-and-download waits for the license record. Focus trap and focus restore. |
| `nirmal-studio/src/drawers/PreferencesModal.tsx` | Focus helpers (`trapTabKey`, `useRestoreFocus`, `focusableWithin`). Picking a 3D backdrop turns Lite mode off (`chooseSceneBackdrop`). |
| `nirmal-studio/src/layout/TopBarMenus.tsx` | Popover menus trap Tab. |
| `nirmal-studio/src/scene/Scene.tsx` | Renderer built once per effect/Lite-mode change. Slider changes go through a params ref. Context is force-lost before dispose. 315 lines (limit < 350). |
| `nirmal-studio/src/lib/logClient.ts` | Early Tauri log buffer capped at 2000 (`bufferEarlyLogEvent`). Held events flush when the log tail fails. |
| `nirmal-studio/tests/feSettingsAndDeckFixes.test.ts` | New. 24 regression tests (see below). |
| `docs/handoffs/s6-fe-settings-deck-fixes.md` | This file. |

Not changed: `package.json`, `tsconfig.json`, existing tests, `nirmal-core/**`.

## FE-SET mapping

The brief's list was relayed as a summary, so some IDs are my reading. These are the ones I'm not certain of:

- **FE-SET-02:** Read as the scan-stream reconnect cap. `ProcessingStatus` has no "disconnected" state, so the terminal status is `failed`.
- **FE-SET-04 / 05:** Read as the CPU-fallback flag overwrite and telemetry sync.
- **FE-SET-16:** Read as the v2 batch-to-telemetry projection.
- **FE-SET-06 / 24 / 26:** Not clearly defined in the brief. No separate defect was identified for FE-SET-26 beyond the shared store, and it is not claimed as fixed. FE-SET-06 and 24 should be checked against the original bug list.

## Tests

`tests/feSettingsAndDeckFixes.test.ts` has 24 tests covering FE-SET-01, 02, 03, 08, 09, 10, 12, 14, 16, 19, 21, 23, 27, 28, 31, 32, 33, 35, and 36, plus a reset-preservation test. They pass on the final code. They have not yet been run against the unmodified base to confirm they fail there. That red-before-green check is still to do.

`npm test` runs a fixed file list in `package.json`, and the new file is not in it. The brief said to run it separately, so I did not edit `package.json`. To include it in `npm test`, add `tests/feSettingsAndDeckFixes.test.ts` to the `test` script.

## Commands and results (final code)

All run from `nirmal-studio` in the worktree.

| Command | Exit | Result |
|---|---|---|
| `npm run typecheck` (`tsc --noEmit`) | 0 | No errors. |
| `npm run build` | 0 | `✓ built in 393ms`. Chunk-size warning only (`> 550 kB`), pre-existing. |
| `npm test` | 0 | `tests 433 / suites 95 / pass 433 / fail 0 / cancelled 0 / skipped 0 / todo 0`. |
| `node --test tests/feSettingsAndDeckFixes.test.ts` | 0 | `tests 24 / pass 24 / fail 0`. |
| `wc -l src/deck/SpecialistDeck.tsx src/scene/Scene.tsx` | n/a | `349` and `315`. Both under 350. |

Before the edits, `npm run typecheck` and `npm test` were also run and both passed (433/433).

The substrings asserted by `tests/specialistDeck.test.ts` and `tests/opticalSceneAndIcons.test.ts` still pass because the full 433-test suite passes.

## Blocked or needs a decision (for the lead)

1. **roi_box is not forwarded.** `nirmal-core/nirmal/core/models_v2.py:173` `RestorationSettings` is `extra="forbid"` and has no `roi_box` field. The client serializer and validator are in place, but `readBuildContext` returns `cropBox: null`, so crop is not sent, as before this change. Re-enable once Core adds `roi_box` to `RestorationSettings`. Forwarding it earlier would have rejected every job with a crop box.
2. **Still-image extended settings are not forwarded (FE-SET-09).** `nirmal-core` `StillImageRestoreRequest` is `extra="forbid"` and accepts only nine fields. Sending face_fidelity, reference_face_path, restoration_model_id, blur, upscale, scale_factor, or roi_box would return 422 for every still restore. Instead, submit refuses an image with identity lock and no reference face, client-side, before any network call. Full FE-SET-09 forwarding needs a Core schema change, which is outside this scope.
3. **tsconfig has no Node types.** `vite.config.ts` uses `node:fs`/`node:url` via `// @ts-ignore`, with locally declared request/response types. Proper fix: add `@types/node` and `"node"` to tsconfig `types`. Both are outside this scope.
4. **The new test file is not in `npm test`** (see Tests above).
5. **Preview and dev bridge:** the bridge reads `../.nirmal-dev-core.json` (or `NIRMAL_DEV_CORE_FILE`). Core must write that file for the browser preview to connect. Verified by unit test only, not against a running Core.

## Not verified

- Desktop (Tauri) and WebGL behavior in a real browser or on Windows GPU hardware. No browser or GPU run was done. The Scene change is verified by source assertions and the typecheck only.
- Real media runs (none in scope).
- The red-before-green check of the new tests against the base commit.

## Cleanup

Run in order: remove the `nirmal-studio\node_modules` junction with `cmd /c rmdir` (no `/s`, so only the link is removed), remove `nirmal-studio\dist` (build output), then confirm `git status`.
