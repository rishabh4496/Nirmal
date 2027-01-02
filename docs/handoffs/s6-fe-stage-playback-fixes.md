# S6 handoff: FE-STAGE playback, Instant Frame, and stage fixes

Sub-agent: `SA-FIX-FE-STAGE-AND-PLAYBACK`
Branch: `t3/fix-42-fe-stage-video-playback-audio`
Worktree: `F:\T3-worktrees\Nirmal\t3-cf988b39-c1921c619ec23c53`
Scope: `nirmal-studio` frontend only.

## Phase gate evidence (CLAUDE.md)

No Phase 0 / Phase 1 / Phase 1.5 record for this FE-STAGE work was found in the repo. `docs/REVAMP_STATE.json` covers an older sprint and reports `current_stage: COMPLETED`. The brief came from the lead, who owns the gates and the frozen contracts. The work proceeded on the lead's brief; the lead should confirm the gate record exists or was waived. No contract files were touched.

## Verification (exact commands, run from `nirmal-studio/`)

| Command | Exit | Result |
|---|---|---|
| `npm run typecheck` (`tsc --noEmit`) | 0 | clean |
| `npm run build` (vite build) | 0 | built in 385 ms; chunk-size advisory only (pre-existing) |
| `npm test` | 0 | tests 433, pass 433, fail 0 (duration_ms in `/tmp/test_final.log`) |
| `node --test tests/feStagePlaybackAndInstantFixes.test.ts` | 0 | tests 45, pass 45, fail 0 (duration 378 ms) |

Baseline before edits: `npm run typecheck` exit 0, `npm test` 433/433.

Type-check of the new test file: `npx tsc -p tsconfig.tests.json --noEmit` reports only TS2591 (`node:` module imports) for the new file, the same pattern as the pre-existing test files. The TS2394 overload error on `ScriptedSocket.addEventListener` was fixed by typing the listener payload as `any` in the test double. `tsconfig.tests.json` has 183 pre-existing errors in other test files; those are not mine and were not changed.

Not run: live nirmal-core, GPU inference, real-media runs, Windows media/process verification, and the Playwright visual QA script. No live verification was performed.

## Gaps and follow-ups for the lead

1. **Core route missing.** `nirmal-core` has no `/api/v1/preview/stage-upload` route (grep found none). `uploadBrowserMediaToCore` will get a 404; the blob fallback stays active, so the UI works without core. A core change is required to enable real upload. That is out of scope for this sub-agent.
2. **Test not wired into `npm test`.** `package.json` is out of scope, so `tests/feStagePlaybackAndInstantFixes.test.ts` runs only when invoked directly. The lead should add it to the `test` script.
3. **Browser file FPS.** An HTML `<video>` does not expose FPS. Browser-staged videos default to 24 fps.
4. **Brief items not mapped.** FE-STAGE-05, -25, -27, and -33 were not in the brief as written and were not addressed.
5. **FE-STAGE-29 interpretation.** A span-write conflict refetch is guarded by a clip generation check.

## Changed files

Source (all under `nirmal-studio/`):

- `src/lib/previewClient.ts`: stage-upload endpoint and `uploadBrowserMediaToCore`; WebSocket reconnect cooldown with `fallback_http` gating (FE-STAGE-06/08 area).
- `src/stores/stageStore.ts`: `shallowEqual` default for `useTransientSelector` (FE-STAGE-35); blob URL tracking and pruning; `patchMedia`.
- `src/stores/timelineStore.ts`: playback rate, volume, and mute state; `applyMediaDuration`; preferences preserved on `loadMedia`.
- `src/stage/transport.ts`: play/pause, shuttle, trim-at-playhead, and keyboard shortcut resolver (`resolveTransportShortcut`).
- `src/stage/useVideoSync.ts`: frame bounds, trim-out pause, seek-before-ready queueing, play-promise generations, genuine play errors surfaced (FE-STAGE-02/12/13/31 area).
- `src/stage/viewport.ts`: loupe magnification (FE-STAGE-23), wheel delta normalization (FE-STAGE-38), fit drag threshold (FE-STAGE-28), space-held flag. ResizeObserver still applies synchronously.
- `src/stage/paintStrokes.ts`: coverage-before-brush reset on user coverage (FE-STAGE-36); magnet nearest-edge (FE-STAGE-37); `sameBox`.
- `src/stage/useSpanManifest.ts`: span kind mapping, serial toggle runner (FE-STAGE-18), stale result dropping (FE-STAGE-19).
- `src/stage/useInstantFrameBridge.ts`: `buildInstantFrameRequest` (render mode, face, blur backend, ltx strength, ROI, upscale fields); cancel before supersede (FE-STAGE-04); preview-inferring telemetry (FE-STAGE-11); blob-URL hint (FE-STAGE-03/10); sensitivity, performance mode, and chain-upscale subscriptions (FE-STAGE-09).
- `src/stage/useMediaSource.ts`: per-media attempt counter (FE-STAGE-30); Tauri `convertFileSrc` fallback without error (FE-STAGE-22).
- `src/stage/diagnostics.ts`: preview hint constant; tighter OOM pattern (FE-STAGE-39); skip non-included spans (FE-STAGE-21).
- `src/stage/OpticalStage.tsx`: browser file staging and core upload/patch; metadata patching (FE-STAGE-01/02/07); Tauri picker dedupe by path (FE-STAGE-41); drag depth counter (FE-STAGE-42); blob pruning on unmount (FE-STAGE-17).
- `src/stage/SpanTrack.tsx`: unmount cleanup of rAF and drag state (FE-STAGE-40).
- `src/stage/StageChrome.tsx`: preview hint shown in HUD when not inferring.
- `src/stage/demoShowcase.ts`: import extensions only.
- `src/compare/CompareOverlay.tsx`: stale image load guards (FE-STAGE-34); loupe redraw cache; shared loupe magnification.
- `src/paint/CropFrame.tsx`: crop committed only on change (FE-STAGE-26).
- `src/paint/PaintSurface.tsx`: shared `nearestMagnet`; pointer-up point appended (FE-STAGE-37).
- `src/editor/TimelineStrip.tsx`: window-level transport shortcuts; mute button; volume/rate meter; trim set at playhead. Drawer labels `Queue`, `Problems`, `Terminal` preserved.
- `src/styles/strip.css`: meter rule.

Tests:

- `tests/feStagePlaybackAndInstantFixes.test.ts` (new): 45 tests.

Handoff:

- `docs/handoffs/s6-fe-stage-playback-fixes.md` (this file).

Cleanup:

- `nirmal-studio/node_modules` junction removed with `cmd //c rmdir node_modules` (exit 0); target `F:\Nirmal\nirmal-studio\node_modules` verified intact (40 entries).
- `nirmal-studio/dist` removed after build.

## Bugs found during verification

- `ArrowLeft`/`ArrowRight` never matched because key lowercasing applied only to single-character keys. Fixed; the test caught it.
- First post-drop request reconnected immediately because the cooldown started only on reconnect attempt. Fixed by setting `nextReconnectAt` when entering `fallback_http`.
- `pendingSeek` unused-variable error in `useVideoSync`. Fixed by using it in `flushPendingSeek`.
- `cmd /c mklink /J` reported exit 0 but created no junction. Created with PowerShell `New-Item -ItemType Junction` instead.
