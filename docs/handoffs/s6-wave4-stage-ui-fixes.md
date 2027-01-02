# Handoff: `s6-wave4-stage-ui-fixes` (Sub-Agent W4-FIX-CLAUDE-1)

- **Worktree / branch:** `F:\T3-worktrees\Nirmal\t3-50f5ac68-e8fc7db03531dd45` on `t3/wave-4-fix-stage-loupe-video-sync-splash`
- **Base:** `main` @ `9ead313` (the branch's starting commit)
- **Status:** PARTIAL. Most items are done and verified. Four items are blocked by a test or a file-scope rule and are listed under "Blocked: needs lead decision". Nothing is merged.
- **Phase gate reading:** the repo holds no Phase 0, 1, or 1.5 record for this wave. Source edits were made on the lead's dispatch, the same reading the wave 3 handoff used. No frozen contract was touched: `contracts/**`, `nirmal-studio/src/lib/telemetry_types.ts`, and `nirmal-studio/package.json` are unchanged.

## Blocked: needs lead decision

1. **W4-UI-19, dark `--op-ink-faint` to `#7d8899`: reverted, not applied.** The change is in `src/styles/tokens.css`, but the same value is mirrored in `splash/splash.css` (line 31, outside my scope) and in the bootstrapper theme JSON (`packaging/windows/art/bootstrapper-theme.json`, `inkFaint`, outside my scope). With only `tokens.css` changed, two tests fail: `installerArtAndSplash.test.ts` "inkFaint equals tokens.css --op-ink-faint" and "splash/splash.css ... mirrors tokens.css custom properties by name and value". Those tests are kept as they are. To apply it, the lead must add `splash/splash.css` and `packaging/windows/art/bootstrapper-theme.json` to scope and change all three in one commit.
   - Measured contrast against the dark void background `--op-bg-void` (`#090a0d`): `#6b7688` = 4.31:1, `#7d8899` = 5.52:1. The brief's "5.23:1" figure does not match the token it names.

2. **W4-UI-07, `setTrimAtPlayhead` (`src/stage/transport.ts`): not clamped.** The one-frame minimum is applied on the drag path (`SpanTrack.tsx`) and exported as `clampTrimIn` / `clampTrimOut` from `transport.ts`. The keyboard I/O path still allows in == out. `tests/feStagePlaybackAndInstantFixes.test.ts` lines 411-420 assert exactly that (trim-in 90 with trim-out 40 yields 40, and trim-out 10 with trim-in 40 yields 40). The fixture has 240 frames, so the clamp would yield 39 and 41 and break those assertions. Changing the assertions is a test edit, so I did not make it. Decision needed: update those two expectations to 39 and 41, and then call `clampTrimIn` / `clampTrimOut` from `setTrimAtPlayhead`.

3. **W4-UI-17, `src/lib/compareRuns.ts`: not changed.** The brief asks for unpin/revoke of a snapshot when a slot replaces it. `tests/instantFrameAndCompareRuns.test.ts` lines 556-577 require the opposite: after pins s1..s4 the list must hold 3 snapshots (s2, s3, s4), with s3 still unreferenced by any slot and its URL still active. The brief also said to keep the current behavior if the test required it. Unreferenced snapshots are bounded by `maxSnapshots` (default 12) and are not exposed to the UI (only `pinnedSnapshotA/B` reach it), so there is no unbounded leak. Decision needed: accept the bounded behavior, or change that test.

4. **`npm test` does not run the new suite.** `package.json` is outside my scope. `tests/wave4StageLoupeLayoutFixes.test.ts` is run with `node --test` directly. The lead must add it to the `test` script to include it.

## Changed files

| File | Item(s) | Change |
| --- | --- | --- |
| `src/styles/compare.css` | W4-UI-01, 11, 13, 12 | `.op-loupe` is content-sized (`width/height: auto`, `border-radius: 14px`, flex row, gap 8px). The keyframe animates opacity only. Removed dead selectors `op-compare-layer`, `op-split-divider`, `op-compare-label`, `op-loupe-anchor`, `op-loupe__readout`, `op-compare-bar`, `op-snapshot-pill`, and the `data-animate` rules. Added `.op-compare-pending`. `.op-loupe { ... var(--op-compare-stroke) }` and `.op-split-handle` are kept because `specUiBugfixes.test.ts` asserts on them. |
| `src/compare/CompareOverlay.tsx` | W4-UI-01, 11 | `LENS_PX` (170) replaced by `CELL_PX = 140`, used for the `draw()` size and both canvas styles, so Source and Restored are both visible. Split mode with no `rightUrl` shows a "Restored frame pending" badge on the right side. |
| `src/stage/useVideoSync.ts` | W4-UI-02 | `FRAME_EPSILON = 1e-6`. Added to `frameAtTime` and to `exact` in the playback tick. |
| `src/stage/useMediaSource.ts` | W4-UI-03 | Removed the `thumbnailUrl` shortcut. The `blob:` / `data:` branch and the core-stream fallback (`retry: attempt > 0 && polls === 0`) are kept. |
| `src/stores/telemetryStore.ts` | W4-UI-04 | `batchInferring: boolean` (initial `false`, reset by `reset()`). `inferringFor(jobState, batchInferring)` ORs it with `previewInferring` and the job state. New `telemetryActions.setBatchInferring(active)`, idempotent. |
| `src/layout/Studio.tsx` | W4-UI-04, 10, 16 | The queue subscription calls `telemetryActions.setBatchInferring(next.batches.some(batchHasActiveWork))`. `bottomMax = max(140, min(640, viewportHeight - 360))`. The bottom splitter gets `valuePx={drawerHeight}`. |
| `splash/splash.ts` | W4-UI-05 | The `catch` in `completeTransition()` re-arms `fallbackTimer` for 1000 ms. All milestone keys and labels are unchanged. |
| `src/stage/useSpanManifest.ts` | W4-UI-06 | `manifest.current = null; setNotice(null)` moved to a `[jobId]`-only effect. A 404 from the spans endpoint adopts an empty manifest and sets no notice. |
| `src/stage/transport.ts` | W4-UI-07 | Added exported `clampTrimIn` / `clampTrimOut`. `setTrimAtPlayhead` is unchanged (see blocked item 2). |
| `src/stage/SpanTrack.tsx` | W4-UI-07 | Drag path uses `clampTrimIn` / `clampTrimOut` with `totalFrames`. |
| `src/stage/OpticalStage.tsx` | W4-UI-08, 09 | For stills, the decoded natural size wins once both sides are above 1. The decoded size is written back to the bin when the probe disagreed (`onImageLoad`). 352 lines (cap 500). |
| `src/stage/baseStyles.ts` | W4-UI-08, 12 | The whole injected block is in `@layer base { ... }`, so `components` rules win. `.op-world .op-layer` gets `object-fit: fill`. |
| `src/styles/paint.css` | W4-UI-12 | Removed dead `.op-brush-anchor`, `.op-crop-frame` (+`::before`), and `.op-crop-handle--{nw,n,ne,e,se,s,sw,w}`. |
| `src/styles/stage.css` | W4-UI-12 | Removed dead `.op-stage-canvas-wrap` (+ `[data-panning]`, `[data-animate]`, `> :is(canvas,video,img)`), `.op-stage-canvas`, `.op-stage-layer`, `.op-stage-layer--preview` (+ `[data-visible]`), and their reduced-motion rule. |
| `src/styles/app.css` | W4-UI-12, 20 | Removed `.sr-only` from the `.visually-hidden` selector list (`.sr-only` was never used). Appended the media-bin block that was inline in `MediaBinSidebar.tsx`, left unlayered so it keeps its cascade against `MediaDropzone.css`. Added `.op-media-thumb` and `.op-media-meta`. |
| `src/layout/MediaBinSidebar.tsx` | W4-UI-20 | Removed the inline `BIN_STYLES` block and `<style>` tag (moved to `app.css`). Added `binThumbSrc(item)` and a thumbnail span per row: an `<img>` for `data:image/` or `blob:` images, and a play glyph for videos without a poster. 336 lines (cap 350). |
| `tests/wave4StageLoupeLayoutFixes.test.ts` (new) | all | 38 tests. Runtime checks for `frameAtTime`, `clampTrimIn` / `clampTrimOut`, and the telemetry store. Source checks for the CSS, `.tsx`, and splash changes, plus line caps. |
| `docs/handoffs/s6-wave4-stage-ui-fixes.md` (new) | - | This file. |

Not changed: `src/lib/compareRuns.ts` (blocked item 3), `src/styles/tokens.css` (blocked item 1), `package.json`, `contracts/*`, `src/lib/telemetry_types.ts`.

## Deviations from the brief

- **`setBatchInferring` lives on `telemetryActions`,** not on the store state. The brief wrote `telemetryStore.getState().setBatchInferring(...)`. The existing `setPreviewInferring` follows the `telemetryActions` pattern, and state should hold data, so I followed that pattern.
- **W4-UI-03:** `useMediaSource.ts` has no `isBrowserOnlyPath` call. The shortcut that existed was the `thumbnailUrl` blob/data branch, which ran before the source loaded and handed a still thumbnail to the video element. It is removed.
- **W4-UI-13 pending state:** a small glass badge ("Restored frame pending") in the right half. The right side is not covered, so the base video stays visible beneath it.
- **W4-UI-08 also writes back:** `onImageLoad` patches the media bin's width/height to the decoded size when the probe disagreed. This is the "probe sync" part of W4-UI-09.
- **W4-UI-20 thumbnails** come only from `item.thumbnailUrl`. This change does not generate new poster frames, so most video rows show the play glyph.
- **W4-UI-12 dead selectors** were checked against `src/`, `tests/`, and `splash/` (whole-token match), and `.css` files are excluded from that search. Kept on purpose:
  - `.op-splitter-*` and `.op-splitter-wrap-*`: built dynamically in `Splitter.tsx`.
  - `.op-split-handle`, `.op-loupe`, `.op-divider`, `.op-paint-surface`, `.op-crop-handle`, `.op-brush-ring`: referenced by source or by contract tests.
- **`@layer base` cascade change:** the base block used to be unlayered, so it beat every `components` rule. Now `src/styles` rules win over it. That is the intended effect, but it also changes any stage rule that overlapped a base rule (for example `.op-track`, `.op-span`, `.op-optical-stage`). Visual QA has not been run.

## Commands and results

All runs from `nirmal-studio` unless noted. Exit codes are from the shell.

| # | Command | Exit | Result |
| --- | --- | --- | --- |
| 1 | `cmd /c mklink /J nirmal-studio\node_modules F:\Nirmal\nirmal-studio\node_modules` | 0 | Junction created. |
| 2 | `npm run typecheck` (baseline, before edits) | 0 | `tsc --noEmit` clean. |
| 3 | `npm test` (baseline, before edits) | 0 | 555 tests, 133 suites, 555 pass, 0 fail. |
| 4 | `npm test` (after first edit batch, before the token revert) | 1 | 555 tests, 553 pass, 2 fail. Both failures were `installerArtAndSplash.test.ts` token-mirror tests caused by the `tokens.css` change. Recorded for the record. |
| 5 | `npm test` (after the token revert) | 0 | 555 pass, 0 fail. |
| 6 | `node --test tests/wave4StageLoupeLayoutFixes.test.ts` (first run) | 0 | 38 tests, 11 suites, 38 pass, 0 fail. |
| 7 | `npm run typecheck` (final) | 0 | Clean. |
| 8 | `npm run build` (final) | 0 | `vite build` built in about 310 ms. Chunk-size warning only. |
| 9 | `npm test` (final) | 0 | 555 tests, 133 suites, 555 pass, 0 fail, 0 cancelled, 0 skipped, 0 todo. |
| 10 | `node --test tests/wave4StageLoupeLayoutFixes.test.ts` (final) | 0 | 38 tests, 11 suites, 38 pass, 0 fail. |
| 11 | `cmd /c rmdir nirmal-studio\node_modules` | 0 | Junction removed. Shared `F:\Nirmal\nirmal-studio\node_modules` still has 40 entries, including `typescript`. |
| 12 | `rm -rf nirmal-studio/dist` | 0 | Build output removed. It is a real directory, not the junction. |

Line-cap checks (final): `CompareOverlay.tsx` 262, `Studio.tsx` 282, `MediaBinSidebar.tsx` 336 (under 350), `SpanTrack.tsx` 160, `OpticalStage.tsx` 352 (under 500). Also checked by the new suite.

Line endings: every touched file and the new files are uniformly CRLF, matching the surrounding files (0 lines without CR).

## Not verified

- No live run: the app was not started and no visual QA was done. The loupe layout, the pending badge, the media-bin thumbnails, and the `@layer base` cascade are checked against source and the unit suite only.
- No Windows runtime verification of media or splash behavior. The splash retry and the FFmpeg stream fallback are checked against source only.
- Nothing was run against ports `4789`, `1420`, or `9240`.

## Cleanup pass record

- Changed files: 16 modified source/style files, plus 2 new files (`tests/wave4StageLoupeLayoutFixes.test.ts` and this handoff).
- Junction and `dist` removed (commands 11 and 12). `git status --short` shows only the files being committed.
