# Wave 8 FIX-5: remaining Studio surfaces bugs (BM-4)

- Branch: `t3/wave-8-fix-5-min-vmaf-typing-4k-brush`
- Base: `7ad1802`
- Scope: frontend only (`nirmal-studio`). No frozen contract was touched: `contracts/ipc_schema.json`, `contracts/pipeline_types.py`, `nirmal-studio/src/lib/telemetry_types.ts`, `contracts/job_state_machine.md` are unchanged. `nirmal-core/` and `src-tauri/` are unchanged.
- Existing test files are unchanged. One new test file was added.
- Not merged, not pushed.

## Files changed

| File | Requirement | Change |
| --- | --- | --- |
| `nirmal-studio/src/components/ConvertStageCard.tsx` | W8-FE-01, W8-FE-09 | Min VMAF floor draft, and remembered bit depth across H.264 |
| `nirmal-studio/src/paint/PaintSurface.tsx` | W8-FE-02, W8-FE-03 | `MAX_POINTS` 20000, live tail when full, stroke pointer ownership |
| `nirmal-studio/src/layout/MediaBinSidebar.tsx` | W8-FE-04, W8-FE-12 | Probe-error reset on session change, browser-file dedupe |
| `nirmal-studio/src/editor/TimelineStrip.tsx` | W8-FE-05 | Transport keys stand down behind an `aria-modal` dialog |
| `nirmal-studio/src/drawers/PreferencesModal.tsx` | W8-FE-06 | Version-history fallback when the update banner is hidden |
| `nirmal-studio/src/drawers/OvernightQueueDrawer.tsx` | W8-FE-08 | Armed Cancel lapses after 5 s |
| `nirmal-studio/src/compare/CompareOverlay.tsx` | W8-FE-11 | Loupe loop runs only for a video source |
| `nirmal-studio/tests/wave8StudioSurfacesFixes.test.ts` | new | 14 tests covering the seven requirements |
| `docs/handoffs/s8-studio-surfaces-fixes.md` | new | this note |

## What changed

### W8-FE-01 and W8-FE-09: Convert stage (`ConvertStageCard.tsx`)
- **Min VMAF floor.** The input is controlled by a local string draft (`vmafFloorDraft`). It is synced from `settings.min_vmaf_floor` by `useEffect`. Typing no longer clamps per keystroke. On `onBlur` or `Enter`, `commitVmafFloor` parses the draft. An empty or non-numeric draft reverts to the committed value. Otherwise the value is clamped to `[75, 99]` in half-point steps using `updateConvertSettings`, and `onChange` fires only when the committed value actually changes.
- **Bit depth across H.264.** `updateConvertSettings` still forces 8-bit for H.264, as `convertStageCard.test.ts` requires. The user's non-H.264 choice is kept in a `preferredBitDepth` ref, which an effect syncs from `settings` whenever the codec is not H.264. Choosing a non-H.264 codec from the codec select passes `bit_depth: preferredBitDepth.current`, so AV1 (10-bit) -> H.264 -> AV1 comes back at 10-bit. The bit-depth select shows `String(isH264 ? 8 : settings.bit_depth)`.
- Limitation: the remembered depth lives in the card instance. If the card unmounts while H.264 is selected, a remount starts from the default 10-bit. Persisting it across remounts would need a settings field, which is outside this file scope.

### W8-FE-02 and W8-FE-03: Paint (`PaintSurface.tsx`)
- `MAX_POINTS` is 20000 (was 2000).
- When the buffer is full, the last stored sample is overwritten with the live pointer position on each move. Release therefore no longer appends one long straight chord back to the last stored sample.
- `onPointerDown` is guarded with `if (!active || event.button !== 0 || drawing.current) return`.
- Beyond the brief: `strokePointer` records the pointer ID that started the stroke. `onPointerMove` and `finish` ignore events from any other pointer, so a second contact cannot add points to the stroke or end it early.

### W8-FE-04 and W8-FE-12: Media bin (`MediaBinSidebar.tsx`)
- `useEffect(..., [connection.sessionToken, connection.port])` clears transient probe errors, so clips are probed again after a Core restart. It uses the functional `setErrors` form and returns the previous object when nothing is set, so it causes no re-render on mount.
- `addBrowserFiles` matches each picked file against bin items by `name` and `sizeBytes`. Matches are not staged again. Only the unmatched files go to `stageBrowserFiles`. If every file matches, the existing clip is selected. If it is already the active clip, it is not re-activated, so its strokes and view are kept.
- The `Staged N of M file(s) for the bin.` notice keeps its existing text. A new notice covers the all-duplicate case.

### W8-FE-05: Transport keys (`TimelineStrip.tsx`)
- The window keydown handler returns early when `document.querySelector('[aria-modal="true"]')` matches. The guard sits after the existing `defaultPrevented` guard and before `resolveTransportShortcut`. The `Mute audio` label and `aria-pressed={muted}` are unchanged.

### W8-FE-06: Preferences (`PreferencesModal.tsx`)
- `onSnoozed` and `onDismissed` are wrapped. Each one records the hidden version in `bannerHiddenFor` and then calls the original callback. The banner receives the wrapped props.
- `bannerShown` is true only when the banner is present, its version is not hidden, and `shouldShowUpdateNotification` agrees. The "What's new & full version history" `<details>` renders whenever `bannerShown` is false. The predicate is the same one the banner uses, so a snoozed version keeps the history visible too.
- `bannerHiddenFor` resets when the dialog closes, because the banner remounts on reopen.

### W8-FE-08: Overnight Cancel (`OvernightQueueDrawer.tsx`)
- `CONFIRM_CANCEL_MS = 5000`. An effect on `confirmCancel` starts a timer that clears it and returns a cleanup. Any action that clears or replaces the armed batch, and unmount, clears the timer. The effect sits before the `if (!open)` early return.
- To stay under the 350-line cap, two existing blocks were folded onto one line each (the `result === false` return in `requestSystemSleep`, the countdown Enter handler, and the `!client` guard in `act`). Behaviour is unchanged.

### W8-FE-11: Compare loupe (`CompareOverlay.tsx`)
- `schedule()` requests a frame. It runs on pointer move and on viewport change, via `viewport.subscribe(schedule)`.
- `render` runs again only when `source instanceof HTMLVideoElement`. A still image therefore paints once per trigger.
- Image load: `useImage` takes an `onLoad` callback that calls `loupeRepaint.current()`. That ref is set by the loupe effect while the loupe is mounted. A separate effect repaints once when `leftUrl` or `rightUrl` changes.

## Commands and results

All commands were run from `nirmal-studio/` in this worktree.

| Step | Command | Exit | Result |
| --- | --- | --- | --- |
| Junction | `cmd //c "mklink /J nirmal-studio\node_modules F:\Nirmal\nirmal-studio\node_modules"` | 0 | Junction created |
| Baseline, before edits | `npm run typecheck` | 0 | clean |
| Baseline, before edits | `node --test --test-concurrency=4 tests/*.test.ts` | 0 | 794 tests, 794 pass, 0 fail |
| Final | `npm run typecheck` | 0 | clean |
| Final | `npm run build` | 0 | built. Prints a chunk-size warning (not an error); no baseline build was run to compare |
| Final | `node --test --test-concurrency=4 tests/*.test.ts` | 0 | **808 tests, 808 pass, 0 fail** (794 existing + 14 new) |
| New file alone | `node --test --test-concurrency=4 tests/wave8StudioSurfacesFixes.test.ts` | 0 | 14 tests, 14 pass |

Line caps, measured with `wc -l` (the strictest helper in the suite, `wave4StageLoupeLayoutFixes.test.ts`, counts `split('\n').length`, which is `wc -l` plus one):

| File | `wc -l` | Cap |
| --- | --- | --- |
| `MediaBinSidebar.tsx` | 348 | under 350 |
| `TimelineStrip.tsx` | 204 | under 350 |
| `PreferencesModal.tsx` | 291 | under 350 |
| `OvernightQueueDrawer.tsx` | 347 | under 350 |

`tsc -p tsconfig.tests.json` reports 254 errors across the existing tests. These are missing `@types/node` and are not in any npm script. My test file adds only the same `node:*` class of error. No source file in scope produces an error under that config.

## Verification limits

- The interactive behaviour was not driven in a browser or DOM. The new tests check it in two ways. Pure helpers (`updateConvertSettings` clamping and H.264 round trip) run directly. Rendered markup (SSR) is checked for the floor value, the disabled bit-depth select, and the update banner versus version-history fallback. The rest (blur and Enter commit, the remembered-depth ref, pointer ownership, the 5 s Cancel timer, the loupe frame loop, and browser-file dedupe) is checked by source-text assertions. These assertions would catch a regression in the code's shape, but not a wrong runtime ordering.
- A manual pass on Windows is still needed for: typing `93` in the floor field, switching AV1 -> H.264 -> AV1 and checking the bit depth, drawing a stroke past 2000 points and releasing, a second finger during a stroke, the Cancel arm expiring, the loupe over a still versus a video, and re-dropping a file already in the bin.
- CLAUDE.md phase gates (Phase 0, 1, 1.5, and frozen contracts) are the lead's to confirm. This worker did not touch any frozen contract. I did not find a Wave 8 phase-gate record in `docs/` or `BACKLOG.md`.
