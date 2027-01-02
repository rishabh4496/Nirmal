# Handoff: `s6-wave6-ui-fixes` (Sub-Agent W6-FIX-CLAUDE-1)

- **Worktree / branch:** `F:\T3-worktrees\Nirmal\t3-a5992045-3bdb7bf2e00c8a30` on `t3/wave-6-fix-multi-item-batch-merge`
- **Base:** `e9f8e09` (the branch's starting commit)
- **Status:** DONE for W6-UI-01 through W6-UI-12, with three deviations from the brief (listed below). Nothing is merged.
- **Phase gate reading:** the repo holds no Phase 0, 1, or 1.5 record for this wave. Source edits were made on the lead's dispatch, the same reading the wave 4 handoff used. No frozen contract was touched: `contracts/**`, `nirmal-studio/src/lib/telemetry_types.ts`, and `nirmal-studio/package.json` are unchanged.

## Changed files

| File | Item(s) | Change |
| --- | --- | --- |
| `nirmal-studio/src/components/upscale/v2QueueState.ts` | W6-UI-01 | `batch.item` with an existing row now computes the merged row with `mergeBatchItems(batch.items, [incoming], batch.state)[0]` and replaces `prevItem` in place with `batch.items.map`. Unmatched items are still appended. Sibling rows and count are preserved. |
| `nirmal-studio/src/components/upscale/upscale.css` | W6-UI-02 | `.nirmal-v2-track-indeterminate-static` base rule, the `prefers-reduced-motion` override, and the `data-nirmal-motion='off'` / `data-nirmal-lite='on'` / `data-nirmal-gpu-saver='active'` override are all `width: 40%` (was `100%`). The active class is `-static` under reduced motion, so its base rule was the one producing the false full bar. |
| `nirmal-studio/src/lib/modelHubClient.ts` | W6-UI-03 | `HubModelEntry` gains `download_indeterminate?: boolean` and `download_bytes_done?: number \| null`. Both are set in `normalizeHubItem`. `download_indeterminate` is true when state is `downloading`, the total is absent or 0, and no percent is reported. |
| `nirmal-studio/src/drawers/ModelHubCardList.tsx` | W6-UI-03 | New exported `describeDownloadStatus(model)`. Indeterminate renders `Downloading… <size> downloaded` (or `Downloading…`). The `<progress>` omits `value` when indeterminate. |
| `nirmal-studio/src/drawers/ModelHubDrawer.tsx` | W6-UI-04, 05, 08 | See "W6-UI-04 / 05 / 08" below. 313 lines (cap 350). |
| `nirmal-studio/src/components/TopBarGpuPill.tsx` | W6-UI-06, 07 | `getGpuDeviceSnapshot` and `preflightDevice` treat a total `<= 0` as `null`. The rung chip gate is `connection.connected && healthSnapshot?.http_ready !== false`, the same gate as the label's `'Core offline'` branch. 322 lines (cap 350). |
| `nirmal-studio/src/components/StudioEmblem.tsx` | W6-UI-09, 12 | Reads `useThemeStore((s) => s.theme) === 'frosted-silica'` itself. Light strokes are dark cyan/slate at full opacity, each at least 3:1 against `#f3f5f8`. Rotation steps by `dt` seconds (`SPIN` rates in rad/s, equal to the old per-frame steps at 60 Hz) and draws at most about 30 fps (`FRAME_INTERVAL_MS = 32`). 281 lines (cap 350). |
| `nirmal-studio/src/scene/Scene.tsx` | W6-UI-10, 11 | The 2D fallback assigns `canvas.width` / `height` only when they differ from the buffer size. A `resize` listener re-applies `setPixelRatio(Math.min(1.5, dpr))` when `devicePixelRatio` changes. 348 lines (cap 350). |
| `nirmal-studio/tests/wave6BatchHubSceneAndEmblemFixes.test.ts` (new) | all | 29 tests. Runtime checks for the batch reducer, `normalizeHubItem`, the card list, and the gpu label and pill. Source and CSS contract checks for the remaining items. Contrast math for the light strokes. Line caps for the six `.tsx` files. |
| `docs/handoffs/s6-wave6-ui-fixes.md` (new) | - | This file. |

Not changed: `src/layout/TopBar.tsx` (identical to HEAD), `package.json`, `contracts/*`, `src/lib/telemetry_types.ts`, and `TopBarModelPopover.tsx` (out of scope).

## W6-UI-04 / 05 / 08 (ModelHubDrawer)

- **04:** when the license `alertdialog` opens, focus moves to `Not now`. It has `aria-describedby` pointing at the body paragraph (`useId`). Escape clears `pending` first and closes the drawer only when no prompt is open. When the prompt closes, focus returns to the Download button that opened it (`returnFocusRef`, set only if focus was on an element).
- **05:** `generationRef` is a monotonic counter. `refresh()` and `run()` bump it. The poll captures it at the start of each tick and breaks out of its loop when stale. A stale poll neither sets models nor sets status. It also does not trigger a refresh.
- **08:** `persistRoots` calls `onCoreRestart()` right after `saveWeightRoots` resolves, before the readback. The readback is wrapped in try/catch, so a throwing `getWeightRoots()` no longer hides the success message. `addRoot` rejects a duplicate with the notice "That folder is already a weights folder. Nothing was changed." The comparison is trimmed, and case-insensitive when `navigator.userAgent` contains `Windows`. It still calls `persistRoots([...roots, rootInput.trim()])`.

## Deviations from the brief

- **W6-UI-03: `download_percent` stays `number`, not `null`.** Widening it to `number | null` fails typecheck in `src/components/TopBarModelPopover.tsx` at lines 193, 298, and 299 (`Math.max` / `Math.min` on `number | null`). That file is out of scope, so I could not fix it. I measured it: `npx tsc --noEmit` exited 2 with five errors (three in `TopBarModelPopover.tsx`, two in `ModelHubCardList.tsx`). I reverted to `number` and added the explicit `download_indeterminate` flag. `download_percent` stays 0 for an unknown total, which is the previous behavior, so `TopBarModelPopover` is unchanged. To adopt `null`, the lead must add `TopBarModelPopover.tsx` to scope and change the three sites to `?? 0`.
- **W6-UI-09: the emblem reads the theme itself, not a `lightTheme` prop from `TopBar`.** `tests/wave2FrontendIntegrationFixes.test.ts` pins the exact JSX `<StudioEmblem paused={emblemPaused} suspendWebgl={liteMode} />`. Passing a new prop would break it, and that test may not be edited. `TopBar.tsx` is unchanged.
- **W6-UI-11: the Scene pixel-ratio cap stays at `1.5`, not `2`.** The brief's formula used `2`. The existing `renderer.setPixelRatio(Math.min(1.5, ...))` and the cap of `1.5` were kept, so the background renderer's GPU cost does not rise.
- **`npm test` does not run the new suite.** `package.json` is outside scope. The lead must add `tests/wave6BatchHubSceneAndEmblemFixes.test.ts` to the `test` script. Until then it runs only through its own `node --test` command.

## Commands and results

All runs from `nirmal-studio` unless noted. Exit codes are from the shell.

| # | Command | Exit | Result |
| --- | --- | --- | --- |
| 1 | `cmd /c mklink /J nirmal-studio\node_modules F:\Nirmal\nirmal-studio\node_modules` | 0 | Junction created. |
| 2 | `npm run typecheck` (after the first two edits, `v2QueueState.ts` and `upscale.css`) | 0 | `tsc --noEmit` clean. |
| 3 | `npx tsc --noEmit` (after widening `download_percent` to `number \| null`) | 2 | 5 errors, all as described under Deviations. Reverted. |
| 4 | `node --test --test-name-pattern="W6-UI-01" tests/wave6BatchHubSceneAndEmblemFixes.test.ts` with the original `mergeBatchItems(...)` line restored | 1 | 1 of 3 pass. Two fail: "replaces the matched row in place…" and "does not duplicate a row…". This shows the regression test catches the bug. The fix was then restored. |
| 5 | `npm test` (first run, before the follow-up fixes) | 1 | 619 tests, 615 pass, 4 fail. Failures: `FE-SET-12` and "keeps Scene.tsx modular" (the file measured 350 lines, cap is `< 350`), `wave2` "TopBar suspends the emblem…" (I had added a prop to the TopBar JSX), and `wave3` "persists the trimmed path…" (the Add folder call text changed). Fixed by trimming Scene by one line, reverting `TopBar.tsx` and moving the read into the emblem, and keeping the literal `persistRoots([...roots, rootInput.trim()])` call. No existing test was edited. |
| 6 | `npm run typecheck` (final) | 0 | Clean. |
| 7 | `npm test` (final) | 0 | 619 tests, 151 suites, 619 pass, 0 fail, 0 cancelled, 0 skipped, 0 todo. |
| 8 | `npm run build` (final) | 0 | `vite build` built in 346 ms. Chunk-size warning only. |
| 9 | `node --test tests/wave6BatchHubSceneAndEmblemFixes.test.ts` (final) | 0 | 29 tests, 8 suites, 29 pass, 0 fail. |
| 10 | `cmd /c rmdir nirmal-studio\node_modules` | 0 | Junction removed. Shared `F:\Nirmal\nirmal-studio\node_modules` still has 44 entries. |
| 11 | `cmd /c rmdir /s /q nirmal-studio\dist` | 0 | Build output removed. Before removal I confirmed `dist` was a real directory with no links inside. |

Line counts (final, `wc -l`): `TopBarGpuPill.tsx` 322, `StudioEmblem.tsx` 281, `TopBar.tsx` 154, `Scene.tsx` 348, `ModelHubDrawer.tsx` 313, `ModelHubCardList.tsx` 112. All are under 350.

## Not verified

- **No visual or browser QA.** The light-theme contrast is checked by a computed WCAG ratio, not by looking at the emblem on the frosted-silica theme.
- **No real-hardware run on Windows.** The 30 fps throttle, the DPR follow on monitor change, and the 2D fallback were not measured on a 120 Hz or 144 Hz display.
- **W6-UI-04 and W6-UI-05 are covered by source-contract tests only.** No DOM test drives the focus return, the Escape path, or the poll race. One known edge: after "Accept and download", the Download button is disabled while busy, so focus return may not land on it. The focus then falls back to the document.
- **W6-UI-08 Windows detection** uses `navigator.userAgent`. It was not checked in the WebView2 host.
