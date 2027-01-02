# Handoff: `s7-topbar-terminal-tab` (Wave 7 FIX-6)

- **Worktree / branch:** `F:\T3-worktrees\Nirmal\t3-17333098-0aaf54851f1cc663` on `t3/wave-7-fix-6-topbar-terminal-tab-rich`
- **Base:** `3bfa0c2` (the branch's starting commit)
- **Status:** DONE. Committed on the worktree branch. Not merged, not pushed.
- **Scope:** the Live Terminal leaves the bottom dock for a TopBar `Terminal` tab that opens a full-canvas workspace over the area below the TopBar. Frozen contracts were not touched beyond the lead-authorized `terminalOpen` field. `logClient.ts`, the existing tests, `StageChrome.tsx`, `OpticalStage.tsx`, `deck/*`, `TopBarMenus.tsx`, `PreferencesModal.tsx`, `ModelHubDrawer.tsx`, `stage.css`, `index.css`, and `package.json` are unchanged.

## Changed files

| File | Change |
| --- | --- |
| `nirmal-studio/src/contracts/opticalStudioContract.ts` | `ThemeWorkspaceState` gains `terminalOpen: boolean`. `BottomDrawerId` is unchanged and still includes `'terminal'`. |
| `nirmal-studio/src/stores/themeStore.ts` | `terminalOpen: false` in `INITIAL_THEME_STATE`. New `themeActions.setTerminalOpen` writes state only and never calls `persist`. `reset()` keeps `terminalOpen` alongside `modelHubOpen` and `preferencesOpen`. `saveThemeWorkspace` does not write the flag, so it is session-only. |
| `nirmal-studio/src/components/StudioIcons.tsx` | New `IconTerminal`. |
| `nirmal-studio/src/editor/TimelineStrip.tsx` | `DRAWERS` keeps Queue and Problems only. The type excludes `'terminal'`. |
| `nirmal-studio/src/layout/Studio.tsx` | Bottom dock no longer mounts the terminal. `useLiveTerminalLogs(terminalTarget)` is lifted here. The hook result feeds the TopBar status and the overlay. `LiveTerminalDrawer` is mounted as a sibling of `.op-studio-body`. A ResizeObserver on `.op-topbar` sets `--op-terminal-top`. |
| `nirmal-studio/src/layout/TopBar.tsx` | New `Terminal` tab between Model Hub and Preferences: `op-topbar-button op-terminal-tab`, `aria-pressed={terminalOpen}`, `op-menu-label` label, connection dot (`data-tone` live / degraded / offline, `data-pulse` while inferring), and `op-mode-count op-terminal-err-badge` shown only when errors exist, capped at `99+`. `terminal` is an optional prop, defaulting to offline with zero errors. |
| `nirmal-studio/src/drawers/LiveTerminalDrawer.tsx` | Rewritten as the full workspace. Accepts an optional `terminalState`. Without it, a standalone wrapper opens its own stream, so the component still mounts on its own. Escape closes via a window `keydown` listener that respects `defaultPrevented`. |
| `nirmal-studio/src/lib/terminalView.ts` (new) | Pure helpers: category and level filters, labels, connection tone, badge capping, search stepping, row windowing, highlight splitting, metadata JSON, event age, export text and filename, stream target. No React or DOM. Imports use explicit `.ts` extensions so plain `node --test` can load it. |
| `nirmal-studio/src/styles/drawers.css` | Old `.op-terminal-drawer` / `.op-terminal-line` rules removed (no remaining references). New `.op-terminal-workspace` and `.op-term-*` styles. Reduced-motion list updated. |
| `nirmal-studio/src/styles/app.css` | `.op-terminal-dot`, `.op-terminal-err-badge`, pulse keyframes with a reduced-motion override. `.op-notice` gets `position: relative; z-index: 26` so error notices stay above the overlay (z 25). |
| `nirmal-studio/tests/wave7TopBarTerminalTab.test.ts` (new) | 36 tests: pure helpers on the real module, store behaviour, contract and icon presence, bottom-dock removal, Studio lift and overlay placement, TopBar tab order and states, locked strings, line caps, and server-rendered workspace markup through Vite `ssrLoadModule`. |
| `docs/handoffs/s7-topbar-terminal-tab.md` (new) | This file. |

## Workspace behaviour

- **Header:** connection pill (`Live stream` / `Polling core` / `Process output` / `Offline`), `Core 127.0.0.1:<port>` (or `not running`), total lines, error pill, warning pill, `Paused` pill while frozen, and `Last event <age>`, which re-renders once a second in its own component.
- **Filters:** category pills (All / Core / Worker / FFmpeg / UI), `Errors & Warnings`, search with a live `n / total matches` counter, up and down step buttons, and Enter / Shift+Enter stepping. Stepping grows the row window so the active match is always mounted.
- **Controls:** `Pause` freezes a snapshot and shows `Resume (N new)`, where N counts entries newer than the frozen anchor. `Copy All` copies every filtered line, not just the mounted rows. `Export .log` downloads a header plus the clipboard line format. `Clear` also clears the frozen view. `Close (Esc)`.
- **Table:** sticky header (`Time | Level | Source | Message | Details`), 3px severity rail per row, `INFO` / `WARN` / `ERROR` / `DBG` pills, `CORE` / `GPU` / `JOB` / `FFMPEG` / `STDERR` / `UI` source pills, `Show trace` for tracebacks, and `JSON` for non-empty metadata. Expansion state is kept per entry.
- **Performance:** only the newest 500 rows are mounted. `Show older` adds 500 at a time. Rows are memoised. Copy and export use the full filtered set.

## Verification

All commands run from `nirmal-studio` unless noted. A temporary junction was created first with `cmd //c mklink //J node_modules F:\Nirmal\nirmal-studio\node_modules`.

| Command | Exit | Result |
| --- | --- | --- |
| `npm run typecheck` (baseline, before edits) | 0 | `tsc --noEmit` clean |
| `node --test --test-concurrency=4 tests/*.test.ts` (baseline) | 0 | 702 tests, 702 pass, 0 fail |
| `npm run typecheck` (final) | 0 | `tsc --noEmit` clean |
| `npm run build` (final) | 0 | `vite build` succeeded (`built in 318ms`). It also prints a chunk-size advisory (main JS 1,423.72 kB, gzip 408.05 kB). I did not measure the baseline advisory, and bundling was not changed. |
| `node --test --test-concurrency=4 tests/*.test.ts` (final) | 0 | 738 tests in 184 suites, 738 pass, 0 fail, 0 cancelled, 0 skipped |
| `node --test tests/wave7TopBarTerminalTab.test.ts` | 0 | 36 pass, 0 fail |
| `npx tsc -p tsconfig.tests.json --noEmit` | 2 | Pre-existing, unrelated to this change: 242 errors, almost all `TS2591` (`node:` modules without `@types/node`) plus existing test typing issues. No error is attributed to the new or edited files beyond that same `TS2591` category. |

Line caps, measured with `wc -l`:

- `src/layout/Studio.tsx`: 308 (limit under 350)
- `src/layout/TopBar.tsx`: 187 (limit under 350)
- `src/editor/TimelineStrip.tsx`: 202 (limit under 350)
- `src/drawers/LiveTerminalDrawer.tsx`: 358. The brief asks for it to be "clean and well-factored" without a numeric cap, so it is over 350 on purpose. See open item 1.

Locked strings, all present and checked by the new test and the existing suites: `telemetryActions.setBatchInferring`, the `bottomMax` expression, `label="Resize bottom drawer" valuePx={drawerHeight}`, `aria-label="Mute audio"` with `aria-pressed={muted}`, `if (!navigator.clipboard?.writeText) {`, `.op-splitter:focus-visible .op-splitter-pill {`, `.op-media-thumb {`, `.nrm-update-banner {`, and no `.sr-only`.

`git diff --check`: exit 0, no whitespace errors.

Cleanup: the junction and `dist` are removed before commit (see the cleanup record below). `F:\Nirmal\nirmal-studio\node_modules` is not modified; the junction is removed with `rmdir`, which removes only the link.

## Decisions

1. **Overlay placement.** Studio measures the TopBar height and sets `--op-terminal-top` to that height plus 10px, which is the root's gap. The overlay therefore never paints under the TopBar, and the TopBar stays visible and clickable. TopBar z 30 is unchanged.
2. **Hook location.** The hook lives in Studio as specified, and the standalone wrapper handles the unlifted case. `logClient.ts` is untouched.
3. **`terminalOpen` is session-only.** It is excluded from `saveThemeWorkspace`, and `loadThemeWorkspace` always yields `false` for it.
4. **Search filters rows.** The existing filtering behaviour is kept. The counter reports matches in the filtered set, and stepping moves through them. The row window is enlarged when a match lies beyond it.
5. **Export.** A Blob plus a transient anchor with `download`. The object URL is revoked after one second.

## Open items and risks (read before merging)

1. **`LiveTerminalDrawer.tsx` is 358 lines.** No numeric cap applies to it in the brief. If the lead wants under 350, the two candidates are moving `LastEventAge` and the export download into helpers, which would need a new file outside this scope.
2. **The new test is not in `npm test`.** `package.json` lists test files explicitly, and that file is outside this scope. The lead should add `tests/wave7TopBarTerminalTab.test.ts` to the `test` script. The verification above used the `tests/*.test.ts` glob, as specified.
3. **The log stream now runs for the whole session.** Before this change it ran only while the bottom terminal drawer was open. Studio now holds the hook state, so every log flush re-renders Studio, and Studio renders the whole layout. Under heavy log output this could cost frames. It has not been measured on Windows and should be checked with a real inference run.
4. **Not verified on Windows in a running app.** No Tauri or browser run was done. The layout (TopBar-measured inset, z-order against the notice), the `.log` download inside WebView2, and the pulsing dot were checked only by source and server-render tests. The brief asks for Windows verification of Windows behaviour, so a manual pass is still required.
5. **Filter state resets on close.** Category, search, pause, and expansion are local to the workspace. Closing it clears them. This is deliberate for the first version.
6. **`BottomDrawerId` still contains `'terminal'`.** Per the lead's instruction, the type and `isBottomDockHidden` are unchanged. Nothing sets `activeBottomDrawer` to `'terminal'` any more.

## Cleanup record

Run before the commit, and recorded here with the results:

- `cmd //c rmdir nirmal-studio\node_modules`, which removes the junction only. The target `F:\Nirmal\nirmal-studio\node_modules` is confirmed intact afterwards.
- `rm -rf nirmal-studio/dist`, the output of this session's build. No `dist` existed at session start.
- `git status --short` is clean after the commit.
