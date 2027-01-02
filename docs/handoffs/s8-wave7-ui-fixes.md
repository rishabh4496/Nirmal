# Handoff: `s8-wave7-ui-fixes` (Wave 8 FIX-4)

- **Worktree / branch:** `F:\T3-worktrees\Nirmal\t3-2d206a3a-12d133602ec5d7b9` on `t3/wave-8-fix-4-infotip-escape-trap-studio`
- **Base:** `7ad1802` (the branch's starting commit)
- **Status:** Implemented and committed on the worktree branch. Not merged, not pushed. No live browser or CDP run was done for this wave; verification is typecheck, build, and node tests.
- **Scope:** the Wave 7 UI and live visual-QA bugs (`W8-VQA-01`, `W8-VQA-02`, `W8-VQA-04`, `W8-VQA-05`, `W8-UI-01`, `W8-UI-04`, `W8-UI-05`, `W8-UI-06`, `W8-UI-07`, `W8-UI-09`, `W8-UI-11`, `W8-UI-12`, `W8-UI-13`, `W8-UI-14`, `W8-UI-15`). No existing test file was edited. No frozen contract was touched.

## Changed files

| File | Change |
| --- | --- |
| `nirmal-studio/src/components/InfoTip.tsx` | `suppressFocusOpenRef`: `dismiss(true)` sets it before `triggerRef.focus()`, and the trigger `onFocus` clears it and returns without reopening (`W8-VQA-01`). The placement layout effect now depends on `[open, info]` (`W8-UI-11`). Theme falls back to `.op-studio-root`'s `data-optical-theme` for InfoTips portaled outside the studio (`W8-UI-12`). The popover stops `onPointerMove` propagation so `ModelCards` tilt does not jitter (`W8-UI-13`). |
| `nirmal-studio/src/styles/infotip.css` | `.op-infotip-pop` gets `max-height: calc(100vh - 24px); overflow: auto;` (`W8-UI-11`). |
| `nirmal-studio/src/layout/TopBarMenus.tsx` | `PopoverMenu` outside-click ignores pointer events inside `.op-infotip-pop`, so a pinned InfoTip does not close the Layout, Scene, or Theme menu (`W8-UI-04`). |
| `nirmal-studio/src/layout/Studio.tsx` | `MemoScene`, `MemoSpecialistDeck`, and `MemoTimelineStrip` are module-level `memo` wrappers. `sceneStyle`, `sizes`, and `terminalStatus` are `useMemo`. `openModelHub`, `selectDrawer`, and `closeDrawer` are `useCallback` (`W8-UI-01`). `--op-terminal-top` is `topBarHeight + 20` so the overlay leaves a 10px island gap below the TopBar, not 0px (`W8-VQA-05`). |
| `nirmal-studio/src/drawers/LiveTerminalDrawer.tsx` | `useEscapeToClose` reads `onClose` through a ref and subscribes once per open session (`W8-UI-01`). The search input drops `className="op-field"` (`W8-VQA-02`). The active search match is stored as `activeId` (an entry id), and its index is resolved from the current matches, so eviction at the 2,500-line cap cannot move the highlight (`W8-VQA-04`). The banner reads "Copy & export include all matching lines." (`W8-VQA-05`). The literal `if (!navigator.clipboard?.writeText) {` is unchanged. |
| `nirmal-studio/src/styles/drawers.css` | `.op-term-search input` uses `var(--op-well)`, `var(--op-border-strong)`, `var(--op-ink)`, and `border-radius: 10px`, so the search box reads on `frosted-silica` (`W8-VQA-02`, `W8-UI-14`). |
| `nirmal-studio/src/stage/baseStyles.ts` | `:where(.op-field)` uses `var(--op-well,rgba(0,0,0,.35))` and `var(--op-border-strong,rgba(255,255,255,.14))` (`W8-UI-14`). |
| `nirmal-studio/src/deck/SpecialistDeck.tsx` | The config selector adds `chainDemosaic: s.chainDemosaic` on the existing selector line, so a chain toggle re-renders the deck (`W8-UI-07`). The CTA label is `ctaLabel(workflowMode, mode)`, which follows the resolved route (`W8-UI-05`). Line count stays at 349, under the 350 cap. |
| `nirmal-studio/src/deck/deckModel.tsx` | `buildDeckChecks` adds a `convert-chain` warning when Convert is focused and enabled alongside a chained demosaic, deblur, or upscale. It is a warning, not a block, because the chain runs instead (`W8-UI-05`). New export `ctaLabel(workflowMode, mode)` names a chained restore or upscale route, and keeps the focused stage's label otherwise (`W8-UI-05`). |
| `nirmal-studio/src/stage/useInstantFrameBridge.ts` | The queue subscription adds `convert`, `convertEnabled`, `subtitle`, and `subtitlesEnabled`, so CRF, codec, and checkpoint changes refresh Instant Frame (`W8-UI-06`). `selectPreviewView` sets a `stageNoticeStore.previewHint` when a live tier cannot render: playing, Core offline, or an excluded span (`W8-UI-15`). A module-level `coreOnline` flag is set by the hook effect. |
| `nirmal-studio/src/layout/TopBar.tsx` | The chain toggle is `disabled={chained && activeStages.length === 1}`, placed after `aria-pressed` (`W8-UI-09`). |
| `nirmal-studio/src/styles/app.css` | In the last `@layer components` block: `.op-mode-chain-toggle` gets a `::after` pseudo-element with `inset: -4px`, so the click and touch area is about 26px and the 18px dot and TopBar layout are unchanged. The `:disabled` state is styled (`W8-UI-09`). |
| `nirmal-studio/tests/wave8Wave7UiPolishAndFixes.test.ts` (new) | 34 tests. Behaviour tests run real modules: `ctaLabel`, the `convert-chain` warning, the Tier hints from `selectPreviewView`, and server-rendered terminal markup (no `op-field` on the search input, banner text). Source tests pin the wiring that node cannot drive: focus suppression, pointer propagation, memoization, CSS tokens and layers, and the line caps. |
| `docs/handoffs/s8-wave7-ui-fixes.md` (new) | This file. |

## Deviations from the brief

1. **`closeTerminal` is not a `useCallback`.** `tests/wave7TopBarTerminalTab.test.ts` (existing, not edited) asserts the literal `onClose={() => themeStore.setState({ terminalOpen: false })}` on `<LiveTerminalDrawer>`. Keeping the test green meant keeping the inline arrow. The `W8-UI-01` goal is still met: `useEscapeToClose` now reads `onClose` through a ref, so the inline arrow no longer re-subscribes the window listener on each render.
2. **`Studio` still re-renders on each log flush.** The brief asks for the terminal overlay to be isolated. The existing `wave7TopBarTerminalTab` and `wave4` tests require the single `useLiveTerminalLogs(` call to stay in `Studio.tsx`, and `TopBar` needs its status. So the hook stays in `Studio`. The heavy children (`Scene`, `SpecialistDeck`, `TimelineStrip`) now skip those renders via `memo` with stable props. `TAURI_LIVE_FLUSH_MS` is 50 ms in `logClient.ts`.
3. **`TopBar` chain-toggle title is unchanged.** A `title` ternary would break the existing `wave7MultiSelectStages` regex that pins the literal `title={\`Combine …\`}`. The disabled state is conveyed by `disabled` and the dimmed style.
4. **The `W8-UI-15` excluded-span hint is not unit-tested.** It needs `coreOnline === true`, which only the hook effect sets. The playing and offline hints are tested. The excluded-span branch is reviewed by reading only.
5. **The InfoTip focus behaviour is checked by source only.** Node has no DOM, so the Escape-does-not-reopen path is pinned by regex on the suppression ref and the `onFocus` early return, not by driving a focus event.

## Verification

All commands run from `F:\T3-worktrees\Nirmal\t3-2d206a3a-12d133602ec5d7b9\nirmal-studio`, with the temporary `node_modules` junction to `F:\Nirmal\nirmal-studio\node_modules`.

| Command | Exit | Result |
| --- | --- | --- |
| `npm run typecheck` (`tsc --noEmit`) | 0 | Clean, before and after the changes. |
| `node --test --test-concurrency=4 tests/*.test.ts` (baseline, before edits) | 0 | `tests 794`, `pass 794`, `fail 0`. |
| `node --test --test-concurrency=4 tests/*.test.ts` (final) | 0 | `tests 828`, `suites 209`, `pass 828`, `fail 0`, `cancelled 0`, `skipped 0`, `todo 0`. That is the 794 existing tests plus 34 new ones. |
| `node --test tests/wave8Wave7UiPolishAndFixes.test.ts` | 0 | `tests 34`, `pass 34`, `fail 0`. |
| `npm run build` (`vite build`) | 0 | Built. The only output is the existing chunk-size advisory for the main bundle (about 1.49 MB, 428 kB gzip). |

Line caps (`wc -l`): `Studio.tsx` 321 (was 308), `TopBar.tsx` 216 (was 215), `SpecialistDeck.tsx` 349 (was 349). All are under 350.

Note: `tsconfig.tests.json` is not a working gate in this repo, and I did not measure it before this wave. Its current run reports 256 errors (`npx tsc --noEmit -p tsconfig.tests.json`, exit 2). About 251 sit in existing test files. The other 5 are `TS2591` (no `@types/node` installed) in the new test file, the same class the existing tests hit. None are in the changed source files. The one non-`TS2591` error in the new file (an unnarrowed `assert.ok` result) was fixed.

## Cleanup

Before commit, the temporary `nirmal-studio\node_modules` junction is removed with `cmd /c rmdir`, and `nirmal-studio\dist` is deleted. `git status --short` should list only the files above.
