# Handoff: `s6-wave5-deck-crop-fixes` (Sub-Agent W5-FIX-CLAUDE-2)

- **Worktree / branch:** `F:\T3-worktrees\Nirmal\t3-f4e818f9-f2bc3982844c8ba4` on `t3/wave-5-fix-focus-contrast-lora-face`
- **Base:** branch start commit `e9f8e09`
- **Status:** DONE for every item in the dispatch (`W5-DCK-01`, `02`, `03`, `04`, `05`, `07`, `08`, `09`). Verification is green. Nothing is merged. Three follow-ups need a lead decision; see "Needs lead decision".
- **Phase gate reading:** the repo holds no Phase 0, 1, or 1.5 record for this wave. Source edits were made on the lead's dispatch, the same reading the wave 3 and wave 4 handoffs used. No frozen contract was touched: `contracts/**`, `nirmal-studio/src/lib/telemetry_types.ts`, and `nirmal-studio/package.json` are unchanged.

## Changes by item

| Item | File | Change |
| --- | --- | --- |
| W5-DCK-01 | `nirmal-studio/src/styles/app.css` | `:focus-visible` outline is `var(--op-accent-ink)`. Added `.op-splitter:focus-visible .op-splitter-pill { background: var(--op-accent-ink); }`. |
| W5-DCK-02 | `nirmal-studio/src/styles/deck.css` | New `.op-lora-item` block: `flex-wrap: wrap`; `.op-lora-item > .op-slider-field { flex: 1 1 100% }`; `.op-lora-item .op-toggle > span { min-width: 0; overflow-wrap: anywhere }`. The shared `.op-lora-item, .op-row` rule is untouched. |
| W5-DCK-03 | `nirmal-studio/src/styles/deck.css` | New `.op-reference` rule with the specified declarations. The class is already rendered at `src/deck/FaceIdentitySection.tsx:71`. |
| W5-DCK-04 | `nirmal-studio/src/editor/TimelineStrip.tsx` | Mute: `aria-label` is fixed at `"Mute audio"`, and `aria-pressed={muted}` carries the state. Span Include/Exclude: `aria-pressed` removed, since the visible verb flips with state. |
| W5-DCK-05 | `nirmal-studio/src/paint/CropFrame.tsx` | Layer style is `overflow: 'clip', overflowClipMargin: '8px'` (was `overflow: 'hidden'`). |
| W5-DCK-09 | `nirmal-studio/src/paint/CropFrame.tsx` | `end()`: when `sameBox(next, origin)` and `boxRef.current` is mounted, `Object.assign(boxRef.current.style, boxStyle(origin))` runs. The store branch is unchanged. |
| W5-DCK-07 | `nirmal-studio/src/deck/LoraSection.tsx` | `{' '}` after `{status.nemoFrameworkQlora.reason}`. |
| W5-DCK-08 | `nirmal-studio/src/lib/loraClient.ts` | The `response.json()` rejection handler throws `LoraClientError('offline', 'Core API did not respond in time (API may be offline).')` when `controller.signal.aborted`. It falls back to `undefined`, which yields `invalid_response`, otherwise. See deviation 1. |
| new | `nirmal-studio/tests/wave5DeckCssCropAndAriaFixes.test.ts` | 17 tests. Source checks for CSS, TSX, and line budgets. Behavioral checks for the LoRA client with a stubbed `fetch` and `mock.timers`. |
| new | `docs/handoffs/s6-wave5-deck-crop-fixes.md` | This file. |

## Deviations and decisions

1. **W5-DCK-08 also checks the caller's signal.** A caller cancellation during the body read now yields `aborted` ("Request cancelled."), not `offline`. Because `controller` is aborted by both the timer and the caller, checking `controller.signal.aborted` alone would report a user cancel as a timeout. The fetch `catch` block already orders the checks this way. A test covers it.
2. **W5-DCK-04 has a visual side effect outside my scope.** `src/styles/strip.css:40` styles `.op-timeline-strip .op-btn[aria-pressed='true']`. Excluded spans used to get that pressed highlight through `aria-pressed={!included}`. With `aria-pressed` removed, they no longer do. Semantics are now consistent, but the excluded-span button loses its highlight. `strip.css` is not in my owned scope, so I did not add a replacement. A follow-up could key a `data-excluded` attribute from `strip.css`.
3. **W5-DCK-01 contrast, measured.** Raw default accent `#22d3ee` against `--op-bg-void` `#f3f5f8` is 1.65:1. The ink mix at 46% (`#166b7f`) is 5.58:1. The dark themes use 100% mix, which is the raw accent, so their appearance is unchanged. Measured with a small WCAG relative-luminance script outside the repo.
4. **Stale-style reset (W5-DCK-09) placement.** The reset runs only in the `sameBox` branch, as the brief specifies. Returning to origin after a move is not an edit, so the store and React do not rewrite the style. Without the reset, the last rAF style would remain on the node.

## Needs lead decision

1. **`npm test` does not run the new suite.** The `test` script in `nirmal-studio/package.json` lists files explicitly, and that file is out of my scope. `tests/wave5DeckCssCropAndAriaFixes.test.ts` runs only via `node --test tests/wave5DeckCssCropAndAriaFixes.test.ts`. The lead must add it to the `test` script. Until then `npm test` still reports 619 pass, the same as before this change.
2. **Strip highlight for excluded spans** (deviation 2). Decide whether to key a `data-excluded` attribute from `strip.css`, which is a file the lead must add to scope.
3. **Test-tree typecheck is not clean, and that predates this change.** `tsconfig.tests.json` is not wired into any npm script. `@types/node` is not installed, so `npx tsc -p tsconfig.tests.json --noEmit` reports `TS2591` on every `node:*` import across all test files. The baseline has 232 errors. After this change there are 226, because my new file now adds only the same `TS2591` class of error. Decision: install `@types/node` and register `tsconfig.tests.json`, or leave it.

## Exact commands and results

Worktree root `F:\T3-worktrees\Nirmal\t3-f4e818f9-f2bc3982844c8ba4`. The `nirmal-studio\node_modules` junction to `F:\Nirmal\nirmal-studio\node_modules` was created with `cmd /c mklink /J`, and removed before commit with `cmd /c rmdir`.

| Step | Command (run in `nirmal-studio`) | Exit | Result |
| --- | --- | --- | --- |
| Baseline before edits | `npm run typecheck` | 0 | clean |
| Baseline before edits | `npm test` | 0 | 619 tests, 619 pass, 0 fail |
| After edits | `node --test tests/wave5DeckCssCropAndAriaFixes.test.ts` | 0 | 17 tests, 17 pass, 0 fail |
| Mutation check | swap in `git show HEAD:nirmal-studio/src/lib/loraClient.ts`, run the new test, restore the fixed file | 1 (expected) | 2 fail: the timeout test and the cancel test. 15 pass. The fixed file was restored. Diff stat re-checked: 8 insertions, 1 deletion. |
| After edits | `npm run typecheck` | 0 | clean |
| After edits | `npm run build` | 0 | `built in 618ms`. The chunk-size warning is pre-existing and not an error. |
| After edits | `npm test` | 0 | 619 tests, 619 pass, 0 fail, 0 cancelled |
| Test tree | `npx tsc -p tsconfig.tests.json --noEmit` | 2 | Not a gate. Pre-existing `TS2591` (missing `@types/node`). See decision 3. |

Line budgets measured with `wc -l`: `TimelineStrip.tsx` 202, `CropFrame.tsx` 125, `LoraSection.tsx` 133. All are under the 350 cap. `loraClient.ts` is 712; it has no cap in scope.

## Existing tests

No existing test was edited, weakened, or deleted. No test asserted on the Mute or Include/Exclude labels or `aria-pressed`, so the W5-DCK-04 change keeps the suite green. `tests/feStagePlaybackAndInstantFixes.test.ts` was checked, and so were the other `tests/*.test.ts` that touch `TimelineStrip`, `LoraSection`, and the CSS files. Their assertions still pass.

## Cleanup

- `nirmal-studio\node_modules` junction removed with `cmd /c rmdir`. The shared target `F:\Nirmal\nirmal-studio\node_modules` is left intact.
- `nirmal-studio\dist` removed with `cmd /c rmdir /s /q` after confirming it holds no reparse points.
