# Handoff: `s7-multiselect-stages` (Wave 7 FIX-7)

- **Worktree / branch:** `F:\T3-worktrees\Nirmal\t3-0e77c767-18841399e70cfc3a` on `t3/wave-7-fix-7-multi-select-pipeline-stage`
- **Base:** `8e9117d` (the branch's starting commit)
- **Status:** DONE. Committed on the worktree branch. Not merged, not pushed.
- **Scope:** De-Mosaic, Deblur, Upscale and Subtitles can run together in one job. Before, only one workflow was focused, and the secondary chain flags were not reachable from the mode pills. Frozen contracts (`contracts/*`, `telemetry_types.ts`, `job_state_machine.md`) and `nirmal-core/*`, `src-tauri/*`, `LiveTerminalDrawer.tsx`, `Studio.tsx`, `TimelineStrip.tsx` and all existing test files are unchanged.

## Changed files

| File | Change |
| --- | --- |
| `nirmal-studio/src/stores/queueStore.ts` | `chainDemosaic` and `chainDeblur` join `QueueStoreState`, `INITIAL_QUEUE_STATE`, `setChain`, `reset` and `resetSettings`. New exports: `PIPELINE_STAGES`, `isStageEnabled`, `getActiveStages`. New actions: `focusStage` (plain pill click) and `toggleStageChain` (Shift/Ctrl/Cmd+click, the `+` button and the chips). `resolveUpscaleMode` and `buildRestorationSettings` gain the combined cases. Single-stage output is unchanged. |
| `nirmal-studio/src/stage/useInstantFrameBridge.ts` | `buildInstantFrameRequest` resolves the focused mode plus its chains. De-Mosaic with Deblur, or Deblur with Upscale, is `render_mode: 'multi'` with a live blur backend. `subtitle_preview` rides beside any restoration or upscale render when Subtitles is chained. The store subscription also watches the three new chain flags. `previewModelId` no longer labels a restoration render as a subtitle preview just because it carries `subtitle_preview`. |
| `nirmal-studio/src/deck/deckSubmit.tsx` | `stillImageSettings` uses `isStageEnabled` for deblur (`blur_rescue_enabled`, `blur_backend`) and for `upscale_enabled`. |
| `nirmal-studio/src/layout/TopBar.tsx` (215 lines) | Each mode pill is wrapped in `span.op-mode-pill-wrap`, with a `button.op-mode-chain-toggle` beside it (`+` / `✓`, `aria-pressed`, `aria-label` `Include <Label> in multi-stage pipeline`). Plain click calls `focusStage`; Shift, Ctrl or Cmd+click calls `toggleStageChain`. Pills in the active set with 2+ stages get `data-chained="true"`. A `span.op-pipeline-chain` shows the stage count, with the pipeline order in its tooltip. |
| `nirmal-studio/src/deck/StageChainBar.tsx` (new, 49 lines) | `Active Pipeline` chip bar with an `InfoTip` (`deck.pipeline`). Each chip is `aria-pressed` for its stage, and one click calls `toggleStageChain`. The focused chip carries `data-focused`. |
| `nirmal-studio/src/deck/SpecialistDeck.tsx` (349 lines) | Mounts `<StageChainBar />` above the preset bar. The Blur `ModelCards` (`slot="blur"`) now show on the De-Mosaic tab when `chainDeblur` is on. Net +2 lines; the rest of the change fits on existing lines. |
| `nirmal-studio/src/lib/studioGuidanceShell.ts` | New `deck.pipeline` guidance entry (title "Multi-stage pipeline"). |
| `nirmal-studio/src/styles/app.css` | 119 added lines, all inside one new `@layer components` block at the end of the file. Existing rules are untouched. Unlayered rules would beat the layered `.op-mode-pill` rules, so the new block stays in the layer. |
| `nirmal-studio/tests/wave7MultiSelectStages.test.ts` (new) | 27 tests: store defaults and resets, the helpers, focus hand-off and the last-stage guard, `resolveUpscaleMode` combinations, restoration settings, still-image mapping, instant-frame render modes and subtitle preview, the chip bar SSR markup, the guidance entry, and source contracts (TopBar and deck wiring, line caps, CSS layer). Every module loads through one Vite SSR server, so the store instances match. |
| `docs/handoffs/s7-multiselect-stages.md` (new) | This file. |

## Stage semantics

- **Focus vs chain.** `workflowMode` is the focused stage. It sets the inspector tab and the pill's `aria-pressed`. The chain flags add secondary stages. `isStageEnabled(state, mode)` is `workflowMode === mode || chainFlag`. Convert & Subtitles counts as the Subtitles stage.
- **Plain click** focuses the stage and clears its own chain flag, so the active set is unchanged when you click an active pill. The previously focused stage leaves the set, as it did before this change.
- **Shift, Ctrl or Cmd+click, `+`, and chips** flip a secondary stage. Turning off the focused stage hands focus to the next active stage in pipeline order. The last active stage cannot be turned off, so one stage always runs.
- **Run resolution** (`resolveUpscaleMode`):
  - De-Mosaic and Deblur together resolve to the same `restore_*` mode as one restoration pass. The blur backend and artifact filter are set in `buildRestorationSettings`.
  - Upscale focus with restoration chained resolves to `restore_then_upscale`.
  - Subtitles appends `_and_subtitle` when `chainSubtitles` is on, or `subtitlesEnabled` on the Convert & Subtitles route.
- **Restoration settings** (`buildRestorationSettings`):
  - De-Mosaic and Deblur both on: `blur_backend` is the configured backend, or `auto` when it is `off` or unset. `selected_artifact_types` is `null`, so mosaic and blur spans are both processed.
  - Deblur only: unchanged, with `DEBLUR_ARTIFACT_TYPES`.
  - De-Mosaic only: unchanged, with `blur_backend: 'off'`.

## Decisions and limitations

1. **Convert cannot be chained with restoration or upscale.** The `UpscaleMode` union has no combined convert mode. When Convert & Subtitles is focused and De-Mosaic, Deblur or Upscale is chained, the run drops the convert step and keeps only the restoration, upscale and subtitle parts. `deck.pipeline` guidance states this. A stale `chainUpscale` left over from a restoration workflow now also changes a Convert & Subtitles run: it resolves to `upscale_only`, where it used to be `convert_only`. This follows the brief's resolution rule.
2. **The Subtitles chip reflects focus.** When Convert & Subtitles is the focused stage, the Subtitles chip reads as active even when the subtitle toggle inside the Convert tab is off. The run then includes no subtitles, because the combined resolver needs `subtitlesEnabled || chainSubtitles`. This follows the brief's `isStageEnabled` definition. Turning the Subtitles chip on or off while focus is on this stage changes only the focus.
3. **Deblur-tab Demosaic models** were already shown by the `restoration` slot in the restoring block, so no new ModelCards were added for `chainDemosaic`.
4. **Upscale focus with Deblur chained** renders the `multi` preview, as the brief asked. The Blur cards stay hidden on the Upscale tab, because the restoring block is not rendered there.
5. **Instant-frame previews** now label a restoration render with its restoration model even when a subtitle rides beside it. Only `render_mode` `subtitle` or `subtitles` names the subtitle checkpoint. The existing label test still passes.
6. **No real media or browser run.** The UI is verified through SSR markup and source contracts, not in a live window. No Windows process, GPU or media behavior changed.

## Verification

Commands run from `nirmal-studio`. The junction was created with `cmd /c mklink /J nirmal-studio\node_modules F:\Nirmal\nirmal-studio\node_modules`, and removed with `cmd /c rmdir nirmal-studio\node_modules` before commit. `dist` was removed after the build.

| Command | Exit | Result |
| --- | --- | --- |
| `npm run typecheck` (baseline, before edits) | 0 | `tsc --noEmit` clean |
| `node --test --test-concurrency=4 tests/*.test.ts` (baseline) | 0 | 767 tests, 767 pass, 0 fail |
| `npm run typecheck` (after edits) | 0 | `tsc --noEmit` clean |
| `node --test --test-concurrency=1 tests/wave7MultiSelectStages.test.ts` | 0 | 27 tests, 27 pass, 0 fail (after one test-regex fix for CRLF line endings) |
| `node --test --test-concurrency=4 tests/*.test.ts` (run 1) | 1 | 794 tests, 793 pass, 1 fail |
| `node --test tests/feStagePlaybackAndInstantFixes.test.ts` ×3 | 0, 0, 0 | 0 fail each run |
| `node --test --test-concurrency=4 tests/*.test.ts` (run 2) | 0 | 794 tests, 794 pass, 0 fail |
| `npm run build` | 0 | `vite build` ✓ built in 978 ms; chunk-size warning only |
| `git diff --check` | 0 | clean |

**Run 1 failure.** The failing test was `feStagePlaybackAndInstantFixes.test.ts`: "returns from HTTP fallback to the binary WebSocket after the cooldown, and holds requests inside it". It asserts `ScriptedSocket.instances.length === 1` during the cooldown, and saw `2`. The test is timing-based around `WS_RECONNECT_COOLDOWN_MS`. That socket code is not in this change. The failure has not been reproduced: the file passed three isolated runs, and the full suite passed on run 2. The cause under 4-way concurrency is unconfirmed.

## Changed-file check

`git status --short` shows only the seven modified files, plus the new `StageChainBar.tsx`, the new test and this handoff. No file outside the FIX-7 scope was touched. Line caps: `TopBar.tsx` 215 (< 350), `SpecialistDeck.tsx` 349 (< 350), `StageChainBar.tsx` 49.
