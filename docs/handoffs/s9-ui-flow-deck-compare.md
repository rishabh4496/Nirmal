# S9 UI flow, deck and compare fixes (Wave 9 FIX-5, studio half)

Branch: `t3/wave-9-fix-5-multi-select-payload`, branched from `main` @ `0bd0396`.

## Scope and gates

- Studio-only change. No file under `contracts/`, `nirmal-core/`, or `nirmal-studio/src/lib/telemetry_types.ts` was edited.
- The frozen contract files were read, not changed.
- Phase 0, 1, and 1.5 gate records were not found in either checkout (`docs/handoffs/`, `AGENTS.md`, `BACKLOG.md`). The dispatch was taken as the lead's confirmation that the gates are green. This needs confirming before merge.

## Implemented

| ID | Change | File(s) |
| --- | --- | --- |
| W9-FLOW-01 | Multi-clip batches drop the active-clip trim and excluded spans. A single clip keeps them. | `queueStore.ts` (`buildBatchRequest`) |
| W9-PIPE-01 (studio) | Convert focused beside a chained restoration or upscale sends `convert` and the Convert codec. Convert-only, subtitle-only, and unchained runs are unchanged. | `queueStore.ts` (`buildSharedRequest`), `deckModel.tsx` (warning copy) |
| W9-FLOW-03, PIPE-03, FLOW-15 | Still-image `restore_general_enabled` requires de-mosaic (focused or chained) and the restore switch. `detect_threshold` is sent: low 0.50, balanced 0.35, aggressive 0.20. | `deckSubmit.tsx` |
| W9-FLOW-04 | `resolveUpscaleFactor` resolves a target against the clip size, clamped to 1x–4x (fit ratio `min(W/w, H/h)`). An unknown size blocks the still run, the Instant Frame preview, and the deck check. It no longer falls back to Core's 2x. | `queueStore.ts`, `deckSubmit.tsx`, `deckModel.tsx`, `useInstantFrameBridge.ts` |
| W9-FLOW-05 | Convert-only Instant Frame also sends `subtitle_preview` when `subtitlesEnabled` is on. | `useInstantFrameBridge.ts` |
| W9-FLOW-07 | A Tier 2 failure keeps Tier 1 only when that request delivered a frame (`deliveredSeq === sent.seq`). The stale on-screen check is gone. | `useInstantFrameBridge.ts` |
| W9-FLOW-08 | `propagationFrameRange` is shared by the batch context and the preview strokes. | `queueStore.ts`, `deckModel.tsx`, `useInstantFrameBridge.ts` |
| W9-FLOW-09 | The excluded-span check in preview no longer depends on `coverageMode === 'auto_spans'`. | `useInstantFrameBridge.ts` |
| W9-FLOW-10 | Each pipeline pill shows its own pending count (`pendingCountsByStage`). Restoration counts on De-Mosaic and Deblur; upscale on Upscale; convert and subtitle routes on Convert & Subtitles. | `queueStore.ts`, `TopBar.tsx` |
| W9-FLOW-12 | In Convert focus the Subtitles chip reads and sets `subtitlesEnabled`. A chip that is on and is the last stage is disabled. | `StageChainBar.tsx` |
| W9-FLOW-13 | Pin Snapshot B is disabled until Snapshot A exists. | `StageChrome.tsx` |

## Not implemented (blocked)

These conflict with a frozen contract, or with an existing test that pins the current behavior. The rule against weakening tests means they were not changed. Each needs a lead decision.

- **W9-FLOW-02 (`demosaic_enabled` on Instant Frame WS):** blocked. `contracts/ipc_schema.json` `instantFrameWsRequest` sets `additionalProperties: false` and does not list `demosaic_enabled`. Core's `_InstantFrameWsRequest` (`nirmal-core/nirmal/api/preview.py`) is `extra="forbid"`. Sending the field would fail validation on every WS preview. The fix needs a lead-owned contract change and a Core change. The HTTP route already sends `demosaic_enabled`.
- **W9-FLOW-06 (`focusStage` drops the prior stage):** conflicts with `tests/wave7MultiSelectStages.test.ts` ("focusStage moves focus without growing the active set…"), which asserts `getActiveStages` is `['deblur']` after focusing Deblur from `[demosaic, deblur]`. Keeping the prior stage breaks that assertion.
- **W9-FLOW-11 (`subtitle_only` CTA reads "Generate Subtitles Now"):** conflicts with `tests/wave8Wave7UiPolishAndFixes.test.ts` (around line 290), which asserts `ctaLabel('convert_subtitles', 'subtitle_only') === 'Convert Now'`.
- **W9-FLOW-14 (`queue-staging` blocked):** conflicts with `tests/wave4WorkflowDeckQueueFixes.test.ts` (around line 396), which asserts `queue-staging` is `warning`. The submit path already refuses unstaged queued clips, so Add to Queue is blocked at submit.

## Verification

Commands run in `nirmal-studio/`. A temporary `node_modules` junction to `F:\Nirmal\nirmal-studio\node_modules` was used for these runs.

| Command | Exit | Result |
| --- | --- | --- |
| `npm test` (baseline, before edits) | 0 | 842 tests, 842 pass, 0 fail |
| `npm run typecheck` | 0 | clean |
| `npm test` (after edits, first run) | 1 | 840 pass, 2 fail (wave3 still-image `deepStrictEqual` and feStage stroke range). Both were fixed. |
| `npm test` (after fixes, run 1) | 1 | 841 pass, 1 fail: `feStagePlaybackAndInstantFixes` "returns from HTTP fallback…" (cooldown timing, `previewClient.ts`, untouched) |
| `npm test` (run 2) | 0 | 842 pass, 0 fail |
| `npm test` (run 3, final) | 0 | 842 pass, 0 fail |
| `npm run typecheck` (final) | 0 | clean |
| `npm run build` | 0 | built; the >550 kB chunk warning is pre-existing |
| `node --test tests/wave9WorkflowPayloadAndCompareFixes.test.ts` | 0 | 30 tests, 10 suites, 30 pass, 0 fail |

The one intermittent failure is a 40 ms reconnect-cooldown test. It passed on two later full runs. It is noted here because the rule is to report it, not because this change touches it.

Line counts of touched `.tsx` files: `TopBar.tsx` 216, `deckSubmit.tsx` 188, `deckModel.tsx` 291, `StageChainBar.tsx` 60, `StageChrome.tsx` 180, `SpecialistDeck.tsx` 349 (not edited). All are under the 350 cap.

`npm test` does not list the new file. `package.json` is outside this task's file scope, so the new file runs only through `node --test`. Adding it to the `test` script is a follow-up for the lead.

## Follow-ups

- Core: add `demosaic_enabled` to the WS preview request model and `instantFrameWsRequest` (FLOW-02). Until then the Deblur+Upscale preview still runs de-mosaic.
- Core: confirm the executor honors `convert` on restoration and upscale routes (PIPE-01 studio half). Studio now sends it.
- `upscaleApiV2.ts` `StillImageRestoreRequestV2` should declare `detect_threshold` (Core accepts it). Studio currently widens the type locally in `deckSubmit.tsx`.
- Decide on FLOW-06, FLOW-11, and FLOW-14 against their pinned tests.
