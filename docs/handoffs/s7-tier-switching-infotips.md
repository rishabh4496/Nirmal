# Wave 7 FIX-5: interactive Source / Tier 1 / Tier 2 switching and InfoTip guidance

- Branch: `t3/wave-7-fix-5-interactive-tier-1-2`
- Base: `3bfa0c2`
- Scope: frontend only (`nirmal-studio`). No frozen contract was touched: `contracts/ipc_schema.json`, `contracts/pipeline_types.py`, `nirmal-studio/src/lib/telemetry_types.ts`, `contracts/job_state_machine.md` are unchanged.
- Not merged, not pushed.

## What changed

### Tier switching (stage HUD)
- `StageChrome.tsx`: `Source`, `Tier 1 Fast`, `Tier 2 Temporal` are `<button type="button" className="op-step op-step-btn" aria-pressed>`, each with an `InfoTip` beside it. Clicking calls `selectPreviewView(view)`.
- A tier the current frame lacks is requested with `requestInstantFrame([1])` or `([2])`. Source never triggers a render.
- Engine chip (`op-chip op-hud-chip`) from `engineChipLabel(engine_used)`. `Fallback engine` amber hint when `fallbackUsed`. `previewNote` line.
- Amber hints: `0 regions detected — switch Coverage to Full Frame or paint with Brush` (only when `coverage === 'auto_spans'` and `detectedRegions === 0`), and `Tier 2 failed — showing Tier 1` with the error message.
- The single `role="status"` region (W3-UI-07) is kept.
- `useInstantFrameBridge.ts`: `PreviewView = 'auto' | 'source' | 'tier1' | 'tier2'`. `previewMetaStore` gained `selectedView`, `engineUsed`, `detectedRegions`, `fallbackUsed`, `previewNote`, `tier2Failed`. `selectedView` survives frame and clip changes. Pure helpers: `liveSelection`, `visibleLayers`, `pinnableForView`, `hasTierForCurrentFrame`, `selectPreviewView`.
- `onError`: a Tier 2 failure while Tier 1 for the same frame is on screen sets `tier2Failed` and keeps Tier 1. Otherwise the existing drop logic runs.
- `OpticalStage.tsx` renders layers from `visibleLayers` / `liveSelection`. `useCompareRuns.ts` pins `pinnableForView(result, selectedView)`.
- `transport.ts`: `requestInstantFrame(tiers?)` passes tiers to listeners (`onInstantFrameRequest((tiers) => ...)`).

### Client (`src/lib/previewClient.ts`)
- `requestFrame()` seq is available as `sent.seq`, which the bridge stores.
- `cancel(seq)` records the seq (remembers the last 64). Frames and errors for cancelled seqs are dropped before any object URL is created, including on the HTTP fallback path.
- The WS header parser reads optional `engine_used`, `detected_regions`, `fallback_used`, `preview_note`. Each is added to the parsed header only when present, so existing exact-shape assertions still hold. Delivered frames carry `engineUsed`, `detectedRegions`, `fallbackUsed`, `previewNote`.
- The frozen `telemetry_types.ts` is not changed. The extension lives in `previewClient.ts`.

### InfoTip system
- `components/InfoTip.tsx`: trigger `aria-label="Info: <title>"`, `aria-expanded`, `aria-haspopup="dialog"`, `aria-controls` while open. Hover and focus open it, with a 180 ms hover bridge. Click pins it. Escape and outside click close it. Escape is captured so an enclosing modal does not also close. Click calls `preventDefault` and `stopPropagation`, so a trigger inside `<summary>` does not toggle the `<details>`.
- The popover is portaled to `document.body` with `position: fixed`. It copies the nearest `data-optical-theme`. Sections: title and badge, What it does, What it will do to your clip, Recommendation, Speed & VRAM chip.
- `components/infoTipPlacement.ts`: pure placement. Opens below unless there is no room and the top has more. Horizontal centring is clamped to the viewport margin. The arrow is kept clear of the corners.
- `styles/infotip.css`: dark defaults plus explicit token blocks for all five Optical themes (`reference-obsidian`, `prism-caustics`, `anamorphic-bokeh`, `pixel-dissolve-lattice`, `frosted-silica`). Imported from `src/index.css`.
- `lib/studioGuidance.ts` (+ `studioGuidanceShell.ts`, `studioGuidanceDeck.ts`, `studioGuidanceConvert.ts`): the guidance dictionary. Covers tiers and tools, layouts, panels, scene effects, the 5 themes, the restoration, upscale, and face model cards, all hub models (SPAN, RealPLKSR, Real-ESRGAN, SeedVR2, FlashVSR, RF-DETR, GPEN, GFPGAN, CodeFormer, Kiyo, Restormer, Faster-Whisper), tuning controls, presets, preferences, and convert and subtitle controls.
- `deck/controls.tsx`: `info` prop on `Section`, `Segmented`, `Toggle`, `SliderField`. When set, these wrap in `.op-info-host`.

### Wiring (InfoTips added)
`StageChrome`, `TopBarMenus` (layout, scene, theme menus, cards, switch rows), `SpecialistDeck`, `RestorationPanels`, `ModelCards`, `FaceIdentitySection`, `LoraSection`, `ConvertSubtitlesSection`, `ConvertStageCard`, `upscale/SubtitleWorkflowPanel`, `upscale/OutputPreflightPanel`, `PreferencesModal`, `ModelHubDrawer`, `ModelHubCardList`.
- InfoTips sit outside `<label>` elements, so accessible names for selects and checkboxes do not change.
- Existing button text and aria-labels are unchanged.

## Files

Modified (22): `components/ConvertStageCard.tsx`, `components/upscale/OutputPreflightPanel.tsx`, `components/upscale/SubtitleWorkflowPanel.tsx`, `deck/ConvertSubtitlesSection.tsx`, `deck/FaceIdentitySection.tsx`, `deck/LoraSection.tsx`, `deck/ModelCards.tsx`, `deck/RestorationPanels.tsx`, `deck/SpecialistDeck.tsx`, `deck/controls.tsx`, `drawers/ModelHubCardList.tsx`, `drawers/ModelHubDrawer.tsx`, `drawers/PreferencesModal.tsx`, `index.css`, `layout/TopBarMenus.tsx`, `lib/previewClient.ts`, `stage/OpticalStage.tsx`, `stage/StageChrome.tsx`, `stage/transport.ts`, `stage/useCompareRuns.ts`, `stage/useInstantFrameBridge.ts`, `styles/stage.css`.

New (8): `components/InfoTip.tsx`, `components/infoTipPlacement.ts`, `lib/studioGuidance.ts`, `lib/studioGuidanceShell.ts`, `lib/studioGuidanceDeck.ts`, `lib/studioGuidanceConvert.ts`, `styles/infotip.css`, `tests/wave7TierSwitchingAndInfoTips.test.ts`. Plus this handoff.

Not touched, as required: `TopBar.tsx`, `Studio.tsx`, `TimelineStrip.tsx`, `LiveTerminalDrawer.tsx`, `StudioIcons.tsx`, `themeStore.ts`, `opticalStudioContract.ts`, `app.css`, `drawers.css`. No existing test file was edited.

## Commands and results

Run from `nirmal-studio/` in the worktree. Evidence files were kept outside the worktree.

| Step | Command | Exit | Result |
|---|---|---|---|
| Baseline (before edits) | `npm run typecheck` | 0 | clean |
| Baseline | `node --test --test-concurrency=4 tests/*.test.ts` | 0 | tests 702, pass 702, fail 0 |
| Interim | same test command, after the first full wiring | 1 | 701 pass, 1 fail: `wave6RaceTransportAndBridgeFixes` expected the literal `if (isIgnoredRequestError(error.requestSeq, sent?.seq ?? null)) return` |
| Fix | `onError` now adopts the reported seq into the draft during the synchronous `requestFrame` window (`requestFrame` can emit `disconnected` synchronously), so the literal guard stands | | `wave6RaceTransportAndBridgeFixes` 16/16 |
| Final | `npm run typecheck` | 0 | clean |
| Final | `npm run build` | 0 | built. Vite warns that some chunks exceed 550 kB. This warning is not new to this change. |
| Final | `node --test --test-concurrency=4 tests/*.test.ts` | 0 | tests 731, suites 183, pass 731, fail 0 (702 existing + 29 new) |
| New file alone | `node --test tests/wave7TierSwitchingAndInfoTips.test.ts` | 0 | tests 29, pass 29 |

First run of the new test file failed to load: Node type-stripping rejects TypeScript parameter properties. Fixed by using an explicit field assignment. No test logic was changed to pass.

Whitespace: `git diff --check` reported a trailing blank line at EOF in `StageChrome.tsx`. Fixed. Final check result is recorded below under "Cleanup".

Line caps (brief): `SpecialistDeck.tsx` 347 lines (baseline 347, net 0). `LoraSection.tsx` 134. `ModelHubDrawer.tsx` 315. `ModelHubCardList.tsx` 115. All under 350. The new test enforces this.

## Deviations and gaps (for the lead)

1. **Path.** The brief names `src/components/upscale/ConvertStageCard.tsx`. That file does not exist. The real file is `src/components/ConvertStageCard.tsx`, which is the one I changed.
2. **Phase gate.** CLAUDE.md requires Phase 0, 1, and 1.5 to be green before source edits. I found no recorded Wave 7 gate artifact in the repo. I proceeded on the brief's exclusive scope in a provisioned worktree, without touching frozen contracts. Please confirm this is acceptable.
3. **Core does not emit the new header hints yet.** `engine_used`, `detected_regions`, `fallback_used`, `preview_note` are not produced by `nirmal-core` (grep finds nothing). The frontend parses them when present. The engine chip, region hint, fallback hint, and preview note stay hidden until the core emits them. The tier buttons, requests, and the Tier 2 failure path work without them.
4. **`pref.vramCap` has guidance but no InfoTip.** No standalone VRAM cap control exists in these files, so the dictionary entry is not wired.
5. **Some labels have no matching guidance key, so no InfoTip was added:** upscale "Temporary folder (optional)", "Output quality", "Existing output", and the subtitle "Skip existing" checkbox. Adding these needs new dictionary entries, which is outside the brief's "use the existing dictionary" scope.
6. **`Reset` / per-preset InfoTips** are handled at group level (one `deck.presets` InfoTip), not per button.
7. **Visual verification not performed.** I did not run the app or a browser. The popover's theme contrast is verified by the parsed token test (WCAG ratios ≥ 4.5:1 computed from the CSS). Layout of the wrapped rows (`op-info-host`, `op-card-cell`, preset bar) and hover or focus behaviour are untested in a real renderer. This needs a manual pass on Windows.

## Cleanup

- Junction `nirmal-studio/node_modules` removed with `cmd /c rmdir nirmal-studio\node_modules`. Its target `F:\Nirmal\nirmal-studio\node_modules` was not deleted.
- `nirmal-studio/dist` (build output) removed.
- Worktree-root scratch logs were moved out of the worktree before the final run. Nothing of mine is left untracked.
