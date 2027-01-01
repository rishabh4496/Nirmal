# s3-stores-deck-tests (SA-04-CLAUDE2B)

Branch `t3/sa-04-claude2b-stage-3-transient-stores`, base `8d79d2d`. Date: 2027-01-02.

## What was delivered

- `nirmal-studio/src/stores/*`: the five contract stubs are now working stores with the same export names. Selectors compare with `Object.is` (or a custom equality), `subscribeTransientSlice` coalesces on `requestAnimationFrame`, and each store has an action object (`stageActions`, `timelineActions`, `telemetryActions`, `queueActions`, `themeActions`). `workspaceActions` moves stage and timeline together. Theme and panel sizes persist to `localStorage`.
- `src/lib/upscaleApiV2.ts`: additive only. Six revamp restoration fields with validation and serialization, optional `gpu_preflight` on health and capabilities, and `restoreStillImageV2`.
- `src/deck/*.tsx`: the Specialist Deck for all four workflow modes. Largest file is `SpecialistDeck.tsx` at about 190 lines.
- `src/drawers/OvernightQueueDrawer.tsx`: queue progress, Stop / Cancel / Pause / Resume, Open in Explorer, Overnight Mode with an abortable countdown.
- `nirmal-studio/tests/*` and the `test` script in `package.json`. No dependency changes.

## Commands and results

Run inside `nirmal-studio/`, with a temporary `node_modules` junction to `F:\Nirmal\nirmal-studio\node_modules` that was removed before commit.

| Command | Exit | Result |
|---|---|---|
| `npm test` (before any edit) | 0 | 338 tests, 338 pass |
| `npm run typecheck` | 0 | no errors (covers `src`, not `tests`) |
| `npm run build` | 0 | built; chunk-size warning only |
| `npm test` | 0 | 364 tests, 84 suites, 364 pass, 0 fail, 0 skipped |

No test file references a retired monolith, and every `tests/*.test.ts` file is listed in the `test` script.

## Test migration

338 - 106 removed + 5 rewritten in place + 127 in newly listed files = 364.

- Deleted: `materialStudioFeatures` (27), `proStudioWorkspace` (44), `runtimeSetupCard` (12).
- `studioProfilesAndPreview` (30) keeps the studio-profile and preview-client cases from `proStudioWorkspace`.
- Cases that loaded retired files or asserted `App.tsx` wiring were removed from `errorBoundaryAndLifecycle`, `m2WiringFixes`, `mediaDropzone`, `playableBlurPick`, `restorationSpecialistsPanel`, `restorationTogglesApi`, `selectiveBlurAndFixes`, `spliceModeUi` and `updaterUi`. `studioWorkspace` was rewritten.
- New: `opticalStores` (19), `specialistDeck` (30), `overnightQueueDrawer` (19), `upscaleApiV2Revamp` (11).
- Newly listed in `package.json`: `opticalSceneAndIcons` (7), `instantFrameAndCompareRuns` (11).

### Coverage that is now missing and needs an owner

- Model Hub download terminal states, LoRA stacker and license dialog: SA-01, with `ModelHubDrawer`.
- `App.tsx` wiring (upload surfaces per tab, update banner, live readiness): re-add after SA-01 lands the new shell.
- First-launch runtime setup (`RuntimeSetupCard`, 12 tests): no replacement exists in this task. Confirm who owns it before the card is removed.
- Timeline monitor, timecode and clamp helpers from the old workspace: SA-03.
- `PipelineVisualizer3D` WebGL cleanup and telemetry honesty: retired with the component.

## Integration notes

### SA-01 (shell)

- `SpecialistDeck` submits jobs itself. `onStartRestoreNow` and `onAddToQueue` fire after Core accepts; do not submit again from them.
- Keep `OvernightQueueDrawer` mounted while closed. Polling and the countdown live in it.
- `src/components/TopBarModelPopover.tsx` imports from `./ModelHubPanel`. Deleting `ModelHubPanel` without moving that import breaks the build and `topBarWidgets.test.ts`.
- `themeStore` holds theme and panel sizes but does not apply anything to the DOM.

### SA-03 (stage)

- Nothing in this task calls `telemetryActions.applyTelemetryFrame`, `stageActions.bindCompareRuns` or `stageActions.setInstantPreview`. The stage and live-telemetry wiring must.
- `zoomPreset === 'fit'` means the stage computes the fit; otherwise `zoom` is authoritative.
- `zoomAtCursor` expects cursor coordinates relative to the viewport center. Brush points are normalized 0 to 1.

### SA-02 (styles)

The deck and drawer are unstyled until these classes exist: `op-specialist-deck`, `op-deck-scroll`, `op-deck-section*`, `op-deck-cta`, `op-segmented`, `op-segment`, `op-toggle`, `op-slider-field`, `op-field`, `op-row`, `op-note[data-tone]`, `op-preset-bar`, `op-preset`, `op-model-cards`, `op-model-card`, `op-model-select`, `op-model-meta`, `op-badge`, `op-button`, `op-link-button`, `op-cta-primary`, `op-reference`, `op-lora-list`, `op-lora-item`, `op-tabular`, `op-drawer`, `op-overnight-drawer`, `op-drawer-header`, `op-overnight-countdown`, `op-overnight-floating`, `op-queue-batch*`, `op-queue-items`, `op-queue-item`, `op-queue-item-name`, `op-queue-item-error`.

## Limits

These come from reading `nirmal-core`; none was exercised against a running Core.

- The local worker loads one LoRA adapter at strength 1.00. The deck blocks other configurations.
- `optical_flow` span propagation is rejected by the worker, so the control is disabled.
- The detector has only `normal` and `high` sensitivity. Low and Balanced differ only by minimum area.
- Manual-brush and full-frame regions are treated as mosaic spans, so the deblur specialists are unlikely to run on them.
- Timeline span exclusions and trim have no v2 request field. They are preview-only and the deck warns.
- Still images support restore only. Specialist model, LoRA, reference and fidelity choices are not sent.
- **Sleep does not work.** There is no `sleep_system` Tauri command. The drawer says so and leaves the PC awake. Needs a Rust-side owner.

## Not verified

- No run of the desktop app, no visual check, and no real media or GPU job.
- No DOM library is installed, so click handlers are not driven in tests. Rendering is checked with server-side markup, and behavior by calling the actions and submit functions with a fake `fetch`.
