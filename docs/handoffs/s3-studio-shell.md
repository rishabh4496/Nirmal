# Handoff: s3-studio-shell (SA-01-CLAUDE1A)

Branch `t3/sa-01-claude1a-stage-3-lean-app-shell`, based on `8d79d2d`.

## Status

The shell builds and mounts. **This branch alone cannot submit a job:** the stage, deck, timeline,
drawers and style sheets are still base stubs owned by SA-02, SA-03 and SA-04.

The full test suite is not green (see below). Test migration belongs to SA-04.

## Changed files (under `nirmal-studio/`)

| Change | File | Lines |
| --- | --- | --- |
| Rewritten | `src/App.tsx` (was 2,496) | 311 |
| Edited | `src/main.tsx` | 31 |
| New | `src/layout/Studio.tsx` | 208 |
| New | `src/layout/Splitter.tsx` | 99 |
| New | `src/layout/TopBar.tsx` | 101 |
| New | `src/layout/MediaBinSidebar.tsx` | 166 |
| New | `src/drawers/ModelHubDrawer.tsx` | 250 |
| New | `src/drawers/ModelHubCardList.tsx` | 98 |
| New | `src/drawers/PreferencesModal.tsx` | 124 |
| New | `src/lib/modelHubClient.ts` | 288 |
| Edited | `src/components/TopBarGpuPill.tsx` | 294 |
| Edited | `src/components/TopBarModelPopover.tsx` | 345 |
| Unchanged | `src/components/UpdateNotificationBanner.tsx` | 302 |

Removed with `git rm`: `ProStudioWorkspace`, `ModelHubPanel`, `RuntimeSetupCard`,
`PipelineVisualizer3D`, `FxSurface3D`, `MaterialRippleButton`, `AdvancedSettingsStudio`,
`QuickProcessingDeck`, `StudioTimelinePreview` (all `.tsx` in `src/components/`).

## Differences from the brief

1. **`App.tsx` does not submit jobs.** SA-04's `SpecialistDeck` (uncommitted in its worktree when
   checked) submits to API v2 itself and documents that the parent "must not resubmit". Submitting
   from `App.tsx` as well would queue every job twice. `onStartRestoreNow` and `onAddToQueue` now
   only release preview VRAM and open the queue drawer. If SA-04 drops in-deck submission, both
   buttons stop doing anything, so confirm this before merging.
2. **Folder batch sources are not supported.** The frozen `MediaBinItem` has no folder kind, there
   is no native command that lists a folder, and the deck queues only media-bin videos. Picking or
   dropping a folder shows a message saying so. The old app could submit folder sources. Fixing this
   needs a contract change or a new Tauri command.
3. `TopBarModelPopover` is no longer mounted; the top bar opens the Model Hub drawer. Its helpers
   are still re-exported, so `tests/topBarWidgets.test.ts` passes unchanged.
4. `StudioEmblem` is lazy-loaded to keep three.js out of the startup chunk.

## Commands and results (Windows 11, Node v26.15.1)

Run in `nirmal-studio/` with a temporary `node_modules` junction to the main checkout, removed
afterwards.

| Command | Result |
| --- | --- |
| `npm run typecheck` | exit 0 |
| `npm run build` | exit 0 |
| `node --test tests/topBarWidgets.test.ts tests/licenseAcceptance.test.ts` | exit 0, 10/10 pass |
| `node --test "tests/*.test.ts"` on this branch | exit 1, 354 run, 282 pass, 72 fail |
| `node --test "tests/*.test.ts"` on `8d79d2d` | exit 0, 356/356 pass |

### Bundle size (minified)

| | `8d79d2d` | this branch |
| --- | --- | --- |
| Main JS chunk | 1,003.99 kB | 420.06 kB |
| All JS | 1,715,081 bytes | 980,577 bytes |
| All CSS | about 236.8 kB | 206.30 kB |

three.js is now a separate 540.19 kB chunk loaded after the shell paints.

### Why 72 tests fail

They load deleted components, or assert the old tabbed `App` (its markup, exports or source text).

| Test file | Failing |
| --- | --- |
| `materialStudioFeatures` | 27 |
| `proStudioWorkspace` | 14 |
| `runtimeSetupCard` | 12 |
| `studioWorkspace` | 5 |
| `mediaDropzone` | 3 |
| `playableBlurPick` | 3 |
| `restorationTogglesApi` | 3 |
| `m2WiringFixes`, `restorationSpecialistsPanel`, `selectiveBlurAndFixes`, `spliceModeUi`, `updaterUi` | 1 each |

One more suite in `errorBoundaryAndLifecycle` reads `PipelineVisualizer3D.tsx` at load, so its 2
tests do not run and are not in the 354.

`updaterUi` and `restorationTogglesApi` include assertions that `App.tsx` passes restoration
settings into readiness and blocks restoration submissions. That logic now has to be covered in the
deck. SA-04 should check parity with the old `getRestorationBlockers` before rewriting those tests.

## Mount check

The built bundle was served locally and loaded in headless Edge, once as a plain browser and once
with a **stand-in Tauri bridge and stand-in core responses**. No console errors in either. Exercised:
splash hand-off call, media probe badges, Model Hub list, preferences CPU-fallback toggle changing
the health query, mode pill, keyboard splitter resize and its persistence. A screenshot caught the
`Scene` backdrop painting over the shell; fixed with `zIndex: -1` in `Studio.tsx`. The harness was
temporary and is not committed.

**Not tested:** the real Tauri shell, real Nirmal Core, a real GPU, native pickers, Explorer drag and
drop, pointer dragging of splitters, downloads, updates, or any media processing.

## Removed from the UI

- In-app first-launch runtime setup (`RuntimeSetupCard`). `lib/bootstrapClient.ts` remains for the
  Stage 4 bootstrapper.
- The floating `StudioPreferencesPanel` and `bootstrapStudioPreferences()`. Its motion, Lite Mode,
  GPU Saver and layout choices are no longer applied.
- The old tabs, including the Stage 1 scan launcher.

## Merge notes

- **SA-04 stores:** layout persists under `nirmal.theme-workspace.v1`, the same key and shape as
  SA-04's `themeStore`. Panel limits differ: shell left 200-420, right 280-520, bottom 140-640;
  SA-04 has 180-480, 280-560, 160-560. Pick one set.
- **CPU fallback:** `App.tsx` owns the preference (`nirmal.shell-prefs.v1`). SA-04's
  `setGpuPreflight` copies the server's `diagnostic_cpu_fallback_allowed` into the store, and the
  deck fetches capabilities without the query parameter, so it can overwrite the toggle until the
  next 5 s poll restores it.
- **Live batches:** `Studio.tsx` fetches each batch and subscribes to v2 events. Do not add a second
  subscription in the queue drawer.
- **SA-02 CSS:** the shell's layout rules are zero-specificity `:where(...)` fallbacks on `op-*`
  classes, so style sheet rules override them.
