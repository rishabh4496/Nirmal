# Handoff: `s9-ui-drawers-a11y-contrast` (Wave 9 FIX-6)

- **Worktree / branch:** `F:\T3-worktrees\Nirmal\t3-9dec1f75-d0e766a514b21778` on `t3/wave-9-fix-6-escape-layering-wcag`
- **Base:** `0bd0396` (`main`)
- **Status:** Implemented and committed on the worktree branch. Not merged, not pushed. Verified by typecheck, build, and node tests only. No live Tauri, browser, or visual run was done.
- **Scope:** Escape layering (`W9-UI-01`), WCAG AA contrast (`W9-UI-02` to `W9-UI-05`), preset and LoRA InfoTips (`W9-UI-07`, `W9-UI-15`), the shared update-banner flow and updater feed pass-through (`W9-UI-08`, `W9-UI-09`, `W9-PKG-11`, `W9-PKG-18`), ModelHub clearing and error copy (`W9-UI-10`, `W9-UI-11`), InfoTip focus return and popover body (`W9-UI-12`, `W9-UI-13`), and the Convert Target MB draft (`W9-UI-14`).
- **Frozen contracts:** not touched. `contracts/*` and `nirmal-studio/src/lib/telemetry_types.ts` are unchanged. `--op-ink-faint` and `--op-border-subtle` are unchanged, since the splash and installer tests mirror them.

## Changed files

| File | Change |
| --- | --- |
| `nirmal-studio/src/drawers/PreferencesModal.tsx` | Escape calls `preventDefault()` before `onClose()`, so LiveTerminalDrawer underneath stays open (`W9-UI-01`). Form controls use `--op-border-control` (`W9-UI-04`). |
| `nirmal-studio/src/drawers/ModelHubDrawer.tsx` | Escape is consumed for the license prompt and the drawer (`W9-UI-01`). Controls use `--op-border-control` (`W9-UI-04`). `token` and `pending` clear when `open` becomes false (`W9-UI-10`). `getWeightRoots` failures are kept in `rootsError`. Inside Tauri the message is the real error, or "Loading weight folders…" while pending. The browser note shows only outside Tauri (`W9-UI-11`). |
| `nirmal-studio/src/layout/TopBarMenus.tsx` | `PopoverMenu` Escape listener moves from `window` to `document` and calls `preventDefault()` (`W9-UI-01`). |
| `nirmal-studio/src/drawers/LiveTerminalDrawer.tsx` | Not changed. It already skips `defaultPrevented` Escapes, which is what makes the layering work. |
| `nirmal-studio/src/components/InfoTip.tsx` | Escape refocuses the trigger only when `document.activeElement` is inside the popover or on the trigger (`W9-UI-12`). Content is wrapped in `.op-infotip-body` (`W9-UI-13`). |
| `nirmal-studio/src/styles/infotip.css` | Focus outline uses `--op-accent-ink` (`W9-UI-03`). `.op-infotip-pop` is `overflow: visible`. The new `.op-infotip-body` has `max-height: calc(100vh - 50px); overflow: auto`, so the arrow is never clipped (`W9-UI-13`). |
| `nirmal-studio/src/styles/drawers.css` | `.op-term-pill[data-source]` uses `--op-accent-ink` (`W9-UI-02`). Chip and search focus outlines use `--op-accent-ink` (`W9-UI-03`). |
| `nirmal-studio/src/styles/stage.css` | `.op-step-btn:focus-visible` outline uses `--op-accent-ink` (`W9-UI-03`). |
| `nirmal-studio/src/styles/app.css` | `.op-terminal-err-badge` uses `color: var(--nrm-on-accent)` instead of `#fff` (`W9-UI-05`). |
| `nirmal-studio/src/styles/tokens.css` | New `--op-border-control`. Dark themes alias `--op-border-subtle`, so they are unchanged. Frosted Silica is `rgba(15, 23, 42, 0.52)` (`W9-UI-04`). |
| `nirmal-studio/src/components/UpdateNotificationBanner.tsx` | New `UpdateBannerFlow` type and `INITIAL_UPDATE_BANNER_FLOW`. Optional controlled props `flow` and `onFlowChange`. Without them the banner keeps local state, so standalone and SSR use still work (`W9-UI-08`). Snooze failures set a separate `snoozeError` and never set `flowState: 'error'`, so "Retry Update" is no longer shown for them (`W9-UI-09`). |
| `nirmal-studio/src/App.tsx` | Holds `bannerFlow` and passes `flow` and `onFlowChange` in `updateBannerProps`. TopBar spreads that object, and PreferencesModal gets it too, so TopBar.tsx needs no change. `manifestUrl` is passed through unchanged, so an empty custom feed reaches Rust (`W9-PKG-11`, `W9-PKG-18`). |
| `nirmal-studio/src/lib/updaterClient.ts` | `downloadAndStageUpdate` passes `validation.normalized` verbatim, so an explicit `""` reaches Rust and clears `custom_manifest_url` (`W9-PKG-11`). |
| `nirmal-studio/src/deck/RestorationPanels.tsx` | Each Quick preset button has a sibling `InfoTip` (`preset.<id>`) in a flex cell. The button is never nested inside another interactive control (`W9-UI-07`). |
| `nirmal-studio/src/components/ConvertStageCard.tsx` | Each Convert preset card has a sibling `InfoTip` (`convert.preset.<id>`) (`W9-UI-07`). Target MB uses a string draft, committed on blur or Enter, with the same rule as the VMAF floor. Blank or non-positive input reverts (`W9-UI-14`). |
| `nirmal-studio/src/deck/LoraSection.tsx` | `InfoTip` beside the Adapter manifest and Allowed root folder inputs, outside their labels (`W9-UI-15`). |
| `nirmal-studio/src/lib/studioGuidanceDeck.ts` | New `lora.manifest` and `lora.allowedRoot` entries (`W9-UI-15`). The allowed-root copy matches `_ensure_within_roots` in `nirmal-core/nirmal/adapters/video.py`. |
| `nirmal-studio/tests/wave8Wave7UiPolishAndFixes.test.ts` | One assertion relocated, see Deviation 1. |
| `nirmal-studio/tests/wave9UiDrawersA11yAndContrastFixes.test.ts` (new) | 36 tests. Pure value tests compute WCAG contrast from the parsed tokens. SSR tests render the real components through Vite. Source tests pin the focus, key, and pointer wiring that node cannot drive. Also a line-cap guard on every touched component. |
| `docs/handoffs/s9-ui-drawers-a11y-contrast.md` (new) | This file. |

## Deviations from the brief

1. **One existing assertion was relocated, outside the file scope.** `tests/wave8Wave7UiPolishAndFixes.test.ts` asserted that `.op-infotip-pop` carries `max-height: calc(100vh - 24px)` and `overflow: auto`. `W9-UI-13` requires that behaviour to move to `.op-infotip-body`, so the assertion cannot stay as written. It now checks the same invariant on `.op-infotip-body`, and checks that `.op-infotip-pop` is `overflow: visible`. No test was removed. The file is outside the FIX-6 exclusive scope, so the lead should confirm this edit.
2. **`--op-border-control` alpha is 0.52, not 0.48.** The brief's example `rgba(15, 23, 42, 0.48)` measures 3.20:1 over white. That is below the 3.4:1 target. 0.52 measures 3.64:1 over white and 3.54:1 over the light backdrop.
3. **App.tsx `manifestUrl` pass-through.** The brief covers only the `updaterClient` half of this fix. App's `manifestUrl: updater.manifestUrl || undefined` converted `""` to `undefined` before it reached `downloadAndStageUpdate`, so the fix could never trigger from the banner. The `|| undefined` is removed. Rust treats `None` and the default feed the same way when no custom feed is stored.
4. **`npm test` does not run the new file.** `package.json` lists test files explicitly, and it is outside the scope. The new file runs with `node --test tests/wave9UiDrawersA11yAndContrastFixes.test.ts`. Adding it to the `test` script is a one-line follow-up.
5. **Line caps.** `ConvertStageCard.tsx` was already 1095 lines before this change, over the 350 cap. It is now 1110. It was not split, because that is a refactor outside this brief. Every other touched `.tsx` file is under 350. `LiveTerminalDrawer.tsx` (368) was already over and was not touched.
6. **Phase gates.** The repository has no record of the Wave 9 Phase 0, 1, and 1.5 gates. This work was assigned on a provisioned worktree with an exclusive file scope, and I treated that as the gate output. The lead should confirm that.

## Verification

All commands run from `nirmal-studio` with the temporary `node_modules` junction to `F:\Nirmal\nirmal-studio\node_modules`.

| Command | Exit | Result |
| --- | --- | --- |
| `npm run typecheck` | 0 | `tsc --noEmit` clean |
| `npm run build` | 0 | `vite build` succeeded (the chunk-size warning is pre-existing) |
| `npm test` | 0 | `tests 842`, `pass 842`, `fail 0`, `cancelled 0`, `skipped 0` |
| `node --test tests/wave9UiDrawersA11yAndContrastFixes.test.ts` | 0 | `tests 36`, `suites 8`, `pass 36`, `fail 0` |

Baseline before any edit: `npm run typecheck` exit 0, and `npm test` exit 0 with `tests 842`, `pass 842`.

## Not verified here

- No live Tauri run, no Windows run, and no visual check of the contrast or the popover arrow. These were checked by computed contrast, SSR markup, and source assertions only.
- Escape layering is verified by listener-phase reasoning and source assertions. The document listener runs before the window listener in bubble order, and LiveTerminalDrawer skips `defaultPrevented` events. No real key event was dispatched.
