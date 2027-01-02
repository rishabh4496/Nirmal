# Handoff: `s6-wave3-frontend-fixes` (Sub-Agent W3-FIX-FRONTEND-HAIKU)

- **Worktree / branch:** `F:\T3-worktrees\Nirmal\t3-2e6ce2dd-995fcb70cad15ed9` on `t3/wave-3-fix-ui-focus-blob-prune-all-mode`
- **Base:** `main` @ `23693ec`
- **Status:** DONE for the brief's items, with the deviations listed under "Deviations from the brief". Nothing is merged. Verification is on the suite and build; focus and live-region behavior are checked against source, not in a DOM (see "Not verified at runtime").
- **Phase gate reading:** the lead's dispatch was treated as gate clearance for source edits. I did not re-audit Phase 0, 1, or 1.5. No frozen contract was touched: `contracts/**`, `nirmal-studio/src/lib/telemetry_types.ts`, `nirmal-core/**`, `src-tauri/**`, and `packaging/**` are unchanged.

## Changed files

Modified (14):

| File | What changed |
| --- | --- |
| `nirmal-studio/src/components/MediaDropzone.tsx` | W3-UI-04: the inline `DROPZONE_THEME_CSS` block and its `<style>` element are removed, and the file now does `import './MediaDropzone.css'`. W3-UI-03: browser picks and drops no longer set a raw count notice. They clear the notice with `setDropNotice(null)`. 683 to 485 LOC. |
| `nirmal-studio/src/drawers/PreferencesModal.tsx` | W3-UI-01: `useRestoreFocus` captures the opener in render and restores focus to it on close, if it is still connected. |
| `nirmal-studio/src/layout/MediaBinSidebar.tsx` | W3-UI-02: `remove()` calls `pruneBlobUrls()` after the bin and active clip are updated. The browser-pick notice now reports the staged count. 349 LOC, still under 350. |
| `nirmal-studio/src/drawers/ModelHubDrawer.tsx` | W3-UI-05: adds `rootInput.trim()` when a weights folder is saved. |
| `nirmal-studio/src/paint/PaintBar.tsx` | W3-UI-06: `<option value="optical_flow">` is `disabled`, matching the deck preflight. |
| `nirmal-studio/src/stage/StageChrome.tsx` | W3-UI-07: the HUD container is `role="group"` with `aria-label="Instant Frame"`. Only the status and hint sit in a `<span role="status">`. |
| `nirmal-studio/src/stage/useInstantFrameBridge.ts` | W2-INT-07: `convert_subtitles` builds a `convert` or `subtitle` request. It returns `null` when both are off. |
| `nirmal-studio/src/deck/deckSubmit.tsx` | Item 8: new exported `stillImageSettings(queue)`. `submitDeck` spreads it into `restoreStillImageV2`. |
| `nirmal-studio/src/deck/deckModel.tsx` | Item 9: `useLicenseAccepted()` also listens for `nirmal:license-change`, so the deck updates in the same tab. |
| `nirmal-studio/src/lib/licenseAcceptance.ts` | Item 9: `pushLicenseChoice` aborts after 10 s (`LICENSE_PUSH_TIMEOUT_MS`). `storeLicenseChoice` dispatches `nirmal:license-change`. |
| `nirmal-studio/src/lib/updaterClient.ts` | Item 9: `CURRENT_APP_VERSION = '1.7.1'`. |
| `nirmal-studio/package.json` | Item 9: the `test` script registers `tests/wave2FrontendIntegrationFixes.test.ts` and `tests/wave3StudioPolishFixes.test.ts`. |
| `nirmal-studio/tests/feStagePlaybackAndInstantFixes.test.ts` | W2-INT-07: the `convert_subtitles → null` test at line ~631 becomes three tests. They cover the disabled case (`null`), the convert and subtitle enabled cases, and convert winning when both are on. |
| `nirmal-studio/tests/updaterUi.test.ts` | Item 9: the two `'1.6.0'` assertions that come from `CURRENT_APP_VERSION` now expect `'1.7.1'`. |

Added (2):

| File | What it is |
| --- | --- |
| `nirmal-studio/src/components/MediaDropzone.css` | The dropzone theme moved out of the component, 205 lines, including the forced-colors focus ring. |
| `nirmal-studio/tests/wave3StudioPolishFixes.test.ts` | 20 tests. Behavior tests run through the SSR graph. Source guards cover focus wiring, the live region, and the sidebar. |

This handoff is also added: `docs/handoffs/s6-wave3-frontend-fixes.md`.

## Fixed items, by ID

- **W3-UI-01** (`PreferencesModal.tsx`): the opener is read during render, and focus is restored on close. Details are in "Deviations".
- **W3-UI-02** (`MediaBinSidebar.tsx`): blob URLs of removed clips are revoked at once.
- **W3-UI-03** (`MediaDropzone.tsx`, `MediaBinSidebar.tsx`): the dropzone no longer reports a raw count. The sidebar reports the staged count.
- **W3-UI-04** (`MediaDropzone.css`): the forced-colors focus ring (`outline: 2px solid Highlight; outline-offset: 2px`) on dropzone buttons and inputs. The rule is in the built CSS.
- **W3-UI-05** (`ModelHubDrawer.tsx`): the folder path is saved trimmed.
- **W3-UI-06** (`PaintBar.tsx`): optical flow is disabled, with the label "Optical flow (unavailable)".
- **W3-UI-07** (`StageChrome.tsx`): `role="group"` on the HUD. A `role="status"` span wraps the status and hint only.
- **W2-INT-07** (`useInstantFrameBridge.ts`, `feStagePlaybackAndInstantFixes.test.ts`): `convert_subtitles` implemented, with its test.
- **Item 8** (`deckSubmit.tsx`): the still-image request carries restoration, blur, upscale, face reference, fidelity, and enabled LoRAs.
- **W3-BRG-05** (`updaterClient.ts`, `updaterUi.test.ts`, `package.json`): version 1.7.1 and the test registration.
- **W3-BRG-06** (`licenseAcceptance.ts`, `deckModel.tsx`): 10 s timeout on the core write, the same-tab change event, and the deck listener.

## Deviations from the brief

The brief named store fields that do not exist. I checked each against the types and mapped it to the real field. The still-image mapping is the one with the most judgment.

1. **`convert_subtitles` field names.** `queue.convert.enabled` does not exist. Enablement is the store's `convertEnabled`. `queue.subtitles` does not exist. The settings are `queue.subtitle` (singular) with `checkpoint` and an optional `task`, and enablement is `subtitlesEnabled`. I send `task: queue.subtitle.task ?? 'transcribe'`, the same default `previewClient.ts` uses. Convert wins when both are on.
2. **Still-image field names (item 8).**
   - `queue.restoration.restoration_model_id` becomes `queue.restoration.model_id`. That is the field the store has.
   - `restoration.blur_rescue_enabled` does not exist. I set `blur_rescue_enabled` to `workflowMode === 'deblur'`. The blur backend follows the batch builder: deblur gets the configured backend, with `off` mapped to `auto`, and other workflows get `off`. This is a judgment call, and the lead should confirm it.
   - `queue.upscale.model` becomes `queue.upscale.model_id`. `scale_factor` is read from `upscale.scale` when it is a factor.
   - `queue.restoration.face_identity` does not exist. Face fields come from `queue.faceIdentity`.
   - `reference_face_path` is sent only while face work is on. The batch builder does the same, so a stale path cannot reach the still route.
   - `lora_modules` keeps entries that are `enabled` and have a `path`, as the batch builder does.
3. **Browser-pick notice (W3-UI-03).** The brief said `MediaBinSidebar` already had an accurate staged-count notice. It did not. `addBrowserFiles` set the notice to `null` on success, so removing the dropzone's count alone would have left no count at all. The sidebar now shows `Staged N of M file(s) for the bin.` The dropzone clears its own notice with `setDropNotice(null)` so a stale message cannot contradict it.
4. **Focus restore (W3-UI-01).** Capturing the opener only while `open` is false would be wrong in two ways. Clicking or tabbing to the opener does not re-render the closed modal, so the captured value goes stale. And the render that closes the dialog still has focus inside the dialog. The hook therefore captures while the previous committed render was closed. That covers every closed render and the render that opens the dialog, which runs before the `autoFocus` commit. It does not capture on the closing render.
5. **Optical flow label (W3-UI-06).** The brief did not name a label. I used "Optical flow (unavailable)" so the disabled option says why.
6. **`shell.ts` still reports `1.6.0`.** `src/lib/shell.ts` (`browserStatus.appVersion`) is outside this brief's files. The updater is now `1.7.1`, so the browser shell and the updater disagree. `tests/updaterUi.test.ts:42` still asserts `'1.6.0'` for the shell, because that test reads `shell.ts`. **Follow-up for the lead:** the `shell.ts` owner should change it to `1.7.1`, and then line 42 can follow.

## Verification

Every command ran from `nirmal-studio/` in this worktree. The junction was created as the brief specifies. Results are exact.

| Step | Command | Exit | Result |
| --- | --- | --- | --- |
| Baseline (before edits) | `npm test` | 0 | 509 pass, 0 fail (the registered suite) |
| Baseline | `node --test tests/wave2FrontendIntegrationFixes.test.ts` | 0 | 24 pass, 0 fail. Not registered before this change, so 509 + 24 = 533 |
| Baseline | `npm run typecheck` | 0 | clean |
| After edits | `node --test tests/wave3StudioPolishFixes.test.ts` | 0 | 20 pass, 0 fail |
| After edits | `npm test` | 0 | **555 tests, 133 suites, 555 pass, 0 fail** (509 + 24 + 20, plus 2 extra cases from splitting the convert/subtitle test) |
| After edits | `npm run typecheck` | 0 | clean |
| After edits | `npm run build` | 0 | built. The chunk-size notice is a warning, not an error. The built CSS contains `@media (forced-colors:active){.m3-dropzone-shell button:focus-visible,…}` |

Cleanup:

- The `nirmal-studio\node_modules` junction was removed with `cmd /c rmdir`, exit 0, without `/s`. The shared `F:\Nirmal\nirmal-studio\node_modules` still holds 44 entries.
- `nirmal-studio\dist` was removed.
- A stray junction that I created by mistake at `nirmal-studio\nirmal-studio\node_modules` was removed the same way before any test ran.

Line counts: `MediaDropzone.tsx` 485 (was 683, under 500). `MediaBinSidebar.tsx` 349 (under 350).

## Not verified at runtime

- **Focus restore and the HUD live region** are not verified in a DOM. The suite has no DOM environment. The tests for these check the source, which is the repo's existing pattern. To confirm them, open Preferences from the keyboard and check that focus returns to its opener. Then check that the HUD announces only "Rendering…" or the hint, not each frame.
- **`display: contents` on the HUD status span.** The span keeps the HUD's flex layout unchanged. Some assistive technologies have dropped roles on `display: contents` elements. Check it in a screen reader before relying on it.
- **Instant Frame `convert` and `subtitle` renders** depend on the core handling those `render_mode` values. I did not check the core's handling.

## Not done, and why

- Nothing in the brief was skipped. The items above are the complete list.
- I did not change anything in `src/lib/shell.ts` or `src-tauri/`. Both are outside this brief.
