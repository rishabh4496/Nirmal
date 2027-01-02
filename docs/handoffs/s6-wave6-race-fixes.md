# Stage 6 Wave-6 Race Fixes: Shuttle K Repeat, Clip-Switch Error Guard, Clear Strokes Coverage, Convert/Subtitle Snapshot Label, Excluded-Span CSS

Branch: `t3/wave-6-fix-k-repeat-clip-switch-error`
Role: `W6-FIX-CLAUDE-2`

## Changed Files (strictly within owned boundaries)
- `nirmal-studio/src/stage/transport.ts`
- `nirmal-studio/src/stage/useInstantFrameBridge.ts`
- `nirmal-studio/src/deck/RestorationPanels.tsx` (239 lines, under the 350 limit)
- `nirmal-studio/src/styles/strip.css`
- `nirmal-studio/tests/wave6RaceTransportAndBridgeFixes.test.ts` (new)
- `docs/handoffs/s6-wave6-race-fixes.md` (new)

Not modified: `nirmal-studio/package.json`, `contracts/*`, `nirmal-studio/src/lib/telemetry_types.ts`, `nirmal-studio/src/lib/previewClient.ts`, `nirmal-studio/src/stage/paintStrokes.ts`, `nirmal-studio/src/paint/PaintBar.tsx`. No existing test was changed or removed.

## Fixes Applied

### 1. Held `K` no longer flickers play/pause (`W6-RACE-01`)
- `transport.ts` `resolveTransportShortcut`: `case 'k'` returns `input.repeat ? null : { kind: 'playPause' }`, matching the `Space` guard above it. OS auto-repeat now produces one toggle per physical press.

### 2. Late request errors after a clip switch are ignored (`W6-RACE-02`)
- `useInstantFrameBridge.ts`: new exported pure helper `isIgnoredRequestError(requestSeq, sentSeq)`. It returns true when `requestSeq` is non-null and `sentSeq` is null or differs.
- The `onError` handler calls it first. After `abandon()` clears `sent`, a late render error from clip A can no longer set `previewError` or `instantPhase: 'error'` on clip B.
- Connection-level errors (`requestSeq === null`) still surface.

### 3. Convert and subtitle previews are labelled with their own provenance (`W6-RACE-04`)
- `useInstantFrameBridge.ts`: new exported pure helper `previewModelId(mode, request)`. It replaces the inline `modelId` expression in `deliver()`.
  - Upscale: `upscale_model_id`, as before.
  - `render_mode === 'convert'` (or `convert_settings` present): `convert:<codec>`, or `convert:unknown`.
  - `render_mode === 'subtitle'` or `'subtitles'` (or `subtitle_preview` present): `subtitle:<checkpoint>`, or `subtitle:unknown`.
  - Everything else: `restoration_model_id`, as before.
- Pinned Snapshot A/B labels therefore no longer show `kiyo-v4` for convert or subtitle previews.

### 4. Clear strokes restores coverage mode (`W6-RACE-03`)
- `RestorationPanels.tsx`: imports `clearStrokes` from `../stage/paintStrokes.ts` (the same helper `PaintBar.tsx` uses) and binds it to the `Clear strokes` button, replacing `stageActions.clearStrokes`.
- The paint-module helper calls `restoreCoverageIfEmpty`, so with zero strokes left the coverage returns to the mode it replaced. The user is no longer stranded in `manual_brush` with no strokes.
- `stageActions` is still imported because `setPaintActive` and `setPropagateMode` use it.

### 5. Excluded-span selector added to the highlight block (item 4)
- `strip.css`: the `aria-pressed='true'` rule block now also lists `.op-strip-btn[data-excluded='true']`.
- **Deviation:** the brief's base selector `.op-strip-btn[aria-pressed='true']` does not exist in `nirmal-studio/src`. The real rule at that location is `.op-timeline-strip .op-btn[aria-pressed='true']`. The excluded-span markup is `SpanTrack.tsx`'s `button.op-span` with `data-excluded=""` (an empty string, not `'true'`), and its styling lives in `baseStyles.ts` and `strip.css` `.op-span-pill--excluded`.
- The added selector therefore matches no element in the current tree. It is a no-op until something renders `.op-strip-btn` with `data-excluded="true"`. Pointing it at the real excluded-span markup would be a behavior change outside this brief, so it was not done here. Lead decision needed.

## Verification (run from `nirmal-studio/`, Windows, Node v26.15.1)

| Command | Exit | Result |
|---|---|---|
| `npm run typecheck` | 0 | `tsc --noEmit` clean |
| `npm run build` | 0 | `vite build` built in 352 ms; only the existing chunk-size advisory warning |
| `npm test` | 0 | `tests 619 / pass 619 / fail 0 / skipped 0` |
| `node --test tests/wave6RaceTransportAndBridgeFixes.test.ts` | 0 | `tests 16 / pass 16 / fail 0` (5 suites) |

Note: `npm test` runs the explicit file list in `package.json`, which this task may not edit, so the new `wave6RaceTransportAndBridgeFixes.test.ts` is **not** in that list. It passes when run directly with `node --test` (exit 0 above). The lead should add it to the `test` script when `package.json` is next in scope.

## Cleanup pass
- `nirmal-studio/node_modules` junction created as `mklink /J` to `F:\Nirmal\nirmal-studio\node_modules` for testing, then removed with `cmd /c rmdir nirmal-studio\node_modules` before commit. The shared target directory was not touched.
- `nirmal-studio/dist` removed after the build. It is gitignored.

## Test Coverage Added
- Transport: held `K` and `Space` auto-repeat return null; fresh `K` toggles; neighbouring keys unchanged.
- Bridge: `isIgnoredRequestError` truth table covering null sent, superseded, current, and connection-level errors; static check that the guard runs before the error notice.
- Bridge: `previewModelId` for convert (`convert:av1`), subtitle (`subtitle:whisper-small`), missing-detail fallbacks, and unchanged restoration and upscale labels.
- Deck: behavioral check that `commitStroke` then `clearStrokes` returns coverage from `manual_brush` to `auto_spans`; static check that the button uses the paint helper; `RestorationPanels.tsx` under 350 lines.
- CSS: the selector sits in the same rule block as `aria-pressed='true'`.

## Known Limits
- Test file is not in `npm test`'s file list (see above).
- `.op-strip-btn[data-excluded='true']` matches nothing in the current markup (see item 5).
- Handoff doc and commit were made from the worktree branch only. No merge proposed.
