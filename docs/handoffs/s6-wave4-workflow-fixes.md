# Stage 6 Wave-4 Workflow Fixes: Model Hub, Trim/Span, Queue Stop/Discard, Deck & Preferences

Branch: `t3/wave-4-fix-model-hub-camelcase-queue`
Role: `W4-FIX-CLAUDE-2`

## Changed Files (strictly within owned boundaries)
- `nirmal-studio/src/lib/modelHubClient.ts`
- `nirmal-studio/src/lib/upscaleApiV2.ts`
- `nirmal-studio/src/stores/queueStore.ts`
- `nirmal-studio/src/deck/deckModel.tsx`
- `nirmal-studio/src/deck/deckSubmit.tsx`
- `nirmal-studio/src/stage/browserStaging.ts`
- `nirmal-studio/src/App.tsx`
- `nirmal-studio/src/drawers/OvernightQueueDrawer.tsx`
- `nirmal-studio/src/drawers/PreferencesModal.tsx`
- `nirmal-studio/tests/wave4WorkflowDeckQueueFixes.test.ts` (new)
- `docs/handoffs/s6-wave4-workflow-fixes.md` (new)

Not modified: `nirmal-studio/package.json`, `contracts/*`, `nirmal-studio/src/lib/telemetry_types.ts`, `MediaBinSidebar.tsx`, `MediaDropzone.tsx`, and no existing test was changed or removed.

## Fixes Applied

### 1. Model Hub weight roots use the camelCase Tauri wire (`W4-WF-01`)
- `modelHubClient.ts`: the Rust `UserRuntimeConfig` is `rename_all = "camelCase"` with `deny_unknown_fields` (`src-tauri/src/core_runtime.rs:60-66`). Reads accept `weightsRoots` / `pythonExecutable` / `ltxWorkerPython` first and fall back to the legacy snake_case keys.
- `saveWeightRoots()` now sends exactly `{ config: { pythonExecutable, weightsRoots, ltxWorkerPython } }`. The existing Python and LTX overrides round-trip, and no unknown key reaches `deny_unknown_fields`.

### 2. Trim In/Out and span exclusions forwarded to Core (`W4-WF-02`)
- `upscaleApiV2.ts`: `RestorationSettingsSubset` gains optional `trim_range_frames: [number, number]` and `excluded_frame_ranges: Array<[number, number]>`. Both are in the validator's allowed keys, and both are emitted by `serializeRestorationSettings` only when active (`serializeFrameRangeFields`). Malformed ranges (non-integer, negative, or reversed) are rejected by `validateRestorationSettings`.
- `queueStore.ts`: `V2BuildContext.timeline` carries `totalFrames`, `trimInFrame`, `trimOutFrame`, and `spans`. `frameScopeOf()` derives the active trim (`trimIn > 0 || trimOut < totalFrames - 1`, emitted as `[trimIn, max(trimIn, trimOut)]`) and the excluded spans (`included === false`). `buildRestorationSettings` adds them through `frameScopeFields()`.
- `deckModel.tsx` `readBuildContext()` supplies the timeline from `timelineStore`, so the existing deck component needed no change.

### 3. Honest deck timeline check (`W4-WF-11`)
- Restoration (demosaic or deblur) with a trim or exclusion that is actually in the request: `ready`, "Trim and excluded spans are sent with the restoration request."
- Restoration with edits flagged but nothing forwarded: `warning`, "the whole file is processed."
- Upscale or convert (no `restoration_settings` sent): `warning`, "Full-clip upscale and convert process the whole source file; trim and span exclusions are not sent."

### 4. Queue Stop copy, Discard Parts, and poll sequencing (`W4-WF-04`, `07`, `12`)
- `upscaleApiV2.ts`: `discardJobParts(connection, jobId, artifactIds)` posts `{ artifact_ids }` to `POST /api/v2/jobs/{id}/discard` and throws the Core error message on failure.
- `queueStore.ts`: `discardablePartIds(item)` lists `part_id`s of parts in `ready` or `partial_ready` state, only for paused, stopped, or partial items. `takeBatchTicket(batchId)` and `isLatestBatchTicket(batchId, ticket)` implement a per-batch monotonic sequence.
- `OvernightQueueDrawer.tsx`:
  - `runBatchAction` takes a ticket before and after the request. `refreshBatch` takes a ticket and applies its snapshot and job merges only while that ticket is still the newest for its batch. A poll that started before a Pause, Resume, Stop, Cancel, or Discard therefore cannot overwrite newer state. Covered by a race test.
  - "Discard Parts" appears per item when discardable parts exist. It calls `discardJobParts` with the job's own ID, then refreshes the batch.
  - Resume requires `item.resume_eligible === true` at item level.
  - Cancel's tooltip now says it abandons unfinished work and cannot be resumed. Stop's tooltip says finished parts are kept and can be resumed.

### 5. Browser-staged `blob:` clips: retry on reconnect and pre-submit guard (`W4-WF-05`)
- `browserStaging.ts`: a bounded `Map<blobUrl, File>` (`MAX_PENDING_BROWSER_FILES = 32`, oldest evicted) holds the `File` whenever a pick happens while Core is offline or the upload fails. `retryPendingBrowserUploads(connection)` uploads each bin item that is still browser-only and has a cached `File`. On success it patches `path`, runs `probeMediaPreview`, patches the probed metadata, and drops the cache entry. An in-flight set prevents double uploads. Returns the number of clips staged.
- Entries are pruned against live bin and active items at the start of each retry, so a removed clip's `File` is dropped.
- `App.tsx`: `useCoreConnection` runs `void retryPendingBrowserUploads(connection)` whenever `connection.connected` becomes true.
- `deckModel.tsx`: `blocked` check `staging` when the active clip is browser-only ("Nirmal Core has not copied this browser-picked file yet…"). A queued-clip note (`queue-staging`, warning) covers bin clips.
- `deckSubmit.tsx`: `submitDeck` returns "Nirmal Core has not copied the browser-picked clip yet…" for `now` (active clip) or `queue` (bin videos) before any network call.

### 6. Still-image queue guard and accurate copy (`W4-WF-06`, `10`)
- `deckSubmit.tsx`: `submitDeck` returns `{ ok: false, message: 'Still images run with Restore Now; they cannot be queued.' }` for `kind === 'queue'` and a still image, before any network call.
- `deckModel.tsx`: the still-route message is now "Still images run one restore pass with the chosen model; upscale, subtitles, and conversion are off." The previous message falsely said model, LoRA, and reference were not sent. `stillImageSettings()` does send them.

### 7. Persisted default performance mode and CPU diagnostic copy (`W4-WF-08`, `09`)
- `queueStore.ts`: `readDefaultPerformanceMode()` reads `nirmal.defaultPerformanceMode.v1` and validates `turbo_trt | balanced | cinema`, falling back to `balanced` (also when storage throws). `INITIAL_QUEUE_STATE`, `reset()`, and `resetSettings()` use it. `setDefaultPerformanceMode(mode)` rejects unknown values, persists, and applies the mode now.
- `PreferencesModal.tsx`: the Default Performance Mode selector calls `queueActions.setDefaultPerformanceMode`. The CPU fallback text now says the toggle enables CPU fallback (Rung 4) in the diagnostic readiness check and leaves normal runs unchanged.

## Deviations from the Brief
1. The brief names a `RESTORATION_SETTING_KEYS` allowlist. No such constant exists in this codebase. The equivalent is the validator's `allowedKeys` set plus `serializeRestorationSettings`.
2. `CoreConnection` has `connected`, not `status`, so App.tsx keys off `connection.connected`.
3. Cancel keeps its button label "Cancel", because `tests/overnightQueueDrawer.test.ts:119` requires `>Cancel$`. The copy change is in the tooltip.
4. Queued bin clips that are still staging show as a `warning`, not `blocked`. A blocked check disables Restore Now for the active clip too. The queue submit returns the clear message instead.
5. The existing `specialistDeck.test.ts` case "warns that timeline exclusions are preview-only" (demosaic, `timelineEdited = true`, no trim in the store) still expects `warning`. So restoration reports `ready` only when the trim or exclusion is actually in the request. The test name is now stale; it was left unchanged.
6. `discardJobParts` takes an optional fourth `fetchImpl` argument, used by the tests.
7. Stale cached `File` entries are pruned lazily, at the start of each stage or retry call, not in `pruneBlobUrls`. `stageStore.ts`, which owns that function, is outside scope. Stale entries are never uploaded, because retry only targets live bin items.
8. `package.json`'s `test` script lists files explicitly and is out of scope, so `tests/wave4WorkflowDeckQueueFixes.test.ts` runs through its own `node --test` command. It is not part of `npm test`.
9. The brief does not name the artifact field for discard. The implementation sends `JobPartView.part_id` for verified parts.

## Dependencies and Risks
- **Backend dependency:** `trim_range_frames` and `excluded_frame_ranges` are sent only while a trim or span exclusion is active. Until the sibling `nirmal-core` branch accepts them, a trimmed or span-excluded run can be rejected by Core. Default payloads are byte-identical to before.
- **Discard route:** the client assumes `POST /api/v2/jobs/{id}/discard` exists in Core and returns 2xx on success. Core must implement it.
- **Not verified on Windows or in the Tauri shell:** the Model Hub IPC shape was checked against the Rust source only. Windows and GPU behavior were not exercised, as CLAUDE.md requires for Windows behavior.

## Verification

Commands were run from `nirmal-studio` with the `node_modules` junction described below.

| Command | Exit | Result |
| --- | --- | --- |
| `npm run typecheck` | 0 | `tsc --noEmit` clean |
| `npm run build` | 0 | `vite build` built in 389 ms. Only a chunk-size advisory (>550 kB), no errors. |
| `npm test` | 0 | tests 555, pass 555, fail 0, cancelled 0 |
| `node --test tests/wave4WorkflowDeckQueueFixes.test.ts` | 0 | tests 26, pass 26, fail 0 |

Line counts (`.tsx` cap is under 350):

| File | Lines |
| --- | --- |
| `src/drawers/OvernightQueueDrawer.tsx` | 348 |
| `src/App.tsx` | 327 |
| `src/deck/deckModel.tsx` | 264 |
| `src/drawers/PreferencesModal.tsx` | 230 |
| `src/deck/deckSubmit.tsx` | 163 |

`npx tsc --noEmit -p tsconfig.tests.json` reports errors in every existing test file, including `TS2591` for missing `@types/node` (pre-existing, not introduced here). The new test file has no errors beyond that shared `TS2591`.

### Cleanup pass
- `node_modules` junction: created with `cmd /c mklink /J nirmal-studio\node_modules F:\Nirmal\nirmal-studio\node_modules` and removed before commit with `cmd /c rmdir nirmal-studio\node_modules`. No recursive delete was used.
- `nirmal-studio\dist` was removed before commit.
- Git status before commit lists only the files in the "Changed Files" section above.
