# S6 Wave 5: drawers, log client, desktop opener, Lite mode, Model popover

Scope: W5-DRW-01 through W5-DRW-07 in `nirmal-studio`. Branch `t3/wave-5-fix-terminal-log-client-file`.

## Gate status

- No Wave 5 Phase 0 / 1 / 1.5 record was found under `docs/handoffs/`. The dispatching lead assigned this Phase 2 work. No frozen contract (`contracts/ipc_schema.json`, `contracts/pipeline_types.py`, `nirmal-studio/src/lib/telemetry_types.ts`, `contracts/job_state_machine.md`) was touched. The lead should confirm the gate record exists.

## Changed files

- `nirmal-studio/src/lib/logClient.ts`: W5-DRW-01, W5-DRW-05, W5-DRW-07.
- `nirmal-studio/src/lib/desktopFileOpener.ts`: W5-DRW-02.
- `nirmal-studio/src/scene/scenePrefsStore.ts`: W5-DRW-03, new `applyLiteModeAttributes`.
- `nirmal-studio/src/layout/Studio.tsx`: W5-DRW-03, startup effect calls the helper. 282 LOC.
- `nirmal-studio/src/components/TopBarModelPopover.tsx`: W5-DRW-04, W5-DRW-06. 347 LOC (limit 350).
- `nirmal-studio/tests/wave5DrawersLogsAndPopoverFixes.test.ts`: new, 19 tests.
- `docs/handoffs/s6-wave5-drawers-logs-fixes.md`: this file.

`package.json` was not edited.

## What changed

- **W5-DRW-01.** Stream B drops `origin === 'backend'` entries when a connection starts, after the `!connection` guard, and only if any exist. Tauri entries stay. Two in-flight async callbacks (`fetchPollPage` after `res.json()`, and the SSE loop after `reader.read()`) now check `cancelled`, so an old session's batch cannot append after cleanup.
- **W5-DRW-05.** `clearAllLogs` awaits both backend clears, then in `finally` clears `pendingTauriRef` and calls `setEntries([])` and updates the sequence. Lines that arrive during the round trip are also cleared.
- **W5-DRW-07.** Live `core-log` events go through `queueTauriEntries`. They are normalized immediately, then flushed with one `appendEntries` per 50 ms (`TAURI_LIVE_FLUSH_MS`). Tail hydration and the catch-path flush stay immediate. Unmount clears the timer and drops the queue. Dedupe in `mergeTerminalEntries` runs against the accumulated array, so batch boundaries do not change results.
- **W5-DRW-02.** A string rejection is surfaced as its trimmed text. A blank string falls back to the generic message. Error instances are unchanged.
- **W5-DRW-03.** `applyLiteModeAttributes(lite)` sets `data-calm` to `lite`. It sets `data-nirmal-lite` to `'on'` or `'off'`. Both `setLiteMode` and `Studio.tsx` use it. Decision: `data-nirmal-lite` is on when the scene toggle OR the saved Preferences `liteMode` is on. The two Lite settings are separate state (`nirmal.scene-prefs.v1` vs `nirmal.studio-preferences.v1`), and nothing bridges them. Without the OR, Studio's startup effect would turn off the Preferences Lite attribute. The preference key is mirrored as a string, not imported, to keep React UI out of the scene store.
- **W5-DRW-04.** Terminal notices: `failed` gives `Model download failed: <reason>` when a reason exists, otherwise `A model download failed.`. `cancelled` gives `Model download cancelled.`. Everything else gives `A model download finished.`. The previous suffix "Refreshing model readiness…" was dropped so the notice matches the brief. The refresh still runs.
- **W5-DRW-06.** The trigger button has `triggerRef`. `closePanel` (used by Escape and the Close button) restores focus to the trigger only if `document.activeElement` is inside `wrapperRef`. The outside-pointerdown path is unchanged and does not move focus.

## Commands and exit codes

Run from `nirmal-studio` with the junction `nirmal-studio\node_modules -> F:\Nirmal\nirmal-studio\node_modules`:

| Command | Exit | Result |
|---|---|---|
| `npm run typecheck` | 0 | `tsc --noEmit` clean |
| `npm run build` | 0 | `built in 344ms` |
| `npm test` | 0 | tests 619, pass 619, fail 0 |
| `node --test tests/wave5DrawersLogsAndPopoverFixes.test.ts` | 0 | tests 19, pass 19, fail 0 |

Line counts: `Studio.tsx` 282, `TopBarModelPopover.tsx` 347.

## Open items

- `npm test` does not run the new Wave 5 test file. `package.json` is outside this worktree's scope, so the lead must add `tests/wave5DrawersLogsAndPopoverFixes.test.ts` to the `test` script.
- The React hook effects (batching timer, Stream B filter, focus restore) were checked by source-level tests only. No Tauri or DOM run was done on Windows, so the behavior still needs a manual check in the desktop app.
- Two independent Lite settings exist (scene toggle and Preferences). Unifying them is a follow-up, not part of this wave.
