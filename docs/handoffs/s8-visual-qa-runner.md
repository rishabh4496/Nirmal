# Handoff: `s8-visual-qa-runner` (Wave 8 FIX-6 / W8-VQA-03)

- **Branch:** `t3/wave-8-fix-6-update-5-theme-visual-qa`
- **Base:** `7ad1802` (`release(v2.0.4): GPU RF-DETR, all-mode engine fixes, interactive Tier 1/2, InfoTips, TopBar Terminal & multi-select stages`)
- **Status:** DONE. Committed on the worktree branch. Not merged, not pushed.
- **Exclusive file scope:**
  - `scripts/verify_studio_visual_qa.mjs` (modified)
  - `docs/handoffs/s8-visual-qa-runner.md` (new)
- **Servers:** Left running untouched (no stop/restart on ports 4789/1420/4420).

## Changes in `scripts/verify_studio_visual_qa.mjs`

1. Removed `'Terminal'` from `BOTTOM_DRAWERS` so bottom-dock checks validate `['Queue', 'Problems']`, matching the Wave 7 TopBar Terminal Tab move.
2. Added `pressKey(key)` to both browser drivers (`page.keyboard.press(key)` in Playwright, `Input.dispatchKeyEvent` with `Escape` key mapping in CDP) so real `Escape` key events are dispatched.
3. Added TopBar Terminal Tab verification inside `drawers-and-modals` (`terminalSettled`, `readTerminalLayout`):
   - Clicks `.op-topbar .op-terminal-tab` and verifies `aria-pressed="true"` and `[data-testid="live-terminal-drawer"]` mounts.
   - Waits `SETTLE_MS` (400 ms) and verifies the workspace is visible, sits strictly below `.op-topbar` (`rect.top >= topbarRect.bottom`), and fits within the viewport with no horizontal or bottom overflow.
   - Presses `Escape` and verifies `aria-pressed="false"` and `[data-testid="live-terminal-drawer"]` unmounts cleanly.
4. Added an `infotip-popover` check per combo (`infoTipSettled`, `readInfoTipLayout`, `focusControl`):
   - Focuses and clicks the first `.op-infotip-trigger` (matching real pointer/keyboard focus order).
   - Verifies `.op-infotip-pop` opens (`aria-expanded="true"`, visible), carries the matching `data-optical-theme`, stays within the viewport with no horizontal overflow, and closes cleanly on `Escape`.
5. Updated the header doc comment to list the TopBar Terminal tab and InfoTip checks.

## Verification

### 1. Baseline run (before edits)

Command:
```powershell
node scripts/verify_studio_visual_qa.mjs --url "http://localhost:1420" --out-dir "$env:TEMP\nirmal-w8-fix6-vqa-base"
```

Exit code: `1` (26s)

Output:
```text
Driver: cdp (Edg/159.0.4402.78) at http://localhost:1420
FAIL 1480x940 reference-obsidian -> drawers-and-modals
FAIL 1480x940 prism-caustics -> drawers-and-modals
FAIL 1480x940 anamorphic-bokeh -> drawers-and-modals
FAIL 1480x940 pixel-dissolve-lattice -> drawers-and-modals
FAIL 1480x940 frosted-silica -> drawers-and-modals
FAIL 1280x760 reference-obsidian -> drawers-and-modals
FAIL 1280x760 prism-caustics -> drawers-and-modals
FAIL 1280x760 anamorphic-bokeh -> drawers-and-modals
FAIL 1280x760 pixel-dissolve-lattice -> drawers-and-modals
FAIL 1280x760 frosted-silica -> drawers-and-modals
FAIL 960x640 reference-obsidian -> drawers-and-modals
FAIL 960x640 prism-caustics -> drawers-and-modals
FAIL 960x640 anamorphic-bokeh -> drawers-and-modals
FAIL 960x640 pixel-dissolve-lattice -> drawers-and-modals
FAIL 960x640 frosted-silica -> drawers-and-modals
PASS splash 520x320
Report: C:\Users\rishr\AppData\Local\Temp\nirmal-w8-fix6-vqa-base\visual-qa-report.json
Result: FAILED (0/15 studio combos, splash passed, 15/148 checks failed, 16 PNGs)
```

### 2. Interim run (unfocused `.click()` on `.op-infotip-trigger`)

Exit code: `1` (1m34s) — **15/15 `drawers-and-modals` (including `topbarTerminal`) PASSED**; all 15 `infotip-popover` checks failed only on `escClosed=false`:
```text
1480x940 reference-obsidian
  drawers-and-modals PASS modelHub[open:found=true,hit=true;close:found=true,hit=true]:ok queue:ok problems:ok topbarTerminal[open:found=true,hit=true,opened=true;top=91,topbarBottom=91,belowTopbar=true,noOverflow=true;escClosed=true]:ok dockHiddenAfterClose=true scrollWidth=1480 innerWidth=1480
  infotip-popover FAIL open:found=true,hit=true,opened=true theme=reference-obsidian rect=1106,198 304x332 inViewport=true overflowOk=true escClosed=false
Result: FAILED (0/15 studio combos, splash passed, 15/163 checks failed, 16 PNGs)
```

### 3. Final run (with `focusControl('.op-infotip-trigger')` before click)

Command:
```powershell
Remove-Item -Recurse -Force "$env:TEMP\nirmal-w8-fix6-vqa" -ErrorAction SilentlyContinue; node scripts/verify_studio_visual_qa.mjs --url "http://localhost:1420" --out-dir "$env:TEMP\nirmal-w8-fix6-vqa"
```

Exit code: `0` (34s)

Output:
```text
Driver: cdp (Edg/159.0.4402.78) at http://localhost:1420
PASS 1480x940 reference-obsidian
PASS 1480x940 prism-caustics
PASS 1480x940 anamorphic-bokeh
PASS 1480x940 pixel-dissolve-lattice
PASS 1480x940 frosted-silica
PASS 1280x760 reference-obsidian
PASS 1280x760 prism-caustics
PASS 1280x760 anamorphic-bokeh
PASS 1280x760 pixel-dissolve-lattice
PASS 1280x760 frosted-silica
PASS 960x640 reference-obsidian
PASS 960x640 prism-caustics
PASS 960x640 anamorphic-bokeh
PASS 960x640 pixel-dissolve-lattice
PASS 960x640 frosted-silica
PASS splash 520x320
Report: C:\Users\rishr\AppData\Local\Temp\nirmal-w8-fix6-vqa\visual-qa-report.json
Result: PASSED (15/15 studio combos, splash passed, 0/163 checks failed, 16 PNGs)
```

Sample report details (`schemaVersion: 2`, `driver: cdp Edg/159.0.4402.78`, `durationMs: 33249`, `matrix.bottomDrawers: [ 'Queue', 'Problems' ]`):
```text
1480x940 reference-obsidian
  drawers-and-modals PASS modelHub[open:found=true,hit=true;close:found=true,hit=true]:ok queue:ok problems:ok topbarTerminal[open:found=true,hit=true,opened=true;top=91,topbarBottom=91,belowTopbar=true,noOverflow=true;escClosed=true]:ok dockHiddenAfterClose=true scrollWidth=1480 innerWidth=1480
  infotip-popover PASS open:found=true,hit=true,opened=true theme=reference-obsidian rect=1106,198 304x332 inViewport=true overflowOk=true escClosed=true
1480x940 frosted-silica
  drawers-and-modals PASS modelHub[open:found=true,hit=true;close:found=true,hit=true]:ok queue:ok problems:ok topbarTerminal[open:found=true,hit=true,opened=true;top=91,topbarBottom=91,belowTopbar=true,noOverflow=true;escClosed=true]:ok dockHiddenAfterClose=true scrollWidth=1480 innerWidth=1480
  infotip-popover PASS open:found=true,hit=true,opened=true theme=frosted-silica rect=1106,198 304x332 inViewport=true overflowOk=true escClosed=true
1280x760 reference-obsidian
  drawers-and-modals PASS modelHub[open:found=true,hit=true;close:found=true,hit=true]:ok queue:ok problems:ok topbarTerminal[open:found=true,hit=true,opened=true;top=91,topbarBottom=91,belowTopbar=true,noOverflow=true;escClosed=true]:ok dockHiddenAfterClose=true scrollWidth=1280 innerWidth=1280
  infotip-popover PASS open:found=true,hit=true,opened=true theme=reference-obsidian rect=906,198 304x332 inViewport=true overflowOk=true escClosed=true
960x640 reference-obsidian
  drawers-and-modals PASS modelHub[open:found=true,hit=true;close:found=true,hit=true]:ok queue:ok problems:ok topbarTerminal[open:found=true,hit=true,opened=true;top=91,topbarBottom=91,belowTopbar=true,noOverflow=true;escClosed=true]:ok dockHiddenAfterClose=true scrollWidth=960 innerWidth=960
  infotip-popover PASS open:found=true,hit=true,opened=true theme=reference-obsidian rect=604,198 304x332 inViewport=true overflowOk=true escClosed=true
960x640 frosted-silica
  drawers-and-modals PASS modelHub[open:found=true,hit=true;close:found=true,hit=true]:ok queue:ok problems:ok topbarTerminal[open:found=true,hit=true,opened=true;top=91,topbarBottom=91,belowTopbar=true,noOverflow=true;escClosed=true]:ok dockHiddenAfterClose=true scrollWidth=960 innerWidth=960
  infotip-popover PASS open:found=true,hit=true,opened=true theme=frosted-silica rect=604,198 304x332 inViewport=true overflowOk=true escClosed=true
```

## Follow-up finding (outside file scope — not modified)

- **`nirmal-studio/src/components/InfoTip.tsx:57,179`:** If an `InfoTip` is pinned without focus on its trigger button (e.g., via programmatic `.click()`, or if focus moved elsewhere while pinned) and the user presses `Escape`, `dismiss(true)` calls `setPinned(false)`, `setEngaged(false)`, and then synchronously calls `triggerRef.current?.focus()`. That triggers `onFocus={() => setEngaged(true)}`, immediately re-opening the popover. Fixing it (e.g., suppressing `onFocus` during Escape-triggered focus restoration) is out of scope for this task because `InfoTip.tsx` is outside the exclusive file list. In the QA script, focusing the trigger before clicking matches real pointer/keyboard focus order and exercises Escape closing cleanly while the trigger is focused.

## Cleanup

- Removed `%TEMP%\nirmal-w8-fix6-vqa-base` and `%TEMP%\nirmal-w8-fix6-vqa` (`Test-Path "$env:TEMP\nirmal-w8-fix6-vqa"` -> `False`).
- Only `scripts/verify_studio_visual_qa.mjs` and `docs/handoffs/s8-visual-qa-runner.md` were touched.
