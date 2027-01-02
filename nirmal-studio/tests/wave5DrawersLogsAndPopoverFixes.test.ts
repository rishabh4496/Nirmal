/**
 * Wave 5 drawer, log, Lite mode and Model popover fixes: W5-DRW-01..07.
 * Pure helpers run against their real modules (the Lite helper and Explorer opener need no DOM once globals
 * are stubbed). Hook effects, focus handling and popover notices need a DOM this suite does not have, so they
 * are checked against their source, the same way the wave 3 and wave 4 suites guard component wiring.
 */
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { describe, it } from 'node:test'

import { openValidatedOutputInExplorer } from '../src/lib/desktopFileOpener.ts'
import { applyLiteModeAttributes, scenePrefsActions } from '../src/scene/scenePrefsStore.ts'

const STUDIO_ROOT = fileURLToPath(new URL('..', import.meta.url))
const readSource = (relative: string) => readFileSync(join(STUDIO_ROOT, relative), 'utf8')
/** Physical lines, not counting the empty string after a trailing newline. */
const lineCount = (relative: string) => {
  const text = readSource(relative)
  return text.split(/\r?\n/).length - (text.endsWith('\n') ? 1 : 0)
}

/** Minimal attribute store that matches the DOM methods the Lite helper calls. */
function createFakeRoot() {
  const attributes = new Map<string, string>()
  return {
    attributes,
    setAttribute(name: string, value: string) { attributes.set(name, String(value)) },
    getAttribute(name: string) { return attributes.get(name) ?? null },
    hasAttribute(name: string) { return attributes.has(name) },
    removeAttribute(name: string) { attributes.delete(name) },
    toggleAttribute(name: string, force?: boolean) {
      const on = force ?? !attributes.has(name)
      if (on) attributes.set(name, '')
      else attributes.delete(name)
      return on
    },
  }
}

/** Runs `fn` with a fake `document` and `window.localStorage`, then restores the globals. */
function withFakeDom<T>(storedPreferences: unknown, fn: (root: ReturnType<typeof createFakeRoot>) => T): T {
  const g = globalThis as Record<string, unknown>
  const previous = { document: g.document, window: g.window }
  const root = createFakeRoot()
  const storage = new Map<string, string>()
  if (storedPreferences !== undefined) storage.set('nirmal.studio-preferences.v1', JSON.stringify(storedPreferences))
  g.document = { documentElement: root }
  g.window = {
    localStorage: {
      getItem: (key: string) => storage.get(key) ?? null,
      setItem: (key: string, value: string) => { storage.set(key, value) },
    },
  }
  try {
    return fn(root)
  } finally {
    g.document = previous.document
    g.window = previous.window
  }
}

describe('W5-DRW-02: desktop Explorer opener surfaces raw string rejections from Tauri', () => {
  const PATH = 'C:\\out\\result.mp4'

  it('uses the exact trimmed string a Result<String, String> command rejects with', async () => {
    const result = await openValidatedOutputInExplorer(PATH, async () => {
      throw '  Output folder is outside the allowed roots.  '
    })
    assert.deepEqual(result, { ok: false, message: 'Output folder is outside the allowed roots.' })
  })

  it('keeps Error messages and falls back to the generic message for blank or non-string rejections', async () => {
    const fromError = await openValidatedOutputInExplorer(PATH, async () => { throw new Error('Explorer launch failed.') })
    assert.deepEqual(fromError, { ok: false, message: 'Explorer launch failed.' })

    const blank = await openValidatedOutputInExplorer(PATH, async () => { throw '   ' })
    assert.deepEqual(blank, { ok: false, message: 'Could not open the output in Explorer.' })

    const unknown = await openValidatedOutputInExplorer(PATH, async () => { throw { code: 42 } })
    assert.deepEqual(unknown, { ok: false, message: 'Could not open the output in Explorer.' })
  })
})

describe('W5-DRW-03: one writer for Lite mode DOM state', () => {
  it('sets data-calm and data-nirmal-lite from the scene toggle using the selector values used by the CSS', () => {
    withFakeDom(undefined, (root) => {
      applyLiteModeAttributes(true)
      assert.equal(root.hasAttribute('data-calm'), true)
      assert.equal(root.getAttribute('data-nirmal-lite'), 'on')

      applyLiteModeAttributes(false)
      assert.equal(root.hasAttribute('data-calm'), false)
      assert.equal(root.getAttribute('data-nirmal-lite'), 'off')
    })
  })

  it('keeps data-nirmal-lite on when the saved Preferences Lite setting is on, so the scene toggle cannot clobber it', () => {
    withFakeDom({ liteMode: true }, (root) => {
      applyLiteModeAttributes(false)
      assert.equal(root.hasAttribute('data-calm'), false)
      assert.equal(root.getAttribute('data-nirmal-lite'), 'on')
    })
  })

  it('setLiteMode writes both attributes through the same helper', () => {
    withFakeDom(undefined, (root) => {
      scenePrefsActions.setLiteMode(true)
      assert.equal(root.hasAttribute('data-calm'), true)
      assert.equal(root.getAttribute('data-nirmal-lite'), 'on')
      scenePrefsActions.setLiteMode(false)
      assert.equal(root.hasAttribute('data-calm'), false)
      assert.equal(root.getAttribute('data-nirmal-lite'), 'off')
    })
  })

  it('is a no-op without a document (SSR and Node test contexts)', () => {
    assert.equal(typeof (globalThis as { document?: unknown }).document, 'undefined')
    assert.doesNotThrow(() => applyLiteModeAttributes(true))
  })

  it('Studio.tsx routes its startup effect through the shared helper instead of writing data-calm itself', () => {
    const studio = readSource('src/layout/Studio.tsx')
    assert.match(studio, /import \{[^}]*applyLiteModeAttributes[^}]*\} from '\.\.\/scene\/scenePrefsStore'/)
    assert.match(studio, /applyLiteModeAttributes\(liteMode\)/)
    assert.doesNotMatch(studio, /toggleAttribute\('data-calm'/)
    assert.ok(lineCount('src/layout/Studio.tsx') < 350, 'Studio.tsx must stay under 350 LOC')
  })

  it('the attribute values match the selectors in upscale.css, MediaDropzone.css and tokens.css', () => {
    assert.match(readSource('src/components/upscale/upscale.css'), /html\[data-nirmal-lite=['"]on['"]\]/)
    assert.match(readSource('src/components/MediaDropzone.css'), /html\[data-nirmal-lite="on"\]/)
    assert.match(readSource('src/styles/tokens.css'), /html\[data-nirmal-lite='on'\]/)
  })
})

describe('W5-DRW-01 / W5-DRW-05 / W5-DRW-07: live terminal log client', () => {
  const source = readSource('src/lib/logClient.ts')
  const hookStart = source.indexOf('export function useLiveTerminalLogs(')
  const hook = source.slice(hookStart)

  it('W5-DRW-01: a new backend connection drops stale backend entries but keeps Tauri entries', () => {
    const streamB = hook.slice(hook.indexOf('// Stream B'))
    const connectionGuard = streamB.indexOf('if (!connection) {')
    const drop = streamB.indexOf("setEntries((cur) => (cur.some((entry) => entry.origin === 'backend')")
    assert.ok(connectionGuard > 0 && drop > connectionGuard, 'stale backend entries are dropped after the connection guard')
    assert.match(streamB, /cur\.filter\(\(entry\) => entry\.origin !== 'backend'\)/)
    assert.doesNotMatch(streamB.slice(drop, drop + 400), /origin !== 'tauri'/)
    assert.match(source, /`backend:\$\{seq\}`/, 'backend ids are still keyed by seq, which is why the reset is needed')
  })

  it('W5-DRW-01: in-flight backend batches from a cancelled connection are not appended', () => {
    assert.match(hook, /if \(cancelled \|\| !isRecord\(payload\)/)
    assert.match(hook, /if \(done \|\| cancelled\) break/)
  })

  it('W5-DRW-05: clearAllLogs clears local entries only after the backend round trip, even when it throws', () => {
    const start = hook.indexOf('const clearAllLogs = useCallback(')
    const body = hook.slice(start, hook.indexOf('}, [connection])', start))
    const roundTrip = body.indexOf('await Promise.all([')
    const finallyAt = body.indexOf('} finally {')
    const clearAt = body.indexOf('setEntries([])')
    assert.ok(roundTrip > 0, 'awaits both backend clears')
    assert.ok(finallyAt > roundTrip, 'clearing sits in finally after the await')
    assert.ok(clearAt > finallyAt, 'setEntries([]) runs in finally, after the round trip')
    assert.doesNotMatch(body.slice(0, roundTrip), /setEntries\(\[\]\)/)
    assert.match(body, /pendingTauriRef\.current = \[\]/)
  })

  it('W5-DRW-07: live Tauri lines are queued and flushed as one batch per 50 ms window', () => {
    assert.match(source, /const TAURI_LIVE_FLUSH_MS = 50/)
    assert.match(hook, /window\.setTimeout\(flushPendingTauri, TAURI_LIVE_FLUSH_MS\)/)
    assert.match(hook, /pendingTauriRef\.current\.push\(\.\.\.incoming\)/)
    assert.match(hook, /queueTauriEntries\(normalizeTauri\(\[event\.payload\]\)\)/)
    assert.match(hook, /const batch = pendingTauriRef\.current\s*\n\s*if \(batch\.length === 0\) return\s*\n\s*pendingTauriRef\.current = \[\]\s*\n\s*appendEntries\(batch\)/)
  })

  it('W5-DRW-07: unmount cancels the pending flush timer and drops the queue', () => {
    assert.match(hook, /useEffect\(\(\) => \(\) => \{\s*\n\s*if \(tauriFlushTimerRef\.current !== null\) window\.clearTimeout\(tauriFlushTimerRef\.current\)/)
  })

  it('W5-DRW-07: tail hydration and the catch-path flush stay immediate (not batched), so ordering is unchanged', () => {
    assert.match(hook, /processTauriBatch\(combined\)/)
    assert.match(hook, /if \(held\.length > 0\) processTauriBatch\(held\)/)
  })
})

describe('W5-DRW-04 / W5-DRW-06: TopBarModelPopover notices and focus', () => {
  const source = readSource('src/components/TopBarModelPopover.tsx')

  it('W5-DRW-04: terminal download notices branch by state', () => {
    assert.match(source, /if \(name === 'failed'\) return reason \? `Model download failed: \$\{reason\}` : 'A model download failed\.'/)
    assert.match(source, /return name === 'cancelled' \? 'Model download cancelled\.' : 'A model download finished\.'/)
    assert.match(source, /setStatusMessage\(downloadTerminalNotice\(terminal\.name, terminal\.reason\)\)/)
    assert.match(source, /const reason = typeof state === 'object' && typeof state\.reason === 'string' \? state\.reason\.trim\(\) \|\| null : null/)
  })

  it('W5-DRW-06: the trigger button holds a ref that focus returns to', () => {
    assert.match(source, /const triggerRef = useRef<HTMLButtonElement>\(null\)/)
    assert.match(source, /<button type="button" ref=\{triggerRef\}/)
  })

  it('W5-DRW-06: Escape and the Close button restore focus only when focus was inside the popover', () => {
    assert.match(source, /const closePanel = useCallback\(\(\) => \{ setOpen\(false\); if \(wrapperRef\.current\?\.contains\(document\.activeElement\)\) triggerRef\.current\?\.focus\(\) \}, \[\]\)/)
    assert.match(source, /if \(event\.key === 'Escape'\) closePanel\(\)/)
    assert.match(source, /aria-label="Close Model Hub status" onClick=\{closePanel\}/)
  })

  it('W5-DRW-06: an outside pointerdown closes the popover without moving focus', () => {
    const pointer = source.slice(source.indexOf('const onPointerDown'), source.indexOf('const onKeyDown'))
    assert.match(pointer, /setOpen\(false\)/)
    assert.doesNotMatch(pointer, /focus\(|closePanel/)
  })

  it('stays under 350 LOC', () => {
    assert.ok(lineCount('src/components/TopBarModelPopover.tsx') < 350, 'TopBarModelPopover.tsx must stay under 350 LOC')
  })
})
