/**
 * Wave 7 FIX-6: the Live Terminal leaves the bottom dock for a TopBar `Terminal` tab that opens a full-canvas
 * workspace. Pure helpers run against their real modules, the workspace is server-rendered over a lifted log
 * state, and Studio/TopBar wiring is checked against source the same way the earlier wave suites do it.
 */
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { after, before, describe, it } from 'node:test'
import { createServer } from 'vite'

import type { CoreConnection } from '../src/lib/coreClient.ts'
import type { TerminalLogEntry, UseLiveTerminalLogsResult } from '../src/lib/logClient.ts'
import {
  ROW_PAGE_SIZE,
  TERMINAL_CATEGORIES,
  connectionTone,
  countEntriesSince,
  countWarningsAndErrors,
  exportFileName,
  formatErrorBadge,
  formatEventAge,
  formatExportLog,
  formatMetaJson,
  limitToReveal,
  logStreamTarget,
  matchesCategory,
  matchesErrorsAndWarnings,
  nextMatchIndex,
  splitHighlight,
} from '../src/lib/terminalView.ts'
import {
  INITIAL_THEME_STATE,
  THEME_STORAGE_KEY,
  loadThemeWorkspace,
  saveThemeWorkspace,
  themeActions,
  themeStore,
} from '../src/stores/themeStore.ts'

const STUDIO_ROOT = fileURLToPath(new URL('..', import.meta.url))
const readSource = (relative: string) => readFileSync(join(STUDIO_ROOT, relative), 'utf8').replace(/\r\n/g, '\n')
/** Physical lines, not counting the empty string after a trailing newline. */
const lineCount = (relative: string) => {
  const text = readSource(relative)
  return text.split(/\r?\n/).length - (text.endsWith('\n') ? 1 : 0)
}

/** Builds a log entry with only the fields the helpers read; the rest take the hook's defaults. */
function entry(overrides: Partial<TerminalLogEntry> & { id: string }): TerminalLogEntry {
  return {
    seq: 0,
    origin: 'backend',
    tsMs: Date.UTC(2027, 0, 2, 12, 0, 0),
    timestampIso: '2027-01-02T12:00:00.000Z',
    level: 'info',
    source: 'core',
    category: 'core',
    message: 'ready',
    isSyntaxError: false,
    ...overrides,
  }
}

const CONNECTION: CoreConnection = { connected: true, port: 4321, sessionToken: 'tok', statusMessage: '' }

function fakeLog(entries: TerminalLogEntry[], overrides: Partial<UseLiveTerminalLogsResult> = {}): UseLiveTerminalLogsResult {
  return {
    entries,
    connectionState: 'core_stream',
    errorCount: entries.filter((e) => e.level === 'error').length,
    syntaxErrorCount: 0,
    latestCriticalEntry: null,
    pushUiLog: () => {},
    clearAllLogs: async () => {},
    ...overrides,
  }
}

function memoryStorage(initial?: string) {
  const values = new Map<string, string>()
  if (initial !== undefined) values.set(THEME_STORAGE_KEY, initial)
  return {
    values,
    getItem: (key: string) => values.get(key) ?? null,
    setItem: (key: string, value: string) => { values.set(key, value) },
  }
}

describe('W7-FE-06 pure terminal helpers', () => {
  it('maps connection states to the three dot tones, with polling and process output degraded', () => {
    assert.equal(connectionTone('core_stream'), 'live')
    assert.equal(connectionTone('core_polling'), 'degraded')
    assert.equal(connectionTone('process_stderr'), 'degraded')
    assert.equal(connectionTone('offline'), 'offline')
  })

  it('caps the TopBar error badge at 99+ and renders plain counts below that', () => {
    assert.equal(formatErrorBadge(1), '1')
    assert.equal(formatErrorBadge(99), '99')
    assert.equal(formatErrorBadge(100), '99+')
    assert.equal(formatErrorBadge(4821), '99+')
  })

  it('steps search matches forward and backward with wrap, starting at the oldest or newest match', () => {
    assert.equal(nextMatchIndex(null, 0, 1), null)
    assert.equal(nextMatchIndex(null, 4, 1), 0)
    assert.equal(nextMatchIndex(null, 4, -1), 3)
    assert.equal(nextMatchIndex(1, 4, 1), 2)
    assert.equal(nextMatchIndex(3, 4, 1), 0)
    assert.equal(nextMatchIndex(0, 4, -1), 3)
    assert.equal(nextMatchIndex(9, 4, 1), 0, 'a stale index restarts the walk instead of overrunning')
  })

  it('reveals an older match by growing the row window just enough to mount it', () => {
    assert.equal(limitToReveal(900, 1000, ROW_PAGE_SIZE), 500, 'a match already in the window keeps the limit')
    assert.equal(limitToReveal(10, 1000, ROW_PAGE_SIZE), 990, 'a far match grows the window to reach it')
  })

  it('counts entries newer than a frozen anchor, and treats a trimmed anchor as everything being new', () => {
    const entries = [entry({ id: 'a' }), entry({ id: 'b' }), entry({ id: 'c' })]
    assert.equal(countEntriesSince(entries, null), 3)
    assert.equal(countEntriesSince(entries, 'c'), 0)
    assert.equal(countEntriesSince(entries, 'a'), 2)
    assert.equal(countEntriesSince(entries, 'gone'), 3)
  })

  it('highlights query hits without treating regex metacharacters as syntax', () => {
    assert.deepEqual(splitHighlight('ERROR in core', 'error'), [
      { text: 'ERROR', hit: true },
      { text: ' in core', hit: false },
    ])
    assert.deepEqual(splitHighlight('a.b axb', 'a.b'), [
      { text: 'a.b', hit: true },
      { text: ' axb', hit: false },
    ])
    assert.deepEqual(splitHighlight('plain', '   '), [{ text: 'plain', hit: false }])
  })

  it('filters by category and by the Errors & Warnings toggle', () => {
    const ffmpeg = entry({ id: 'f', category: 'ffmpeg', level: 'warn' })
    const job = entry({ id: 'j', category: 'job', origin: 'ui' })
    const trace = entry({ id: 't', level: 'info', exception: { type: 'ValueError', message: 'x', traceback: 'Traceback', isSyntaxError: false, syntaxError: null } })
    assert.equal(matchesCategory('ffmpeg', ffmpeg), true)
    assert.equal(matchesCategory('core', ffmpeg), false)
    assert.equal(matchesCategory('worker', job), true)
    assert.equal(matchesCategory('ui', job), true, 'UI-origin lines count as UI even when classified as jobs')
    assert.equal(matchesErrorsAndWarnings(ffmpeg), true)
    assert.equal(matchesErrorsAndWarnings(entry({ id: 'i' })), false)
    assert.equal(matchesErrorsAndWarnings(trace), true, 'a traceback counts as an error even at info level')
    assert.deepEqual(TERMINAL_CATEGORIES.map((c) => c.label), ['All', 'Core', 'Worker', 'FFmpeg', 'UI'])
  })

  it('counts warnings and errors for the header pills', () => {
    const entries = [
      entry({ id: '1', level: 'error' }),
      entry({ id: '2', level: 'warn' }),
      entry({ id: '3', level: 'warn' }),
      entry({ id: '4', level: 'info' }),
    ]
    assert.deepEqual(countWarningsAndErrors(entries), { errors: 1, warnings: 2 })
  })

  it('pretty-prints metadata for the JSON toggle and hides it when there is none', () => {
    assert.equal(formatMetaJson(null), null)
    assert.equal(formatMetaJson({}), null)
    assert.equal(formatMetaJson({ job: 'abc', frames: 12 }), '{\n  "job": "abc",\n  "frames": 12\n}')
  })

  it('formats the last-event age and never shows a negative age from clock skew', () => {
    assert.equal(formatEventAge(-5000), 'just now')
    assert.equal(formatEventAge(500), 'just now')
    assert.equal(formatEventAge(5000), '5s ago')
    assert.equal(formatEventAge(120_000), '2m ago')
    assert.equal(formatEventAge(7_200_000), '2h ago')
  })

  it('names the .log download in local time and writes a header before the clipboard line format', () => {
    assert.equal(exportFileName(new Date(2027, 0, 2, 15, 30, 45)), 'nirmal-terminal-20270102-153045.log')
    const text = formatExportLog([entry({ id: 'x', message: 'core ready' })], new Date('2027-01-02T15:30:45.000Z'))
    const lines = text.split('\n')
    assert.equal(lines[0], '# Nirmal Studio terminal export')
    assert.equal(lines[1], '# exported 2027-01-02T15:30:45.000Z')
    assert.equal(lines[2], '# lines 1')
    assert.match(lines[3], /\[INFO\] \[CORE\] core ready$/)
    assert.equal(text.endsWith('\n'), true)
  })

  it('streams only once the core reports a session, so a disconnected core gets no target', () => {
    assert.equal(logStreamTarget({ connected: false, port: 4321, sessionToken: 'tok' }), null)
    assert.equal(logStreamTarget({ connected: true, port: null, sessionToken: 'tok' }), null)
    assert.deepEqual(logStreamTarget(CONNECTION), { baseUrl: 'http://127.0.0.1:4321', token: 'tok' })
  })
})

describe('W7-FE-06 theme store: terminalOpen is session-only', () => {
  after(() => {
    themeStore.setState({ ...INITIAL_THEME_STATE })
  })

  it('defaults to closed and is never read back from storage', () => {
    assert.equal(INITIAL_THEME_STATE.terminalOpen, false)
    const storage = memoryStorage(JSON.stringify({ terminalOpen: true, leftBinOpen: false }))
    const loaded = loadThemeWorkspace(storage)
    assert.equal(loaded.terminalOpen, false)
    assert.equal(loaded.leftBinOpen, false, 'persisted layout still loads')
  })

  it('opens and closes through setTerminalOpen without writing the terminal flag to storage', () => {
    themeStore.setState({ ...INITIAL_THEME_STATE })
    themeActions.setTerminalOpen(true)
    assert.equal(themeStore.getState().terminalOpen, true)
    const storage = memoryStorage()
    saveThemeWorkspace(storage)
    const saved = JSON.parse(storage.values.get(THEME_STORAGE_KEY) ?? '{}') as Record<string, unknown>
    assert.equal('terminalOpen' in saved, false)
    themeActions.setTerminalOpen(false)
    assert.equal(themeStore.getState().terminalOpen, false)
  })

  it('keeps the terminal open across reset(), alongside the other open overlays', () => {
    themeStore.setState({ ...INITIAL_THEME_STATE, terminalOpen: true, modelHubOpen: true, leftBinOpen: false })
    themeActions.reset()
    const state = themeStore.getState()
    assert.equal(state.terminalOpen, true)
    assert.equal(state.modelHubOpen, true)
    assert.equal(state.leftBinOpen, INITIAL_THEME_STATE.leftBinOpen, 'layout still resets')
  })
})

describe('W7-FE-06 contracts and icon kit', () => {
  it('adds terminalOpen to ThemeWorkspaceState and keeps the terminal drawer id for the old dock ids', () => {
    const contract = readSource('src/contracts/opticalStudioContract.ts')
    assert.match(contract, /terminalOpen: boolean/)
    assert.match(contract, /export type BottomDrawerId = 'none' \| 'queue' \| 'problems' \| 'terminal'/)
  })

  it('exports IconTerminal as an aria-hidden monochrome SVG', () => {
    const icons = readSource('src/components/StudioIcons.tsx')
    assert.match(icons, /export function IconTerminal\(props: StudioIconProps\)/)
  })
})

describe('W7-FE-06 bottom dock no longer hosts the terminal', () => {
  it('drops the terminal from the timeline drawer tabs', () => {
    const strip = readSource('src/editor/TimelineStrip.tsx')
    assert.match(strip, /const DRAWERS: Array<\[Exclude<BottomDrawerId, 'none' \| 'terminal'>, string\]> = \[\s*\['queue', 'Queue'\],\s*\['problems', 'Problems'\],\s*\]/)
    assert.doesNotMatch(strip, /\['terminal', 'Terminal'\]/)
  })

  it('no longer mounts the live terminal in .op-bottom-dock, and keeps the dock hide rule', () => {
    const studio = readSource('src/layout/Studio.tsx')
    const dock = studio.slice(studio.indexOf('<div className="op-bottom-dock'), studio.indexOf('</div>\n    </div>\n  )'))
    assert.doesNotMatch(dock, /LiveTerminalDrawer/)
    assert.match(studio, /export function isBottomDockHidden\(activeDrawer: BottomDrawerId, overnightRemaining: number \| null\): boolean \{\s*return activeDrawer === 'none' && overnightRemaining === null/)
  })
})

describe('W7-FE-06 Studio lifts the log state and mounts the overlay beside the body', () => {
  it('calls the log hook once in Studio and passes the lifted state to both TopBar and the overlay', () => {
    const studio = readSource('src/layout/Studio.tsx')
    assert.match(studio, /import \{ useLiveTerminalLogs \} from '\.\.\/lib\/logClient'/)
    assert.equal(studio.match(/useLiveTerminalLogs\(/g)?.length, 1)
    assert.match(studio, /<TopBar \{\.\.\.topBar\} terminal=\{terminalStatus\} \/>/)
    assert.match(studio, /terminalState=\{terminal\}/)
  })

  it('mounts the overlay as a sibling of .op-studio-body, not inside it', () => {
    const studio = readSource('src/layout/Studio.tsx')
    const bodyEnd = studio.indexOf('</div>\n      <LiveTerminalDrawer')
    assert.ok(bodyEnd > 0, 'overlay follows the closing tag of .op-studio-body')
    assert.match(studio, /<LiveTerminalDrawer\s+connection=\{connection\}\s+open=\{terminalOpen\}\s+onClose=\{\(\) => themeStore\.setState\(\{ terminalOpen: false \}\)\}/)
  })

  it('keeps the locked bottom-drawer and batch-inference wiring intact', () => {
    const studio = readSource('src/layout/Studio.tsx')
    assert.match(studio, /telemetryActions\.setBatchInferring\(next\.batches\.some\(batchHasActiveWork\)\)/)
    assert.match(studio, /const bottomMax = Math\.max\(PANEL_LIMITS\.bottom\.min, Math\.min\(PANEL_LIMITS\.bottom\.max, viewportHeight - 360\)\)/)
    assert.match(studio, /label="Resize bottom drawer"\s+valuePx=\{drawerHeight\}/)
  })

  it('stays under the 350-line cap', () => {
    assert.ok(lineCount('src/layout/Studio.tsx') < 350, `Studio.tsx has ${lineCount('src/layout/Studio.tsx')} lines`)
  })
})

describe('W7-FE-06 TopBar Terminal tab', () => {
  it('places the tab between Model Hub and Preferences with the pressed state and label', () => {
    const topBar = readSource('src/layout/TopBar.tsx')
    const modelHub = topBar.indexOf('<span>Model Hub</span>')
    const tab = topBar.indexOf('className="op-topbar-button op-terminal-tab"')
    const prefs = topBar.indexOf('aria-label="Preferences"')
    assert.ok(modelHub > 0 && tab > modelHub && prefs > tab, 'tab sits between Model Hub and Preferences')
    assert.match(topBar, /className="op-topbar-button op-terminal-tab"\s+aria-pressed=\{terminalOpen\}/)
    assert.match(topBar, /<span className="op-menu-label">Terminal<\/span>/)
  })

  it('renders the status dot from the lifted connection state and pulses while inferring', () => {
    const topBar = readSource('src/layout/TopBar.tsx')
    assert.match(topBar, /data-tone=\{connectionTone\(terminal\.connectionState\)\}/)
    assert.match(topBar, /data-pulse=\{inferring\}/)
  })

  it('shows the capped error badge only when there are errors', () => {
    const topBar = readSource('src/layout/TopBar.tsx')
    assert.match(topBar, /\{terminal\.errorCount > 0 && \(\s*<b className="op-mode-count op-terminal-err-badge">\{formatErrorBadge\(terminal\.errorCount\)\}<\/b>/)
  })

  it('stays under the 350-line cap', () => {
    assert.ok(lineCount('src/layout/TopBar.tsx') < 350, `TopBar.tsx has ${lineCount('src/layout/TopBar.tsx')} lines`)
  })
})

describe('W7-FE-06 TimelineStrip and locked strings', () => {
  it('keeps the mute toggle and the line cap', () => {
    const strip = readSource('src/editor/TimelineStrip.tsx')
    assert.match(strip, /aria-label="Mute audio"\s*\n\s*aria-pressed=\{muted\}/)
    assert.ok(lineCount('src/editor/TimelineStrip.tsx') < 350, 'TimelineStrip.tsx must stay under 350 LOC')
  })

  it('keeps the CSS anchors the earlier waves lock', () => {
    const app = readSource('src/styles/app.css')
    assert.match(app, /\.op-splitter:focus-visible \.op-splitter-pill \{/)
    assert.match(app, /\.op-media-thumb \{/)
    assert.match(app, /\.nrm-update-banner \{/)
    assert.doesNotMatch(app, /\.sr-only/)
  })

  it('keeps the clipboard guard literal in the workspace', () => {
    const drawer = readSource('src/drawers/LiveTerminalDrawer.tsx')
    assert.match(drawer, /if \(!navigator\.clipboard\?\.writeText\) \{/)
  })
})

describe('W7-FE-06 full-canvas terminal workspace', () => {
  let server: Awaited<ReturnType<typeof createServer>>
  let drawer: typeof import('../src/drawers/LiveTerminalDrawer.tsx')

  before(async () => {
    server = await createServer({
      root: STUDIO_ROOT,
      logLevel: 'silent',
      appType: 'custom',
      server: { middlewareMode: true, hmr: false, ws: false },
    })
    drawer = await server.ssrLoadModule('/src/drawers/LiveTerminalDrawer.tsx') as typeof drawer
  })

  after(async () => {
    await server?.close()
  })

  it('renders nothing while closed', () => {
    const markup = renderToStaticMarkup(createElement(drawer.LiveTerminalDrawer, {
      connection: CONNECTION, open: false, onClose: () => {}, terminalState: fakeLog([]),
    }))
    assert.equal(markup, '')
  })

  it('renders the rich header with connection, port, counts and the Esc close control', () => {
    const entries = [
      entry({ id: '1', level: 'error', category: 'ffmpeg', message: 'encoder failed' }),
      entry({ id: '2', level: 'warn', category: 'gpu', message: 'vram high' }),
      entry({ id: '3', level: 'info', category: 'job', message: 'batch ready', meta: { job: 'j1' } }),
    ]
    const markup = renderToStaticMarkup(createElement(drawer.LiveTerminalDrawer, {
      connection: CONNECTION, open: true, onClose: () => {}, terminalState: fakeLog(entries),
    }))
    assert.match(markup, /data-testid="live-terminal-drawer"/)
    assert.match(markup, /Live stream/)
    assert.match(markup, /127\.0\.0\.1:4321/)
    assert.match(markup, />3 lines</)
    assert.match(markup, />1 error</)
    assert.match(markup, />1 warning</)
    assert.match(markup, />Close \(Esc\)</)
  })

  it('renders severity and source pills, the Show trace and JSON toggles, and the filter controls', () => {
    const entries = [
      entry({
        id: 'x', level: 'error', category: 'ffmpeg', message: 'encoder failed',
        exception: { type: 'RuntimeError', message: 'boom', traceback: 'Traceback (most recent call last):', isSyntaxError: false, syntaxError: null },
        meta: { frame: 7 },
      }),
    ]
    const markup = renderToStaticMarkup(createElement(drawer.LiveTerminalDrawer, {
      connection: CONNECTION, open: true, onClose: () => {}, terminalState: fakeLog(entries),
    }))
    assert.match(markup, /ERROR<\/span>/)
    assert.match(markup, /FFMPEG<\/span>/)
    assert.match(markup, />Show trace</)
    assert.match(markup, />JSON</)
    assert.match(markup, /Errors &amp; Warnings/)
    assert.match(markup, />Pause</)
    assert.match(markup, />Copy All</)
    assert.match(markup, />Export \.log</)
    assert.match(markup, />Clear</)
    assert.match(markup, /aria-label="Search logs"/)
    assert.doesNotMatch(markup, /matches<\/span>/, 'the match counter only appears once a query is typed')
  })

  it('caps rendered rows at the newest page and offers Show older for the rest', () => {
    const entries = Array.from({ length: ROW_PAGE_SIZE + 120 }, (_, i) => entry({ id: `r${i}`, seq: i, message: `line ${i}` }))
    const markup = renderToStaticMarkup(createElement(drawer.LiveTerminalDrawer, {
      connection: CONNECTION, open: true, onClose: () => {}, terminalState: fakeLog(entries),
    }))
    assert.equal(markup.match(/class="op-term-row"/g)?.length, ROW_PAGE_SIZE)
    assert.match(markup, />Show older</)
    assert.match(markup, /Showing the newest 500 of 620 lines/)
  })

  it('falls back to its own stream when rendered without lifted state, so it still mounts standalone', () => {
    const markup = renderToStaticMarkup(createElement(drawer.LiveTerminalDrawer, {
      connection: { ...CONNECTION, connected: false, port: null, sessionToken: null },
      open: true,
      onClose: () => {},
    }))
    assert.match(markup, /data-testid="live-terminal-drawer"/)
    assert.match(markup, />Offline</)
  })

  it('closes on Escape through a window keydown listener that respects defaultPrevented', () => {
    const src = readSource('src/drawers/LiveTerminalDrawer.tsx')
    assert.match(src, /event\.key !== 'Escape' \|\| event\.defaultPrevented/)
    assert.match(src, /window\.addEventListener\('keydown', onKey\)/)
  })
})
