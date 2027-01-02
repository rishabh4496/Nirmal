/**
 * Wave 8 FIX-4: the Wave 7 UI and live visual-QA fixes. Pure helpers run against their real modules, the deck
 * model and terminal are server-rendered, and the focus, pointer, memoisation and CSS wiring is checked against
 * source the same way the earlier wave suites do it (node has no DOM to drive a real focus or pointer event).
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
import { ROW_PAGE_SIZE } from '../src/lib/terminalView.ts'
import { stageNoticeStore } from '../src/stage/diagnostics.ts'
import { previewMetaStore, selectPreviewView } from '../src/stage/useInstantFrameBridge.ts'
import { queueStore, resolveUpscaleMode } from '../src/stores/queueStore.ts'
import { timelineStore } from '../src/stores/timelineStore.ts'

const STUDIO_ROOT = fileURLToPath(new URL('..', import.meta.url))
const readSource = (relative: string) => readFileSync(join(STUDIO_ROOT, relative), 'utf8').replace(/\r\n/g, '\n')
/** Physical lines, not counting the empty string after a trailing newline. */
const lineCount = (relative: string) => {
  const text = readSource(relative)
  return text.split('\n').length - (text.endsWith('\n') ? 1 : 0)
}
/** The body of the first rule whose selector is `selector`, for checks inside one block. */
const ruleBody = (css: string, selector: string): string => {
  const start = css.indexOf(selector)
  assert.ok(start >= 0, `missing rule ${selector}`)
  return css.slice(start, css.indexOf('}', start))
}

const CONNECTION: CoreConnection = { connected: true, port: 4321, sessionToken: 'tok', statusMessage: '' }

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

function fakeLog(entries: TerminalLogEntry[]): UseLiveTerminalLogsResult {
  return {
    entries,
    connectionState: 'core_stream',
    errorCount: entries.filter((e) => e.level === 'error').length,
    syntaxErrorCount: 0,
    latestCriticalEntry: null,
    pushUiLog: () => {},
    clearAllLogs: async () => {},
  }
}

// One Vite SSR server serves the two modules that need the module graph: the deck model and the terminal.
let server: Awaited<ReturnType<typeof createServer>>
let deckModel: typeof import('../src/deck/deckModel.tsx')
let terminalDrawer: typeof import('../src/drawers/LiveTerminalDrawer.tsx')

before(async () => {
  server = await createServer({
    root: STUDIO_ROOT,
    logLevel: 'silent',
    appType: 'custom',
    server: { middlewareMode: true, hmr: false, ws: false },
  })
  deckModel = await server.ssrLoadModule('/src/deck/deckModel.tsx') as typeof import('../src/deck/deckModel.tsx')
  terminalDrawer = await server.ssrLoadModule('/src/drawers/LiveTerminalDrawer.tsx') as typeof import('../src/drawers/LiveTerminalDrawer.tsx')
})

after(async () => {
  await server?.close()
})

describe('W8-VQA-01 InfoTip Escape does not reopen the popover it closed', () => {
  const src = readSource('src/components/InfoTip.tsx')

  it('keeps a suppression ref that dismiss(true) sets right before it returns focus to the trigger', () => {
    assert.match(src, /const suppressFocusOpenRef = useRef\(false\)/)
    assert.match(src, /suppressFocusOpenRef\.current = true\s*\n\s*triggerRef\.current\?\.focus\(\)/)
  })

  it('clears the flag and returns early in the trigger onFocus, so the refocus does not reopen the popover', () => {
    assert.match(src, /onFocus=\{\(\) => \{\s*if \(suppressFocusOpenRef\.current\) \{\s*suppressFocusOpenRef\.current = false\s*return\s*\}\s*setEngaged\(true\)\s*\}\}/)
  })
})

describe('W8-UI-11 / W8-UI-12 / W8-UI-13 InfoTip popover placement, theme and pointer isolation', () => {
  const src = readSource('src/components/InfoTip.tsx')
  const css = readSource('src/styles/infotip.css')

  it('caps the popover at the viewport and scrolls inside its body (W9-UI-13: the popover itself stays visible so the arrow is not clipped)', () => {
    // The cap and the scroll moved from .op-infotip-pop to .op-infotip-body in Wave 9; the invariant is unchanged.
    const body = ruleBody(css, '.op-infotip-body {')
    assert.match(body, /max-height: calc\(100vh - 50px\);/)
    assert.match(body, /overflow: auto;/)
    assert.match(ruleBody(css, '.op-infotip-pop {'), /overflow: visible;/)
  })

  it('re-places the popover when the guidance key changes, so a new entry is measured again', () => {
    assert.match(src, /\}, \[open, info\]\)/)
  })

  it('falls back to the studio theme for InfoTips portaled outside .op-studio-root', () => {
    assert.match(src, /trigger\.closest\('\[data-optical-theme\]'\)\?\.getAttribute\('data-optical-theme'\)\s*\n\s*\?\? document\.querySelector\('\.op-studio-root'\)\?\.getAttribute\('data-optical-theme'\)/)
  })

  it('stops pointer moves on the portaled popover so the ModelCards tilt does not jitter', () => {
    assert.match(src, /onPointerMove=\{\(event\) => event\.stopPropagation\(\)\}/)
  })
})

describe('W8-UI-04 a pinned InfoTip does not close the menu it sits in', () => {
  it('ignores outside-click pointer events that land inside an InfoTip popover', () => {
    const src = readSource('src/layout/TopBarMenus.tsx')
    assert.match(src, /if \(\(event\.target as Element \| null\)\?\.closest\?\.\('\.op-infotip-pop'\)\) return/)
    assert.match(src, /if \(rootRef\.current\?\.contains\(event\.target as Node\)\) return/)
  })
})

describe('W8-UI-01 Studio memoises the children a log flush would otherwise re-render', () => {
  const studio = readSource('src/layout/Studio.tsx')

  it('counts one log hook call and keeps the lifted state and status wiring the overlay depends on', () => {
    assert.equal(studio.match(/useLiveTerminalLogs\(/g)?.length, 1)
    assert.match(studio, /<TopBar \{\.\.\.topBar\} terminal=\{terminalStatus\} \/>/)
    assert.match(studio, /terminalState=\{terminal\}/)
  })

  it('memoises the terminal status, the scene style and the stable callbacks', () => {
    assert.match(studio, /const terminalStatus = useMemo\(\(\) => \(\{ connectionState, errorCount \}\), \[connectionState, errorCount\]\)/)
    assert.match(studio, /const sceneStyle = useMemo\(\(\) => \(\{ zIndex: -1 \}\), \[\]\)/)
    assert.match(studio, /const openModelHub = useCallback\(\(\) => themeStore\.setState\(\{ modelHubOpen: true \}\), \[\]\)/)
    assert.match(studio, /const selectDrawer = useCallback\(\(drawer: BottomDrawerId\) => queueStore\.setState\(\{ activeBottomDrawer: drawer \}\), \[\]\)/)
    assert.match(studio, /const closeDrawer = useCallback\(\(\) => queueStore\.setState\(\{ activeBottomDrawer: 'none' \}\), \[\]\)/)
  })

  it('wraps the heavy non-terminal children in memo and passes them the stable values', () => {
    assert.match(studio, /const MemoScene = memo\(Scene\)/)
    assert.match(studio, /const MemoSpecialistDeck = memo\(SpecialistDeck\)/)
    assert.match(studio, /const MemoTimelineStrip = memo\(TimelineStrip\)/)
    assert.match(studio, /<MemoScene theme=\{theme\} workflowMode=\{workflowMode\} isInferring=\{isInferring\} style=\{sceneStyle\} \/>/)
    assert.match(studio, /onOpenModelHub=\{openModelHub\}/)
    assert.match(studio, /onSelectDrawer=\{selectDrawer\}/)
  })

  it('stays under the 350-line cap', () => {
    assert.ok(lineCount('src/layout/Studio.tsx') < 350, `Studio.tsx has ${lineCount('src/layout/Studio.tsx')} lines`)
  })
})

describe('W8-VQA-05 terminal overlay sits a 10px island gap below the TopBar', () => {
  it('offsets the overlay by the TopBar height plus 20px (the root pads 10px, then the 10px gap)', () => {
    const studio = readSource('src/layout/Studio.tsx')
    assert.match(studio, /'--op-terminal-top': `\$\{topBarHeight \+ 20\}px`/)
    assert.doesNotMatch(studio, /topBarHeight \+ 10\}px/)
  })
})

describe('W8-VQA-02 / W8-VQA-04 / W8-UI-14 terminal search field on light and dark themes', () => {
  const drawer = readSource('src/drawers/LiveTerminalDrawer.tsx')
  const drawers = readSource('src/styles/drawers.css')
  const base = readSource('src/stage/baseStyles.ts')

  it('drops the shared op-field class from the search input', () => {
    const start = drawer.indexOf('<input\n            type="search"')
    assert.ok(start >= 0, 'search input present')
    const input = drawer.slice(start, drawer.indexOf('/>', start))
    assert.doesNotMatch(input, /op-field/)
  })

  it('styles the search input from theme tokens in drawers.css', () => {
    const rule = ruleBody(drawers, '.op-term-search input {')
    for (const token of ['var(--op-well)', 'var(--op-border-strong)', 'var(--op-ink)', 'border-radius: 10px']) {
      assert.ok(rule.includes(token), `.op-term-search input must use ${token}`)
    }
  })

  it('gives the shared .op-field fallback CSS variables with the dark values as fallbacks', () => {
    assert.ok(base.includes(':where(.op-field){background:var(--op-well,rgba(0,0,0,.35))'))
    assert.ok(base.includes('border:1px solid var(--op-border-strong,rgba(255,255,255,.14))'))
  })

  it('renders the search input without the op-field class', () => {
    const markup = renderToStaticMarkup(createElement(terminalDrawer.LiveTerminalDrawer, {
      connection: CONNECTION, open: true, onClose: () => {}, terminalState: fakeLog([entry({ id: '1' })]),
    }))
    const input = markup.match(/<input[^>]*aria-label="Search logs"[^>]*>/)?.[0] ?? ''
    assert.ok(input.length > 0, 'search input rendered')
    assert.doesNotMatch(input, /op-field/)
  })
})

describe('W8-VQA-04 the active search match is kept by entry id', () => {
  const drawer = readSource('src/drawers/LiveTerminalDrawer.tsx')

  it('stores the active match as an id and resolves its index from the current matches', () => {
    assert.match(drawer, /const \[activeId, setActiveId\] = useState<string \| null>\(null\)/)
    assert.match(drawer, /matching\.findIndex\(\(entry\) => entry\.id === activeId\)/)
    assert.match(drawer, /active=\{entry\.id === activeId\}/)
    assert.doesNotMatch(drawer, /const \[active, setActive\] = useState<number/)
  })

  it('clears the active id when the query changes and when the workspace is cleared', () => {
    assert.equal(drawer.match(/setActiveId\(null\)/g)?.length, 2)
  })
})

describe('W8-VQA-02 the Escape listener reads onClose through a ref', () => {
  const drawer = readSource('src/drawers/LiveTerminalDrawer.tsx')

  it('keeps one window listener per open session and calls the latest onClose', () => {
    assert.match(drawer, /const closeRef = useRef\(onClose\)/)
    assert.match(drawer, /closeRef\.current\(\)/)
    assert.match(drawer, /\}, \[open\]\)\n\}/)
  })

  it('still closes on Escape through a window keydown listener that respects defaultPrevented', () => {
    assert.match(drawer, /event\.key !== 'Escape' \|\| event\.defaultPrevented/)
    assert.match(drawer, /window\.addEventListener\('keydown', onKey\)/)
  })
})

describe('W8-VQA-05 export and copy banner', () => {
  it('names what copy and export include, and keeps the literal clipboard guard', () => {
    const drawer = readSource('src/drawers/LiveTerminalDrawer.tsx')
    assert.ok(drawer.includes('Copy & export include all matching lines.'))
    assert.ok(drawer.includes('if (!navigator.clipboard?.writeText) {'))
  })

  it('renders the clarified banner once the view is capped', () => {
    const entries = Array.from({ length: ROW_PAGE_SIZE + 5 }, (_, i) => entry({ id: `b${i}`, seq: i, message: `line ${i}` }))
    const markup = renderToStaticMarkup(createElement(terminalDrawer.LiveTerminalDrawer, {
      connection: CONNECTION, open: true, onClose: () => {}, terminalState: fakeLog(entries),
    }))
    assert.match(markup, /Copy &amp; export include all matching lines\./)
  })
})

describe('W8-UI-05 / W8-UI-07 deck: convert chain warning, resolved CTA label, chainDemosaic subscription', () => {
  const deck = readSource('src/deck/SpecialistDeck.tsx')

  it('subscribes to chainDemosaic and names the CTA from the resolved route', () => {
    assert.match(deck, /chainDemosaic: s\.chainDemosaic/)
    assert.match(deck, /\{ctaLabel\(workflowMode, mode\)\}/)
    assert.ok(lineCount('src/deck/SpecialistDeck.tsx') < 350, `SpecialistDeck.tsx has ${lineCount('src/deck/SpecialistDeck.tsx')} lines`)
  })

  const queueWith = (patch: Partial<ReturnType<typeof queueStore.getState>>) => ({ ...queueStore.getState(), ...patch })

  it('warns on a convert run that a chained stage replaces, without blocking it', () => {
    const queue = queueWith({ workflowMode: 'convert_subtitles', convertEnabled: true, chainDemosaic: true })
    const checks = deckModel.buildDeckChecks({
      connection: CONNECTION, queue, activeMedia: null, context: deckModel.readBuildContext(true), timelineEdited: false, mediaBin: [],
    })
    const warning = checks.find((check) => check.id === 'convert-chain')
    assert.ok(warning, 'convert-chain warning present')
    assert.equal(warning?.status, 'warning')
  })

  it('does not warn when convert runs alone or a restoration is chained onto a different focus', () => {
    const alone = queueWith({ workflowMode: 'convert_subtitles', convertEnabled: true, chainDemosaic: false, chainDeblur: false, chainUpscale: false })
    const restoring = queueWith({ workflowMode: 'demosaic', convertEnabled: true, chainUpscale: true })
    for (const queue of [alone, restoring]) {
      const checks = deckModel.buildDeckChecks({
        connection: CONNECTION, queue, activeMedia: null, context: deckModel.readBuildContext(true), timelineEdited: false, mediaBin: [],
      })
      assert.equal(checks.some((check) => check.id === 'convert-chain'), false)
    }
  })

  it('names the CTA for the route the run resolves to', () => {
    const chainedConvert = queueWith({ workflowMode: 'convert_subtitles', convertEnabled: true, chainDemosaic: true })
    assert.equal(deckModel.ctaLabel('convert_subtitles', resolveUpscaleMode(chainedConvert)), 'Restore Now')
    assert.equal(deckModel.ctaLabel('convert_subtitles', 'upscale_only'), 'Upscale Now')
    assert.equal(deckModel.ctaLabel('demosaic', 'restore_then_upscale'), 'Restore & Upscale Now')
  })

  it('keeps the focused stage label for plain convert, subtitles and an empty route', () => {
    assert.equal(deckModel.ctaLabel('convert_subtitles', 'convert_only'), 'Convert Now')
    assert.equal(deckModel.ctaLabel('convert_subtitles', 'subtitle_only'), 'Convert Now')
    assert.equal(deckModel.ctaLabel('convert_subtitles', null), 'Convert Now')
    assert.equal(deckModel.ctaLabel('upscale', 'upscale_only'), 'Upscale Now')
    assert.equal(deckModel.ctaLabel('demosaic', 'restore_only'), 'Restore Now')
  })
})

describe('W8-UI-06 Instant Frame refreshes on convert and subtitle settings', () => {
  it('subscribes to the convert and subtitle fields in the queue listener', () => {
    const bridge = readSource('src/stage/useInstantFrameBridge.ts')
    for (const field of ['convert', 'convertEnabled', 'subtitle', 'subtitlesEnabled']) {
      assert.ok(bridge.includes(`state.${field} !== prev.${field}`), `queue subscription must watch ${field}`)
    }
  })
})

describe('W8-UI-15 Tier 1 and Tier 2 clicks explain why nothing renders', () => {
  // The bridge is never connected in node, so Core reads as offline unless a test sets the play state first.
  const hint = () => stageNoticeStore.getState().previewHint ?? null

  before(() => {
    stageNoticeStore.setState({ previewHint: null })
    previewMetaStore.setState({ selectedView: 'auto' })
  })

  after(() => {
    timelineStore.setState({ isPlaying: false })
    stageNoticeStore.setState({ previewHint: null })
  })

  it('says to pause when a live tier is clicked mid-playback', () => {
    timelineStore.setState({ isPlaying: true })
    selectPreviewView('tier2')
    assert.match(hint() ?? '', /Pause to render Tier 1 or Tier 2/)
    timelineStore.setState({ isPlaying: false })
  })

  it('says Core is offline when a live tier is clicked without a connection', () => {
    stageNoticeStore.setState({ previewHint: null })
    selectPreviewView('tier1')
    assert.match(hint() ?? '', /Nirmal Core is offline/)
  })

  it('still records the chosen view, so the stage follows the user once the blocker clears', () => {
    selectPreviewView('tier1')
    assert.equal(previewMetaStore.getState().selectedView, 'tier1')
  })

  it('raises no hint for the source view, which renders nothing live', () => {
    stageNoticeStore.setState({ previewHint: null })
    selectPreviewView('source')
    assert.equal(hint(), null)
  })
})

describe('W8-UI-09 TopBar chain toggle', () => {
  it('disables the toggle when it is the only active stage, after aria-pressed', () => {
    const topBar = readSource('src/layout/TopBar.tsx')
    assert.match(topBar, /className="op-mode-chain-toggle"\s+aria-pressed=\{chained\}\s+disabled=\{chained && activeStages\.length === 1\}/)
    assert.ok(lineCount('src/layout/TopBar.tsx') < 350, `TopBar.tsx has ${lineCount('src/layout/TopBar.tsx')} lines`)
  })

  it('widens the toggle hit area with a pseudo-element, inside the components layer', () => {
    const css = readSource('src/styles/app.css')
    const layer = css.slice(css.lastIndexOf('@layer components {'))
    assert.ok(layer.includes('.op-mode-chain-toggle::after'))
    assert.ok(ruleBody(layer, '.op-mode-chain-toggle::after {').includes('inset: -4px;'))
    assert.ok(layer.includes('.op-mode-chain-toggle:disabled'))
  })
})
