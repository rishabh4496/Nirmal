/**
 * Wave 9 FIX-6: Escape layering, WCAG AA contrast across the five themes, InfoTips on presets and LoRA inputs,
 * the shared update-banner flow, ModelHub clearing and error copy, InfoTip focus and popover body, and the
 * Convert Target MB draft. Pure values run against the real modules. Components are server-rendered through Vite's
 * SSR loader. Focus, key and pointer wiring is checked against source, because node has no DOM to drive events.
 */
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, it } from 'node:test'
import { createServer } from 'vite'

import type { CoreConnection } from '../src/lib/coreClient.ts'
import { STUDIO_GUIDANCE, type StudioGuideKey } from '../src/lib/studioGuidance.ts'
import { QUICK_PRESETS } from '../src/stores/queueStore.ts'
import type { ConvertStageCardProps, ConvertStageSettings } from '../src/components/ConvertStageCard.tsx'

const STUDIO_ROOT = fileURLToPath(new URL('..', import.meta.url))
const readSource = (relative: string) => readFileSync(join(STUDIO_ROOT, relative), 'utf8').replace(/\r\n/g, '\n')
/** Physical lines, not counting the empty string after a trailing newline. */
const lineCount = (relative: string) => {
  const text = readSource(relative)
  return text.split('\n').length - (text.endsWith('\n') ? 1 : 0)
}
/** The text of the first block whose opening text is `marker`, up to its closing brace. */
const blockOf = (css: string, marker: string): string => {
  const start = css.indexOf(marker)
  assert.ok(start >= 0, `missing block ${marker}`)
  return css.slice(start, css.indexOf('}', start))
}
/** The value of `--name` declared inside `block`. */
const declared = (block: string, name: string): string => {
  const match = new RegExp(`${name}:\\s*([^;]+);`).exec(block)
  assert.ok(match, `${name} is not declared in this block`)
  return match[1]!.trim()
}

type Rgb = [number, number, number]
/** Parses #rrggbb and rgba(r, g, b, a). Anything else is a test bug, not a colour. */
const parseColor = (value: string): { rgb: Rgb; alpha: number } => {
  const hex = /^#([0-9a-f]{6})$/i.exec(value)
  if (hex) {
    const digits = hex[1]!
    return { rgb: [0, 2, 4].map((i) => parseInt(digits.slice(i, i + 2), 16)) as Rgb, alpha: 1 }
  }
  const rgba = /^rgba\(\s*(\d+),\s*(\d+),\s*(\d+),\s*([\d.]+)\s*\)$/.exec(value)
  assert.ok(rgba, `unsupported colour ${value}`)
  return { rgb: [Number(rgba[1]), Number(rgba[2]), Number(rgba[3])], alpha: Number(rgba[4]) }
}
/** Composites a colour with alpha over an opaque backdrop. */
const over = (color: { rgb: Rgb; alpha: number }, backdrop: Rgb): Rgb =>
  color.rgb.map((c, i) => Math.round(c * color.alpha + backdrop[i]! * (1 - color.alpha))) as Rgb
const luminance = (rgb: Rgb): number => {
  const [r, g, b] = rgb.map((c) => {
    const s = c / 255
    return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4
  }) as Rgb
  return 0.2126 * r + 0.7152 * g + 0.0722 * b
}
/** WCAG contrast ratio between two opaque colours. */
const contrast = (a: Rgb, b: Rgb): number => {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x) as [number, number]
  return (hi + 0.05) / (lo + 0.05)
}

const tokens = readSource('src/styles/tokens.css')
const DARK = blockOf(tokens, "[data-optical-theme]:not([data-optical-theme='frosted-silica']) {")
const FROSTED = blockOf(tokens, "[data-optical-theme='frosted-silica'],\nhtml:has(")
const WHITE: Rgb = [255, 255, 255]

async function withStudioServer<T>(fn: (server: Awaited<ReturnType<typeof createServer>>) => Promise<T>): Promise<T> {
  const server = await createServer({
    root: STUDIO_ROOT.replace(/[\\/]$/, ''),
    logLevel: 'silent',
    appType: 'custom',
    server: { middlewareMode: true, hmr: false, ws: false },
  })
  try {
    return await fn(server)
  } finally {
    await server.close()
  }
}

/** Runs `fn` with the Tauri desktop globals set, and restores them afterwards. */
async function withTauri<T>(invoke: ((cmd: string, args?: unknown) => Promise<unknown>) | null, fn: () => Promise<T>): Promise<T> {
  const g = globalThis as { isTauri?: unknown; window?: unknown }
  const prevIsTauri = g.isTauri
  const prevWindow = g.window
  g.isTauri = invoke !== null
  if (invoke) g.window = { isTauri: true, __TAURI_INTERNALS__: { invoke } }
  try {
    return await fn()
  } finally {
    if (prevIsTauri === undefined) delete g.isTauri
    else g.isTauri = prevIsTauri
    if (prevWindow === undefined) delete g.window
    else g.window = prevWindow
  }
}

const CONNECTION: CoreConnection = { connected: false, port: null, sessionToken: '', statusMessage: '' }

/** Convert card props with the real settings shape; `settings` overrides individual fields. */
function cardProps(settings: Partial<ConvertStageSettings> = {}): ConvertStageCardProps {
  const base: ConvertStageSettings = {
    preset: 'cinema_projector', codec: 'av1', bit_depth: 10, rate_mode: 'target_vmaf', target_vmaf: 95,
    target_size_mb: null, target_size_percent: null, crf: null, min_vmaf_floor: 93, encoder_preference: 'auto',
    audio_mode: 'aac_192k', deband: true, denoise: 'off', film_grain: 4, sharpen: 0, faststart: true,
  }
  return {
    enabled: true,
    onToggle: () => undefined,
    settings: { ...base, ...settings },
    onChange: () => undefined,
    sourceSizeBytes: 1024 * 1024 * 1024,
    estimate: null,
    availableEncoders: ['libsvtav1', 'libx264'],
    postProcessContext: null,
    disabled: false,
  }
}

const CHECK_RESULT = {
  status: 'update_available',
  current_version: '2.0.5',
  target_version: '9.9.9',
  release_notes: null,
  published_at: null,
  download_url: null,
  sha256: null,
  size_bytes: null,
  should_notify: true,
  snoozed_until: null,
  checked_at: null,
  message: null,
  error: null,
} as const

const SOURCES = {
  preferences: 'src/drawers/PreferencesModal.tsx',
  modelHub: 'src/drawers/ModelHubDrawer.tsx',
  topBarMenus: 'src/layout/TopBarMenus.tsx',
  liveTerminal: 'src/drawers/LiveTerminalDrawer.tsx',
  infoTip: 'src/components/InfoTip.tsx',
  banner: 'src/components/UpdateNotificationBanner.tsx',
  app: 'src/App.tsx',
  topBar: 'src/layout/TopBar.tsx',
  updater: 'src/lib/updaterClient.ts',
  convertCard: 'src/components/ConvertStageCard.tsx',
  restoration: 'src/deck/RestorationPanels.tsx',
  lora: 'src/deck/LoraSection.tsx',
  guidanceDeck: 'src/lib/studioGuidanceDeck.ts',
} as const

describe('W9-UI-01 Escape closes only the top-most layer', () => {
  it('Preferences claims Escape on document and calls preventDefault before closing', () => {
    const src = readSource(SOURCES.preferences)
    assert.match(src, /document\.addEventListener\('keydown', onKeyDown\)/)
    assert.match(src, /if \(event\.key === 'Escape'\) \{\s*event\.preventDefault\(\)\s*onClose\(\)\s*\}/)
  })

  it('ModelHub consumes Escape for both the license prompt and the drawer itself', () => {
    const src = readSource(SOURCES.modelHub)
    assert.match(src, /if \(event\.key === 'Escape'\) \{\s*if \(pendingRef\.current\) setPending\(null\)\s*else onClose\(\)\s*(?:\/\/[^\n]*\n\s*)?event\.preventDefault\(\)/)
  })

  it('PopoverMenu listens for Escape on document, not window, and consumes it', () => {
    const src = readSource(SOURCES.topBarMenus)
    assert.match(src, /document\.addEventListener\('keydown', onKeyDown\)/)
    assert.match(src, /document\.removeEventListener\('keydown', onKeyDown\)/)
    assert.doesNotMatch(src, /window\.addEventListener\('keydown', onKeyDown\)/)
    assert.match(src, /if \(event\.key !== 'Escape'\) return\s*\/\/[^\n]*\n\s*event\.preventDefault\(\)\s*setOpen\(false\)/)
  })

  it('LiveTerminalDrawer still yields to a defaultPrevented Escape, so the layers above it own the key', () => {
    const src = readSource(SOURCES.liveTerminal)
    assert.match(src, /if \(event\.key !== 'Escape' \|\| event\.defaultPrevented\) return/)
    assert.match(src, /window\.addEventListener\('keydown', onKey\)/)
  })

  it('InfoTip still stops Escape in the capture phase, so an open popover closes before the dialog behind it', () => {
    const src = readSource(SOURCES.infoTip)
    assert.match(src, /window\.addEventListener\('keydown', onKeyDown, true\)/)
    assert.match(src, /event\.stopPropagation\(\)/)
  })
})

describe('W9-UI-02 WCAG AA contrast across the five themes', () => {
  it('uses the accent ink, not the raw accent, for the terminal source pill and focus outlines', () => {
    const drawers = readSource('src/styles/drawers.css')
    const infotip = readSource('src/styles/infotip.css')
    const stage = readSource('src/styles/stage.css')
    assert.match(drawers, /\.op-term-pill\[data-source\] \{\s*color: var\(--op-accent-ink\);\s*\}/)
    assert.match(drawers, /\.op-term-chip:focus-visible,\s*\.op-term-search input:focus-visible \{\s*outline: 2px solid var\(--op-accent-ink\);/)
    assert.match(infotip, /\.op-infotip-trigger:focus-visible \{\s*outline: 2px solid var\(--op-accent-ink\);/)
    assert.match(stage, /\.op-optical-stage \.op-step-btn:focus-visible \{\s*outline: 2px solid var\(--op-accent-ink\);/)
    for (const css of [drawers, infotip, stage]) {
      assert.doesNotMatch(css, /outline: 2px solid var\(--op-accent\);/)
    }
  })

  it('uses the on-accent token, not white, for the terminal error badge', () => {
    const app = readSource('src/styles/app.css')
    assert.match(app, /\.op-terminal-err-badge \{\s*background: var\(--op-danger\);\s*color: var\(--nrm-on-accent\);\s*\}/)
    assert.doesNotMatch(app, /\.op-terminal-err-badge \{[^}]*color: #fff/)
  })

  it('error badge text meets 7:1 in the dark themes and 6:1 in Frosted Silica', () => {
    const darkBg = parseColor(declared(DARK, '--op-bg-void'))
    const darkDanger = parseColor(declared(DARK, '--op-danger'))
    const lightBg = parseColor(declared(FROSTED, '--op-bg-void'))
    const lightDanger = parseColor(declared(FROSTED, '--op-danger'))
    // --nrm-on-accent resolves to --op-bg-void in every theme (tokens.css).
    assert.match(tokens, /--nrm-on-accent: var\(--op-bg-void\);/)
    assert.ok(contrast(darkBg.rgb, darkDanger.rgb) >= 7, `dark badge ${contrast(darkBg.rgb, darkDanger.rgb).toFixed(2)}`)
    assert.ok(contrast(lightBg.rgb, lightDanger.rgb) >= 6, `light badge ${contrast(lightBg.rgb, lightDanger.rgb).toFixed(2)}`)
  })

  it('defines --op-border-control: the existing subtle edge in dark themes, and 3.4:1 or better in Frosted Silica', () => {
    assert.equal(declared(DARK, '--op-border-control'), 'var(--op-border-subtle)')
    const control = parseColor(declared(FROSTED, '--op-border-control'))
    const frostedBg = parseColor(declared(FROSTED, '--op-bg-void')).rgb
    assert.ok(contrast(over(control, WHITE), WHITE) >= 3.4)
    assert.ok(contrast(over(control, frostedBg), frostedBg) >= 3.4)
  })

  it('leaves --op-border-subtle and the ink-faint tokens untouched, since splash and installer tests mirror them', () => {
    assert.equal(declared(DARK, '--op-border-subtle'), 'rgba(148, 163, 184, 0.14)')
    assert.equal(declared(FROSTED, '--op-border-subtle'), 'rgba(15, 23, 42, 0.14)')
    assert.equal(declared(DARK, '--op-ink-faint'), '#7d8899')
    assert.equal(declared(FROSTED, '--op-ink-faint'), '#5b6779')
  })

  it('Preferences and Model Hub form controls draw their edge from --op-border-control', () => {
    const prefs = readSource(SOURCES.preferences)
    const hub = readSource(SOURCES.modelHub)
    assert.match(prefs, /\.op-prefs button, \.op-prefs select, \.op-prefs input\[type="text"\] \{[^}]*border: 1px solid var\(--op-border-control\);/)
    assert.match(hub, /\.op-hub-drawer button, \.op-hub-drawer input:not\(\[type="checkbox"\]\) \{[^}]*border: 1px solid var\(--op-border-control\);/)
  })
})

describe('W9-UI-07 and W9-UI-15 InfoTips on presets and LoRA inputs', () => {
  it('every Quick preset has a preset.<id> guidance entry, and so does every Convert preset', async () => {
    for (const preset of QUICK_PRESETS) {
      const key = `preset.${preset.id}`
      assert.ok(key in STUDIO_GUIDANCE, `missing ${key}`)
    }
    await withStudioServer(async (server) => {
      const card = await server.ssrLoadModule('/src/components/ConvertStageCard.tsx') as typeof import('../src/components/ConvertStageCard.tsx')
      assert.ok(card.CONVERT_PRESETS.length > 0)
      for (const preset of card.CONVERT_PRESETS) {
        const key = `convert.preset.${preset.id}`
        assert.ok(key in STUDIO_GUIDANCE, `missing ${key}`)
      }
    })
  })

  it('adds lora.manifest and lora.allowedRoot with every guidance field filled in', () => {
    for (const key of ['lora.manifest', 'lora.allowedRoot'] as const) {
      const entry = STUDIO_GUIDANCE[key as StudioGuideKey]
      assert.ok(entry, `missing ${key}`)
      for (const field of ['title', 'whatItDoes', 'clipEffect', 'recommendation'] as const) {
        assert.ok(entry[field].trim().length > 0, `${key}.${field} is empty`)
      }
    }
    assert.match(readSource(SOURCES.guidanceDeck), /'lora\.manifest': \{/)
    assert.match(readSource(SOURCES.guidanceDeck), /'lora\.allowedRoot': \{/)
  })

  it('renders one Quick preset InfoTip per preset, beside the button rather than inside it', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/deck/RestorationPanels.tsx') as typeof import('../src/deck/RestorationPanels.tsx')
      const html = renderToStaticMarkup(createElement(mod.PresetBar))
      for (const preset of QUICK_PRESETS) {
        const title = STUDIO_GUIDANCE[`preset.${preset.id}` as StudioGuideKey].title.replace(/&/g, '&amp;')
        const trigger = `<button type="button" class="op-infotip-trigger" aria-label="Info: ${title}"`
        assert.ok(html.includes(trigger), `missing InfoTip for ${preset.id}`)
        // The trigger follows the preset button's closing tag, so the two are siblings, never nested.
        assert.ok(html.includes(`</button>${trigger}`), `InfoTip for ${preset.id} must not sit inside its button`)
      }
      // Each preset contributes a button and its InfoTip; the group's own deck.presets InfoTip is the one extra.
      assert.equal((html.match(/<button/g) ?? []).length, QUICK_PRESETS.length * 2 + 1)
    })
  })

  it('renders an InfoTip beside each Convert preset card, with the card still a single button', async () => {
    await withStudioServer(async (server) => {
      const card = await server.ssrLoadModule('/src/components/ConvertStageCard.tsx') as typeof import('../src/components/ConvertStageCard.tsx')
      const html = renderToStaticMarkup(createElement(card.ConvertStageCard, cardProps()))
      for (const preset of card.CONVERT_PRESETS) {
        // React escapes "&" inside attributes, so the expected label is escaped the same way.
        const title = STUDIO_GUIDANCE[`convert.preset.${preset.id}` as StudioGuideKey].title.replace(/&/g, '&amp;')
        const trigger = `<button type="button" class="op-infotip-trigger" aria-label="Info: ${title}"`
        assert.ok(html.includes(trigger), `missing InfoTip for ${preset.id}`)
        assert.ok(html.includes(`</button>${trigger}`), `InfoTip for ${preset.id} must not sit inside its button`)
      }
    })
  })

  it('attaches an InfoTip beside both LoRA inputs, outside their labels', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/deck/LoraSection.tsx') as typeof import('../src/deck/LoraSection.tsx')
      const html = renderToStaticMarkup(createElement(mod.LoraSection, { connection: CONNECTION }))
      assert.ok(html.includes('aria-label="Info: Adapter manifest"'))
      assert.ok(html.includes('aria-label="Info: Allowed root folder"'))
      // The trigger sits after the label's closing tag, so clicking the label never activates the (i).
      assert.ok(html.includes('</label><button type="button" class="op-infotip-trigger" aria-label="Info: Adapter manifest"'))
      assert.ok(html.includes('</label><button type="button" class="op-infotip-trigger" aria-label="Info: Allowed root folder"'))
    })
  })
})

describe('W9-UI-08 / W9-UI-09 / W9-PKG-11 / W9-PKG-18 shared update-banner flow', () => {
  it('App owns one flow and passes it to every banner through updateBannerProps', () => {
    const app = readSource(SOURCES.app)
    assert.match(app, /const \[bannerFlow, setBannerFlow\] = useState<UpdateBannerFlow>\(INITIAL_UPDATE_BANNER_FLOW\)/)
    assert.match(app, /flow: bannerFlow,\s*onFlowChange: setBannerFlow,/)
    // TopBar spreads the whole object into the banner, so the shared flow reaches it without touching TopBar.tsx.
    assert.match(readSource(SOURCES.topBar), /<UpdateNotificationBanner \{\.\.\.update\} \/>/)
    assert.match(readSource(SOURCES.preferences), /<UpdateNotificationBanner \{\.\.\.banner\} defaultExpanded \/>/)
  })

  it('App passes the custom feed through verbatim, so an empty string clears it in Rust', () => {
    const app = readSource(SOURCES.app)
    assert.match(app, /manifestUrl: updater\.manifestUrl,/)
    assert.doesNotMatch(app, /manifestUrl: updater\.manifestUrl \|\| undefined/)
  })

  it('a failed snooze writes snoozeError and leaves the install flow alone', () => {
    const src = readSource(SOURCES.banner)
    const start = src.indexOf('const handleLater')
    const end = src.indexOf('}, [flowState, onDismissed', start)
    assert.ok(start >= 0 && end > start)
    const handler = src.slice(start, end)
    // The failure branch only: the success branch legitimately clears errorMessage.
    const failure = handler.slice(handler.indexOf('} catch (error) {'))
    assert.match(failure, /setSnoozeError\(/)
    assert.doesNotMatch(failure, /flowState/)
    assert.doesNotMatch(failure, /errorMessage/)
    assert.match(src, /\{snoozeError && \(\s*<div className="nrm-update-error" role="alert">/)
  })

  it('a successful snooze hides the banner through the shared flow', () => {
    const src = readSource(SOURCES.banner)
    assert.match(src, /patchFlow\(\{ hiddenVersion: targetVersion, flowState: 'idle', errorMessage: null \}\)/)
  })

  it('the banner accepts optional controlled flow props and falls back to local state', () => {
    const src = readSource(SOURCES.banner)
    assert.match(src, /flow\?: UpdateBannerFlow/)
    assert.match(src, /onFlowChange\?: \(next: UpdateBannerFlow\) => void/)
    assert.match(src, /const current = flow \?\? localFlow/)
    assert.match(src, /if \(flow === undefined\) setLocalFlow\(next\)/)
  })

  it('renders a controlled error flow with its real message and the retry label', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/UpdateNotificationBanner.tsx') as typeof import('../src/components/UpdateNotificationBanner.tsx')
      const html = renderToStaticMarkup(createElement(mod.UpdateNotificationBanner, {
        checkResult: CHECK_RESULT as never,
        flow: { ...mod.INITIAL_UPDATE_BANNER_FLOW, flowState: 'error', errorMessage: 'Signature mismatch' },
        onFlowChange: () => undefined,
      }))
      assert.match(html, /data-update-state="error"/)
      assert.match(html, />Retry Update</)
      assert.match(html, /Signature mismatch/)
    })
  })

  it('hides the banner when the shared flow has dismissed this version', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/UpdateNotificationBanner.tsx') as typeof import('../src/components/UpdateNotificationBanner.tsx')
      const html = renderToStaticMarkup(createElement(mod.UpdateNotificationBanner, {
        checkResult: CHECK_RESULT as never,
        flow: { ...mod.INITIAL_UPDATE_BANNER_FLOW, hiddenVersion: '9.9.9' },
        onFlowChange: () => undefined,
      }))
      assert.equal(html, '')
    })
  })

  it('standalone banner without flow props renders its own idle state', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/UpdateNotificationBanner.tsx') as typeof import('../src/components/UpdateNotificationBanner.tsx')
      const html = renderToStaticMarkup(createElement(mod.UpdateNotificationBanner, { checkResult: CHECK_RESULT as never }))
      assert.match(html, /Download &amp; Update Now/)
      assert.doesNotMatch(html, /Retry Update/)
    })
  })

  it('downloadAndStageUpdate passes an explicit empty feed to Rust and leaves an absent one undefined', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/lib/updaterClient.ts') as typeof import('../src/lib/updaterClient.ts')
      const calls: Array<{ cmd: string; args: unknown }> = []
      const invoke = async (cmd: string, args?: unknown) => {
        calls.push({ cmd, args })
        return { ok: true, staged_id: 'staged-1', installer_path: 'C:/x.exe', sha256_verified: true, message: 'ok', error: null }
      }
      await withTauri(invoke, async () => {
        await mod.downloadAndStageUpdate('')
        await mod.downloadAndStageUpdate('https://updates.example.com/manifest.json')
        await mod.downloadAndStageUpdate()
      })
      assert.deepEqual(calls.map((c) => c.cmd), ['download_and_stage_update', 'download_and_stage_update', 'download_and_stage_update'])
      assert.deepEqual(calls[0]!.args, { manifestUrl: '' })
      assert.deepEqual(calls[1]!.args, { manifestUrl: 'https://updates.example.com/manifest.json' })
      assert.deepEqual(calls[2]!.args, { manifestUrl: undefined })
    })
  })

  it('downloadAndStageUpdate still rejects credentialed URLs before invoking Rust', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/lib/updaterClient.ts') as typeof import('../src/lib/updaterClient.ts')
      const calls: string[] = []
      await withTauri(async (cmd) => { calls.push(cmd); return {} }, async () => {
        const result = await mod.downloadAndStageUpdate('https://alice:secret@example.com/manifest.json')
        assert.equal(result.ok, false)
        assert.match(result.error ?? '', /credentials/i)
      })
      assert.deepEqual(calls, [])
    })
  })
})

describe('W9-UI-10 / W9-UI-11 ModelHub clears its secrets and reports the real folder error', () => {
  it('clears the token and any open license prompt when the drawer closes', () => {
    const src = readSource(SOURCES.modelHub)
    assert.match(src, /if \(!open\) \{\s*setToken\(''\)\s*setPending\(null\)\s*\}/)
  })

  it('keeps the weight-folder load error instead of discarding it', () => {
    const src = readSource(SOURCES.modelHub)
    assert.match(src, /\.catch\(\(error: unknown\) => \{ setRoots\(null\); setRootsError\(messageOf\(error\)\) \}\)/)
    assert.match(src, /role=\{rootsError \? 'alert' : undefined\}/)
  })

  it('shows the desktop-app note only outside Tauri, and the load error or a loading note inside it', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/drawers/ModelHubDrawer.tsx') as typeof import('../src/drawers/ModelHubDrawer.tsx')
      const render = () => renderToStaticMarkup(createElement(mod.ModelHubDrawer, {
        connection: CONNECTION,
        open: true,
        onClose: () => undefined,
        onCoreRestart: () => undefined,
      }))
      const browserHtml = render()
      assert.match(browserHtml, /Weight folders are configured in the Nirmal Studio desktop app\./)

      await withTauri(async () => ({}), async () => {
        const tauriHtml = render()
        assert.doesNotMatch(tauriHtml, /configured in the Nirmal Studio desktop app/)
        assert.match(tauriHtml, /Loading weight folders…/)
      })
    })
  })
})

describe('W9-UI-12 / W9-UI-13 InfoTip focus return and popover body', () => {
  it('returns focus to the trigger on Escape only when focus was already inside the InfoTip', () => {
    const src = readSource(SOURCES.infoTip)
    assert.match(src, /const focusInside = active instanceof Node/)
    assert.match(src, /popoverRef\.current\?\.contains\(active\)\)\s*\|\|\s*Boolean\(triggerRef\.current\?\.contains\(active\)\)/)
    assert.match(src, /dismiss\(focusInside\)/)
    assert.doesNotMatch(src, /dismiss\(true\)/)
  })

  it('wraps the popover content in .op-infotip-body, which carries the scroll', () => {
    const src = readSource(SOURCES.infoTip)
    const open = src.indexOf('<div className="op-infotip-body">')
    const close = src.indexOf('</div>,', open)
    assert.ok(open > 0 && close > open)
    const body = src.slice(open, close)
    assert.match(body, /className="op-infotip-head"/)
    assert.match(body, /What it will do to your clip/)
    assert.match(body, /className="op-infotip-chip"/)
  })

  it('caps and scrolls the body, and leaves the popover itself visible so its arrow is not clipped', () => {
    const css = readSource('src/styles/infotip.css')
    const body = blockOf(css, '.op-infotip-body {')
    assert.match(body, /max-height: calc\(100vh - 50px\);/)
    assert.match(body, /overflow: auto;/)
    const pop = blockOf(css, '.op-infotip-pop {')
    assert.match(pop, /overflow: visible;/)
    assert.doesNotMatch(pop, /overflow: auto;/)
    assert.doesNotMatch(pop, /max-height:/)
  })
})

describe('W9-UI-14 Convert Target MB is typed locally and committed on blur or Enter', () => {
  it('keeps a string draft, syncs it from settings, and commits only a valid positive number', () => {
    const src = readSource(SOURCES.convertCard)
    assert.match(src, /const \[targetMbDraft, setTargetMbDraft\] = useState\(\(\) => String\(targetMbValue\)\)/)
    assert.match(src, /\}, \[targetMbValue\]\)/)
    assert.match(src, /const commitTargetMb = \(\) => \{\s*const parsed = Number\(targetMbDraft\)\s*if \(targetMbDraft\.trim\(\) === '' \|\| !Number\.isFinite\(parsed\) \|\| parsed <= 0\) \{\s*setTargetMbDraft\(String\(targetMbValue\)\)\s*return/)
    assert.match(src, /value=\{targetMbDraft\}/)
    assert.match(src, /onChange=\{\(event\) => setTargetMbDraft\(event\.currentTarget\.value\)\}/)
    assert.match(src, /onBlur=\{commitTargetMb\}/)
    assert.match(src, /onKeyDown=\{\(event\) => \{ if \(event\.key === 'Enter'\) commitTargetMb\(\) \}\}/)
  })

  it('no longer patches on every keystroke, which is what snapped a cleared field back', () => {
    const src = readSource(SOURCES.convertCard)
    assert.doesNotMatch(src, /if \(Number\.isFinite\(value\) && value > 0\) \{\s*patch\(\{\s*rate_mode: 'target_size',\s*target_size_percent: null,\s*target_size_mb: value/)
  })

  it('renders the committed value, not the draft, into the field', async () => {
    await withStudioServer(async (server) => {
      const card = await server.ssrLoadModule('/src/components/ConvertStageCard.tsx') as typeof import('../src/components/ConvertStageCard.tsx')
      const html = renderToStaticMarkup(createElement(card.ConvertStageCard, cardProps({
        preset: 'custom',
        rate_mode: 'target_size',
        target_size_mb: 250,
      })))
      assert.match(html, /id="[^"]*-size-mb"[^>]*value="250"/)
    })
  })
})

describe('Line caps on the Wave 9 .tsx files', () => {
  it('keeps every touched component under its 350-line cap', () => {
    for (const file of [
      'src/App.tsx',
      'src/components/InfoTip.tsx',
      'src/components/UpdateNotificationBanner.tsx',
      'src/deck/RestorationPanels.tsx',
      'src/deck/LoraSection.tsx',
      'src/drawers/PreferencesModal.tsx',
      'src/drawers/ModelHubDrawer.tsx',
      'src/layout/TopBarMenus.tsx',
    ]) {
      assert.ok(lineCount(file) < 350, `${file} has ${lineCount(file)} lines`)
    }
  })
})
