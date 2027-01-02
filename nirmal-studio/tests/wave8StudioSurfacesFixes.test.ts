import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { after, before, describe, it } from 'node:test'
import { createServer } from 'vite'

import type { ConvertStageSettings } from '../src/components/ConvertStageCard.tsx'
import type { UpdateCheckResult } from '../src/lib/updaterClient.ts'

const root = new URL('../', import.meta.url)
const readSource = (path: string) => readFileSync(new URL(path, root), 'utf8')
const lineCount = (path: string) => readSource(path).replace(/\r?\n$/, '').split(/\r?\n/).length

let server: Awaited<ReturnType<typeof createServer>>

before(async () => {
  server = await createServer({
    root: new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'),
    logLevel: 'silent',
    appType: 'custom',
    server: { middlewareMode: true, hmr: false, ws: false },
  })
})

after(async () => {
  await server.close()
})

function makeSettings(overrides: Partial<ConvertStageSettings> = {}): ConvertStageSettings {
  return {
    preset: 'cinema_projector',
    codec: 'av1',
    bit_depth: 10,
    rate_mode: 'target_vmaf',
    target_vmaf: 95,
    target_size_mb: null,
    target_size_percent: null,
    crf: null,
    min_vmaf_floor: 93,
    encoder_preference: 'auto',
    audio_mode: 'aac_192k',
    deband: true,
    denoise: 'off',
    film_grain: 4,
    sharpen: 0,
    faststart: true,
    ...overrides,
  }
}

describe('W8-FE-01 / W8-FE-09: Convert stage Min VMAF draft and remembered bit depth', () => {
  it('renders the committed floor into a locally drafted field that commits on blur or Enter', async () => {
    const mod = await server.ssrLoadModule('/src/components/ConvertStageCard.tsx') as typeof import('../src/components/ConvertStageCard.tsx')
    const html = renderToStaticMarkup(createElement(mod.ConvertStageCard, {
      enabled: true,
      onToggle: () => undefined,
      // The floor is only offered in Target Size mode, where it bounds the size-driven encode.
      settings: makeSettings({ rate_mode: 'target_size', target_size_percent: 20, min_vmaf_floor: 93 }),
      onChange: () => undefined,
    }))
    assert.match(html, /id="[^"]*-vmaf-floor"[^>]*value="93"/)
    const src = readSource('src/components/ConvertStageCard.tsx')
    assert.match(src, /const \[vmafFloorDraft, setVmafFloorDraft\] = useState\(\(\) => String\(settings\.min_vmaf_floor\)\)/)
    assert.match(src, /\}, \[settings\.min_vmaf_floor\]\)/)
    assert.match(src, /onChange=\{\(event\) => setVmafFloorDraft\(event\.currentTarget\.value\)\}/)
    assert.match(src, /onBlur=\{commitVmafFloor\}/)
    assert.match(src, /onKeyDown=\{\(event\) => \{ if \(event\.key === 'Enter'\) commitVmafFloor\(\) \}\}/)
    assert.doesNotMatch(src, /onChange=\{\(event\) => patch\(\{ min_vmaf_floor/)
  })

  it('clamps a committed floor to [75, 99] in half-point steps, so typed values are never clamped per keystroke', async () => {
    const mod = await server.ssrLoadModule('/src/components/ConvertStageCard.tsx') as typeof import('../src/components/ConvertStageCard.tsx')
    assert.equal(mod.updateConvertSettings(makeSettings(), { min_vmaf_floor: 93 }).min_vmaf_floor, 93)
    assert.equal(mod.updateConvertSettings(makeSettings(), { min_vmaf_floor: 120 }).min_vmaf_floor, 99)
    assert.equal(mod.updateConvertSettings(makeSettings(), { min_vmaf_floor: 60 }).min_vmaf_floor, 75)
    assert.equal(mod.updateConvertSettings(makeSettings(), { min_vmaf_floor: 92.6 }).min_vmaf_floor, 92.5)
  })

  it('keeps the user 10-bit choice across AV1 -> H.264 -> AV1, while H.264 output stays 8-bit', async () => {
    const mod = await server.ssrLoadModule('/src/components/ConvertStageCard.tsx') as typeof import('../src/components/ConvertStageCard.tsx')
    const av1 = makeSettings({ codec: 'av1', bit_depth: 10 })
    const h264 = mod.updateConvertSettings(av1, { codec: 'h264' })
    assert.equal(h264.bit_depth, 8, 'H.264 wire value is 8-bit')
    const back = mod.updateConvertSettings(h264, { codec: 'av1', bit_depth: 10 })
    assert.equal(back.bit_depth, 10)
    const html = renderToStaticMarkup(createElement(mod.ConvertStageCard, {
      enabled: true,
      onToggle: () => undefined,
      settings: h264,
      onChange: () => undefined,
    }))
    assert.match(html, /<select[^>]*id="[^"]*-bit-depth"[^>]*disabled=""/)
    const src = readSource('src/components/ConvertStageCard.tsx')
    assert.match(src, /const preferredBitDepth = useRef<ConvertBitDepth>\(settings\.codec === 'h264' \? 10 : settings\.bit_depth\)/)
    assert.match(src, /if \(settings\.codec !== 'h264'\) preferredBitDepth\.current = settings\.bit_depth/)
    assert.match(src, /patch\(codec === 'h264' \? \{ codec \} : \{ codec, bit_depth: preferredBitDepth\.current \}\)/)
    assert.match(src, /value=\{String\(isH264 \? 8 : settings\.bit_depth\)\}/)
  })
})

describe('W8-FE-02 / W8-FE-03: PaintSurface stroke capacity and pointer ownership', () => {
  it('raises the stored sample cap to 20000 and keeps a live tail once it is full', () => {
    const src = readSource('src/paint/PaintSurface.tsx')
    assert.match(src, /const MAX_POINTS = 20000/)
    assert.doesNotMatch(src, /const MAX_POINTS = 2000\b/)
    assert.match(src, /points\[points\.length - 1\] = \[at\.x, at\.y\]/)
  })

  it('ignores a second touch or pen contact so it never discards an active stroke', () => {
    const src = readSource('src/paint/PaintSurface.tsx')
    assert.match(src, /if \(!active \|\| event\.button !== 0 \|\| drawing\.current\) return/)
    assert.match(src, /if \(points && event\.pointerId !== strokePointer\.current\) return/)
    assert.match(src, /if \(!points \|\| \(event && event\.pointerId !== strokePointer\.current\)\) return/)
  })
})

describe('W8-FE-04 / W8-FE-12: Media bin recovers probes and dedupes browser files', () => {
  it('clears transient probe errors when the Core session token or port changes', () => {
    const src = readSource('src/layout/MediaBinSidebar.tsx')
    assert.match(src, /setErrors\(\(previous\) => \(Object\.keys\(previous\)\.length \? \{\} : previous\)\)/)
    assert.match(src, /\}, \[connection\.sessionToken, connection\.port\]\)/)
    assert.ok(lineCount('src/layout/MediaBinSidebar.tsx') < 350, 'MediaBinSidebar.tsx must stay under 350 LOC')
  })

  it('selects an existing clip for a re-picked file matched by name and size instead of staging a duplicate', () => {
    const src = readSource('src/layout/MediaBinSidebar.tsx')
    assert.match(src, /const matchOf = \(file: File\) => bin\.find\(\(item\) => item\.name === file\.name && item\.sizeBytes === file\.size\)/)
    assert.match(src, /const fresh = files\.filter\(\(file\) => !matchOf\(file\)\)/)
    assert.match(src, /const target = added\[0\] \?\? reused/)
    assert.match(src, /const added = stageBrowserFiles\(fresh, connection\)/)
    assert.match(src, /setNotice\(added\.length > 0 \? `Staged \$\{added\.length\} of \$\{files\.length\} file\(s\) for the bin\.`/)
  })
})

describe('W8-FE-05: transport shortcuts stand down behind open modals', () => {
  it('returns early from the transport keydown handler while an aria-modal dialog is open', () => {
    const src = readSource('src/editor/TimelineStrip.tsx')
    const defaultGuard = src.indexOf('if (event.defaultPrevented) return')
    const modalGuard = src.indexOf('if (document.querySelector(\'[aria-modal="true"]\')) return')
    const resolve = src.indexOf('resolveTransportShortcut({')
    assert.ok(defaultGuard > 0 && modalGuard > defaultGuard && resolve > modalGuard, 'modal guard must sit between the defaultPrevented guard and the shortcut lookup')
  })

  it('keeps the mute toggle locked strings and stays under the 350-line cap', () => {
    const src = readSource('src/editor/TimelineStrip.tsx')
    assert.match(src, /aria-label="Mute audio"\s*\n\s*aria-pressed=\{muted\}/)
    assert.ok(lineCount('src/editor/TimelineStrip.tsx') < 350, 'TimelineStrip.tsx must stay under 350 LOC')
  })
})

describe('W8-FE-06: version history stays visible once the update banner is snoozed or dismissed', () => {
  const available: UpdateCheckResult = {
    status: 'update_available',
    current_version: '2.0.4',
    target_version: '2.0.5',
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
  }

  it('renders the version history fallback while the banner is snoozed, and hides it while the banner is shown', async () => {
    const mod = await server.ssrLoadModule('/src/drawers/PreferencesModal.tsx') as typeof import('../src/drawers/PreferencesModal.tsx')
    const base = {
      open: true,
      onClose: () => undefined,
      manifestUrl: '',
      onSaveManifestUrl: () => undefined,
      autoCheckEnabled: false,
      onAutoCheckChange: () => undefined,
      onCheckForUpdates: () => undefined,
      updateMessage: null,
      allowCpuFallback: false,
      onAllowCpuFallbackChange: () => undefined,
    }
    const shown = renderToStaticMarkup(createElement(mod.PreferencesModal, {
      ...base,
      updateBanner: { checkResult: available, updateState: null },
    }))
    assert.match(shown, /nrm-update-banner/)
    assert.doesNotMatch(shown, /full version history/)

    const snoozed = renderToStaticMarkup(createElement(mod.PreferencesModal, {
      ...base,
      updateBanner: {
        checkResult: available,
        updateState: { snoozed_version: '2.0.5', snoozed_until: '2999-01-01T00:00:00.000Z' },
      },
    }))
    assert.doesNotMatch(snoozed, /nrm-update-banner/)
    assert.match(snoozed, /full version history/)
  })

  it('wraps the banner callbacks so a snooze or dismiss hides the banner and reveals the fallback', () => {
    const src = readSource('src/drawers/PreferencesModal.tsx')
    assert.match(src, /onSnoozed: \(state, version\) => \{\s*setBannerHiddenFor\(version\)\s*updateBanner\.onSnoozed\?\.\(state, version\)/)
    assert.match(src, /onDismissed: \(\) => \{\s*setBannerHiddenFor\(bannerVersion\)\s*updateBanner\.onDismissed\?\.\(\)/)
    assert.match(src, /\{banner \? <UpdateNotificationBanner \{\.\.\.banner\} defaultExpanded \/> : null\}/)
    assert.match(src, /\{!bannerShown \? \(/)
    assert.ok(lineCount('src/drawers/PreferencesModal.tsx') < 350, 'PreferencesModal.tsx must stay under 350 LOC')
  })
})

describe('W8-FE-08: an armed overnight Cancel expires', () => {
  it('lapses the armed Cancel after 5 seconds and clears the timer on action or unmount', () => {
    const src = readSource('src/drawers/OvernightQueueDrawer.tsx')
    assert.match(src, /const CONFIRM_CANCEL_MS = 5000/)
    assert.match(src, /if \(!confirmCancel\) return undefined\s*const timer = setTimeout\(\(\) => setConfirmCancel\(null\), CONFIRM_CANCEL_MS\)\s*return \(\) => clearTimeout\(timer\)\s*\}, \[confirmCancel\]\)/)
    assert.ok(lineCount('src/drawers/OvernightQueueDrawer.tsx') < 350, 'OvernightQueueDrawer.tsx must stay under 350 LOC')
  })

  it('keeps the confirm-cancel effect ahead of the closed-drawer early return', () => {
    const src = readSource('src/drawers/OvernightQueueDrawer.tsx')
    const effect = src.indexOf('CONFIRM_CANCEL_MS)')
    const earlyReturn = src.indexOf('if (!open) {')
    assert.ok(effect > 0 && earlyReturn > effect, 'hooks must run before the early return')
  })
})

describe('W8-FE-11: the compare loupe stops spinning on still images', () => {
  it('runs its frame loop only for a video source and repaints stills on move, viewport change and load', () => {
    const src = readSource('src/compare/CompareOverlay.tsx')
    assert.match(src, /if \(source instanceof HTMLVideoElement\) raf = requestAnimationFrame\(render\)/)
    assert.doesNotMatch(src, /raf = requestAnimationFrame\(render\)\s*\n\s*return/)
    assert.match(src, /const unsubscribeViewport = viewport\.subscribe\(schedule\)/)
    assert.match(src, /image\.onload = \(\) => \{ if \(current\) \{ ref\.current = image; onLoad\(\) \} \}/)
    assert.match(src, /loupeRepaint\.current = schedule/)
  })
})
