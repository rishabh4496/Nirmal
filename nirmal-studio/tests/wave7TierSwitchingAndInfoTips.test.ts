import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { describe, it } from 'node:test'

import {
  clampToRange,
  computeInfoTipPlacement,
  INFOTIP_ARROW_INSET,
  INFOTIP_GAP,
  INFOTIP_MARGIN,
} from '../src/components/infoTipPlacement.ts'
import {
  encodeInstantFrameBinaryPacket,
  InstantFrameSessionClient,
  parseInstantFrameBinaryPacket,
  PREVIEW_WS_PATH,
  type InstantFrameDelivered,
  type InstantFrameRequestInput,
  type InstantFrameSocketLike,
  type ObjectUrlManagerLike,
} from '../src/lib/previewClient.ts'
import type { CoreConnection } from '../src/lib/coreClient.ts'
import type { InstantFrameWsResponseHeader } from '../src/lib/telemetry_types.ts'
import { engineChipLabel, getStudioGuidance, modelGuideKey, STUDIO_GUIDANCE, type StudioGuideKey } from '../src/lib/studioGuidance.ts'
import {
  liveSelection,
  pinnableForView,
  visibleLayers,
  type PinnableResult,
  type PreviewView,
} from '../src/stage/useInstantFrameBridge.ts'
import { onInstantFrameRequest, requestInstantFrame } from '../src/stage/transport.ts'

const root = new URL('../', import.meta.url)
const readSource = (path: string) => readFileSync(new URL(path, root), 'utf8')
const lineCount = (path: string) => readSource(path).replace(/\r?\n$/, '').split(/\r?\n/).length

const TOKEN = 'wave7-preview-session-token'
const CONNECTED: CoreConnection = { connected: true, port: 43160, sessionToken: TOKEN, statusMessage: 'connected' }
const REQUEST: InstantFrameRequestInput = {
  path: 'F:\\clip.mp4',
  media_kind: 'video',
  frame_index: 3,
  render_mode: 'demosaic',
  coverage_mode: 'auto_spans',
  tiers: [1, 2],
}

function makeHeader(overrides: Partial<InstantFrameWsResponseHeader> & Record<string, unknown> = {}) {
  return {
    type: 'preview.frame',
    request_seq: 1,
    tier: 1,
    frame_index: 3,
    width: 320,
    height: 240,
    mime_type: 'image/webp',
    elapsed_ms: 12.5,
    gpu_rung: 'RUNG_3_PYTORCH_CUDA_FP16',
    temporal_window_used: 1,
    cancelled: false,
    ...overrides,
  } as InstantFrameWsResponseHeader
}

const HINTS = {
  engine_used: 'kiyo-v4',
  detected_regions: 3,
  fallback_used: true,
  preview_note: 'Coverage fell back to full frame',
}

// ---------------------------------------------------------------------------
// Placement
// ---------------------------------------------------------------------------

describe('InfoTip placement', () => {
  const viewport = { width: 1000, height: 700 }
  const popover = { width: 300, height: 200 }

  it('clamps values into range and lets the minimum win an empty range', () => {
    assert.equal(clampToRange(5, 0, 10), 5)
    assert.equal(clampToRange(-3, 0, 10), 0)
    assert.equal(clampToRange(42, 0, 10), 10)
    assert.equal(clampToRange(7, 20, 10), 20)
  })

  it('opens below the trigger with the gap when there is room', () => {
    const anchor = { left: 400, top: 100, width: 20, height: 20 }
    const placement = computeInfoTipPlacement({ anchor, popover, viewport })
    assert.equal(placement.side, 'bottom')
    assert.equal(placement.top, anchor.top + anchor.height + INFOTIP_GAP)
  })

  it('flips above when the trigger sits near the bottom edge', () => {
    const anchor = { left: 400, top: 640, width: 20, height: 20 }
    const placement = computeInfoTipPlacement({ anchor, popover, viewport })
    assert.equal(placement.side, 'top')
    assert.equal(placement.top, anchor.top - INFOTIP_GAP - popover.height)
    assert.ok(placement.top >= INFOTIP_MARGIN)
  })

  it('keeps the popover inside the viewport margins at both horizontal edges', () => {
    const leftEdge = computeInfoTipPlacement({ anchor: { left: 0, top: 100, width: 10, height: 10 }, popover, viewport })
    assert.equal(leftEdge.left, INFOTIP_MARGIN)
    const rightEdge = computeInfoTipPlacement({ anchor: { left: 995, top: 100, width: 10, height: 10 }, popover, viewport })
    assert.equal(rightEdge.left, viewport.width - popover.width - INFOTIP_MARGIN)
  })

  it('keeps the arrow clear of the popover corners', () => {
    const leftEdge = computeInfoTipPlacement({ anchor: { left: 0, top: 100, width: 4, height: 4 }, popover, viewport })
    assert.equal(leftEdge.arrowLeft, INFOTIP_ARROW_INSET)
    const rightEdge = computeInfoTipPlacement({ anchor: { left: 990, top: 100, width: 4, height: 4 }, popover, viewport })
    assert.equal(rightEdge.arrowLeft, popover.width - INFOTIP_ARROW_INSET)
  })
})

// ---------------------------------------------------------------------------
// Popover contrast across the five Optical themes
// ---------------------------------------------------------------------------

const THEMES = ['reference-obsidian', 'prism-caustics', 'anamorphic-bokeh', 'pixel-dissolve-lattice', 'frosted-silica'] as const

function parseThemeTokens(css: string): Map<string, Record<string, string>> {
  const blocks = new Map<string, Record<string, string>>()
  for (const match of css.matchAll(/\.op-infotip-pop\[data-optical-theme='([a-z-]+)'\]\s*\{([^}]*)\}/g)) {
    const tokens: Record<string, string> = {}
    for (const token of match[2]!.matchAll(/--op-infotip-([a-z-]+):\s*(#[0-9a-fA-F]{6})/g)) {
      tokens[token[1]!] = token[2]!
    }
    blocks.set(match[1]!, tokens)
  }
  return blocks
}

function luminance(hex: string): number {
  const channel = (offset: number) => {
    const v = parseInt(hex.slice(offset, offset + 2), 16) / 255
    return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4
  }
  return 0.2126 * channel(1) + 0.7152 * channel(3) + 0.0722 * channel(5)
}

function contrast(a: string, b: string): number {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x) as [number, number]
  return (hi + 0.05) / (lo + 0.05)
}

describe('InfoTip popover contrast (WCAG AA)', () => {
  const blocks = parseThemeTokens(readSource('src/styles/infotip.css'))

  it('defines an explicit token block for every Optical theme', () => {
    for (const theme of THEMES) {
      assert.ok(blocks.has(theme), `missing .op-infotip-pop[data-optical-theme='${theme}'] block`)
    }
  })

  for (const theme of THEMES) {
    it(`meets 4.5:1 for every text pair in ${theme}`, () => {
      const tokens = blocks.get(theme)!
      const pairs: Array<[string, string]> = [
        ['ink', 'bg'],
        ['muted', 'bg'],
        ['badge-ink', 'badge-bg'],
        ['chip-ink', 'chip-bg'],
      ]
      for (const [fg, bg] of pairs) {
        const fgHex = tokens[fg]
        const bgHex = tokens[bg]
        assert.ok(fgHex && bgHex, `${theme} is missing --op-infotip-${fg} or --op-infotip-${bg}`)
        const ratio = contrast(fgHex, bgHex)
        assert.ok(ratio >= 4.5, `${theme} ${fg} on ${bg} is ${ratio.toFixed(2)}:1, below 4.5:1`)
      }
    })
  }
})

// ---------------------------------------------------------------------------
// Guidance dictionary
// ---------------------------------------------------------------------------

const REQUIRED_KEYS: StudioGuideKey[] = [
  'stage.source', 'stage.tier1', 'stage.tier2', 'stage.pin', 'stage.compare', 'stage.loupe', 'stage.brush', 'stage.region', 'stage.zoom', 'stage.gpuRung',
  'layout.menu', 'layout.balanced', 'layout.focus', 'layout.cinema', 'layout.tuning',
  'panel.bin', 'panel.deck', 'panel.timeline',
  'scene.effects', 'scene.motion', 'scene.intensity', 'scene.lite',
  'theme.menu', 'theme.reference-obsidian', 'theme.prism-caustics', 'theme.anamorphic-bokeh', 'theme.pixel-dissolve-lattice', 'theme.frosted-silica',
  'deck.presets', 'deck.performance', 'deck.destination',
  'preset.fast_clean', 'preset.balanced_studio', 'preset.cinema_archival',
  'coverage.mode', 'coverage.sensitivity', 'coverage.propagation',
  'models.restoration', 'models.blur', 'models.upscale',
  'model.kiyo-v4', 'model.kiyo-ltx-v1.2', 'model.restormer-defocus', 'model.restormer-motion',
  'model.fast.span', 'model.fast.realplksr', 'model.fast.realesrgan-x4plus',
  'model.seedvr2-3b', 'model.flashvsr-plus', 'model.rfdetr-seg-medium', 'model.gfpgan', 'model.codeformer', 'model.gpen',
  'face.section', 'face.restore', 'face.restorer', 'face.identityLock', 'face.nonCommercial', 'face.fidelity', 'face.reference',
  'lora.section', 'lora.strength',
  'tune.section', 'tune.ltxStrength', 'tune.ltxWindow', 'tune.rescue', 'tune.blurBackend',
  'upscale.section', 'upscale.factor', 'upscale.quality', 'upscale.tile',
  'splice.section', 'splice.mode', 'splice.strictRevert',
  'pref.cpuFallback', 'pref.vramCap', 'pref.autoUpdate', 'pref.updateManifest',
  'hub.weightRoots', 'hub.section', 'hub.adopt', 'hub.license',
  'convert.card', 'convert.presets', 'convert.rateMode', 'convert.vmaf', 'convert.vmafFloor', 'convert.crf', 'convert.codec',
  'convert.bitDepth', 'convert.encoder', 'convert.audio', 'convert.denoise', 'convert.filmGrain', 'convert.sharpen', 'convert.deband',
  'convert.faststart', 'convert.advanced',
  'model.faster-whisper-tiny', 'model.faster-whisper-base', 'model.faster-whisper-small', 'model.faster-whisper-medium', 'model.faster-whisper-large-v3-turbo',
  'subtitles.section', 'subtitles.toggle', 'subtitles.checkpoint', 'subtitles.device', 'subtitles.task', 'subtitles.vad', 'subtitles.srt', 'subtitles.container',
  'output.section', 'output.plan', 'output.container', 'output.smartSplice', 'also.run',
]

describe('studio guidance dictionary', () => {
  it('covers every key the InfoTips reference', () => {
    for (const key of REQUIRED_KEYS) {
      assert.ok(key in STUDIO_GUIDANCE, `missing guidance for ${key}`)
    }
  })

  it('fills every guidance field with non-empty text', () => {
    for (const [key, entry] of Object.entries(STUDIO_GUIDANCE)) {
      assert.ok(entry.title.trim().length > 0, `${key} has no title`)
      assert.ok(entry.whatItDoes.trim().length > 0, `${key} has no whatItDoes`)
      assert.ok(entry.clipEffect.trim().length > 0, `${key} has no clipEffect`)
      assert.ok(entry.recommendation.trim().length > 0, `${key} has no recommendation`)
    }
  })

  it('maps hub model ids to their guidance and ignores unknown ids', () => {
    assert.equal(modelGuideKey('fast.span'), 'model.fast.span')
    assert.equal(modelGuideKey('kiyo-v4'), 'model.kiyo-v4')
    assert.equal(modelGuideKey('no-such-model'), undefined)
    assert.equal(getStudioGuidance('model.gpen').title.length > 0, true)
  })

  it('shortens engine ids to display labels and passes unknown ids through', () => {
    assert.equal(engineChipLabel('kiyo-v4'), 'Kiyo v4')
    assert.ok(engineChipLabel('fast.span').includes('SPAN'))
    assert.equal(engineChipLabel('unlisted-engine'), 'unlisted-engine')
  })
})

// ---------------------------------------------------------------------------
// Optional header hints on Instant Frame packets
// ---------------------------------------------------------------------------

describe('Instant Frame header hints', () => {
  it('parses engine, region, fallback and note hints when the core sends them', () => {
    const packet = encodeInstantFrameBinaryPacket(makeHeader({ ...HINTS } as never), new Uint8Array([1, 2, 3]))
    const parsed = parseInstantFrameBinaryPacket(packet)
    assert.equal(parsed.ok, true)
    if (parsed.ok) {
      assert.equal(parsed.value.header.engine_used, 'kiyo-v4')
      assert.equal(parsed.value.header.detected_regions, 3)
      assert.equal(parsed.value.header.fallback_used, true)
      assert.equal(parsed.value.header.preview_note, 'Coverage fell back to full frame')
    }
  })

  it('still parses packets that omit the hints and adds no hint keys', () => {
    const parsed = parseInstantFrameBinaryPacket(encodeInstantFrameBinaryPacket(makeHeader(), new Uint8Array([9])))
    assert.equal(parsed.ok, true)
    if (parsed.ok) {
      for (const key of ['engine_used', 'detected_regions', 'fallback_used', 'preview_note']) {
        assert.equal(key in parsed.value.header, false, `${key} must be absent when the core omits it`)
      }
    }
  })
})

// ---------------------------------------------------------------------------
// Session client: cancelled sequences and delivered hints
// ---------------------------------------------------------------------------

class FakeInstantFrameSocket implements InstantFrameSocketLike {
  static instances: FakeInstantFrameSocket[] = []
  binaryType = 'blob'
  readyState = 0
  readonly sent: Array<string | ArrayBuffer | Uint8Array> = []
  readonly url: string
  private readonly listeners = new Map<string, Set<(...args: unknown[]) => void>>()

  constructor(url: string) {
    this.url = url
    FakeInstantFrameSocket.instances.push(this)
  }

  addEventListener(type: string, listener: (...args: unknown[]) => void): void {
    const set = this.listeners.get(type) ?? new Set()
    set.add(listener)
    this.listeners.set(type, set)
  }

  removeEventListener(type: string, listener: (...args: unknown[]) => void): void {
    this.listeners.get(type)?.delete(listener)
  }

  send(data: string | ArrayBuffer | Uint8Array): void {
    this.sent.push(data)
  }

  close(): void {
    this.readyState = 3
  }

  emit(type: string, payload?: unknown): void {
    if (type === 'open') this.readyState = 1
    for (const fn of Array.from(this.listeners.get(type) ?? [])) fn(payload)
  }
}

function fakeUrlManager(): ObjectUrlManagerLike & { created: string[] } {
  const created: string[] = []
  let id = 0
  return {
    created,
    createObjectURL: () => {
      id += 1
      const url = `blob:wave7/${id}`
      created.push(url)
      return url
    },
    revokeObjectURL: () => undefined,
  }
}

const settle = () => new Promise<void>((resolve) => setTimeout(resolve, 0))

describe('InstantFrameSessionClient cancelled sequences and hints', () => {
  it('drops a late frame for a cancelled seq without creating an object URL, then delivers the next seq with hints', async () => {
    FakeInstantFrameSocket.instances = []
    const urls = fakeUrlManager()
    const delivered: InstantFrameDelivered[] = []
    const errors: Array<{ code: string }> = []
    const client = new InstantFrameSessionClient({
      connection: CONNECTED,
      webSocketImpl: FakeInstantFrameSocket,
      urlImpl: urls,
      enableHttpFallback: false,
      onTier1Frame: (frame) => delivered.push(frame),
      onError: (error) => errors.push(error),
    })

    const seqCancelled = client.requestFrame(REQUEST)
    const ws = FakeInstantFrameSocket.instances[0]!
    assert.equal(ws.url, `ws://127.0.0.1:${CONNECTED.port}${PREVIEW_WS_PATH}`)
    ws.emit('open')
    ws.emit('message', { data: JSON.stringify({ type: 'auth.ok', session_id: 'wave7-session' }) })

    client.cancel(seqCancelled)
    ws.emit('message', {
      data: encodeInstantFrameBinaryPacket(makeHeader({ request_seq: seqCancelled, ...HINTS } as never), new Uint8Array([1, 2])).buffer,
    })
    await settle()
    assert.equal(delivered.length, 0, 'a frame for a cancelled seq must not be delivered')
    assert.equal(urls.created.length, 0, 'a cancelled frame must not allocate an object URL')

    const seqLive = client.requestFrame(REQUEST)
    ws.emit('message', {
      data: encodeInstantFrameBinaryPacket(makeHeader({ request_seq: seqLive, ...HINTS } as never), new Uint8Array([3, 4])).buffer,
    })
    await settle()
    assert.equal(delivered.length, 1)
    assert.equal(delivered[0]?.engineUsed, 'kiyo-v4')
    assert.equal(delivered[0]?.detectedRegions, 3)
    assert.equal(delivered[0]?.fallbackUsed, true)
    assert.equal(delivered[0]?.previewNote, 'Coverage fell back to full frame')
    assert.equal(urls.created.length, 1)
    assert.deepEqual(errors, [])
    client.close()
  })

  it('reports null and false for hint fields the core leaves out', async () => {
    FakeInstantFrameSocket.instances = []
    const delivered: InstantFrameDelivered[] = []
    const client = new InstantFrameSessionClient({
      connection: CONNECTED,
      webSocketImpl: FakeInstantFrameSocket,
      urlImpl: fakeUrlManager(),
      enableHttpFallback: false,
      onTier1Frame: (frame) => delivered.push(frame),
    })
    const seq = client.requestFrame(REQUEST)
    const ws = FakeInstantFrameSocket.instances[0]!
    ws.emit('open')
    ws.emit('message', { data: JSON.stringify({ type: 'auth.ok', session_id: 'wave7-session-2' }) })
    ws.emit('message', { data: encodeInstantFrameBinaryPacket(makeHeader({ request_seq: seq }), new Uint8Array([5])).buffer })
    await settle()
    assert.equal(delivered.length, 1)
    assert.equal(delivered[0]?.engineUsed, null)
    assert.equal(delivered[0]?.detectedRegions, null)
    assert.equal(delivered[0]?.fallbackUsed, false)
    assert.equal(delivered[0]?.previewNote, null)
    client.close()
  })
})

// ---------------------------------------------------------------------------
// Tier request plumbing and pure view helpers
// ---------------------------------------------------------------------------

describe('tier requests and view selection', () => {
  it('passes requested tiers to every listener and stops after unsubscribe', () => {
    const received: Array<readonly number[] | undefined> = []
    const unsubscribe = onInstantFrameRequest((tiers) => received.push(tiers))
    requestInstantFrame([2])
    requestInstantFrame()
    unsubscribe()
    requestInstantFrame([1])
    assert.deepEqual(received, [[2], undefined])
  })

  const meta = (overrides: Partial<{ selectedView: PreviewView; tier1Url: string | null; tier2Url: string | null }>) => ({
    selectedView: 'auto' as PreviewView,
    tier1Url: 'blob:t1',
    tier2Url: 'blob:t2',
    ...overrides,
  })

  it('shows Tier 2 in auto once it exists and Tier 1 until then', () => {
    assert.deepEqual(liveSelection(meta({})), { url: 'blob:t2', tier: 2 })
    assert.deepEqual(liveSelection(meta({ tier2Url: null })), { url: 'blob:t1', tier: 1 })
  })

  it('shows Tier 1 only in the tier1 view and nothing in the source view', () => {
    assert.deepEqual(liveSelection(meta({ selectedView: 'tier1' })), { url: 'blob:t1', tier: 1 })
    assert.deepEqual(liveSelection(meta({ selectedView: 'source' })), { url: null, tier: null })
    assert.deepEqual(visibleLayers(meta({ selectedView: 'tier1' })), { tier1Url: 'blob:t1', tier2Url: null })
    assert.deepEqual(visibleLayers(meta({ selectedView: 'source' })), { tier1Url: null, tier2Url: null })
    assert.deepEqual(visibleLayers(meta({ selectedView: 'tier2' })), { tier1Url: 'blob:t1', tier2Url: 'blob:t2' })
  })

  it('pins the result the selected view shows', () => {
    const tier1 = { url: 'blob:t1' } as unknown as InstantFrameDelivered
    const tier2 = { url: 'blob:t2' } as unknown as InstantFrameDelivered
    const result = { tier1, tier2 } as unknown as PinnableResult
    assert.equal(pinnableForView(result, 'source'), null)
    assert.equal(pinnableForView(result, 'tier1'), tier1)
    assert.equal(pinnableForView(result, 'tier2'), tier2)
    assert.equal(pinnableForView(result, 'auto'), tier2)
    const tier1Only = { tier1, tier2: null } as unknown as PinnableResult
    assert.equal(pinnableForView(tier1Only, 'auto'), tier1)
    assert.equal(pinnableForView(tier1Only, 'tier2'), null)
  })
})

// ---------------------------------------------------------------------------
// Wiring and layout checks
// ---------------------------------------------------------------------------

describe('Wave 7 FIX-5 wiring', () => {
  it('renders Source, Tier 1 and Tier 2 as pressable HUD buttons with InfoTips beside them', () => {
    const source = readSource('src/stage/StageChrome.tsx')
    assert.ok(source.includes('className="op-step op-step-btn"'))
    assert.ok(source.includes('aria-pressed'))
    assert.ok(source.includes('selectPreviewView(step.view)'))
    assert.ok(source.includes('<InfoTip info='))
  })

  it('carries the required amber hints verbatim', () => {
    const source = readSource('src/stage/StageChrome.tsx')
    assert.ok(source.includes('0 regions detected — switch Coverage to Full Frame or paint with Brush'))
    assert.ok(source.includes('Tier 2 failed — showing Tier 1'))
  })

  it('keeps exactly one role="status" region in the stage chrome', () => {
    const source = readSource('src/stage/StageChrome.tsx')
    assert.equal(source.split('role="status"').length - 1, 1)
  })

  it('imports the InfoTip stylesheet from the global index', () => {
    assert.match(readSource('src/index.css'), /@import\s+["']\.\/styles\/infotip\.css["']/)
  })

  it('renders the InfoTip trigger and popover with the required ARIA contract', () => {
    const source = readSource('src/components/InfoTip.tsx')
    assert.ok(source.includes('aria-label={`Info: ${guide.title}`}'))
    assert.ok(source.includes('aria-haspopup="dialog"'))
    assert.ok(source.includes('aria-expanded'))
    assert.ok(source.includes('createPortal'))
    assert.ok(source.includes('role="dialog"'))
  })

  it('keeps the brief-capped files under 350 lines', () => {
    for (const path of [
      'src/deck/SpecialistDeck.tsx',
      'src/deck/LoraSection.tsx',
      'src/drawers/ModelHubDrawer.tsx',
      'src/drawers/ModelHubCardList.tsx',
    ]) {
      assert.ok(lineCount(path) < 350, `${path} has ${lineCount(path)} lines, cap is 350`)
    }
  })
})
