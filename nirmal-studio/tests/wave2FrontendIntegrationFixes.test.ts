/**
 * Wave 2 frontend and integration fixes (W2-FE-01..04, W2-INT-02/04/07/08/11, W2-FE-07..13).
 * Behavior is checked through the real modules. Wiring in the large components is checked against
 * their source, the same way the other FE regression suites guard Scene and the deck.
 */
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { afterEach, beforeEach, describe, it } from 'node:test'
import { createServer } from 'vite'

import { browserFileExtension, browserMediaKind, isBrowserOnlyPath, stageBrowserFiles } from '../src/stage/browserStaging.ts'
import { buildInstantFrameRequest } from '../src/stage/useInstantFrameBridge.ts'
import { INITIAL_QUEUE_STATE, queueStore } from '../src/stores/queueStore.ts'
import { stageStore } from '../src/stores/stageStore.ts'
import { INITIAL_THEME_STATE, themeActions, themeStore } from '../src/stores/themeStore.ts'
import { restoreStillImageV2 } from '../src/lib/upscaleApiV2.ts'
import type { MediaBinItem } from '../src/contracts/opticalStudioContract.ts'
import type { CoreConnection } from '../src/lib/coreClient.ts'

const STUDIO_ROOT = fileURLToPath(new URL('..', import.meta.url))
const readSource = (relative: string) => readFileSync(join(STUDIO_ROOT, relative), 'utf8')
/** Physical lines, not counting the empty string after a trailing newline. */
const lineCount = (relative: string) => {
  const text = readSource(relative)
  return text.split(/\r?\n/).length - (text.endsWith('\n') ? 1 : 0)
}

async function withStudioServer<T>(fn: (server: Awaited<ReturnType<typeof createServer>>) => Promise<T>): Promise<T> {
  const server = await createServer({
    root: STUDIO_ROOT.replace(/[\\/]+$/, ''),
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

const DISCONNECTED: CoreConnection = {
  connected: false, port: null, sessionToken: null, statusMessage: 'offline',
} as unknown as CoreConnection

function videoItem(overrides: Partial<MediaBinItem> = {}): MediaBinItem {
  return {
    id: 'clip', path: 'F:\\Videos\\clip.mp4', name: 'clip.mp4', mediaKind: 'video',
    width: 1920, height: 1080, fps: 24, frameCount: 240, durationSeconds: 10, codec: 'h264',
    thumbnailUrl: null, sizeBytes: 1, ...overrides,
  }
}

/** A browser File whose `type` is empty, the way Chromium reports many MKV, TS and VOB files. */
const untypedFile = (name: string) => new File([new Uint8Array([1, 2, 3])], name, { type: '' })

describe('W2-INT-02 / W2-INT-08 / W2-INT-11: browser File staging', () => {
  const originalCreate = URL.createObjectURL
  beforeEach(() => {
    stageStore.setState({ mediaBin: [], activeMedia: null })
    let counter = 0
    URL.createObjectURL = (() => {
      counter += 1
      const url = `blob:wave2-test/${counter}`
      return url
    }) as typeof URL.createObjectURL
  })
  afterEach(() => {
    URL.createObjectURL = originalCreate
  })

  it('detects video by extension for every required container, even when File.type is empty', () => {
    for (const ext of ['mp4', 'mkv', 'mov', 'avi', 'webm', 'ts', 'm4v', 'mpg', 'mpeg', 'vob', 'flv']) {
      assert.equal(browserMediaKind(untypedFile(`scene.${ext}`)), 'video', `.${ext} must stage as video`)
    }
    assert.equal(browserFileExtension('Archive.TAR.MKV'), 'mkv')
    assert.equal(browserFileExtension('noext'), '')
  })

  it('detects still images by extension and falls back to the MIME type for unknown extensions', () => {
    assert.equal(browserMediaKind(untypedFile('frame.PNG')), 'image')
    assert.equal(browserMediaKind(new File([], 'capture.bin', { type: 'image/heic' })), 'image')
    assert.equal(browserMediaKind(new File([], 'capture.bin', { type: 'video/quicktime' })), 'video')
    assert.equal(browserMediaKind(untypedFile('notes.txt')), null)
  })

  it('stages picked files as blob: bin items that keep their bytes, and skips unsupported files', () => {
    const added = stageBrowserFiles([untypedFile('a.mkv'), untypedFile('readme.txt'), untypedFile('b.png')], DISCONNECTED)
    assert.deepEqual(added.map((item) => [item.name, item.mediaKind]), [['a.mkv', 'video'], ['b.png', 'image']])
    for (const item of added) {
      assert.match(item.path, /^blob:wave2-test\//)
      assert.equal(item.thumbnailUrl, item.path)
    }
    assert.equal(stageStore.getState().mediaBin.length, 2)
    assert.equal(added[0]!.sizeBytes, 3)
  })

  it('appends new files after the existing bin and never touches the active clip', () => {
    const existing = videoItem({ id: 'existing', path: 'F:\\Videos\\existing.mp4', name: 'existing.mp4' })
    stageStore.setState({ mediaBin: [existing], activeMedia: existing })
    stageBrowserFiles([untypedFile('new.webm')], DISCONNECTED)
    const bin = stageStore.getState().mediaBin
    assert.equal(bin[0]?.id, 'existing')
    assert.equal(bin[1]?.name, 'new.webm')
    assert.equal(stageStore.getState().activeMedia?.id, 'existing')
  })

  it('MediaBinSidebar skips blob: and data: paths when probing, and keys errors by id and path', () => {
    const src = readSource('src/layout/MediaBinSidebar.tsx')
    assert.match(src, /const probeKey = \(item: MediaBinItem\) => `\$\{item\.id\}:\$\{item\.path\}`/)
    assert.match(src, /isBrowserOnlyPath\(item\.path\)\) continue/)
    assert.match(src, /onPickBrowserFiles=\{addBrowserFiles\}/)
    assert.match(readSource('src/stage/browserStaging.ts'), /\/\^\(blob\|data\):\/i\.test\(path\)/)
    assert.equal(isBrowserOnlyPath('blob:wave2-test/1'), true)
    assert.equal(isBrowserOnlyPath('data:image/png;base64,AA'), true)
    assert.equal(isBrowserOnlyPath('F:\\Videos\\clip.mp4'), false)
    assert.ok(lineCount('src/layout/MediaBinSidebar.tsx') < 350, 'MediaBinSidebar.tsx must stay under 350 LOC')
  })

  it('OpticalStage and the dropzone use the shared staging helper instead of bare file names', () => {
    const stage = readSource('src/stage/OpticalStage.tsx')
    assert.match(stage, /stageBrowserFiles\(Array\.from\(fileList\), connection\)/)
    assert.doesNotMatch(stage, /uploadBrowserMediaToCore/)
    const dropzone = readSource('src/components/MediaDropzone.tsx')
    assert.match(dropzone, /onPickBrowserFiles\?: \(files: File\[\]\) => void/)
    assert.match(dropzone, /if \(onPickBrowserFiles\) \{\s*onPickBrowserFiles\(files\)/)
    assert.match(dropzone, /\.mpg,\.mpeg,\.vob/)
  })
})

describe('W2-INT-04 / W2-INT-07: Instant Frame request carries the batch settings', () => {
  beforeEach(() => {
    stageStore.setState({ activeMedia: videoItem(), mediaBin: [], manualStrokes: [], cropBox: null })
    queueStore.setState({ ...INITIAL_QUEUE_STATE })
  })

  it('serializes sensitivity, general restoration and performance mode from the queue', () => {
    queueStore.setState({
      sensitivity: 'aggressive',
      performanceMode: 'cinema',
      restoration: { ...INITIAL_QUEUE_STATE.restoration, restore_general_enabled: false },
    })
    const request = buildInstantFrameRequest('demosaic', [1])
    assert.equal(request?.sensitivity, 'aggressive')
    assert.equal(request?.performance_mode, 'cinema')
    assert.equal(request?.restore_general_enabled, false)
  })

  it('sends null, not a guess, when general restoration has no stored value', () => {
    queueStore.setState({ restoration: { ...INITIAL_QUEUE_STATE.restoration, restore_general_enabled: undefined as never } })
    assert.equal(buildInstantFrameRequest('demosaic', [1])?.restore_general_enabled, null)
  })
})

describe('W2-FE-02 / W2-FE-03 / W2-FE-04: scene, emblem and playhead wiring', () => {
  it('keys the Scene canvas by effect and Lite mode, and caches the last size in the frame loop', () => {
    const src = readSource('src/scene/Scene.tsx')
    assert.match(src, /key=\{`\$\{activeEffect\}-\$\{liteMode \? 'lite' : 'gl'\}`\}/)
    assert.match(src, /let lastW = 0/)
    assert.match(src, /if \(w !== lastW \|\| h !== lastH\) \{/)
    // setSize and the projection update must sit inside that guard, not run on every frame.
    const guarded = src.slice(src.indexOf('if (w !== lastW || h !== lastH)'), src.indexOf('gfx.renderer.setClearColor'))
    assert.match(guarded, /gfx\.renderer\.setSize\(w, h, false\)/)
    assert.match(guarded, /gfx\.camera\.updateProjectionMatrix\(\)/)
    assert.ok(lineCount('src/scene/Scene.tsx') < 350, 'Scene.tsx must stay under 350 LOC')
  })

  it('releases the StudioEmblem WebGL context with forceContextLoss before dispose, on both cleanup paths', () => {
    const src = readSource('src/components/StudioEmblem.tsx')
    const pairs = src.match(/renderer\?\.forceContextLoss\(\)\s*\n\s*renderer\?\.dispose\(\)/g) ?? []
    assert.equal(pairs.length, 2)
  })

  it('TopBar suspends the emblem WebGL only for Lite mode; inference pauses the loop instead', () => {
    const src = readSource('src/layout/TopBar.tsx')
    assert.match(src, /<StudioEmblem paused=\{emblemPaused\} suspendWebgl=\{liteMode\} \/>/)
    assert.doesNotMatch(src, /suspendWebgl=\{isProcessing/)
  })

  it('the transport key handler ignores events another handler already consumed', () => {
    const src = readSource('src/editor/TimelineStrip.tsx')
    const guard = src.indexOf('if (event.defaultPrevented) return')
    const resolve = src.indexOf('resolveTransportShortcut({')
    assert.ok(guard > 0 && resolve > guard, 'defaultPrevented guard must run before the shortcut is resolved')
  })
})

describe('W2-FE-01 / threeEffects modularization', () => {
  it('keeps threeEffects.ts under 450 LOC and threeShaderEffects.ts under the 500 LOC canvas target', () => {
    assert.ok(lineCount('src/scene/threeEffects.ts') < 450, 'threeEffects.ts must stay under 450 LOC')
    assert.ok(lineCount('src/scene/threeShaderEffects.ts') < 500, 'threeShaderEffects.ts must stay under 500 LOC')
  })

  it('re-exports the public symbols and builds every backdrop through the original import path', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/scene/threeEffects.ts')
      assert.equal(typeof mod.createThreeSceneEffect, 'function')
      for (const id of ['crystals', 'ribbons', 'tunnel', 'cubes', 'helix', 'galaxy'] as const) {
        const handle = mod.createThreeSceneEffect(id)
        assert.equal(handle.id, id)
        handle.dispose()
      }
    })
  })
})

describe('W2-INT-06 / W2-INT-11: stage build context and still-image request', () => {
  it('reads the crop frame corners as the x, y, width, height roi_box in the build context', async () => {
    await withStudioServer(async (server) => {
      const model = await server.ssrLoadModule('/src/deck/deckModel.tsx') as typeof import('../src/deck/deckModel.tsx')
      assert.deepEqual(model.cropCornersToRoiBox([0.1, 0.2, 0.5, 0.9]), [0.1, 0.2, 0.5 - 0.1, 0.9 - 0.2])
      assert.equal(model.cropCornersToRoiBox(null), null)
      const context = model.readBuildContext(true, {
        manualStrokes: [], propagateMode: 'none', cropBox: [0.25, 0.25, 0.75, 0.75],
      })
      assert.deepEqual(context.cropBox, [0.25, 0.25, 0.5, 0.5])
      assert.equal(model.readBuildContext(true, { manualStrokes: [], propagateMode: 'none', cropBox: null }).cropBox, null)
    })
  })

  it('sends roi_box on the still-image request and rejects a box outside the frame before any network call', async () => {
    const bodies: Array<Record<string, unknown>> = []
    const fetchImpl = (async (_url: unknown, init?: RequestInit) => {
      bodies.push(JSON.parse(String(init?.body)))
      return new Response(JSON.stringify({ job_id: 'still-1' }), { status: 200, headers: { 'Content-Type': 'application/json' } })
    }) as typeof fetch
    const config = { baseUrl: 'http://127.0.0.1:8765', token: 'test-token', fetchImpl }
    const base = {
      input_path: 'F:\\Images\\in.png',
      output_path: 'F:\\Images\\out.png',
      performance_mode: 'turbo_trt' as const,
      restore_general_enabled: true,
      face_enhancement_enabled: true,
      face_backend: 'auto' as const,
      face_identity_lock_enabled: false,
      allow_non_commercial_identity_models: false,
      output_format: 'lossless' as const,
    }

    const sent = await restoreStillImageV2(config, { ...base, roi_box: [0.1, 0.1, 0.5, 0.5] })
    assert.equal(sent.ok, true)
    assert.deepEqual(bodies.at(-1)?.roi_box, [0.1, 0.1, 0.5, 0.5])

    const before = bodies.length
    const rejected = await restoreStillImageV2(config, { ...base, roi_box: [0.9, 0.9, 0.5, 0.5] })
    assert.equal(rejected.ok, false)
    assert.equal(bodies.length, before, 'an out-of-frame box must not reach the network')
  })

  it('omits the optional still-image fields that were not set, because Core rejects unknown keys', async () => {
    const bodies: Array<Record<string, unknown>> = []
    const fetchImpl = (async (_url: unknown, init?: RequestInit) => {
      bodies.push(JSON.parse(String(init?.body)))
      return new Response('{}', { status: 200, headers: { 'Content-Type': 'application/json' } })
    }) as typeof fetch
    await restoreStillImageV2(
      { baseUrl: 'http://127.0.0.1:8765', token: 'test-token', fetchImpl },
      {
        input_path: 'F:\\Images\\in.png', output_path: 'F:\\Images\\out.png', performance_mode: 'balanced',
        restore_general_enabled: true, face_enhancement_enabled: false, face_backend: 'off',
        face_identity_lock_enabled: false, allow_non_commercial_identity_models: false, output_format: 'lossless',
        blur_backend: 'restormer_motion', upscale_enabled: true, upscale_model_id: 'fast.span', scale_factor: 2,
      },
    )
    const body = bodies[0] ?? {}
    assert.equal(body.blur_backend, 'restormer_motion')
    assert.equal(body.scale_factor, 2)
    for (const key of ['roi_box', 'lora_modules', 'reference_face_path', 'face_fidelity', 'restoration_model_id']) {
      assert.equal(key in body, false, `${key} must not be sent unless it is set`)
    }
  })
})

describe('W2-FE-07..13: tokens, drawers, deck, and theme store', () => {
  it('sets the Frosted Silica accent ink mix to 46% for WCAG AA contrast', () => {
    const src = readSource('src/styles/tokens.css')
    const silica = src.slice(src.indexOf("[data-optical-theme='frosted-silica']"), src.indexOf('Workflow mode spectral accents'))
    assert.match(silica, /--op-accent-ink-mix: 46%;/)
    assert.doesNotMatch(silica, /--op-accent-ink-mix: 52%/)
  })

  it('the terminal copy button reports a missing clipboard API instead of throwing', () => {
    const src = readSource('src/drawers/LiveTerminalDrawer.tsx')
    assert.match(src, /if \(!navigator\.clipboard\?\.writeText\) \{/)
  })

  it('the problem finder subscribes to a shallow slice of telemetry, not the whole heartbeat', () => {
    const src = readSource('src/drawers/ProblemFinderDrawer.tsx')
    assert.match(src, /useTelemetryStore\(\(s\) => \(\{/)
    assert.match(src, /\}\), shallowEqual\)/)
    assert.doesNotMatch(src, /useTelemetryStore\(\)/)
  })

  it('the specialist deck subscribes to one shallow stage slice and refreshes the license choice', () => {
    const src = readSource('src/deck/SpecialistDeck.tsx')
    assert.match(src, /const stage = useStageStore\(\(s\) => \(\{ manualStrokes: s\.manualStrokes, propagateMode: s\.propagateMode, cropBox: s\.cropBox \}\), shallowEqual\)/)
    assert.match(src, /const licenseOk = useLicenseAccepted\(\)/)
    assert.match(src, /readBuildContext\(licenseOk, stage\)/)
    assert.ok(lineCount('src/deck/SpecialistDeck.tsx') < 350, 'SpecialistDeck.tsx must stay under 350 LOC')
  })

  it('the face identity section warns when the lock has no reference image or frame', async () => {
    // Stores and component must come from the same Vite module graph, so the state is read by the render.
    await withStudioServer(async (server) => {
      const queue = await server.ssrLoadModule('/src/stores/queueStore.ts') as typeof import('../src/stores/queueStore.ts')
      const mod = await server.ssrLoadModule('/src/deck/FaceIdentitySection.tsx') as typeof import('../src/deck/FaceIdentitySection.tsx')
      const lock = { ...queue.INITIAL_QUEUE_STATE.faceIdentity, face_identity_lock_enabled: true }
      queue.queueStore.setState({ faceIdentity: { ...lock, reference_face_path: null, reference_frame_index: null } })
      assert.match(renderToStaticMarkup(createElement(mod.FaceIdentitySection)), /Identity lock needs a reference/)
      queue.queueStore.setState({ faceIdentity: { ...lock, reference_frame_index: 12 } })
      assert.doesNotMatch(renderToStaticMarkup(createElement(mod.FaceIdentitySection)), /Identity lock needs a reference/)
    })
  })

  it('resetting the theme keeps the Model Hub and Preferences overlays open', () => {
    themeStore.setState({ ...INITIAL_THEME_STATE, modelHubOpen: true, preferencesOpen: true, leftBinOpen: false })
    themeActions.reset()
    const state = themeStore.getState()
    assert.equal(state.modelHubOpen, true)
    assert.equal(state.preferencesOpen, true)
    assert.equal(state.leftBinOpen, INITIAL_THEME_STATE.leftBinOpen)
    themeStore.setState({ ...INITIAL_THEME_STATE })
  })
})

describe('W2-INT-06: multi-LoRA manifest and per-adapter strength support', () => {
  it('adds all verified manifest adapters with per-adapter strength without a single-adapter cap', () => {
    const src = readSource('src/deck/LoraSection.tsx')
    assert.doesNotMatch(src, /if \(enabledAdapters > 1\) \{/)
    assert.match(src, /for \(const adapter of descriptor\.adapters\)/)
    assert.match(src, /strength: adapter\.weight/)
  })
})
