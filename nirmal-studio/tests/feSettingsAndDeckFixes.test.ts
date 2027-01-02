/**
 * Regression tests for the FE-SET settings and deck fixes (S6 fe-settings-deck pass).
 * Each test names the FE-SET id it guards. Pure helpers are exercised directly; component
 * behavior is rendered through Vite's SSR loader, the same way the existing deck tests run.
 */
import assert from 'node:assert/strict'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { after, before, beforeEach, describe, it } from 'node:test'
import { createServer } from 'vite'

import type { BatchSummaryView } from '../src/components/upscale/types.ts'
import type { MediaBinItem } from '../src/contracts/opticalStudioContract.ts'
import type { WorkflowMode } from '../src/scene/themes.ts'

type Stores = typeof import('../src/stores/index.ts')
type Prefs = typeof import('../src/scene/scenePrefsStore.ts')
type DeckModel = typeof import('../src/deck/deckModel.tsx')
type DeckSubmit = typeof import('../src/deck/deckSubmit.tsx')
type RestorationPanels = typeof import('../src/deck/RestorationPanels.tsx')
type SpecialistDeckModule = typeof import('../src/deck/SpecialistDeck.tsx')
type CoreClient = typeof import('../src/lib/coreClient.ts')
type LogClient = typeof import('../src/lib/logClient.ts')
type Studio = typeof import('../src/layout/Studio.tsx')
type Overnight = typeof import('../src/drawers/OvernightQueueDrawer.tsx')
type MediaBin = typeof import('../src/layout/MediaBinSidebar.tsx')
type Preferences = typeof import('../src/drawers/PreferencesModal.tsx')
type DevConfig = typeof import('../vite.config.ts')

const STUDIO_ROOT = fileURLToPath(new URL('..', import.meta.url))
const CONNECTION = { connected: true, port: 8765, sessionToken: 'session-token', statusMessage: 'Connected' }
const JOB_ID = '0f8fad5b-d9cb-469f-a165-8c45a5d0c1a1'
const readSource = (relative: string) => readFileSync(join(STUDIO_ROOT, relative), 'utf8')

let server: Awaited<ReturnType<typeof createServer>>
let stores: Stores
let prefs: Prefs
let model: DeckModel
let submit: DeckSubmit
let panels: RestorationPanels
let deckModule: SpecialistDeckModule
let core: CoreClient
let logClient: LogClient
let studio: Studio
let overnight: Overnight
let mediaBin: MediaBin
let preferences: Preferences
let devConfig: DevConfig

before(async () => {
  server = await createServer({
    root: STUDIO_ROOT,
    logLevel: 'silent',
    appType: 'custom',
    server: { middlewareMode: true, hmr: false, ws: false },
  })
  // Every module is loaded through one SSR graph so the stores the components use are the ones the tests set.
  stores = await server.ssrLoadModule('/src/stores/index.ts') as Stores
  prefs = await server.ssrLoadModule('/src/scene/scenePrefsStore.ts') as Prefs
  model = await server.ssrLoadModule('/src/deck/deckModel.tsx') as DeckModel
  submit = await server.ssrLoadModule('/src/deck/deckSubmit.tsx') as DeckSubmit
  panels = await server.ssrLoadModule('/src/deck/RestorationPanels.tsx') as RestorationPanels
  deckModule = await server.ssrLoadModule('/src/deck/SpecialistDeck.tsx') as SpecialistDeckModule
  core = await server.ssrLoadModule('/src/lib/coreClient.ts') as CoreClient
  logClient = await server.ssrLoadModule('/src/lib/logClient.ts') as LogClient
  studio = await server.ssrLoadModule('/src/layout/Studio.tsx') as Studio
  overnight = await server.ssrLoadModule('/src/drawers/OvernightQueueDrawer.tsx') as Overnight
  mediaBin = await server.ssrLoadModule('/src/layout/MediaBinSidebar.tsx') as MediaBin
  preferences = await server.ssrLoadModule('/src/drawers/PreferencesModal.tsx') as Preferences
  devConfig = await import('../vite.config.ts') as DevConfig
})

after(async () => {
  await server.close()
})

beforeEach(() => {
  stores.queueActions.reset()
  stores.stageActions.reset()
  stores.timelineActions.reset()
  stores.telemetryActions.reset()
})

const video = (id: string, overrides: Partial<MediaBinItem> = {}): MediaBinItem => ({
  id,
  path: `F:\\Videos\\${id}.mp4`,
  name: `${id}.mp4`,
  mediaKind: 'video',
  width: 1920,
  height: 1080,
  fps: 30,
  frameCount: 300,
  durationSeconds: 10,
  codec: 'h264',
  thumbnailUrl: null,
  sizeBytes: 1_000_000,
  ...overrides,
})

function ready(mode: WorkflowMode = 'demosaic', media: MediaBinItem[] = [video('clip')]): void {
  stores.workspaceActions.addMedia(media)
  stores.queueActions.setWorkflowMode(mode)
  const output = stores.queueStore.getState().output
  stores.queueActions.setOutput({ ...output, output_root: 'F:\\Renders' })
}

/** Minimal batch view: enough shape for the projections under test, nothing more. */
function batchWith(items: Array<Record<string, unknown>>): BatchSummaryView {
  return {
    batch_id: 'batch-1', state: 'running', mode: 'upscale_only', items, event_cursor: 1,
  } as unknown as BatchSummaryView
}

interface Call { method: string; url: string; body: Record<string, any> | null }

function fakeCore(reply: (call: Call) => { status?: number; body: unknown }, licenseStatus = 200) {
  const calls: Call[] = []
  const fetchImpl = (async (input: unknown, init?: RequestInit) => {
    const call: Call = {
      method: init?.method ?? 'GET',
      url: String(input),
      body: typeof init?.body === 'string' ? JSON.parse(init.body) : null,
    }
    calls.push(call)
    if (call.url.endsWith('/models/license-acceptance')) return new Response('{}', { status: licenseStatus })
    const result = reply(call)
    return new Response(JSON.stringify(result.body), { status: result.status ?? 200 })
  }) as typeof fetch
  return { calls, fetchImpl }
}

describe('FE-SET-01 / FE-SET-19 / FE-SET-32: overnight countdown and queue drawer', () => {
  it('FE-SET-01: the bottom dock stays visible while a countdown runs with every drawer closed', () => {
    assert.equal(studio.isBottomDockHidden('none', 42), false)
    assert.equal(studio.isBottomDockHidden('none', null), true)
    assert.equal(studio.isBottomDockHidden('queue', null), false)
    assert.equal(studio.isBottomDockHidden('terminal', 3), false)
  })

  it('FE-SET-19: a typed countdown is parsed only once it is a number', () => {
    assert.equal(overnight.parseCountdownDraft(''), null)
    assert.equal(overnight.parseCountdownDraft('   '), null)
    assert.equal(overnight.parseCountdownDraft('abc'), null)
    assert.equal(overnight.parseCountdownDraft('1'), 1)
    assert.equal(overnight.parseCountdownDraft('120'), 120)
  })

  it('FE-SET-19: a committed countdown is stored, with the store clamping it to 5 to 600 seconds', () => {
    stores.queueActions.setOvernight({ enabled: true, postQueueAction: 'notify' })
    stores.queueActions.setOvernight({ countdownSeconds: 120 })
    assert.equal(stores.queueStore.getState().overnight.countdownSeconds, 120)
    stores.queueActions.setOvernight({ countdownSeconds: 1 })
    assert.equal(stores.queueStore.getState().overnight.countdownSeconds, 5)
    stores.queueActions.setOvernight({ countdownSeconds: 10_000 })
    assert.equal(stores.queueStore.getState().overnight.countdownSeconds, 600)
  })

  it('FE-SET-32: an emptied queue projects the job state to IDLE, not the last active state', () => {
    stores.telemetryActions.setJobState('DONE')
    overnight.syncQueueToOvernightAndTelemetry([])
    assert.equal(stores.telemetryStore.getState().jobState, 'IDLE')
  })
})

describe('FE-SET-02 / FE-SET-03: core connection', () => {
  it('FE-SET-02: a scan stream stops reconnecting after the attempt cap and reports failure', () => {
    assert.equal(core.SCAN_RECONNECT_ATTEMPT_LIMIT, 8)
    const sockets: Array<{ emit: (type: string, event?: Record<string, unknown>) => void }> = []
    const timers: Array<() => void> = []
    const statuses: string[] = []
    class FakeSocket {
      private readonly listeners = new Map<string, Array<(event: Record<string, unknown>) => void>>()
      constructor(_url: string) { sockets.push(this) }
      addEventListener(type: string, fn: (event: Record<string, unknown>) => void) {
        this.listeners.set(type, [...(this.listeners.get(type) ?? []), fn])
      }
      send() {}
      close() {}
      emit(type: string, event: Record<string, unknown> = {}) {
        for (const fn of this.listeners.get(type) ?? []) fn(event)
      }
    }
    const saved = { WebSocket: globalThis.WebSocket, window: (globalThis as { window?: unknown }).window }
    globalThis.WebSocket = FakeSocket as unknown as typeof WebSocket
    ;(globalThis as { window?: unknown }).window = {
      setTimeout: (fn: () => void) => { timers.push(fn); return timers.length },
      clearTimeout: () => undefined,
    }
    try {
      core.subscribeToScanJob(CONNECTION, JOB_ID, 0, () => undefined, (status) => { statuses.push(status) })
      sockets[0]!.emit('close', { code: 1006 })
      let guard = 0
      while (timers.length > 0 && guard++ < 100) {
        timers.shift()!()
        sockets[sockets.length - 1]!.emit('close', { code: 1006 })
      }
      // One initial socket plus one per allowed retry; the close after the last retry gives up.
      assert.equal(sockets.length, core.SCAN_RECONNECT_ATTEMPT_LIMIT + 1)
      assert.equal(timers.length, 0)
      assert.equal(statuses.at(-1), 'failed')
    } finally {
      globalThis.WebSocket = saved.WebSocket
      ;(globalThis as { window?: unknown }).window = saved.window
    }
  })

  it('FE-SET-03: the dev handshake reports a live core only for a complete, valid file', () => {
    const dir = mkdtempSync(join(tmpdir(), 'nirmal-dev-core-'))
    try {
      const file = join(dir, 'handshake.json')
      writeFileSync(file, JSON.stringify({ connected: true, port: 8765, sessionToken: 'tok', statusMessage: 'Core up' }))
      assert.deepEqual(devConfig.readDevCoreHandshake(file), { connected: true, port: 8765, sessionToken: 'tok', statusMessage: 'Core up' })
      assert.deepEqual(devConfig.readDevCoreHandshake(join(dir, 'missing.json')), { connected: false })

      writeFileSync(file, '{ not json')
      assert.deepEqual(devConfig.readDevCoreHandshake(file), { connected: false })
      writeFileSync(file, JSON.stringify({ connected: true, port: 70000, sessionToken: 'tok' }))
      assert.deepEqual(devConfig.readDevCoreHandshake(file), { connected: false })
      writeFileSync(file, JSON.stringify({ connected: true, port: 8765, sessionToken: '' }))
      assert.deepEqual(devConfig.readDevCoreHandshake(file), { connected: false })
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  })

  it('FE-SET-03: the dev route answers 200 JSON for GET and passes other paths through', () => {
    const dir = mkdtempSync(join(tmpdir(), 'nirmal-dev-route-'))
    const previous = process.env.NIRMAL_DEV_CORE_FILE
    try {
      const file = join(dir, 'handshake.json')
      writeFileSync(file, JSON.stringify({ connected: true, port: 9001, sessionToken: 'route-token' }))
      process.env.NIRMAL_DEV_CORE_FILE = file
      let handler: ((req: unknown, res: unknown, next: () => void) => void) | null = null
      const plugin = devConfig.nirmalDevCorePlugin() as unknown as { configureServer: (server: unknown) => void }
      plugin.configureServer({ middlewares: { use: (fn: typeof handler) => { handler = fn } } })

      const response = { statusCode: 0, headers: {} as Record<string, string>, body: '' as string,
        setHeader(name: string, value: string) { this.headers[name] = value },
        end(body?: string) { this.body = body ?? '' } }
      let passed = false
      handler!({ url: `${devConfig.DEV_CORE_ROUTE}?t=1`, method: 'GET' }, response, () => { passed = true })
      assert.equal(response.statusCode, 200)
      assert.match(response.headers['Content-Type'] ?? '', /application\/json/)
      assert.deepEqual(JSON.parse(response.body), { connected: true, port: 9001, sessionToken: 'route-token', statusMessage: 'Connected to nirmal-core.' })
      assert.equal(passed, false)

      const other = { statusCode: 0, headers: {} as Record<string, string>, body: '', setHeader() {}, end() {} }
      handler!({ url: '/index.html', method: 'GET' }, other, () => { passed = true })
      assert.equal(passed, true)
    } finally {
      if (previous === undefined) delete process.env.NIRMAL_DEV_CORE_FILE
      else process.env.NIRMAL_DEV_CORE_FILE = previous
      rmSync(dir, { recursive: true, force: true })
    }
  })

  it('FE-SET-03: a browser page adopts a bridged core, and falls back to the preview state otherwise', async () => {
    const savedFetch = globalThis.fetch
    const savedWindow = (globalThis as { window?: unknown }).window
    const fetched: string[] = []
    ;(globalThis as { window?: unknown }).window = {
      location: { origin: 'http://127.0.0.1:1420' },
      setTimeout: (fn: () => void, ms: number) => globalThis.setTimeout(fn, ms),
      clearTimeout: (id: ReturnType<typeof setTimeout>) => globalThis.clearTimeout(id),
    }
    try {
      globalThis.fetch = (async (url: string) => {
        fetched.push(String(url))
        return new Response(JSON.stringify({ connected: true, port: 8765, sessionToken: 'tok', statusMessage: 'ok' }), { status: 200 })
      }) as typeof fetch
      assert.deepEqual(await core.loadCoreConnection(), { connected: true, port: 8765, sessionToken: 'tok', statusMessage: 'ok' })
      assert.deepEqual(fetched, ['http://127.0.0.1:1420/__nirmal_dev_core'])

      globalThis.fetch = (async () => { throw new TypeError('offline') }) as typeof fetch
      const fallback = await core.loadCoreConnection()
      assert.equal(fallback.connected, false)
      assert.equal(fallback.port, null)
      assert.match(fallback.statusMessage, /^Browser preview only\./)

      ;(globalThis as { window?: unknown }).window = {
        location: { origin: 'file://' },
        setTimeout: globalThis.setTimeout,
        clearTimeout: globalThis.clearTimeout,
      }
      fetched.length = 0
      assert.equal((await core.loadCoreConnection()).connected, false)
      assert.equal(fetched.length, 0, 'a non-http origin never probes the dev bridge')
    } finally {
      globalThis.fetch = savedFetch
      ;(globalThis as { window?: unknown }).window = savedWindow
    }
  })
})

describe('FE-SET-08 / FE-SET-09 / FE-SET-14 / FE-SET-23 / FE-SET-36: deck settings and submit', () => {
  it('FE-SET-08: upscale factor, quality and tile are reachable and reach the upscale request', () => {
    const html = renderToStaticMarkup(createElement(panels.UpscaleTuningSection))
    for (const value of ['1.5', '2', '4']) assert.ok(html.includes(`data-value="${value}"`), `factor ${value}`)
    for (const value of ['fast', 'balanced', 'detail']) assert.ok(html.includes(`data-value="${value}"`), `quality ${value}`)
    for (const value of ['auto', '256', '512', '768']) assert.ok(html.includes(`data-value="${value}"`), `tile ${value}`)

    ready('upscale')
    stores.queueActions.updateUpscale({ scale: { kind: 'factor', value: 2 }, quality_preset: 'detail', tile_size: 512, tile_overlap: 32 })
    const request = stores.queueActions.buildJobRequest('F:\\Videos\\clip.mp4', model.readBuildContext(true))!
    assert.deepEqual(request.upscale!.scale, { kind: 'factor', value: 2 })
    assert.equal(request.upscale!.quality_preset, 'detail')
    assert.equal(request.upscale!.tile_size, 512)
    assert.equal(request.upscale!.tile_overlap, 32)
  })

  it('FE-SET-08: upscale settings appear in the de-mosaic deck once upscaling is chained after restoration', () => {
    ready('demosaic')
    assert.ok(!renderToStaticMarkup(createElement(deckModule.SpecialistDeck, { connection: CONNECTION, workflowMode: 'demosaic' })).includes('data-section="upscale-tuning"'))
    stores.queueActions.setChain({ chainUpscale: true })
    const html = renderToStaticMarkup(createElement(deckModule.SpecialistDeck, { connection: CONNECTION, workflowMode: 'demosaic' }))
    assert.ok(html.includes('data-section="upscale-tuning"'))
    assert.ok(html.includes('data-section="tuning"'))
  })

  it('FE-SET-09: identity lock on a still image needs a reference image before anything is sent', async () => {
    ready('demosaic', [video('photo', { mediaKind: 'image', name: 'photo.png', path: 'F:\\Videos\\photo.png', frameCount: 1 })])
    stores.queueActions.updateFaceIdentity({ face_identity_lock_enabled: true, allow_non_commercial_identity_models: true })
    const core = fakeCore(() => ({ body: { output_path: 'F:\\Renders\\photo_restored.png' } }))
    const result = await submit.submitDeck(CONNECTION, 'now', core.fetchImpl)
    assert.equal(result.ok, false)
    assert.match(result.message, /reference face image/)
    assert.equal(core.calls.length, 0)
    assert.ok(model.buildDeckChecks({
      connection: CONNECTION,
      queue: stores.queueStore.getState(),
      activeMedia: stores.stageStore.getState().activeMedia,
      context: model.readBuildContext(true),
      timelineEdited: false,
    }).some((check) => check.id === 'still-identity-reference' && check.status === 'blocked'))
  })

  it('FE-SET-14: the blur backend is off outside deblur, and a deblur choice never leaks into de-mosaic', () => {
    ready('demosaic')
    stores.queueActions.updateRestoration({ blur_backend: 'restormer_motion' })
    const demosaic = stores.buildRestorationSettings(stores.queueStore.getState(), model.readBuildContext(true))
    assert.equal(demosaic.blur_backend, 'off')

    stores.queueActions.setWorkflowMode('deblur')
    assert.equal(stores.buildRestorationSettings(stores.queueStore.getState(), model.readBuildContext(true)).blur_backend, 'restormer_motion')
    stores.queueActions.updateRestoration({ blur_backend: 'off' })
    assert.equal(stores.buildRestorationSettings(stores.queueStore.getState(), model.readBuildContext(true)).blur_backend, 'auto')
  })

  it('FE-SET-23: a leftover frame reference does not pin the queue unless face work is on', () => {
    ready('demosaic', [video('one'), video('two')])
    stores.queueActions.updateFaceIdentity({ reference_frame_index: 5 })
    assert.equal(submit.queueSources().length, 2)
    stores.queueActions.updateFaceIdentity({ face_enhancement_enabled: true })
    assert.deepEqual(submit.queueSources(), [{ kind: 'file', path: 'F:\\Videos\\one.mp4' }])
  })

  it('FE-SET-36: a non-commercial run is not started when Core does not record the license choice', async () => {
    ready('demosaic')
    assert.equal(stores.queueStore.getState().restoration.model_id, 'kiyo-ltx-v1.2')
    const core = fakeCore(() => ({ body: { job_id: JOB_ID, batch_id: 'batch-1', state: 'queued', event_cursor: 0 } }), 500)
    const result = await submit.submitDeck(CONNECTION, 'now', core.fetchImpl)
    assert.equal(result.ok, false)
    assert.match(result.message, /did not record the non-commercial license choice/)
    assert.equal(core.calls.filter((call) => call.url.includes('/api/v2/jobs')).length, 0)
  })
})

describe('FE-SET-10 / FE-SET-33: clip switching', () => {
  it('FE-SET-10: switching clips clears a face reference locked to the previous clip', () => {
    ready('demosaic', [video('one'), video('two')])
    stores.queueActions.updateFaceIdentity({ face_enhancement_enabled: true, reference_frame_index: 42 })
    mediaBin.activateMedia(stores.stageStore.getState().mediaBin[1]!)
    assert.equal(stores.queueStore.getState().faceIdentity.reference_frame_index, null)
    assert.equal(stores.queueStore.getState().faceIdentity.face_enhancement_enabled, true)
  })

  it('FE-SET-33: a late probe keeps user trim points, clamped to the measured length', () => {
    const clip = video('clip', { frameCount: 300 })
    stores.workspaceActions.addMedia([clip])
    stores.timelineStore.setState({ totalFrames: 300, trimInFrame: 10, trimOutFrame: 200 })
    mediaBin.applyProbe(clip.id, { frameCount: 300, width: 1920, height: 1080 })
    let timeline = stores.timelineStore.getState()
    assert.equal(timeline.trimInFrame, 10)
    assert.equal(timeline.trimOutFrame, 200)

    mediaBin.applyProbe(clip.id, { frameCount: 100 })
    timeline = stores.timelineStore.getState()
    assert.equal(timeline.totalFrames, 100)
    assert.equal(timeline.trimInFrame, 10)
    assert.equal(timeline.trimOutFrame, 99)
  })
})

describe('FE-SET-12 / FE-SET-16 / FE-SET-21: scene, live telemetry and logs', () => {
  it('FE-SET-12: the WebGL renderer is keyed to the effect and Lite mode, and sliders only write params', async () => {
    const src = await readSource('src/scene/Scene.tsx')
    assert.match(src, /const paramsRef = useRef</)
    assert.match(src, /\}, \[activeEffect, liteMode\]\)/)
    assert.doesNotMatch(src.match(/\}, \[activeEffect, liteMode\]\)/)?.[0] ?? '', /speed|strength/)
    assert.equal(src.match(/new THREE\.WebGLRenderer\(/g)?.length, 1)
    assert.match(src, /renderer\?\.forceContextLoss\(\)/)
    assert.match(src, /renderer\?\.dispose\(\)/)
    assert.ok(src.split(/\r?\n/).length < 350)
  })

  it('FE-SET-16: v2 progress projects onto live FPS, stage and progress', () => {
    const batches = [batchWith([
      {
        state: 'upscaling', stage: 'upscale', job_id: 'job-1', total_frames_planned: 300,
        progress: { job_id: 'job-1', model_id: 'fast.span', current_frame: 150, completed_windows: null, total_windows: null },
        observed_throughput: { value: 23.5, unit: 'frames/s', sampleCount: 4, spanSeconds: 2 },
        observed_eta: { seconds: 12 },
      },
      { state: 'completed', stage: 'output_verifying', job_id: 'job-0', total_frames_planned: 100 },
    ])]
    const frame = studio.telemetryFrameFromBatches(batches)
    assert.ok(frame)
    assert.equal(frame.fps_current, 23.5)
    assert.equal(frame.stage_name, 'upscale')
    assert.equal(frame.eta_sec, 12)
    // Mean over countable items: the active item at 150/300 (50%) and the completed item (100%).
    assert.equal(frame.overall_pct, 75)

    assert.equal(studio.telemetryFrameFromBatches([batchWith([{ state: 'completed', job_id: 'job-0' }])]), null)

    studio.syncTelemetryFromBatches(batches)
    assert.equal(stores.telemetryStore.getState().jobState, 'UPSCALING')
    assert.equal(stores.telemetryStore.getState().telemetryFrame?.fps_current, 23.5)
  })

  it('FE-SET-21: early Tauri log lines are capped at 2000, and the catch path flushes them', async () => {
    const buffer: Array<{ seq: number }> = []
    for (let seq = 1; seq <= 2005; seq += 1) logClient.bufferEarlyLogEvent(buffer as never, { seq } as never)
    assert.equal(buffer.length, logClient.MAX_BUFFERED_TAURI_EVENTS)
    assert.equal(buffer[0]!.seq, 6)
    assert.equal(buffer.at(-1)!.seq, 2005)

    const src = await readSource('src/lib/logClient.ts')
    assert.match(src, /get_core_log_tail[\s\S]*?\} catch \{[\s\S]*?tailLoaded = true[\s\S]*?processTauriBatch\(held\)/)
  })
})

describe('FE-SET-28 / FE-SET-35 / FE-SET-31 / FE-SET-27: preferences, paths, pickers and tabs', () => {
  it('FE-SET-28: choosing a 3D backdrop turns Lite mode off', () => {
    prefs.scenePrefsActions.setLiteMode(true)
    assert.equal(prefs.scenePrefsStore.getState().liteMode, true)
    preferences.chooseSceneBackdrop('tunnel')
    assert.equal(prefs.scenePrefsStore.getState().effect, 'tunnel')
    assert.equal(prefs.scenePrefsStore.getState().liteMode, false)
  })

  it('FE-SET-35: mixed separators join into one consistent output path', () => {
    assert.equal(model.joinPath('F:/Renders/out/', 'a.png'), 'F:\\Renders\\out\\a.png')
    assert.equal(model.joinPath('F:\\Renders/mixed\\\\sub', 'a.png'), 'F:\\Renders\\mixed\\sub\\a.png')
    assert.equal(model.joinPath('/home/user/', 'a.png'), '/home/user/a.png')
    assert.equal(model.stillOutputPath('F:/Renders/out', 'photo.jpg'), 'F:\\Renders\\out\\photo_restored.png')
    assert.equal(model.checkOutputRoot('F:/Renders/out'), null)
  })

  it('FE-SET-31: a picker that returns no path reports that, not that the picker is unavailable', () => {
    assert.equal(model.pickerFailureMessage({ status: 'selected', message: null }), 'The picker did not return a path.')
    assert.equal(model.pickerFailureMessage({ status: 'unavailable', message: null }), 'The picker is unavailable.')
    assert.equal(model.pickerFailureMessage({ status: 'error', message: 'Permission denied.' }), 'Permission denied.')
  })

  it('FE-SET-27: arrow, Home and End keys move the deck tabs with wrap-around', () => {
    assert.equal(model.tabStepTarget('ArrowRight', 0, 4), 1)
    assert.equal(model.tabStepTarget('ArrowRight', 3, 4), 0)
    assert.equal(model.tabStepTarget('ArrowLeft', 0, 4), 3)
    assert.equal(model.tabStepTarget('Home', 2, 4), 0)
    assert.equal(model.tabStepTarget('End', 0, 4), 3)
    assert.equal(model.tabStepTarget('Enter', 0, 4), null)
  })
})

describe('Reset keeps queued work and folders (supporting FE-SET-xx deck Reset)', () => {
  it('resetSettings clears inspector settings but keeps batches, overnight, the drawer and folders', () => {
    ready('upscale')
    stores.queueActions.setOvernight({ enabled: true, postQueueAction: 'notify', countdownSeconds: 90 })
    stores.queueActions.setActiveBottomDrawer('queue')
    stores.queueActions.setBatches([batchWith([{ state: 'queued', job_id: 'job-9' }])])
    stores.queueActions.updateRestoration({ model_id: 'kiyo-v4' })
    stores.queueActions.updateUpscale({ scale: { kind: 'factor', value: 2 } })

    stores.queueActions.resetSettings()
    const state = stores.queueStore.getState()
    assert.equal(state.restoration.model_id, 'kiyo-ltx-v1.2')
    // Default scale is 4x; the 2x set above proves the reset actually ran.
    assert.deepEqual(state.upscale.scale, { kind: 'factor', value: 4 })
    assert.equal(state.output.output_root, 'F:\\Renders')
    assert.equal(state.batches.length, 1)
    assert.equal(state.overnight.countdownSeconds, 90)
    assert.equal(state.activeBottomDrawer, 'queue')
  })
})

