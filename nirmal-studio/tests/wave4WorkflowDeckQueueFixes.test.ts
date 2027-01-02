import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { after, afterEach, before, beforeEach, describe, it } from 'node:test'
import { createServer } from 'vite'

import type { BatchItemView, BatchSummaryView, BatchItemState } from '../src/components/upscale/types.ts'
import type { MediaBinItem } from '../src/contracts/opticalStudioContract.ts'
import type { CoreConnection } from '../src/lib/coreClient.ts'
import type { WorkflowMode } from '../src/scene/themes.ts'

type Stores = typeof import('../src/stores/index.ts')
type DeckModel = typeof import('../src/deck/deckModel.tsx')
type DeckSubmit = typeof import('../src/deck/deckSubmit.tsx')
type Api = typeof import('../src/lib/upscaleApiV2.ts')
type Drawer = typeof import('../src/drawers/OvernightQueueDrawer.tsx')
type Prefs = typeof import('../src/drawers/PreferencesModal.tsx')
type HubClient = typeof import('../src/lib/modelHubClient.ts')
type Staging = typeof import('../src/stage/browserStaging.ts')

const CONNECTION: CoreConnection = { connected: true, port: 8765, sessionToken: 'session-token', statusMessage: 'Connected' }
const OFFLINE: CoreConnection = { connected: false, port: null, sessionToken: null, statusMessage: 'Nirmal Core is offline.' }
const PREF_KEY = 'nirmal.defaultPerformanceMode.v1'
const STAGED_PATH = 'F:\\Staged\\clip.mp4'

let server: Awaited<ReturnType<typeof createServer>>
let stores: Stores
let model: DeckModel
let submit: DeckSubmit
let api: Api
let drawer: Drawer
let prefs: Prefs
let hub: HubClient
let staging: Staging

before(async () => {
  server = await createServer({
    root: new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'),
    logLevel: 'silent',
    appType: 'custom',
    server: { middlewareMode: true, hmr: false, ws: false },
  })
  // Every module must come from the same graph so the stores and the deck share state.
  stores = await server.ssrLoadModule('/src/stores/index.ts') as Stores
  model = await server.ssrLoadModule('/src/deck/deckModel.tsx') as DeckModel
  submit = await server.ssrLoadModule('/src/deck/deckSubmit.tsx') as DeckSubmit
  api = await server.ssrLoadModule('/src/lib/upscaleApiV2.ts') as Api
  drawer = await server.ssrLoadModule('/src/drawers/OvernightQueueDrawer.tsx') as Drawer
  prefs = await server.ssrLoadModule('/src/drawers/PreferencesModal.tsx') as Prefs
  hub = await server.ssrLoadModule('/src/lib/modelHubClient.ts') as HubClient
  staging = await server.ssrLoadModule('/src/stage/browserStaging.ts') as Staging
})

after(async () => {
  await server.close()
})

// Globals the modules read at call time. Each test restores what it replaced.
const originals = {
  fetch: Object.getOwnPropertyDescriptor(globalThis, 'fetch'),
  localStorage: Object.getOwnPropertyDescriptor(globalThis, 'localStorage'),
  window: Object.getOwnPropertyDescriptor(globalThis, 'window'),
  isTauri: Object.getOwnPropertyDescriptor(globalThis, 'isTauri'),
}

function stubGlobal(name: string, value: unknown): void {
  Object.defineProperty(globalThis, name, { value, configurable: true, writable: true })
}

function restoreGlobals(): void {
  for (const [name, descriptor] of Object.entries(originals)) {
    if (descriptor) Object.defineProperty(globalThis, name, descriptor)
    else delete (globalThis as Record<string, unknown>)[name]
  }
}

/** A `localStorage` stand-in backed by a Map, so preference persistence can be read back. */
function stubLocalStorage(): Map<string, string> {
  const values = new Map<string, string>()
  stubGlobal('localStorage', {
    getItem: (key: string) => values.get(key) ?? null,
    setItem: (key: string, value: string) => { values.set(key, value) },
    removeItem: (key: string) => { values.delete(key) },
    clear: () => values.clear(),
    key: () => null,
    get length() { return values.size },
  })
  return values
}

/** A fetch that must never run: the guard under test has to return before any network call. */
const throwingFetch = (async () => { throw new Error('network must not be reached') }) as unknown as typeof fetch

beforeEach(() => {
  stores.queueActions.reset()
  stores.stageActions.reset()
  stores.timelineActions.reset()
})

afterEach(() => {
  restoreGlobals()
  stores.queueActions.reset()
  stores.stageActions.reset()
  stores.timelineActions.reset()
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

/** Loads the active clip into the timeline the way the stage does: 300 frames, full-clip trim. */
const loadTimeline = () => stores.timelineActions.loadMedia(video('clip'))

const span = (spanId: string, startFrame: number, endFrame: number, included: boolean) => ({
  spanId, startFrame, endFrame, kind: 'mosaic' as const, confidence: 0.9, included,
})

function deckChecks(timelineEdited = false, connection = CONNECTION) {
  return model.buildDeckChecks({
    connection,
    queue: stores.queueStore.getState(),
    activeMedia: stores.stageStore.getState().activeMedia,
    context: model.readBuildContext(true),
    timelineEdited,
  })
}

const checkOf = (id: string, checks: ReturnType<typeof deckChecks>) => checks.find((check) => check.id === id)

const batchItem = (state: BatchItemState, overrides: Partial<BatchItemView> = {}): BatchItemView => ({
  input: 'F:\\Videos\\clip.mp4',
  job_id: 'job-1',
  state,
  error: null,
  output_root: 'F:\\Renders',
  ...overrides,
})

const batchOf = (state: string, items: BatchItemView[]): BatchSummaryView => ({
  batch_id: 'batch-1',
  state,
  accepted_count: items.length,
  rejected_count: 0,
  mode: 'restore_only',
  items,
})

const renderDrawer = (open = true) => renderToStaticMarkup(createElement(drawer.OvernightQueueDrawer, {
  connection: CONNECTION, open, onClose: () => {},
}))

function fakeCore(reply: (url: string) => { status?: number; body: unknown }) {
  const calls: string[] = []
  const fetchImpl = (async (input: unknown) => {
    const url = String(input)
    calls.push(url.replace('http://127.0.0.1:8765', ''))
    const result = reply(url)
    return new Response(JSON.stringify(result.body), { status: result.status ?? 200 })
  }) as typeof fetch
  return { calls, client: api.createUpscaleApiV2Client({ baseUrl: 'http://127.0.0.1:8765', token: 'session-token', fetchImpl }) }
}

const snapshot = (state: string, itemState: BatchItemState) => ({
  body: { batch_id: 'batch-1', state, items: [{ input: 'F:\\Videos\\clip.mp4', job_id: 'job-1', state: itemState, error: null }] },
})

describe('W4-WF-01 Model Hub weight roots use the camelCase Tauri wire', () => {
  it('reads camelCase config and still accepts legacy snake_case keys', async () => {
    stubGlobal('isTauri', true)
    stubGlobal('window', { __TAURI_INTERNALS__: { invoke: async () => ({ config: { pythonExecutable: 'C:\\py.exe', weightsRoots: ['F:\\a'], ltxWorkerPython: null } }) } })
    assert.deepEqual(await hub.getWeightRoots(), ['F:\\a'])
    stubGlobal('window', { __TAURI_INTERNALS__: { invoke: async () => ({ config: { weights_roots: ['F:\\b'] } }) } })
    assert.deepEqual(await hub.getWeightRoots(), ['F:\\b'])
  })

  it('saves exactly the three camelCase keys so deny_unknown_fields accepts them and overrides survive', async () => {
    const calls: Array<{ cmd: string; args: unknown }> = []
    stubGlobal('isTauri', true)
    stubGlobal('window', {
      __TAURI_INTERNALS__: {
        invoke: async (cmd: string, args: unknown) => {
          calls.push({ cmd, args })
          if (cmd === 'get_runtime_config') {
            return { config: { pythonExecutable: 'C:\\py.exe', weightsRoots: [], ltxWorkerPython: 'C:\\ltx.exe' } }
          }
          return {}
        },
      },
    })
    await hub.saveWeightRoots([' F:\\a ', 'F:\\a', ''])
    const save = calls.find((call) => call.cmd === 'save_runtime_config')
    assert.deepEqual(save?.args, {
      config: { pythonExecutable: 'C:\\py.exe', weightsRoots: ['F:\\a'], ltxWorkerPython: 'C:\\ltx.exe' },
    })
  })
})

describe('W4-WF-02 trim and span exclusions reach the restoration request', () => {
  it('omits trim and exclusion fields while none are active', () => {
    ready()
    loadTimeline()
    const settings = stores.queueActions.buildJobRequest('F:\\Videos\\clip.mp4', model.readBuildContext(true))!.restoration_settings!
    assert.equal('trim_range_frames' in settings, false)
    assert.equal('excluded_frame_ranges' in settings, false)
    assert.equal('trim_range_frames' in api.serializeRestorationSettings(settings), false)
  })

  it('forwards an active trim and excluded spans, and the request validates and serializes', () => {
    ready()
    loadTimeline()
    stores.timelineActions.setTrimIn(10)
    stores.timelineActions.setTrimOut(200)
    stores.timelineActions.setSpans([span('s1', 40, 60, false), span('s2', 80, 90, true)])
    const request = stores.queueActions.buildJobRequest('F:\\Videos\\clip.mp4', model.readBuildContext(true))!
    assert.deepEqual(request.restoration_settings!.trim_range_frames, [10, 200])
    assert.deepEqual(request.restoration_settings!.excluded_frame_ranges, [[40, 60]])
    assert.deepEqual(api.validateCreateJobRequest(request), [])
    const wire = api.serializeCreateJobRequest(request).restoration_settings!
    assert.deepEqual(wire.trim_range_frames, [10, 200])
    assert.deepEqual(wire.excluded_frame_ranges, [[40, 60]])
  })

  it('does not send restoration settings for upscale-only requests', () => {
    ready('upscale')
    loadTimeline()
    stores.timelineActions.setTrimIn(10)
    const request = stores.queueActions.buildJobRequest('F:\\Videos\\clip.mp4', model.readBuildContext(true))!
    assert.equal(request.restoration_settings, null)
  })

  it('rejects malformed trim and exclusion ranges before they reach Core', () => {
    ready()
    loadTimeline()
    const request = stores.queueActions.buildJobRequest('F:\\Videos\\clip.mp4', model.readBuildContext(true))!
    const reversedTrim = api.validateCreateJobRequest({
      ...request, restoration_settings: { ...request.restoration_settings!, trim_range_frames: [9, 3] },
    })
    assert.ok(reversedTrim.some((error) => error.message.includes('trim_range_frames')))
    const reversedSpan = api.validateCreateJobRequest({
      ...request, restoration_settings: { ...request.restoration_settings!, excluded_frame_ranges: [[5, 2]] },
    })
    assert.ok(reversedSpan.some((error) => error.message.includes('excluded_frame_ranges')))
  })
})

describe('W4-WF-11 the timeline check states what the request really sends', () => {
  it('reports forwarded trim as ready for restoration', () => {
    ready()
    loadTimeline()
    stores.timelineActions.setTrimIn(10)
    assert.equal(checkOf('timeline', deckChecks(true))?.status, 'ready')
  })

  it('warns that upscale and convert process the whole source file', () => {
    ready('upscale')
    loadTimeline()
    stores.timelineActions.setTrimIn(10)
    const check = checkOf('timeline', deckChecks(true))
    assert.equal(check?.status, 'warning')
    assert.match(check?.detail ?? '', /whole source file/)
  })
})

describe('W4-WF-04/07/12 Overnight drawer copy, discard, and poll sequencing', () => {
  it('keeps Stop resumable and says Cancel abandons unfinished work', () => {
    stores.queueActions.setBatches([batchOf('running', [batchItem('restoring')])])
    const html = renderDrawer()
    assert.match(html, /data-action="stop"[^>]*title="Stop gracefully; finished parts are kept and can be resumed"/)
    assert.match(html, /data-action="cancel"[^>]*title="Cancel abandons unfinished work and cannot be resumed"/)
  })

  it('lists discardable parts only for paused, stopped, or partial items', () => {
    type Part = NonNullable<BatchItemView['parts']>[number]
    const ready = { part_id: 'p1', state: 'ready' } as Part
    const processing = { part_id: 'p2', state: 'processing' } as Part
    assert.deepEqual(stores.discardablePartIds(batchItem('stopped', { parts: [ready, processing] })), ['p1'])
    assert.deepEqual(stores.discardablePartIds(batchItem('paused', { parts: [ready] })), ['p1'])
    assert.deepEqual(stores.discardablePartIds(batchItem('restoring', { parts: [ready] })), [])
    assert.deepEqual(stores.discardablePartIds(batchItem('failed', {
      parts: [ready], partial_output: { output_path: 'F:\\Temp\\p.mp4', verified: true } as BatchItemView['partial_output'],
    })), ['p1'])
    stores.queueActions.setBatches([batchOf('stopped', [batchItem('stopped', { parts: [ready] })])])
    assert.match(renderDrawer(), />Discard Parts</)
  })

  it('posts only the chosen artifact ids to the job discard route', async () => {
    const calls: Array<{ url: string; method: string; body: unknown }> = []
    const fetchImpl = (async (input: unknown, init?: RequestInit) => {
      calls.push({ url: String(input), method: init?.method ?? 'GET', body: JSON.parse(String(init?.body ?? 'null')) })
      return new Response('{}', { status: 200 })
    }) as typeof fetch
    await api.discardJobParts(CONNECTION, 'job 1', ['p1', 'p2'], fetchImpl)
    assert.deepEqual(calls, [{
      url: 'http://127.0.0.1:8765/api/v2/jobs/job%201/discard', method: 'POST', body: { artifact_ids: ['p1', 'p2'] },
    }])
    await assert.rejects(api.discardJobParts(CONNECTION, 'job-1', [], fetchImpl), /Select at least one part/)
    await assert.rejects(api.discardJobParts(OFFLINE, 'job-1', ['p1'], fetchImpl), /offline/)
  })

  it('surfaces a Core refusal from discard as the error message', async () => {
    const fetchImpl = (async () => new Response(JSON.stringify({ error: { message: 'Job is still running.' } }), { status: 409 })) as typeof fetch
    await assert.rejects(api.discardJobParts(CONNECTION, 'job-1', ['p1'], fetchImpl), /Job is still running/)
  })

  it('drops a poll that was in flight when Stop was answered', async () => {
    stores.queueActions.setBatches([batchOf('running', [batchItem('restoring')])])
    const core = fakeCore((url) => (url.endsWith('/stop') ? snapshot('stopping', 'stopping') : snapshot('running', 'restoring')))
    let release!: () => void
    const gate = new Promise<void>((resolve) => { release = resolve })
    // The poll reads "running" but only lands after the Stop has already been applied.
    const slowPoll = {
      ...core.client,
      getBatch: async (batchId: string) => {
        const result = await core.client.getBatch(batchId)
        await gate
        return result
      },
    } as unknown as Parameters<typeof drawer.refreshBatch>[0]
    const poll = drawer.refreshBatch(slowPoll, 'batch-1')
    assert.equal(await drawer.runBatchAction(core.client, 'batch-1', 'stop'), null)
    assert.equal(stores.queueStore.getState().batches[0]!.state, 'stopping')
    release()
    await poll
    assert.equal(stores.queueStore.getState().batches[0]!.state, 'stopping', 'the stale running poll must not overwrite Stop')
  })

  it('gates Resume on item.resume_eligible being true', () => {
    assert.equal(drawer.availableBatchActions(batchOf('running', [batchItem('stopped')])).resume, false)
    assert.equal(drawer.availableBatchActions(batchOf('running', [batchItem('stopped', { resume_eligible: false })])).resume, false)
    assert.equal(drawer.availableBatchActions(batchOf('running', [batchItem('stopped', { resume_eligible: true })])).resume, true)
  })
})

describe('W4-WF-05 browser-staged clips wait for Core and retry on reconnect', () => {
  it('keeps the File for an offline pick, and copies it once Core connects', async () => {
    const uploads: string[] = []
    stubGlobal('fetch', (async (input: unknown, init?: RequestInit) => {
      const url = String(input)
      if (url.endsWith('/api/v1/preview/stage-upload') && init?.method === 'POST') {
        uploads.push(url)
        return new Response(JSON.stringify({ path: STAGED_PATH }), { status: 200 })
      }
      return new Response('{}', { status: 404 })
    }) as typeof fetch)
    const file = new File([new Uint8Array([1, 2, 3])], 'clip.mp4', { type: 'video/mp4' })
    const [added] = staging.stageBrowserFiles([file], OFFLINE)
    assert.ok(added && added.path.startsWith('blob:'))
    assert.equal(await staging.retryPendingBrowserUploads(OFFLINE), 0)
    assert.equal(uploads.length, 0)
    assert.equal(await staging.retryPendingBrowserUploads(CONNECTION), 1)
    assert.equal(stores.stageStore.getState().mediaBin[0]!.path, STAGED_PATH)
    assert.equal(uploads.length, 1)
    assert.equal(await staging.retryPendingBrowserUploads(CONNECTION), 0, 'a staged clip is not uploaded twice')
  })

  it('forgets the cached File once its clip leaves the bin', async () => {
    let uploads = 0
    stubGlobal('fetch', (async () => { uploads += 1; return new Response('{}', { status: 500 }) }) as typeof fetch)
    staging.stageBrowserFiles([new File([new Uint8Array([1])], 'gone.mp4', { type: 'video/mp4' })], OFFLINE)
    stores.stageActions.clearMedia()
    assert.equal(await staging.retryPendingBrowserUploads(CONNECTION), 0)
    assert.equal(uploads, 0)
  })

  it('blocks Restore Now with a clear message while the active clip is unstaged', async () => {
    ready('demosaic', [video('clip', { path: 'blob:http://localhost/clip' })])
    assert.equal(checkOf('staging', deckChecks())?.status, 'blocked')
    const result = await submit.submitDeck(CONNECTION, 'now', throwingFetch)
    assert.equal(result.ok, false)
    assert.match(result.message, /not copied the browser-picked clip yet/)
  })

  it('warns about unstaged queued clips without blocking the active one', () => {
    ready('demosaic', [video('clip'), video('queued', { path: 'blob:http://localhost/queued' })])
    assert.equal(checkOf('staging', deckChecks()), undefined)
    assert.equal(checkOf('queue-staging', deckChecks())?.status, 'warning')
  })
})

describe('W4-WF-06/10 still images: queue guard and accurate copy', () => {
  const photo = () => video('photo', { mediaKind: 'image', name: 'photo.png', path: 'F:\\Videos\\photo.png', frameCount: 1 })

  it('refuses to queue a still image before any network call', async () => {
    ready('demosaic', [photo()])
    const result = await submit.submitDeck(CONNECTION, 'queue', throwingFetch)
    assert.deepEqual(result, { ok: false, message: 'Still images run with Restore Now; they cannot be queued.' })
  })

  it('describes the still-image route accurately', () => {
    ready('demosaic', [photo()])
    assert.equal(
      checkOf('still-route', deckChecks())?.detail,
      'Still images run one restore pass with the chosen model; upscale, subtitles, and conversion are off.',
    )
  })
})

describe('W4-WF-08/09 preferences persist the default performance mode', () => {
  it('persists a chosen default and applies it to the live mode now', () => {
    const values = stubLocalStorage()
    stores.queueActions.setDefaultPerformanceMode('cinema')
    assert.equal(values.get(PREF_KEY), 'cinema')
    assert.equal(stores.queueStore.getState().performanceMode, 'cinema')
  })

  it('loads a valid stored default and falls back to balanced for anything else', () => {
    const values = stubLocalStorage()
    values.set(PREF_KEY, 'turbo_trt')
    assert.equal(stores.readDefaultPerformanceMode(), 'turbo_trt')
    values.set(PREF_KEY, 'ultra')
    assert.equal(stores.readDefaultPerformanceMode(), 'balanced')
    values.delete(PREF_KEY)
    assert.equal(stores.readDefaultPerformanceMode(), 'balanced')
  })

  it('falls back to balanced when storage throws', () => {
    stubGlobal('localStorage', { getItem: () => { throw new Error('denied') } })
    assert.equal(stores.readDefaultPerformanceMode(), 'balanced')
  })

  it('rejects a value outside the three modes without touching storage or the live mode', () => {
    const values = stubLocalStorage()
    stores.queueActions.setPerformanceMode('turbo_trt')
    stores.queueActions.setDefaultPerformanceMode('bogus' as never)
    assert.equal(values.has(PREF_KEY), false)
    assert.equal(stores.queueStore.getState().performanceMode, 'turbo_trt')
  })

  it('resetSettings returns to the stored default, and to balanced when none is stored', () => {
    const values = stubLocalStorage()
    values.set(PREF_KEY, 'cinema')
    stores.queueActions.setPerformanceMode('turbo_trt')
    stores.queueActions.resetSettings()
    assert.equal(stores.queueStore.getState().performanceMode, 'cinema')
    values.delete(PREF_KEY)
    stores.queueActions.setPerformanceMode('turbo_trt')
    stores.queueActions.resetSettings()
    assert.equal(stores.queueStore.getState().performanceMode, 'balanced')
  })

  it('wires the selector to setDefaultPerformanceMode and explains the CPU fallback check', () => {
    const html = renderToStaticMarkup(createElement(prefs.PreferencesModal, {
      open: true,
      onClose: () => {},
      manifestUrl: '',
      onSaveManifestUrl: () => {},
      autoCheckEnabled: false,
      onAutoCheckChange: () => {},
      onCheckForUpdates: () => {},
      updateMessage: null,
      allowCpuFallback: false,
      onAllowCpuFallbackChange: () => {},
    }))
    assert.match(html, /diagnostic readiness check allows CPU fallback \(Rung 4\)/)
    const source = readFileSync(new URL('../src/drawers/PreferencesModal.tsx', import.meta.url), 'utf8')
    assert.match(source, /queueActions\.setDefaultPerformanceMode\(event\.target\.value as PerformanceMode\)/)
    assert.doesNotMatch(source, /queueStore\.setState\(\{ performanceMode/)
  })
})
