import assert from 'node:assert/strict'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { after, before, beforeEach, describe, it } from 'node:test'
import { createServer } from 'vite'

import type { MediaBinItem } from '../src/contracts/opticalStudioContract.ts'
import type { WorkflowMode } from '../src/scene/themes.ts'

type Stores = typeof import('../src/stores/index.ts')
type DeckModel = typeof import('../src/deck/deckModel.tsx')
type DeckSubmit = typeof import('../src/deck/deckSubmit.tsx')
type Api = typeof import('../src/lib/upscaleApiV2.ts')

const CONNECTION = { connected: true, port: 8765, sessionToken: 'session-token', statusMessage: 'Connected' }
const OFFLINE = { connected: false, port: null, sessionToken: null, statusMessage: 'Nirmal Core is offline.' }

let server: Awaited<ReturnType<typeof createServer>>
let stores: Stores
let model: DeckModel
let submit: DeckSubmit
let api: Api
let SpecialistDeck: (typeof import('../src/deck/SpecialistDeck.tsx'))['SpecialistDeck']
let lockPlayheadReference: () => void

before(async () => {
  server = await createServer({
    root: new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'),
    logLevel: 'silent',
    appType: 'custom',
    server: { middlewareMode: true, hmr: false, ws: false },
  })
  // Stores must come from the same module graph as the deck.
  stores = await server.ssrLoadModule('/src/stores/index.ts') as Stores
  model = await server.ssrLoadModule('/src/deck/deckModel.tsx') as DeckModel
  submit = await server.ssrLoadModule('/src/deck/deckSubmit.tsx') as DeckSubmit
  api = await server.ssrLoadModule('/src/lib/upscaleApiV2.ts') as Api
  SpecialistDeck = (await server.ssrLoadModule('/src/deck/SpecialistDeck.tsx')).SpecialistDeck
  lockPlayheadReference = (await server.ssrLoadModule('/src/deck/FaceIdentitySection.tsx')).lockPlayheadReference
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

function render(mode: WorkflowMode, connection = CONNECTION): string {
  stores.queueActions.setWorkflowMode(mode)
  return renderToStaticMarkup(createElement(SpecialistDeck, { connection, workflowMode: mode }))
}

const section = (id: string) => `data-section="${id}"`
const button = (html: string, action: string): string => {
  const match = html.match(new RegExp(`<button[^>]*data-action="${action}"[^>]*>[^<]*`))
  assert.ok(match, `missing ${action} button`)
  return match[0]
}
const pressed = (html: string, value: string): boolean => (
  new RegExp(`data-value="${value}" aria-pressed="true"`).test(html)
)

function checks(timelineEdited = false, licenseOk = true, connection = CONNECTION) {
  return model.buildDeckChecks({
    connection,
    queue: stores.queueStore.getState(),
    activeMedia: stores.stageStore.getState().activeMedia,
    context: model.readBuildContext(licenseOk),
    timelineEdited,
  })
}
const blockedIds = (...args: Parameters<typeof checks>) => (
  checks(...args).filter((check) => check.status === 'blocked').map((check) => check.id)
)

interface Call {
  method: string
  url: string
  body: Record<string, any> | null
}

function fakeCore(reply: (call: Call) => { status?: number; body: unknown }) {
  const calls: Call[] = []
  const fetchImpl = (async (input: unknown, init?: RequestInit) => {
    const call: Call = {
      method: init?.method ?? 'GET',
      url: String(input),
      body: typeof init?.body === 'string' ? JSON.parse(init.body) : null,
    }
    calls.push(call)
    const result = call.url.endsWith('/models/license-acceptance') ? { body: {} } : reply(call)
    return new Response(JSON.stringify(result.body), { status: result.status ?? 200 })
  }) as typeof fetch
  const sent = () => calls.filter((call) => !call.url.endsWith('/models/license-acceptance'))
  return { calls, sent, fetchImpl }
}

const jobCreated = {
  body: { job_id: 'job-1', batch_id: 'batch-1', state: 'queued', created_at: '2027-01-02T00:00:00Z', event_cursor: 0 },
}
const batchCreated = (paths: string[]) => ({
  body: {
    batch_id: 'batch-2',
    state: 'queued',
    accepted_count: paths.length,
    rejected_count: 0,
    items: paths.map((input, index) => ({ input, job_id: `job-${index}`, state: 'queued', error: null })),
  },
})

describe('SpecialistDeck workflow modes', () => {
  it('renders the de-mosaic inspector with every restoration section', () => {
    ready('demosaic')
    const html = render('demosaic')
    assert.match(html, /data-testid="specialist-deck" data-mode="demosaic"/)
    assert.match(html, /aria-label="De-Mosaic settings"/)
    for (const id of ['coverage', 'models-restoration', 'chain', 'face', 'lora', 'splice', 'output', 'plan']) {
      assert.ok(html.includes(section(id)), `missing section ${id}`)
    }
    assert.ok(!html.includes(section('models-blur')))
    assert.ok(!html.includes(section('models-upscale')))
    for (const label of ['Fast Clean', 'Balanced Studio', 'Cinema Archival', 'Kiyo v4', 'Kiyo LTX v1.2']) {
      assert.ok(html.includes(label), `missing ${label}`)
    }
    assert.match(button(html, 'restore-now'), /Restore Now$/)
  })

  it('adds the deblur specialists in deblur mode', () => {
    ready('deblur')
    const html = render('deblur')
    assert.ok(html.includes(section('models-blur')))
    assert.ok(html.includes(section('models-restoration')))
    assert.ok(html.includes('Restormer Defocus') && html.includes('Restormer Motion'))
  })

  it('shows only upscalers in upscale mode', () => {
    ready('upscale')
    const html = render('upscale')
    assert.ok(html.includes(section('models-upscale')))
    for (const id of ['coverage', 'models-restoration', 'face', 'lora', 'splice']) {
      assert.ok(!html.includes(section(id)), `unexpected section ${id}`)
    }
    for (const label of ['4x SPAN', '4x RealPLKSR', '4x Real-ESRGAN']) assert.ok(html.includes(label))
    assert.match(button(html, 'restore-now'), /Upscale Now$/)
  })

  it('shows converter presets and Faster-Whisper controls in convert mode', () => {
    ready('convert_subtitles')
    stores.queueActions.setChain({ subtitlesEnabled: true })
    const html = render('convert_subtitles')
    assert.ok(html.includes(section('subtitles')))
    assert.ok(!html.includes('op-preset-bar'))
    assert.match(html, /Faster-Whisper/)
    assert.match(html, /NVENC/)
    assert.match(html, /CRF/)
    assert.match(html, /VAD/i)
    assert.match(button(html, 'restore-now'), /Convert Now$/)
  })

  it('opens upscalers when upscaling is chained after restoration', () => {
    ready('demosaic')
    stores.queueActions.setChain({ chainUpscale: true })
    assert.ok(render('demosaic').includes(section('models-upscale')))
    assert.equal(stores.resolveUpscaleMode(stores.queueStore.getState()), 'restore_then_upscale')
  })
})

describe('Coverage modes', () => {
  it('shows sensitivity for auto spans', () => {
    ready()
    const html = render('demosaic')
    assert.ok(pressed(html, 'auto_spans'))
    assert.ok(pressed(html, 'balanced'))
    assert.match(html, /aria-label="Detection sensitivity"/)
    assert.doesNotMatch(html, /aria-label="Span propagation"/)
  })

  it('shows propagation and blocks an empty manual brush run', () => {
    ready()
    stores.queueActions.setCoverageMode('manual_brush')
    const html = render('demosaic')
    assert.ok(pressed(html, 'manual_brush'))
    assert.match(html, /aria-label="Span propagation"/)
    assert.match(html, /data-value="optical_flow"[^>]*disabled=""/)
    assert.ok(blockedIds().includes('brush'))
    assert.match(button(html, 'restore-now'), /disabled=""/)

    stores.stageActions.beginStroke(4, [0.25, 0.25])
    stores.stageActions.extendStroke([0.4, 0.4])
    stores.stageActions.endStroke()
    assert.deepEqual(blockedIds(), [])
    assert.doesNotMatch(button(render('demosaic'), 'restore-now'), /disabled=""/)
  })

  it('sends bbox-tracked strokes with the span range', () => {
    ready()
    stores.queueActions.setCoverageMode('manual_brush')
    stores.stageActions.setPropagateMode('bbox_track')
    stores.stageActions.beginStroke(4, [0.5, 0.5])
    stores.stageActions.endStroke()
    const request = stores.queueActions.buildJobRequest('F:\\Videos\\clip.mp4', model.readBuildContext(true))!
    const settings = request.restoration_settings!
    assert.equal(settings.coverage_mode, 'manual_brush')
    assert.equal(settings.manual_strokes!.length, 1)
    assert.equal(settings.manual_strokes![0]!.propagate_mode, 'bbox_track')
    assert.equal(settings.manual_strokes![0]!.start_frame, 0)
    assert.equal(settings.manual_strokes![0]!.end_frame, 299)
    assert.deepEqual(api.validateCreateJobRequest(request), [])
  })

  it('marks full frame requests and drops brush strokes', () => {
    ready('deblur')
    stores.stageActions.beginStroke(0, [0.5, 0.5])
    stores.stageActions.endStroke()
    stores.queueActions.setCoverageMode('full_frame')
    assert.match(render('deblur'), /Every frame is restored in full/)
    const request = stores.queueActions.buildJobRequest('F:\\Videos\\clip.mp4', model.readBuildContext(true))!
    assert.equal(request.restoration_settings!.full_frame, true)
    assert.deepEqual(request.restoration_settings!.manual_strokes, [])
    assert.equal(request.restoration_settings!.selected_artifact_types, null)
    assert.deepEqual(api.validateCreateJobRequest(request), [])
  })
})

describe('Face identity and LoRA', () => {
  it('locks the reference to the playhead frame', () => {
    ready()
    stores.timelineActions.seekFrame(42)
    lockPlayheadReference()
    stores.queueActions.updateFaceIdentity({ face_enhancement_enabled: true, fidelity: 0.4 })
    const html = render('demosaic')
    assert.match(html, /Reference: frame 42/)
    assert.match(html, /GFPGAN/)
    assert.match(html, /CodeFormer/)
    assert.match(html, /non-commercial work only/)
    const request = stores.queueActions.buildJobRequest('F:\\Videos\\clip.mp4', model.readBuildContext(true))!
    assert.equal(request.restoration_settings!.reference_frame_index, 42)
    assert.equal(request.restoration_settings!.face_fidelity, 0.4)
    assert.deepEqual(api.validateCreateJobRequest(request), [])
  })

  it('blocks identity lock until the non-commercial opt-in is ticked', () => {
    ready()
    stores.queueActions.updateFaceIdentity({ face_identity_lock_enabled: true })
    assert.ok(blockedIds().includes('identity-consent'))
    stores.queueActions.updateFaceIdentity({ allow_non_commercial_identity_models: true, reference_frame_index: 1 })
    assert.ok(!blockedIds().includes('identity-consent'))
  })

  it('lists multiple enabled adapters with fractional strengths and blocks zero-strength enabled adapters', () => {
    ready()
    stores.queueActions.updateRestoration({ model_id: 'kiyo-ltx-v1.2' })
    stores.queueActions.addLoraModule({ path: 'F:\\Lora\\first.safetensors', strength: 1, enabled: true })
    stores.queueActions.addLoraModule({ path: 'F:\\Lora\\second.safetensors', strength: 0.65, enabled: true })
    const html = render('demosaic')
    assert.match(html, /first\.safetensors/)
    assert.match(html, /second\.safetensors/)
    assert.match(html, /2 enabled/)
    assert.ok(!blockedIds().includes('lora-count'))
    assert.ok(!blockedIds().includes('lora-strength'))

    stores.queueActions.updateLoraModule('F:\\Lora\\second.safetensors', { strength: 0 })
    assert.ok(blockedIds().includes('lora-strength'))
  })

  it('blocks the licensed model when the license is declined', () => {
    ready()
    stores.queueActions.updateRestoration({ model_id: model.LTX_MODEL_ID })
    assert.ok(blockedIds(false, false).includes('license'))
    assert.ok(!blockedIds(false, true).includes('license'))
  })

  it('needs no LTX license in Turbo, where Core runs Kiyo v4, unless an adapter is selected', () => {
    ready()
    stores.queueActions.updateRestoration({ model_id: model.LTX_MODEL_ID })
    stores.queueActions.setPerformanceMode('turbo_trt')
    assert.ok(!blockedIds(false, false).includes('license'))
    assert.equal(checks(false, false).find((check) => check.id === 'turbo-model')?.status, 'warning')

    stores.queueActions.updateFaceIdentity({ face_identity_lock_enabled: true })
    assert.ok(blockedIds(false, false).includes('identity-consent'))

    stores.queueActions.addLoraModule({ path: 'F:\\Lora\\a.safetensors', strength: 1, enabled: true })
    assert.ok(blockedIds(false, false).includes('license'))
  })
})

describe('Restoration specialists', () => {
  it('allows face-only restoration and blocks a run with no specialist', () => {
    ready()
    assert.match(render('demosaic'), /turn off for face-only restoration/)
    stores.queueActions.updateRestoration({ restore_general_enabled: false })
    assert.ok(blockedIds().some((id) => id.startsWith('request-')))

    stores.queueActions.updateFaceIdentity({ face_enhancement_enabled: true })
    assert.deepEqual(blockedIds(), [])
    const request = stores.queueActions.buildJobRequest('F:\\Videos\\clip.mp4', model.readBuildContext(true))!
    assert.equal(request.restoration_settings!.restore_general_enabled, false)
  })
})

describe('Splice mode and output preflight', () => {
  it('defaults to Smart GOP with telemetry-only verification', () => {
    ready()
    const html = render('demosaic')
    assert.ok(pressed(html, 'smart_gop'))
    assert.match(html, /Telemetry only/)
    const request = stores.queueActions.buildJobRequest('F:\\Videos\\clip.mp4', model.readBuildContext(true))!
    assert.equal(request.output.splice_mode, 'smart_gop')
    assert.equal(request.restoration_settings!.strict_auto_revert, false)

    stores.queueActions.setSpliceMode('full_reencode')
    stores.queueActions.setStrictAutoRevert(true)
    const strict = stores.queueActions.buildJobRequest('F:\\Videos\\clip.mp4', model.readBuildContext(true))!
    assert.equal(strict.output.splice_mode, 'full_reencode')
    assert.equal(strict.restoration_settings!.strict_auto_revert, true)
    assert.match(render('demosaic'), /reverted to the original footage/)
  })

  it('blocks when Core, the source, or the output folder is missing', () => {
    assert.deepEqual(blockedIds(false, true, OFFLINE), ['core', 'source', 'output-root'])
    const html = render('demosaic', OFFLINE)
    assert.match(button(html, 'restore-now'), /disabled=""/)
    assert.match(button(html, 'add-to-queue'), /disabled=""/)
  })

  it('is ready once Core, a video, and an output folder exist', () => {
    ready()
    assert.deepEqual(blockedIds(), [])
    const html = render('demosaic')
    assert.doesNotMatch(button(html, 'restore-now'), /disabled=""/)
    assert.doesNotMatch(button(html, 'add-to-queue'), /disabled=""/)
  })

  it('rejects relative output folders and accepts local ones', () => {
    assert.equal(typeof model.checkOutputRoot('renders'), 'string')
    assert.equal(model.checkOutputRoot('F:\\Renders'), null)
    assert.equal(model.stillOutputPath('F:\\Renders\\', 'photo.jpg'), 'F:\\Renders\\photo_restored.png')
  })

  it('warns that timeline exclusions are preview-only', () => {
    ready()
    const warning = checks(true).find((check) => check.id === 'timeline')
    assert.equal(warning?.status, 'warning')
  })

  it('limits still images to the restore-only auto route', () => {
    ready('demosaic', [video('photo', { mediaKind: 'image', name: 'photo.png', path: 'F:\\Videos\\photo.png', frameCount: 1 })])
    assert.deepEqual(blockedIds(), [])
    assert.match(button(render('demosaic'), 'add-to-queue'), /disabled=""/)
    stores.queueActions.setCoverageMode('full_frame')
    assert.ok(blockedIds().includes('still-coverage'))
    stores.queueActions.setChain({ chainUpscale: true })
    assert.ok(blockedIds().includes('still-mode'))
  })

  it('blocks convert mode with nothing enabled', () => {
    ready('convert_subtitles')
    stores.queueActions.setChain({ convertEnabled: false, subtitlesEnabled: false })
    assert.ok(blockedIds().includes('mode'))
  })
})

describe('Hub status parsing', () => {
  it('maps ready, installed, and missing entries', () => {
    assert.deepEqual(model.parseHubStatuses({ models: [
      { model_id: 'kiyo-v4', ready: true },
      { model_id: 'fast.span', installed: true },
      { model_id: 'restormer-motion' },
      null,
    ] }), { 'kiyo-v4': 'ready', 'fast.span': 'installed', 'restormer-motion': 'missing' })
    assert.deepEqual(model.parseHubStatuses(null), {})
  })
})

describe('submitDeck', () => {
  it('creates one API v2 job for Restore Now and records the batch', async () => {
    ready()
    const core = fakeCore(() => jobCreated)
    const result = await submit.submitDeck(CONNECTION, 'now', core.fetchImpl)
    assert.deepEqual(result, { ok: true, message: 'Job started.' })
    const [call] = core.sent()
    assert.equal(call!.url, 'http://127.0.0.1:8765/api/v2/jobs')
    assert.equal(call!.body!.mode, 'restore_only')
    assert.deepEqual(call!.body!.source, { kind: 'file', path: 'F:\\Videos\\clip.mp4' })
    assert.equal(call!.body!.restoration_settings.coverage_mode, 'auto_spans')
    assert.equal(call!.body!.output.splice_mode, 'smart_gop')
    assert.equal(stores.queueStore.getState().batches[0]!.batch_id, 'batch-1')
    assert.equal(stores.telemetryStore.getState().jobState, 'QUEUED')
  })

  it('queues every video in the bin as one batch', async () => {
    ready('upscale', [video('one'), video('two')])
    const paths = ['F:\\Videos\\one.mp4', 'F:\\Videos\\two.mp4']
    const core = fakeCore(() => batchCreated(paths))
    const result = await submit.submitDeck(CONNECTION, 'queue', core.fetchImpl)
    assert.deepEqual(result, { ok: true, message: '2 queued.' })
    const [call] = core.sent()
    assert.equal(call!.url, 'http://127.0.0.1:8765/api/v2/batches')
    assert.equal(call!.body!.mode, 'upscale_only')
    assert.deepEqual(call!.body!.sources.map((source: { path: string }) => source.path), paths)
    assert.equal(call!.body!.restoration_settings, null)
  })

  it('keeps brush strokes bound to the active file', () => {
    ready('demosaic', [video('one'), video('two')])
    assert.equal(submit.queueSources().length, 2)
    stores.queueActions.setCoverageMode('manual_brush')
    assert.deepEqual(submit.queueSources(), [{ kind: 'file', path: 'F:\\Videos\\one.mp4' }])
  })

  it('sends a convert and subtitle job', async () => {
    ready('convert_subtitles')
    stores.queueActions.setChain({ subtitlesEnabled: true })
    const core = fakeCore(() => jobCreated)
    const result = await submit.submitDeck(CONNECTION, 'now', core.fetchImpl)
    assert.equal(result.ok, true, result.message)
    const body = core.sent()[0]!.body!
    assert.equal(body.mode, 'convert_and_subtitle')
    assert.equal(body.restoration_settings, null)
    assert.ok(body.convert)
    assert.ok(body.subtitle)
    assert.equal(body.output.codec, stores.queueStore.getState().convert.codec)
  })

  it('routes still images to the image restore endpoint', async () => {
    ready('demosaic', [video('photo', { mediaKind: 'image', name: 'photo.png', path: 'F:\\Videos\\photo.png', frameCount: 1 })])
    const core = fakeCore(() => ({ body: { output_path: 'F:\\Renders\\photo_restored.png' } }))
    const result = await submit.submitDeck(CONNECTION, 'now', core.fetchImpl)
    assert.deepEqual(result, { ok: true, message: 'Image restored.' })
    const [call] = core.sent()
    assert.equal(call!.url, 'http://127.0.0.1:8765/api/v2/restore/image')
    assert.equal(call!.body!.input_path, 'F:\\Videos\\photo.png')
    assert.equal(call!.body!.output_path, 'F:\\Renders\\photo_restored.png')
  })

  it('surfaces Core errors without recording a batch', async () => {
    ready()
    const core = fakeCore(() => ({ status: 409, body: { error: { code: 'busy', message: 'Queue is busy.' } } }))
    const result = await submit.submitDeck(CONNECTION, 'now', core.fetchImpl)
    assert.equal(result.ok, false)
    assert.match(result.message, /Queue is busy/)
    assert.deepEqual(stores.queueStore.getState().batches, [])
  })

  it('sends nothing while disconnected or without media', async () => {
    const core = fakeCore(() => jobCreated)
    assert.equal((await submit.submitDeck(OFFLINE, 'now', core.fetchImpl)).message, OFFLINE.statusMessage)
    assert.equal((await submit.submitDeck(CONNECTION, 'now', core.fetchImpl)).ok, false)
    assert.equal(core.calls.length, 0)
  })
})
