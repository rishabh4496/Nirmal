import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { after, before, beforeEach, describe, it } from 'node:test'
import { createServer } from 'vite'

import type { MediaBinItem } from '../src/contracts/opticalStudioContract.ts'
import type { WorkflowMode } from '../src/scene/themes.ts'

type Stores = typeof import('../src/stores/index.ts')
type QueueModule = typeof import('../src/stores/queueStore.ts')
type BridgeModule = typeof import('../src/stage/useInstantFrameBridge.ts')
type SubmitModule = typeof import('../src/deck/deckSubmit.tsx')
type DeckModelModule = typeof import('../src/deck/deckModel.tsx')
type ChainBarModule = typeof import('../src/deck/StageChainBar.tsx')

let server: Awaited<ReturnType<typeof createServer>>
let stores: Stores
let queue: QueueModule
let bridge: BridgeModule
let submit: SubmitModule
let model: DeckModelModule
let chainBar: ChainBarModule

const CONNECTION = { connected: true, port: 8765, sessionToken: 'session-token', statusMessage: 'Connected' }
const read = (relative: string) => readFileSync(new URL(`../${relative}`, import.meta.url), 'utf8')
const lineCount = (relative: string) => read(relative).split('\n').length - 1

const video = (overrides: Partial<MediaBinItem> = {}): MediaBinItem => ({
  id: 'clip-w9',
  path: 'F:\\Videos\\clip-w9.mp4',
  name: 'clip-w9.mp4',
  mediaKind: 'video',
  width: 1280,
  height: 720,
  fps: 30,
  frameCount: 300,
  durationSeconds: 10,
  codec: 'h264',
  thumbnailUrl: null,
  sizeBytes: 1_000_000,
  ...overrides,
})

const still = (overrides: Partial<MediaBinItem> = {}): MediaBinItem => video({
  id: 'still-w9',
  path: 'F:\\Stills\\still-w9.png',
  name: 'still-w9.png',
  mediaKind: 'image',
  frameCount: 1,
  fps: null,
  durationSeconds: null,
  codec: 'png',
  ...overrides,
})

const span = (spanId: string, startFrame: number, endFrame: number, included: boolean) => ({
  spanId, startFrame, endFrame, included, kind: 'mosaic', confidence: 0.9, reviewBadge: null,
})

interface Call {
  method: string
  url: string
  body: Record<string, any> | null
}

/** Records every Core call and answers the license route on its own, as the deck's own tests do. */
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

const batchCreated = (paths: string[]) => ({
  body: {
    batch_id: 'batch-w9',
    state: 'queued',
    accepted_count: paths.length,
    rejected_count: 0,
    items: paths.map((input, index) => ({ input, job_id: `job-${index}`, state: 'queued', error: null })),
  },
})
const stillRestored = { body: { output_path: 'F:\\Renders\\still-w9_restored.png' } }

function setTimeline(partial: Record<string, unknown>) {
  stores.timelineStore.setState({
    totalFrames: 300, trimInFrame: 0, trimOutFrame: 299, spans: [], selectedSpanId: null,
    currentFrame: 0, isPlaying: false, isScrubbing: false, ...partial,
  } as never)
}

function readyDeck(mode: WorkflowMode, media: MediaBinItem[]): void {
  stores.workspaceActions.addMedia(media)
  stores.queueActions.setWorkflowMode(mode)
  stores.queueActions.setOutput({ ...stores.queueStore.getState().output, output_root: 'F:\\Renders' })
}

before(async () => {
  server = await createServer({
    root: new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'),
    logLevel: 'silent',
    appType: 'custom',
    server: { middlewareMode: true, hmr: false, ws: false },
  })
  // One Vite graph, so the stores every module reads are the same instances the tests write.
  stores = await server.ssrLoadModule('/src/stores/index.ts') as Stores
  queue = await server.ssrLoadModule('/src/stores/queueStore.ts') as QueueModule
  bridge = await server.ssrLoadModule('/src/stage/useInstantFrameBridge.ts') as BridgeModule
  submit = await server.ssrLoadModule('/src/deck/deckSubmit.tsx') as SubmitModule
  model = await server.ssrLoadModule('/src/deck/deckModel.tsx') as DeckModelModule
  chainBar = await server.ssrLoadModule('/src/deck/StageChainBar.tsx') as ChainBarModule
})

after(async () => {
  await server.close()
})

beforeEach(() => {
  stores.queueActions.reset()
  stores.stageActions.reset()
  setTimeline({})
})

const withState = (partial: Partial<ReturnType<typeof queue.queueStore.getState>>) => ({
  ...queue.INITIAL_QUEUE_STATE,
  ...partial,
})

const BUILD_CONTEXT = { manualStrokes: [], propagateMode: 'none', spanFrames: null, licenseAccepted: true } as const

describe('W9-FLOW-01 multi-clip batches keep the active clip timeline out of every source', () => {
  const trimmed = {
    ...BUILD_CONTEXT,
    timeline: {
      totalFrames: 300,
      trimInFrame: 10,
      trimOutFrame: 200,
      spans: [span('s-excluded', 40, 60, false)] as never,
    },
  }

  it('omits trim and excluded spans when the batch carries more than one clip', () => {
    queue.queueActions.setWorkflowMode('demosaic')
    const request = queue.queueActions.buildBatchRequest([
      { kind: 'file', path: 'F:\\Videos\\one.mp4' },
      { kind: 'file', path: 'F:\\Videos\\two.mp4' },
    ], trimmed)
    assert.ok(request, 'a restoration batch builds')
    assert.equal('trim_range_frames' in request!.restoration_settings!, false)
    assert.equal('excluded_frame_ranges' in request!.restoration_settings!, false)
  })

  it('keeps the timeline intact for a single-clip run', () => {
    queue.queueActions.setWorkflowMode('demosaic')
    const request = queue.queueActions.buildBatchRequest([{ kind: 'file', path: 'F:\\Videos\\one.mp4' }], trimmed)
    assert.deepEqual(request!.restoration_settings!.trim_range_frames, [10, 200])
    assert.deepEqual(request!.restoration_settings!.excluded_frame_ranges, [[40, 60]])
  })

  it('sends a multi-clip queue over the wire with no clip-one trim', async () => {
    readyDeck('demosaic', [video({ id: 'one', path: 'F:\\Videos\\one.mp4' }), video({ id: 'two', path: 'F:\\Videos\\two.mp4' })])
    setTimeline({ trimInFrame: 10, trimOutFrame: 200 })
    const core = fakeCore(() => batchCreated(['F:\\Videos\\one.mp4', 'F:\\Videos\\two.mp4']))
    const result = await submit.submitDeck(CONNECTION, 'queue', core.fetchImpl)
    assert.equal(result.ok, true)
    const [call] = core.sent()
    assert.equal(call!.url, 'http://127.0.0.1:8765/api/v2/batches')
    assert.equal('trim_range_frames' in call!.body!.restoration_settings, false)
  })
})

describe('W9-PIPE-01 a Convert route chained with restoration or upscale keeps its convert settings', () => {
  it('sends convert on the batch when Convert is focused beside de-mosaic', () => {
    queue.queueStore.setState(withState({ workflowMode: 'convert_subtitles', convertEnabled: true, chainDemosaic: true }))
    const request = queue.queueActions.buildBatchRequest([{ kind: 'file', path: 'F:\\Videos\\one.mp4' }], BUILD_CONTEXT)
    assert.equal(request!.mode, 'restore_only')
    assert.deepEqual(request!.convert, queue.queueStore.getState().convert)
    assert.equal(request!.output.codec, queue.queueStore.getState().convert.codec)
  })

  it('sends convert beside an upscale chain as well', () => {
    queue.queueStore.setState(withState({ workflowMode: 'convert_subtitles', convertEnabled: true, chainUpscale: true }))
    const request = queue.queueActions.buildBatchRequest([{ kind: 'file', path: 'F:\\Videos\\one.mp4' }], BUILD_CONTEXT)
    assert.equal(request!.mode, 'upscale_only')
    assert.ok(request!.convert)
  })

  it('leaves convert null when the restoration is focused and Convert is not the focus', () => {
    queue.queueStore.setState(withState({ workflowMode: 'demosaic', convertEnabled: true, chainUpscale: true }))
    const request = queue.queueActions.buildBatchRequest([{ kind: 'file', path: 'F:\\Videos\\one.mp4' }], BUILD_CONTEXT)
    assert.equal(request!.mode, 'restore_then_upscale')
    assert.equal(request!.convert, null)
  })

  it('never carries convert when Convert itself is off, even with subtitles chained', () => {
    queue.queueStore.setState(withState({ workflowMode: 'convert_subtitles', convertEnabled: false, subtitlesEnabled: true, chainDemosaic: true }))
    const request = queue.queueActions.buildBatchRequest([{ kind: 'file', path: 'F:\\Videos\\one.mp4' }], BUILD_CONTEXT)
    assert.equal(request!.mode, 'restore_only_and_subtitle')
    assert.equal(request!.convert, null)
  })

  it('keeps the convert-only route unchanged', () => {
    queue.queueStore.setState(withState({ workflowMode: 'convert_subtitles', convertEnabled: true }))
    const request = queue.queueActions.buildBatchRequest([{ kind: 'file', path: 'F:\\Videos\\one.mp4' }], BUILD_CONTEXT)
    assert.equal(request!.mode, 'convert_only')
    assert.ok(request!.convert)
  })
})

describe('W9-FLOW-03 / PIPE-03 / FLOW-15 still-image route carries the de-mosaic gate and sensitivity', () => {
  const stillBody = async (queueState: Partial<ReturnType<typeof queue.queueStore.getState>>, restoration: Record<string, unknown> = {}) => {
    readyDeck('demosaic', [still()])
    stores.queueStore.setState({ ...queueState, restoration: { ...stores.queueStore.getState().restoration, ...restoration } } as never)
    const core = fakeCore(() => stillRestored)
    const result = await submit.submitDeck(CONNECTION, 'now', core.fetchImpl)
    assert.equal(result.ok, true, result.message)
    const restore = core.sent().find((call) => call.url.endsWith('/api/v2/restore/image'))
    assert.ok(restore, 'the still route is called')
    return restore!.body!
  }

  it('enables general restoration only while de-mosaic is focused or chained', async () => {
    assert.equal((await stillBody({ workflowMode: 'demosaic' })).restore_general_enabled, true)
    assert.equal((await stillBody({ workflowMode: 'deblur' })).restore_general_enabled, false)
  })

  it('honors the user restore-general switch even when de-mosaic is focused', async () => {
    assert.equal((await stillBody({ workflowMode: 'demosaic' }, { restore_general_enabled: false })).restore_general_enabled, false)
  })

  it('sends the detector threshold for each sensitivity level', async () => {
    assert.equal((await stillBody({ sensitivity: 'low' })).detect_threshold, 0.5)
    assert.equal((await stillBody({ sensitivity: 'balanced' })).detect_threshold, 0.35)
    assert.equal((await stillBody({ sensitivity: 'aggressive' })).detect_threshold, 0.2)
  })
})

describe('W9-FLOW-04 a target size resolves to its exact factor, or blocks when the clip size is unknown', () => {
  const target = { kind: 'target' as const, width: 2560, height: 1440 }

  it('resolves a target against the clip size, clamped to 1x through 4x', () => {
    assert.equal(queue.resolveUpscaleFactor({ kind: 'factor', value: 2 }, null), 2)
    assert.equal(queue.resolveUpscaleFactor(target, { width: 1280, height: 720 }), 2)
    assert.equal(queue.resolveUpscaleFactor({ kind: 'target', width: 8000, height: 8000 }, { width: 1000, height: 1000 }), 4)
    assert.equal(queue.resolveUpscaleFactor({ kind: 'target', width: 640, height: 360 }, { width: 1280, height: 720 }), 1)
    assert.equal(queue.resolveUpscaleFactor(target, { width: 0, height: 0 }), null)
    assert.equal(queue.resolveUpscaleFactor(target, null), null)
  })

  it('sends the resolved factor on a still-image run', async () => {
    readyDeck('demosaic', [still({ width: 1280, height: 720 })])
    stores.queueActions.setChain({ chainUpscale: true })
    stores.queueActions.updateUpscale({ scale: target })
    const core = fakeCore(() => stillRestored)
    const result = await submit.submitDeck(CONNECTION, 'now', core.fetchImpl)
    assert.equal(result.ok, true, result.message)
    const body = core.sent().find((call) => call.url.endsWith('/api/v2/restore/image'))!.body!
    assert.equal(body.scale_factor, 2)
  })

  it('blocks a still-image target whose size is unknown, without calling Core or falling back to 2x', async () => {
    readyDeck('demosaic', [still({ width: 0, height: 0 })])
    stores.queueActions.setChain({ chainUpscale: true })
    stores.queueActions.updateUpscale({ scale: target })
    const core = fakeCore(() => stillRestored)
    const result = await submit.submitDeck(CONNECTION, 'now', core.fetchImpl)
    assert.equal(result.ok, false)
    assert.match(result.message, /dimensions/)
    assert.equal(core.sent().length, 0)
  })

  it('names the blocked target in the deck checks for a still image', () => {
    const activeMedia = still({ width: 0, height: 0 })
    stores.queueStore.setState(withState({ workflowMode: 'demosaic', chainUpscale: true, upscale: { ...queue.INITIAL_QUEUE_STATE.upscale, scale: target } }))
    const checks = model.buildDeckChecks({
      connection: CONNECTION, queue: stores.queueStore.getState(), activeMedia,
      context: model.readBuildContext(true), timelineEdited: false, mediaBin: [],
    })
    assert.equal(checks.find((check) => check.id === 'still-scale')?.status, 'blocked')
  })

  it('previews the resolved factor in Instant Frame, and holds the preview when the size is unknown', () => {
    stores.stageStore.setState({ activeMedia: video() })
    stores.queueStore.setState(withState({ workflowMode: 'upscale', upscale: { ...queue.INITIAL_QUEUE_STATE.upscale, scale: target } }))
    assert.equal(bridge.buildInstantFrameRequest('upscale', [1])?.scale_factor, 2)
    stores.stageStore.setState({ activeMedia: video({ width: 0, height: 0 }) })
    assert.equal(bridge.buildInstantFrameRequest('upscale', [1]), null)
    assert.match(bridge.upscaleTargetBlocker('upscale') ?? '', /dimensions/)
  })
})

describe('W9-FLOW-05 Convert and Subtitles preview both when both are on', () => {
  it('sends convert settings and the subtitle preview together', () => {
    stores.stageStore.setState({ activeMedia: video() })
    stores.queueStore.setState(withState({ workflowMode: 'convert_subtitles', convertEnabled: true, subtitlesEnabled: true }))
    const request = bridge.buildInstantFrameRequest('convert_subtitles', [1])
    assert.equal(request?.render_mode, 'convert')
    assert.ok(request?.convert_settings)
    assert.equal(request?.subtitle_preview?.enabled, true)
  })

  it('keeps a convert-only preview free of a subtitle preview', () => {
    stores.stageStore.setState({ activeMedia: video() })
    stores.queueStore.setState(withState({ workflowMode: 'convert_subtitles', convertEnabled: true, subtitlesEnabled: false }))
    const request = bridge.buildInstantFrameRequest('convert_subtitles', [1])
    assert.equal('subtitle_preview' in (request ?? {}), false)
  })
})

describe('W9-FLOW-08 / FLOW-09 one span-or-trim range, and excluded spans checked under every coverage mode', () => {
  it('returns the selected span clamped to the clip, else the trim bounds, else null with no frames', () => {
    assert.equal(queue.propagationFrameRange({ totalFrames: 0, trimInFrame: 2, trimOutFrame: 9, spans: [], selectedSpanId: null } as never), null)
    assert.deepEqual(queue.propagationFrameRange({ totalFrames: 300, trimInFrame: 5, trimOutFrame: 20, spans: [], selectedSpanId: null } as never), [5, 20])
    const spans = [span('s1', 30, 400, true)] as never
    assert.deepEqual(queue.propagationFrameRange({ totalFrames: 300, trimInFrame: 5, trimOutFrame: 20, spans, selectedSpanId: 's1' } as never), [30, 299])
  })

  it('gives the batch context and the preview strokes the same frame range', () => {
    setTimeline({ totalFrames: 300, trimInFrame: 5, trimOutFrame: 20, spans: [span('s1', 30, 90, true)], selectedSpanId: 's1' })
    stores.stageStore.setState({
      propagateMode: 'bbox_track',
      manualStrokes: [{ stroke_id: 'k', frame_index: 40, propagate_mode: 'none', points: [[0.5, 0.5]], radius_px: 10, erase: false }],
    } as never)
    stores.stageStore.setState({ activeMedia: video() })
    stores.queueStore.setState(withState({ coverageMode: 'manual_brush', workflowMode: 'demosaic' }))
    const batch = model.readBuildContext(true)
    assert.deepEqual(batch.spanFrames, [30, 90])
    const request = bridge.buildInstantFrameRequest('demosaic', [1])
    assert.equal(request?.manual_strokes?.[0]?.start_frame, 30)
    assert.equal(request?.manual_strokes?.[0]?.end_frame, 90)
  })

  it('checks excluded spans in the preview path regardless of coverage mode', () => {
    const source = read('src/stage/useInstantFrameBridge.ts')
    assert.equal(/coverageMode === 'auto_spans'\s*&&\s*spanAt/.test(source), false, 'no coverage gate on the excluded-span check')
    assert.equal((source.match(/spanAt\(spans, frame\)\?\.included === false/g) ?? []).length >= 2, true)
  })
})

describe('W9-FLOW-07 a failed Tier 1 never reports a Tier 2 failure or keeps an older frame', () => {
  it('keys the Tier 2 failure on a frame delivered for the same request, not the stale on-screen frame', () => {
    const source = read('src/stage/useInstantFrameBridge.ts')
    assert.equal(source.includes('tier1OnScreen'), false)
    assert.ok(source.includes('sent?.request.tiers?.includes(2) && deliveredSeq === sent.seq'))
  })
})

describe('W9-FLOW-10 each pipeline pill counts the work its own stage queued', () => {
  const batch = (mode: string, items: Array<{ state: string }>) => ({
    batch_id: `b-${mode}-${items.length}`, mode, items,
  } as never)

  it('maps batch modes onto the pills they answer to', () => {
    assert.deepEqual(queue.stagesForBatchMode('restore_only'), ['demosaic', 'deblur'])
    assert.deepEqual(queue.stagesForBatchMode('upscale_only'), ['upscale'])
    assert.deepEqual(queue.stagesForBatchMode('restore_then_upscale'), ['demosaic', 'deblur', 'upscale'])
    assert.deepEqual(queue.stagesForBatchMode('convert_and_subtitle'), ['convert_subtitles'])
    assert.deepEqual(queue.stagesForBatchMode('subtitle_only'), ['convert_subtitles'])
    assert.deepEqual(queue.stagesForBatchMode(null), [])
  })

  it('counts only pending items, per stage, instead of one total', () => {
    const counts = queue.pendingCountsByStage([
      batch('upscale_only', [{ state: 'queued' }, { state: 'completed' }]),
      batch('convert_only', [{ state: 'running' }, { state: 'queued' }]),
      batch('restore_only', [{ state: 'completed' }]),
    ])
    assert.equal(counts.upscale, 1)
    assert.equal(counts.convert_subtitles, 2)
    assert.equal(counts.demosaic, undefined)
    assert.equal(counts.deblur, undefined)
  })

  it('wires the TopBar pill badges to the per-stage counts', () => {
    const topBar = read('src/layout/TopBar.tsx')
    assert.match(topBar, /pendingCountsByStage\(state\.batches\)/)
    assert.equal(/countQueueWork\(state\.batches\)\.pending/.test(topBar), false, 'no total count on the pills')
    assert.match(topBar, /\(pendingByStage\[mode\] \?\? 0\) > 0/)
    assert.ok(lineCount('src/layout/TopBar.tsx') < 350, 'TopBar.tsx must stay under 350 lines')
  })
})

describe('W9-FLOW-12 the Subtitles chip follows subtitlesEnabled in Convert focus, and the last stage cannot be removed', () => {
  const chips = (html: string) => {
    const out: Record<string, { pressed: boolean; disabled: boolean }> = {}
    for (const match of html.matchAll(/<button[^>]*data-stage="([a-z_]+)"[^>]*>/g)) {
      const tag = match[0]
      out[match[1]!] = {
        pressed: /aria-pressed="true"/.test(tag),
        disabled: /disabled=""/.test(tag),
      }
    }
    return out
  }
  const render = () => renderToStaticMarkup(createElement(chainBar.StageChainBar))

  it('shows Subtitles off in Convert focus until subtitlesEnabled is on', () => {
    queue.queueStore.setState(withState({ workflowMode: 'convert_subtitles', convertEnabled: true, subtitlesEnabled: false }))
    assert.equal(chips(render()).convert_subtitles?.pressed, false)
    queue.queueStore.setState(withState({ workflowMode: 'convert_subtitles', convertEnabled: true, subtitlesEnabled: true }))
    assert.equal(chips(render()).convert_subtitles?.pressed, true)
  })

  it('disables the only active stage so it cannot be turned off', () => {
    queue.queueStore.setState(withState({ workflowMode: 'demosaic' }))
    const demosaic = chips(render()).demosaic
    assert.equal(demosaic?.pressed, true)
    assert.equal(demosaic?.disabled, true)
  })

  it('leaves a chip enabled when another stage is active beside it', () => {
    queue.queueStore.setState(withState({ workflowMode: 'demosaic', chainUpscale: true }))
    const rendered = chips(render())
    assert.equal(rendered.demosaic?.disabled, false)
    assert.equal(rendered.upscale?.disabled, false)
  })

  it('keeps Subtitles removable in Convert focus while Convert still runs', () => {
    queue.queueStore.setState(withState({ workflowMode: 'convert_subtitles', convertEnabled: true, subtitlesEnabled: true }))
    assert.equal(chips(render()).convert_subtitles?.disabled, false)
    queue.queueStore.setState(withState({ workflowMode: 'convert_subtitles', convertEnabled: false, subtitlesEnabled: true }))
    assert.equal(chips(render()).convert_subtitles?.disabled, true)
  })
})

describe('W9-FLOW-13 Pin Snapshot B waits for Snapshot A', () => {
  it('disables Pin Snapshot B unless Snapshot A exists', () => {
    const chrome = read('src/stage/StageChrome.tsx')
    assert.match(chrome, /const hasSnapshotA = useStageStore\(\(s\) => s\.pinnedSnapshotA !== null\)/)
    assert.match(chrome, /disabled=\{!pinnable \|\| !hasSnapshotA\}/)
  })
})
