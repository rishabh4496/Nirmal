import assert from 'node:assert/strict'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { after, afterEach, before, beforeEach, describe, it, mock } from 'node:test'
import { createServer } from 'vite'

import type { BatchItemState, BatchItemView, BatchSummaryView } from '../src/components/upscale/types.ts'

type Stores = typeof import('../src/stores/index.ts')
type Drawer = typeof import('../src/drawers/OvernightQueueDrawer.tsx')
type Api = typeof import('../src/lib/upscaleApiV2.ts')

const CONNECTION = { connected: true, port: 8765, sessionToken: 'session-token', statusMessage: 'Connected' }

let server: Awaited<ReturnType<typeof createServer>>
let stores: Stores
let drawer: Drawer
let api: Api

before(async () => {
  server = await createServer({
    root: new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'),
    logLevel: 'silent',
    appType: 'custom',
    server: { middlewareMode: true, hmr: false, ws: false },
  })
  stores = await server.ssrLoadModule('/src/stores/index.ts') as Stores
  drawer = await server.ssrLoadModule('/src/drawers/OvernightQueueDrawer.tsx') as Drawer
  api = await server.ssrLoadModule('/src/lib/upscaleApiV2.ts') as Api
})

after(async () => {
  await server.close()
})

beforeEach(() => {
  stores.queueActions.reset()
})

afterEach(() => {
  // Never leave a countdown interval holding the test process open.
  stores.queueActions.reset()
  mock.timers.reset()
})

const item = (state: BatchItemState, overrides: Partial<BatchItemView> = {}): BatchItemView => ({
  input: 'F:\\Videos\\clip.mp4',
  job_id: 'job-1',
  state,
  error: null,
  output_root: 'F:\\Renders',
  ...overrides,
})

const batch = (state: string, items: BatchItemView[]): BatchSummaryView => ({
  batch_id: 'batch-1',
  state,
  accepted_count: items.length,
  rejected_count: 0,
  mode: 'restore_only',
  items,
})

const render = (open: boolean, connection = CONNECTION) => (
  renderToStaticMarkup(createElement(drawer.OvernightQueueDrawer, { connection, open, onClose: () => {} }))
)

const actionButton = (html: string, action: string): string => {
  const match = html.match(new RegExp(`<button[^>]*data-action="${action}"[^>]*>[^<]*`))
  assert.ok(match, `missing ${action} button`)
  return match[0]
}

function fakeCore(reply: (url: string) => { status?: number; body: unknown }) {
  const calls: string[] = []
  const fetchImpl = (async (input: unknown, init?: RequestInit) => {
    const url = String(input)
    calls.push(`${init?.method ?? 'GET'} ${url.replace('http://127.0.0.1:8765', '')}`)
    const result = reply(url)
    return new Response(JSON.stringify(result.body), { status: result.status ?? 200 })
  }) as typeof fetch
  const client = api.createUpscaleApiV2Client({ baseUrl: 'http://127.0.0.1:8765', token: 'session-token', fetchImpl })
  return { calls, client }
}

const snapshot = (state: string, itemState: BatchItemState) => ({
  body: {
    batch_id: 'batch-1',
    state,
    items: [{ input: 'F:\\Videos\\clip.mp4', job_id: 'job-1', state: itemState, error: null }],
  },
})

describe('OvernightQueueDrawer rendering', () => {
  it('renders nothing while closed and idle', () => {
    assert.equal(render(false), '')
  })

  it('renders an empty queue with the overnight controls', () => {
    const html = render(true)
    assert.match(html, /data-testid="overnight-queue-drawer"/)
    assert.match(html, /Overnight Mode/)
    assert.match(html, /Nothing queued/)
    for (const value of ['none', 'notify', 'open_folder', 'sleep']) {
      assert.match(html, new RegExp(`<option value="${value}"`))
    }
  })

  it('warns that this build cannot sleep the PC', () => {
    stores.queueActions.setOvernight({ enabled: true, postQueueAction: 'sleep' })
    assert.match(render(true), /PC will stay awake/)
  })

  it('offers graceful Stop separately from Cancel for a running batch', () => {
    stores.queueActions.setBatches([batch('running', [item('restoring')])])
    const html = render(true)
    assert.match(actionButton(html, 'stop'), /Stop gracefully/)
    assert.doesNotMatch(actionButton(html, 'stop'), /disabled=""/)
    assert.match(actionButton(html, 'cancel'), />Cancel$/)
    assert.match(actionButton(html, 'resume'), /disabled=""/)
    assert.match(html, /Restoring/)
  })

  it('labels stopping, stopped, and cancelling items distinctly', () => {
    stores.queueActions.setBatches([batch('stopping', [item('stopping')])])
    assert.match(render(true), /class="op-badge">Stopping</)
    stores.queueActions.setBatches([batch('stopped', [item('stopped')])])
    assert.match(render(true), /class="op-badge">Stopped</)
    stores.queueActions.setBatches([batch('cancelling', [item('cancelling')])])
    assert.match(render(true), /class="op-badge">Cancelling</)
  })

  it('disables every batch action while Core is offline', () => {
    stores.queueActions.setBatches([batch('running', [item('restoring')])])
    const html = render(true, { connected: false, port: null, sessionToken: null, statusMessage: 'Offline' })
    for (const action of ['pause', 'resume', 'stop', 'cancel']) {
      assert.match(actionButton(html, action), /disabled=""/)
    }
  })

  it('offers Open in Explorer only for a verified output inside the job root', () => {
    stores.queueActions.setBatches([batch('completed', [
      item('completed', { output_path: 'F:\\Renders\\clip.mp4', output_path_verified: true }),
    ])])
    assert.match(render(true), /Open in Explorer/)
    stores.queueActions.setBatches([batch('completed', [
      item('completed', { output_path: 'F:\\Elsewhere\\clip.mp4', output_path_verified: true }),
    ])])
    assert.doesNotMatch(render(true), /Open in Explorer/)
  })
})

describe('Batch actions', () => {
  it('derives availability from the v2 batch state', () => {
    assert.deepEqual(drawer.availableBatchActions(batch('running', [item('restoring')])),
      { pause: true, resume: false, stop: true, cancel: true })
    assert.deepEqual(drawer.availableBatchActions(batch('stopping', [item('stopping')])),
      { pause: false, resume: false, stop: false, cancel: true })
    assert.deepEqual(drawer.availableBatchActions(batch('stopped', [item('stopped')])),
      { pause: false, resume: true, stop: false, cancel: true })
    assert.deepEqual(drawer.availableBatchActions(batch('completed', [item('completed')])),
      { pause: false, resume: false, stop: false, cancel: false })
    assert.equal(drawer.availableBatchActions(
      batch('stopped', [item('stopped', { resume_eligible: false })]),
    ).resume, true, 'a stopped batch stays resumable at batch level')
  })

  it('sends Stop to /stop and tracks stopping then stopped', async () => {
    stores.queueActions.setBatches([batch('running', [item('restoring')])])
    let phase = snapshot('stopping', 'stopping')
    const core = fakeCore((url) => (url.includes('/jobs/') ? { status: 404, body: {} } : phase))
    assert.equal(await drawer.runBatchAction(core.client, 'batch-1', 'stop'), null)
    assert.deepEqual(core.calls, ['POST /api/v2/batches/batch-1/stop'])
    assert.equal(stores.queueStore.getState().batches[0]!.state, 'stopping')

    phase = snapshot('stopped', 'stopped')
    await drawer.refreshBatch(core.client, 'batch-1')
    assert.equal(stores.queueStore.getState().batches[0]!.state, 'stopped')
    assert.equal(stores.queueStore.getState().batches[0]!.items[0]!.state, 'stopped')
  })

  it('sends Cancel, Pause, and Resume to their own routes', async () => {
    stores.queueActions.setBatches([batch('running', [item('restoring')])])
    const core = fakeCore(() => snapshot('cancelling', 'cancelling'))
    await drawer.runBatchAction(core.client, 'batch-1', 'cancel')
    await drawer.runBatchAction(core.client, 'batch-1', 'pause')
    await drawer.runBatchAction(core.client, 'batch-1', 'resume')
    assert.deepEqual(core.calls, [
      'POST /api/v2/batches/batch-1/cancel',
      'POST /api/v2/batches/batch-1/pause',
      'POST /api/v2/batches/batch-1/resume',
    ])
  })

  it('returns the Core error and leaves the batch untouched', async () => {
    stores.queueActions.setBatches([batch('running', [item('restoring')])])
    const core = fakeCore(() => ({ status: 409, body: { error: { code: 'conflict', message: 'Already stopping.' } } }))
    assert.match((await drawer.runBatchAction(core.client, 'batch-1', 'stop'))!, /Already stopping/)
    assert.equal(stores.queueStore.getState().batches[0]!.state, 'running')
  })

  it('pulls the finished output path from the job snapshot', async () => {
    stores.queueActions.setBatches([batch('running', [item('restoring')])])
    const core = fakeCore((url) => (url.includes('/jobs/')
      ? { body: { job_id: 'job-1', batch_id: 'batch-1', state: 'completed', output_path: 'F:\\Renders\\clip_restored.mp4' } }
      : snapshot('completed', 'completed')))
    await drawer.refreshBatch(core.client, 'batch-1')
    assert.ok(core.calls.includes('GET /api/v2/jobs/job-1'))
    const done = stores.queueStore.getState().batches[0]!.items[0]!
    assert.equal(done.output_path, 'F:\\Renders\\clip_restored.mp4')
    assert.deepEqual(drawer.openableOutput(done), { path: 'F:\\Renders\\clip_restored.mp4', root: 'F:\\Renders' })
  })

  it('refuses unverified outputs and accepts a verified partial', () => {
    assert.equal(drawer.openableOutput(item('completed', { output_path: 'F:\\Renders\\a.mp4' })), null)
    assert.deepEqual(drawer.openableOutput(item('stopped', {
      temp_root: 'F:\\Temp',
      partial_output: { output_path: 'F:\\Temp\\partial.mp4', verified: true } as BatchItemView['partial_output'],
    })), { path: 'F:\\Temp\\partial.mp4', root: 'F:\\Temp' })
  })

  it('reports a sleep request honestly', async () => {
    const commands: string[] = []
    assert.equal(await drawer.requestSystemSleep(async (command) => { commands.push(command); return true }), null)
    assert.deepEqual(commands, ['request_system_sleep'])
    assert.match((await drawer.requestSystemSleep(async () => { throw new Error('unknown command') }))!, /left awake/)
    assert.match((await drawer.requestSystemSleep())!, /desktop app/)
  })
})

describe('Overnight countdown', () => {
  const arm = (finalState: BatchItemState) => {
    stores.queueActions.observeQueueForOvernight([batch('running', [item('restoring')])])
    stores.queueActions.observeQueueForOvernight([batch(finalState, [item(finalState)])])
    return stores.queueStore.getState().overnightRemainingSeconds
  }

  beforeEach(() => {
    mock.timers.enable({ apis: ['setInterval'] })
    stores.queueActions.setOvernight({ enabled: true, postQueueAction: 'notify', countdownSeconds: 5 })
  })

  it('counts down after the queue completes and fires the action once', () => {
    const fired: string[] = []
    const off = stores.queueActions.onOvernightElapsed((action) => fired.push(action))
    assert.equal(arm('completed'), 5)
    assert.match(render(false), /data-testid="overnight-countdown"/)
    assert.match(render(true), /notify in/)
    mock.timers.tick(4000)
    assert.equal(stores.queueStore.getState().overnightRemainingSeconds, 1)
    assert.deepEqual(fired, [])
    mock.timers.tick(1000)
    mock.timers.tick(5000)
    assert.deepEqual(fired, ['notify'])
    assert.equal(stores.queueStore.getState().overnightRemainingSeconds, null)
    off()
  })

  it('can be aborted before it fires', () => {
    const fired: string[] = []
    const off = stores.queueActions.onOvernightElapsed((action) => fired.push(action))
    arm('completed')
    stores.queueActions.abortOvernightCountdown()
    mock.timers.tick(10_000)
    assert.deepEqual(fired, [])
    assert.equal(render(false), '')
    off()
  })

  it('never arms after a Stop or a Cancel', () => {
    assert.equal(arm('stopped'), null)
    assert.equal(arm('cancelled'), null)
  })

  it('does not arm when disabled or when no action is chosen', () => {
    stores.queueActions.setOvernight({ enabled: false })
    assert.equal(arm('completed'), null)
    stores.queueActions.setOvernight({ enabled: true, postQueueAction: 'none' })
    assert.equal(arm('completed'), null)
  })

  it('clamps the countdown length', () => {
    stores.queueActions.setOvernight({ countdownSeconds: 1 })
    assert.equal(stores.queueStore.getState().overnight.countdownSeconds, 5)
    stores.queueActions.setOvernight({ countdownSeconds: 10_000 })
    assert.equal(stores.queueStore.getState().overnight.countdownSeconds, 600)
  })
})
