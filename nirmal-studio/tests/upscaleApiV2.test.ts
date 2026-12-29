import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  WS_V2_MAX_SUBSCRIBE_IDS,
  createUpscaleApiV2Client,
  isCanonicalUuidV4,
  parseWsV2Event,
  parseWsV2ServerFrame,
  validateWsV2SubscribeTarget,
  type ApiV2Error,
  type WsV2CloseEventLike,
  type WsV2Event,
  type WsV2InvalidEventInfo,
  type WsV2MessageEventLike,
  type WsV2SocketLike,
  type WsV2SubscriptionStatus,
} from '../src/lib/upscaleApiV2.ts'

const TOKEN = 'secret-session-token-9f8e7d6c5b4a'
const BASE_URL = 'http://127.0.0.1:49152'
const BATCH_A = '11111111-1111-4111-8111-111111111111'
const BATCH_B = '22222222-2222-4222-8222-222222222222'
const JOB_1 = '33333333-3333-4333-8333-333333333333'
const JOB_2 = '44444444-4444-4444-8444-444444444444'
const JOB_3 = '55555555-5555-4555-8555-555555555555'
const PART_1 = '66666666-6666-4666-8666-666666666666'
const AT = '2026-12-29T08:00:00.000Z'

class FakeWebSocket implements WsV2SocketLike {
  static instances: FakeWebSocket[] = []

  readonly url: string
  readonly sent: string[] = []
  readonly closeCalls: Array<{ code?: number; reason?: string }> = []
  private readonly listeners = new Map<string, Set<(...args: unknown[]) => void>>()

  constructor(url: string) {
    this.url = url
    FakeWebSocket.instances.push(this)
  }

  addEventListener(type: 'open', listener: () => void): void
  addEventListener(type: 'message', listener: (event: WsV2MessageEventLike) => void): void
  addEventListener(type: 'error', listener: () => void): void
  addEventListener(type: 'close', listener: (event: WsV2CloseEventLike) => void): void
  addEventListener(type: string, listener: (...args: unknown[]) => void): void {
    let bucket = this.listeners.get(type)
    if (!bucket) {
      bucket = new Set()
      this.listeners.set(type, bucket)
    }
    bucket.add(listener)
  }

  removeEventListener(type: 'open', listener: () => void): void
  removeEventListener(type: 'message', listener: (event: WsV2MessageEventLike) => void): void
  removeEventListener(type: 'error', listener: () => void): void
  removeEventListener(type: 'close', listener: (event: WsV2CloseEventLike) => void): void
  removeEventListener(type: string, listener: (...args: unknown[]) => void): void {
    this.listeners.get(type)?.delete(listener)
  }

  send(data: string): void {
    this.sent.push(data)
  }

  close(code?: number, reason?: string): void {
    this.closeCalls.push({ code, reason })
  }

  emitOpen(): void {
    for (const listener of Array.from(this.listeners.get('open') ?? [])) listener()
  }

  emitMessage(data: unknown): void {
    for (const listener of Array.from(this.listeners.get('message') ?? [])) listener({ data })
  }

  emitError(): void {
    for (const listener of Array.from(this.listeners.get('error') ?? [])) listener()
  }

  emitClose(code?: number, reason?: string): void {
    for (const listener of Array.from(this.listeners.get('close') ?? [])) listener({ code, reason })
  }

  listenerCount(type: string): number {
    return this.listeners.get(type)?.size ?? 0
  }
}

function resetSockets(): void {
  FakeWebSocket.instances = []
}

function makeEnvelope(
  type: string,
  data: Record<string, unknown>,
  overrides: Record<string, unknown> = {},
): Record<string, unknown> {
  const seq = typeof overrides.batch_seq === 'number' ? overrides.batch_seq : 1
  const jobId = 'job_id' in overrides ? overrides.job_id : null
  return {
    protocol_version: 2,
    batch_id: BATCH_A,
    job_id: jobId,
    seq,
    batch_seq: seq,
    job_seq: jobId === null ? null : 1,
    at: AT,
    type,
    data,
    ...overrides,
  }
}

function samplePartReadyData(state: 'ready' | 'partial_ready' = 'ready'): Record<string, unknown> {
  return {
    part_id: PART_1,
    job_id: JOB_1,
    part_index: 0,
    start_frame: 0,
    end_frame: 299,
    first_pts: 0,
    last_pts: 299000,
    time_base_num: 1,
    time_base_den: 1000,
    engine_context_start: 0,
    engine_context_end: 305,
    state,
    output_relpath: 'parts/part_0000.mp4',
    sha256: 'a'.repeat(64),
    frame_count: 300,
    verification_result: {
      verdict: 'pass',
      playable: true,
      frame_count: 300,
      first_pts: 0,
      last_pts: 299000,
      time_base_num: 1,
      time_base_den: 1000,
    },
    failure_details: null,
    created_at: AT,
    updated_at: AT,
  }
}

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms))
}

describe('API v2 WebSocket validation and parsing', () => {
  it('enforces canonical lowercase UUIDv4 and subscribe constraints', () => {
    assert.equal(isCanonicalUuidV4(BATCH_A), true)
    assert.equal(isCanonicalUuidV4('AAAAAAAA-1111-4111-8111-111111111111'), false)
    assert.equal(isCanonicalUuidV4('not-a-uuid'), false)

    assert.equal(validateWsV2SubscribeTarget({ batchIds: [BATCH_A] }), null)
    assert.equal(validateWsV2SubscribeTarget({ jobIds: [JOB_1], afterSeq: 0 }), null)
    assert.equal(validateWsV2SubscribeTarget({ batchIds: [BATCH_A], maxReconnectAttempts: Number.POSITIVE_INFINITY }), null)
    assert.equal(validateWsV2SubscribeTarget({ batchIds: [BATCH_A], maxReconnectAttempts: 0 }), null)
    assert.equal(validateWsV2SubscribeTarget({ batchIds: [BATCH_A], maxReconnectAttempts: 3 }), null)
    assert.equal(validateWsV2SubscribeTarget({ batchIds: [BATCH_A], onEvent: () => {} }), null)
    assert.equal(validateWsV2SubscribeTarget({ jobIds: [JOB_1], afterSeq: 0, onEvent: () => {} }), null)
    assert.ok(validateWsV2SubscribeTarget({ batchIds: [] }))
    assert.ok(validateWsV2SubscribeTarget({ batchIds: ['AAAAAAAA-1111-4111-8111-111111111111'] }))
    assert.ok(validateWsV2SubscribeTarget({ batchIds: [BATCH_A], afterSeq: -1 }))
    assert.ok(validateWsV2SubscribeTarget({ batchIds: [BATCH_A], afterSeq: 1.5 }))
    assert.ok(validateWsV2SubscribeTarget({ batchIds: [BATCH_A], maxReconnectAttempts: Number.NaN }))
    assert.ok(validateWsV2SubscribeTarget({ batchIds: [BATCH_A], maxReconnectAttempts: Number.NEGATIVE_INFINITY }))
    assert.ok(validateWsV2SubscribeTarget({ batchIds: [BATCH_A], maxReconnectAttempts: -1 }))
    assert.ok(validateWsV2SubscribeTarget({
      batchIds: [BATCH_A],
      afterSeqByBatch: { [BATCH_A]: -2 },
    }))

    const tooMany = Array.from({ length: WS_V2_MAX_SUBSCRIBE_IDS + 1 }, (_, index) => {
      const hex = index.toString(16).padStart(12, '0')
      return `11111111-1111-4111-8111-${hex}`
    })
    assert.ok(validateWsV2SubscribeTarget({ batchIds: tooMany, onEvent: () => {} }))

    const both = { batchIds: [BATCH_A], jobIds: [JOB_1], onEvent: () => {} } as unknown as Parameters<typeof validateWsV2SubscribeTarget>[0]
    assert.ok(validateWsV2SubscribeTarget(both))
  })

  it('parses all persisted v2 event shapes matching nirmal-core store.py', () => {
    const cases: Record<string, unknown>[] = [
      makeEnvelope('batch.snapshot', {
        batch_id: BATCH_A,
        settings_revision: 1,
        manifest: [{
          input: 'F:\\media\\clip.mkv',
          size_bytes: 1234,
          mtime_ns: 999999,
          state: 'queued',
          job_id: JOB_1,
          error: null,
        }],
        counts: { queued: 1, active: 0, completed: 0, failed: 0, cancelled: 0, rejected: 0 },
      }, { batch_seq: 1, job_id: null }),
      makeEnvelope('batch.snapshot', {
        batch_id: BATCH_A,
        action: 'stop',
        manifest: [],
        counts: { queued: 0, active: 0, completed: 0, failed: 0, cancelled: 0, rejected: 0 },
      }, { batch_seq: 2, job_id: null }),
      makeEnvelope('batch.item', {
        batch_id: BATCH_A,
        input: 'F:\\media\\bad.mkv',
        job_id: null,
        state: 'rejected',
        error: { code: 'unsupported_color_profile', message: 'HDR not supported', details: { reason_code: 'hdr' } },
      }, { batch_seq: 3, job_id: null }),
      makeEnvelope('job.state', { job_id: JOB_1, state: 'stopping', action: 'pause' }, { batch_seq: 4, job_id: JOB_1 }),
      makeEnvelope('job.stopping', {
        job_id: JOB_1,
        state: 'stopping',
        draining: true,
        last_committed_frame: 120,
        last_committed_pts: 120000,
      }, { batch_seq: 5, job_id: JOB_1 }),
      makeEnvelope('job.stopped', {
        job_id: JOB_1,
        state: 'stopped',
        completed_percent: 50,
        ready_part_ids: [PART_1],
        partial_ready_part_ids: [],
        partial_output_path: 'F:\\out\\clip.partial.mp4',
        resume_eligible: true,
        assembly_error: null,
        committed_part_ids: [PART_1],
      }, { batch_seq: 6, job_id: JOB_1 }),
      makeEnvelope('part.ready', samplePartReadyData('partial_ready'), { batch_seq: 7, job_id: JOB_1 }),
      makeEnvelope('output.partial_ready', {
        job_id: JOB_1,
        output_path: 'F:\\out\\clip.partial.mp4',
        included_part_ids: [PART_1],
        start_frame: 0,
        end_frame: 299,
        first_pts: 0,
        last_pts: 299000,
        time_base_num: 1,
        time_base_den: 1000,
        frame_count: 300,
        verification: { verdict: 'pass', playable: true },
      }, { batch_seq: 8, job_id: JOB_1 }),
      makeEnvelope('job.snapshot', { job_id: JOB_1, batch_id: BATCH_A, state: 'upscaling' }, { batch_seq: 9, job_id: JOB_1 }),
      makeEnvelope('upscale.progress', {
        job_id: JOB_1,
        model_id: 'realesrgan-x2',
        current_frame: 42,
        current_window: 1,
        completed_windows: 0,
        total_windows: 4,
        effective_resolution: '3840x2160',
        effective_device: 'cuda:0',
      }, { batch_seq: 10, job_id: JOB_1 }),
      makeEnvelope('upscale.profile', {
        job_id: JOB_1,
        model_id: 'realesrgan-x2',
        vram_bytes: 1024,
        ram_bytes: null,
        elapsed_seconds: 1.25,
        selected_device: 'cuda:0',
        device_rationale: 'auto',
      }, { batch_seq: 11, job_id: JOB_1 }),
      makeEnvelope('output_verification.result', {
        job_id: JOB_1,
        verdict: 'pass',
        checks: [{ name: 'frame_count', verdict: 'pass', measured: 300, expected: 300 }],
      }, { batch_seq: 12, job_id: JOB_1 }),
      makeEnvelope('part.progress', { arbitrary_future_field: 1 }, { batch_seq: 13, job_id: JOB_1 }),
    ]

    for (const raw of cases) {
      const parsed = parseWsV2Event(raw)
      assert.equal(parsed.protocol_version, 2)
      assert.equal(parsed.type, raw.type)
      assert.equal(parsed.batch_seq, raw.batch_seq)
    }
  })

  it('rejects malformed, mismatched, and unknown frames without throwing or echoing tokens', () => {
    const invalidInputs: unknown[] = [
      'not-json{',
      'null',
      '[]',
      JSON.stringify({ type: 'auth.ok' }),
      JSON.stringify({ type: 'error', protocol_version: 1, error: { code: 'x', message: 'y' } }),
      JSON.stringify(makeEnvelope('stage.changed', { stage: 'upscale' })),
      JSON.stringify(makeEnvelope('job.completed', { job_id: JOB_1 })),
      JSON.stringify(makeEnvelope(`leak-${TOKEN}`, {})),
      JSON.stringify(makeEnvelope('job.state', { job_id: JOB_1, state: 'queued' }, { protocol_version: 1 })),
      JSON.stringify(makeEnvelope('job.state', { job_id: JOB_1, state: 'queued' }, { seq: 2, batch_seq: 3 })),
      JSON.stringify(makeEnvelope('job.state', { job_id: JOB_1, state: 'queued' }, { batch_seq: 0 })),
      JSON.stringify(makeEnvelope('job.state', { job_id: JOB_1, state: 'unknown_state' })),
      JSON.stringify(makeEnvelope('job.stopping', { job_id: JOB_1, state: 'stopping', draining: 'yes', last_committed_frame: null, last_committed_pts: null })),
      JSON.stringify(makeEnvelope('output.partial_ready', { job_id: JOB_1, output_path: 'x', included_part_ids: 'bad' })),
      JSON.stringify(makeEnvelope('batch.snapshot', {
        batch_id: BATCH_A,
        manifest: [],
        counts: { [`leak-${TOKEN}`]: -1 },
      }, { batch_seq: 1, job_id: null })),
      JSON.stringify(makeEnvelope('batch.item', {
        batch_id: BATCH_B,
        input: 'F:\\media\\clip.mkv',
        job_id: JOB_1,
        state: 'queued',
        error: null,
      }, { batch_id: BATCH_A, batch_seq: 1, job_id: JOB_1 })),
      JSON.stringify(makeEnvelope('job.state', { job_id: JOB_2, state: 'queued' }, { batch_id: BATCH_A, batch_seq: 1, job_id: JOB_1 })),
      JSON.stringify(makeEnvelope('upscale.progress', {
        job_id: JOB_2,
        model_id: 'realesrgan-x2',
        current_frame: 1,
        completed_windows: 0,
        total_windows: 1,
        effective_resolution: null,
        effective_device: null,
      }, { batch_id: BATCH_A, batch_seq: 1, job_id: JOB_1 })),
      JSON.stringify(makeEnvelope('job.snapshot', { job_id: JOB_1, batch_id: null, state: 'queued' }, { batch_id: BATCH_A, batch_seq: 1, job_id: JOB_1 })),
      JSON.stringify(makeEnvelope('job.state', { job_id: null, state: 'queued' }, { batch_id: BATCH_A, batch_seq: 1, job_id: JOB_1 })),
    ]

    for (const input of invalidInputs) {
      const result = parseWsV2ServerFrame(input)
      assert.equal(result.kind, 'invalid', `Expected invalid for ${String(input)}`)
      assert.ok(!result.reason.includes(TOKEN))
      assert.ok(!String(result.eventType ?? '').includes(TOKEN))
    }
  })
})

describe('createUpscaleApiV2Client.subscribeEvents', () => {
  it('authenticates via first frame only, never puts token in URL, tracks per-batch cursors, and deduplicates', () => {
    resetSockets()
    const events: WsV2Event[] = []
    const statuses: WsV2SubscriptionStatus[] = []
    const invalids: WsV2InvalidEventInfo[] = []
    const authSessions: string[] = []

    const client = createUpscaleApiV2Client({
      baseUrl: BASE_URL,
      token: TOKEN,
      webSocketImpl: FakeWebSocket,
    })

    assert.equal(client.buildEventsWebSocketUrl(), 'ws://127.0.0.1:49152/api/v2/events')
    assert.ok(!String(client.buildEventsWebSocketUrl()).includes(TOKEN))

    const subscription = client.subscribeEvents({
      batchIds: [BATCH_A, BATCH_B],
      afterSeq: 0,
      afterSeqByBatch: { [BATCH_A]: 5 },
      onEvent: (event) => events.push(event),
      onStatus: (status) => statuses.push(status),
      onInvalidEvent: (info) => invalids.push(info),
      onAuthenticated: (sessionId) => authSessions.push(sessionId),
    })

    assert.equal(FakeWebSocket.instances.length, 1)
    const socket = FakeWebSocket.instances[0]!
    assert.equal(socket.url, 'ws://127.0.0.1:49152/api/v2/events')
    assert.ok(!socket.url.includes(TOKEN))

    socket.emitOpen()
    assert.deepEqual(JSON.parse(socket.sent[0]!), {
      type: 'auth',
      protocol_version: 2,
      token: TOKEN,
    })

    // Events before auth.ok must be rejected safely without advancing cursors.
    socket.emitMessage(JSON.stringify(makeEnvelope('job.state', { job_id: JOB_1, state: 'upscaling' }, { batch_seq: 9, job_id: JOB_1 })))
    assert.equal(events.length, 0)
    assert.equal(invalids.length, 1)
    assert.deepEqual(subscription.getCursors(), { [BATCH_A]: 5, [BATCH_B]: 0 })

    socket.emitMessage(JSON.stringify({ type: 'auth.ok', session_id: 'sess-1' }))
    assert.deepEqual(authSessions, ['sess-1'])
    assert.deepEqual(socket.sent.slice(1).map((item) => JSON.parse(item)), [
      { type: 'subscribe', batch_ids: [BATCH_A], after_seq: 5 },
      { type: 'subscribe', batch_ids: [BATCH_B], after_seq: 0 },
    ])

    // Duplicate/stale event (batch_seq <= 5) is ignored.
    socket.emitMessage(JSON.stringify(makeEnvelope('job.state', { job_id: JOB_1, state: 'queued' }, { batch_seq: 5, job_id: JOB_1 })))
    // Fresh events advance each batch independently.
    socket.emitMessage(JSON.stringify(makeEnvelope('job.state', { job_id: JOB_1, state: 'upscaling' }, { batch_seq: 6, job_id: JOB_1 })))
    socket.emitMessage(JSON.stringify(makeEnvelope('batch.item', {
      batch_id: BATCH_B,
      input: 'F:\\media\\other.mp4',
      job_id: JOB_2,
      state: 'queued',
      error: null,
    }, { batch_id: BATCH_B, batch_seq: 1, job_id: JOB_2 })))
    // Unknown event rejected without advancing cursor.
    socket.emitMessage(JSON.stringify(makeEnvelope('unknown.type', { msg: TOKEN }, { batch_seq: 7, job_id: JOB_1 })))

    assert.equal(events.length, 2)
    assert.equal(invalids.length, 2)
    assert.deepEqual(subscription.getCursors(), { [BATCH_A]: 6, [BATCH_B]: 1 })
    assert.equal(subscription.getStatus(), 'connected')
    assert.ok(statuses.includes('authenticating'))
    assert.ok(statuses.includes('connected'))

    subscription.close()
    assert.equal(subscription.getStatus(), 'closed')
    assert.equal(socket.listenerCount('message'), 0)
    assert.deepEqual(socket.closeCalls, [{ code: 1000, reason: 'Studio unsubscribed' }])
    // Idempotent close
    subscription.close()
    assert.equal(socket.closeCalls.length, 1)
  })

  it('reconnects with exact per-batch cursors for batchIds and learned batch_id for jobIds', async () => {
    resetSockets()
    const events: WsV2Event[] = []
    const client = createUpscaleApiV2Client({
      baseUrl: BASE_URL,
      token: TOKEN,
      webSocketImpl: FakeWebSocket,
    })

    const sub = client.subscribeEvents({
      jobIds: [JOB_1, JOB_2],
      afterSeq: 0,
      initialReconnectDelayMs: 15,
      maxReconnectDelayMs: 30,
      onEvent: (event) => events.push(event),
    })

    const first = FakeWebSocket.instances[0]!
    first.emitOpen()
    first.emitMessage(JSON.stringify({ type: 'auth.ok', session_id: 'sess-1' }))
    assert.deepEqual(JSON.parse(first.sent[1]!), {
      type: 'subscribe',
      job_ids: [JOB_1, JOB_2],
      after_seq: 0,
    })

    // Event for JOB_1 teaches JOB_1 -> BATCH_A.
    first.emitMessage(JSON.stringify(makeEnvelope('job.state', { job_id: JOB_1, state: 'upscaling' }, { batch_id: BATCH_A, batch_seq: 3, job_id: JOB_1 })))
    // Sibling JOB_3 in BATCH_A advances cursor to 4 without delivering to JOB_1/JOB_2 subscriber.
    first.emitMessage(JSON.stringify(makeEnvelope('job.state', { job_id: JOB_3, state: 'upscaling' }, { batch_id: BATCH_A, batch_seq: 4, job_id: JOB_3 })))
    assert.equal(events.length, 1)
    assert.deepEqual(sub.getCursors(), { [BATCH_A]: 4 })

    first.emitClose(1006, 'connection dropped')
    await delay(40)
    assert.equal(FakeWebSocket.instances.length, 2)
    const second = FakeWebSocket.instances[1]!
    second.emitOpen()
    second.emitMessage(JSON.stringify({ type: 'auth.ok', session_id: 'sess-2' }))

    assert.deepEqual(second.sent.slice(1).map((item) => JSON.parse(item)), [
      { type: 'subscribe', batch_ids: [BATCH_A], after_seq: 4 },
      { type: 'subscribe', job_ids: [JOB_2], after_seq: 0 },
    ])

    sub.close()
  })

  it('redacts tokens in server error frames, stops reconnecting on 1008, and cancels reconnect timer on close', async () => {
    resetSockets()
    const errors: ApiV2Error[] = []
    const statuses: WsV2SubscriptionStatus[] = []
    const client = createUpscaleApiV2Client({
      baseUrl: BASE_URL,
      token: TOKEN,
      webSocketImpl: FakeWebSocket,
    })

    const sub = client.subscribeEvents({
      batchIds: [BATCH_A],
      initialReconnectDelayMs: 25,
      onEvent: () => {},
      onError: (error) => errors.push(error),
      onStatus: (status) => statuses.push(status),
    })

    const socket = FakeWebSocket.instances[0]!
    socket.emitOpen()
    socket.emitMessage(JSON.stringify({ type: 'auth.ok', session_id: 'sess-1' }))
    // Non-fatal server error frame keeps subscription connected and redacts token.
    socket.emitMessage(JSON.stringify({
      protocol_version: 2,
      type: 'error',
      error: { code: 'not_found', message: `bad ${TOKEN}`, details: { echo: TOKEN } },
    }))
    assert.equal(sub.getStatus(), 'connected')
    assert.equal(errors[0]?.message, 'bad [redacted]')
    assert.deepEqual(errors[0]?.details, { echo: '[redacted]' })

    // Policy rejection (1008) fails permanently without reconnecting.
    socket.emitClose(1008, 'policy violation')
    assert.equal(sub.getStatus(), 'failed')
    await delay(50)
    assert.equal(FakeWebSocket.instances.length, 1)
    assert.equal(errors.length, 2)

    // Disposing during reconnect backoff cancels scheduled reconnect.
    resetSockets()
    const sub2 = client.subscribeEvents({
      batchIds: [BATCH_A],
      initialReconnectDelayMs: 30,
      onEvent: () => {},
    })
    const s2 = FakeWebSocket.instances[0]!
    s2.emitOpen()
    s2.emitClose(1006, 'transient')
    assert.equal(sub2.getStatus(), 'reconnecting')
    sub2.close()
    await delay(60)
    assert.equal(FakeWebSocket.instances.length, 1)
    assert.equal(sub2.getStatus(), 'closed')
  })

  it('fails closed without opening a socket when disconnected or given a token in baseUrl', () => {
    resetSockets()
    const errors: ApiV2Error[] = []
    const client = createUpscaleApiV2Client({
      baseUrl: `${BASE_URL}?token=${TOKEN}`,
      token: TOKEN,
      webSocketImpl: FakeWebSocket,
    })

    const sub = client.subscribeEvents({
      batchIds: [BATCH_A],
      onEvent: () => {},
      onError: (error) => errors.push(error),
    })

    assert.equal(FakeWebSocket.instances.length, 0)
    assert.equal(sub.getStatus(), 'failed')
    assert.equal(errors[0]?.code, 'engine_not_available')
    sub.close()
    assert.equal(sub.getStatus(), 'closed')
  })

  it('uses lower-bound after_seq for unknown jobIds when afterSeqByBatch is lower than afterSeq', () => {
    resetSockets()
    const events: WsV2Event[] = []
    const client = createUpscaleApiV2Client({
      baseUrl: BASE_URL,
      token: TOKEN,
      webSocketImpl: FakeWebSocket,
    })

    const sub = client.subscribeEvents({
      jobIds: [JOB_1],
      afterSeq: 10,
      afterSeqByBatch: { [BATCH_A]: 2 },
      onEvent: (event) => events.push(event),
    })

    const socket = FakeWebSocket.instances[0]!
    socket.emitOpen()
    socket.emitMessage(JSON.stringify({ type: 'auth.ok', session_id: 'sess-1' }))

    assert.deepEqual(socket.sent.slice(1).map((item) => JSON.parse(item)), [
      { type: 'subscribe', job_ids: [JOB_1], after_seq: 2 },
    ])

    // Events 3..10 for BATCH_A are delivered because BATCH_A's cursor started at 2.
    socket.emitMessage(JSON.stringify(makeEnvelope('job.state', { job_id: JOB_1, state: 'upscaling' }, { batch_id: BATCH_A, batch_seq: 3, job_id: JOB_1 })))
    assert.equal(events.length, 1)
    assert.deepEqual(sub.getCursors(), { [BATCH_A]: 3 })

    sub.close()
  })

  it('learns jobToBatch from deduplicated events without regressing batch cursor', async () => {
    resetSockets()
    const events: WsV2Event[] = []
    const client = createUpscaleApiV2Client({
      baseUrl: BASE_URL,
      token: TOKEN,
      webSocketImpl: FakeWebSocket,
    })

    const sub = client.subscribeEvents({
      jobIds: [JOB_1],
      afterSeq: 0,
      afterSeqByBatch: { [BATCH_A]: 5 },
      initialReconnectDelayMs: 15,
      maxReconnectDelayMs: 30,
      onEvent: (event) => events.push(event),
    })

    const first = FakeWebSocket.instances[0]!
    first.emitOpen()
    first.emitMessage(JSON.stringify({ type: 'auth.ok', session_id: 'sess-1' }))
    assert.deepEqual(JSON.parse(first.sent[1]!), {
      type: 'subscribe',
      job_ids: [JOB_1],
      after_seq: 0,
    })

    // Deduplicated event (batch_seq 3 <= cursor 5) should not emit or lower cursor,
    // yet must still teach JOB_1 -> BATCH_A for reconnect.
    first.emitMessage(JSON.stringify(makeEnvelope('job.state', { job_id: JOB_1, state: 'queued' }, { batch_id: BATCH_A, batch_seq: 3, job_id: JOB_1 })))
    assert.equal(events.length, 0)
    assert.deepEqual(sub.getCursors(), { [BATCH_A]: 5 })

    first.emitClose(1006, 'dropped')
    await delay(40)
    assert.equal(FakeWebSocket.instances.length, 2)
    const second = FakeWebSocket.instances[1]!
    second.emitOpen()
    second.emitMessage(JSON.stringify({ type: 'auth.ok', session_id: 'sess-2' }))

    assert.deepEqual(second.sent.slice(1).map((item) => JSON.parse(item)), [
      { type: 'subscribe', batch_ids: [BATCH_A], after_seq: 5 },
    ])

    sub.close()
  })

  it('guards against close() called synchronously inside onStatus(reconnecting) and onStatus(connected)', async () => {
    resetSockets()
    let authCalled = false
    const client = createUpscaleApiV2Client({
      baseUrl: BASE_URL,
      token: TOKEN,
      webSocketImpl: FakeWebSocket,
    })

    // close() inside onStatus('connected') must skip onAuthenticated.
    let sub1: ReturnType<typeof client.subscribeEvents> | undefined
    sub1 = client.subscribeEvents({
      batchIds: [BATCH_A],
      onEvent: () => {},
      onStatus: (status) => {
        if (status === 'connected') sub1?.close()
      },
      onAuthenticated: () => {
        authCalled = true
      },
    })
    const socket1 = FakeWebSocket.instances[0]!
    socket1.emitOpen()
    socket1.emitMessage(JSON.stringify({ type: 'auth.ok', session_id: 'sess-1' }))
    assert.equal(authCalled, false)
    assert.equal(sub1.getStatus(), 'closed')

    // close() inside onStatus('reconnecting') must not schedule a reconnect timer.
    resetSockets()
    let sub2: ReturnType<typeof client.subscribeEvents> | undefined
    sub2 = client.subscribeEvents({
      batchIds: [BATCH_A],
      initialReconnectDelayMs: 15,
      onEvent: () => {},
      onStatus: (status) => {
        if (status === 'reconnecting') sub2?.close()
      },
    })
    const socket2 = FakeWebSocket.instances[0]!
    socket2.emitOpen()
    socket2.emitClose(1006, 'transient')
    assert.equal(sub2.getStatus(), 'closed')
    await delay(50)
    assert.equal(FakeWebSocket.instances.length, 1)
  })

  it('rejects mismatched envelope/payload IDs in live stream without advancing cursors', () => {
    resetSockets()
    const events: WsV2Event[] = []
    const invalids: WsV2InvalidEventInfo[] = []
    const client = createUpscaleApiV2Client({
      baseUrl: BASE_URL,
      token: TOKEN,
      webSocketImpl: FakeWebSocket,
    })

    const sub = client.subscribeEvents({
      batchIds: [BATCH_A],
      afterSeq: 0,
      onEvent: (event) => events.push(event),
      onInvalidEvent: (info) => invalids.push(info),
    })

    const socket = FakeWebSocket.instances[0]!
    socket.emitOpen()
    socket.emitMessage(JSON.stringify({ type: 'auth.ok', session_id: 'sess-1' }))

    socket.emitMessage(JSON.stringify(makeEnvelope('batch.item', {
      batch_id: BATCH_B,
      input: 'F:\\media\\clip.mkv',
      job_id: JOB_1,
      state: 'queued',
      error: null,
    }, { batch_id: BATCH_A, batch_seq: 9, job_id: JOB_1 })))
    socket.emitMessage(JSON.stringify(makeEnvelope('job.state', {
      job_id: JOB_2,
      state: 'upscaling',
    }, { batch_id: BATCH_A, batch_seq: 10, job_id: JOB_1 })))

    assert.equal(events.length, 0)
    assert.equal(invalids.length, 2)
    assert.deepEqual(sub.getCursors(), { [BATCH_A]: 0 })

    sub.close()
  })

  it('redacts sensitive keys in server error details and rejects invalid maxReconnectAttempts', () => {
    resetSockets()
    const errors: ApiV2Error[] = []
    const client = createUpscaleApiV2Client({
      baseUrl: BASE_URL,
      token: TOKEN,
      webSocketImpl: FakeWebSocket,
    })

    const badSub = client.subscribeEvents({
      batchIds: [BATCH_A],
      maxReconnectAttempts: Number.NaN,
      onEvent: () => {},
      onError: (error) => errors.push(error),
    })
    assert.equal(FakeWebSocket.instances.length, 0)
    assert.equal(badSub.getStatus(), 'failed')
    assert.equal(errors[0]?.code, 'validation_error')

    const badSubNegInf = client.subscribeEvents({
      batchIds: [BATCH_A],
      maxReconnectAttempts: Number.NEGATIVE_INFINITY,
      onEvent: () => {},
      onError: (error) => errors.push(error),
    })
    assert.equal(FakeWebSocket.instances.length, 0)
    assert.equal(badSubNegInf.getStatus(), 'failed')
    assert.equal(errors[1]?.code, 'validation_error')

    const sub = client.subscribeEvents({
      batchIds: [BATCH_A],
      onEvent: () => {},
      onError: (error) => errors.push(error),
    })
    const socket = FakeWebSocket.instances[0]!
    socket.emitOpen()
    socket.emitMessage(JSON.stringify({
      protocol_version: 2,
      type: 'error',
      error: {
        code: 'bad_request',
        message: 'failed',
        details: { [`key-${TOKEN}`]: `val-${TOKEN}` },
      },
    }))
    assert.deepEqual(errors[2]?.details, { 'key-[redacted]': 'val-[redacted]' })

    sub.close()
  })
})
