import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  API_V2_PERSISTED_EVENT_TYPES,
  API_V2_STREAM_CONTRACT_VERSION,
  isBatchItemState,
  parseApiV2EventEnvelope,
  parseJobStoppedData,
  parsePartialOutputReadyData,
  type ApiV2EventsSubscriber,
  type ApiV2SubscriptionState,
} from '../src/components/upscale/v2StreamContract.ts'
import type { ApiV2Error } from '../src/components/upscale/types.ts'
import {
  applyApiV2EventToBatches,
  createBatchViewFromCreateResponse,
} from '../src/components/upscale/v2QueueState.ts'
import {
  createUpscaleApiV2Client,
  type WsV2CloseEventLike,
  type WsV2MessageEventLike,
  type WsV2SocketLike,
} from '../src/lib/upscaleApiV2.ts'

const AT = '2026-12-29T08:00:00.000Z'
const BATCH_A = '11111111-1111-4111-8111-111111111111'
const JOB_1 = '33333333-3333-4333-8333-333333333333'

const EXPECTED_PERSISTED_TYPES = [
  'batch.snapshot',
  'batch.item',
  'upscale.progress',
  'upscale.profile',
  'output_verification.result',
  'part.progress',
  'part.ready',
  'output.partial_ready',
  'job.stopping',
  'job.stopped',
  'job.state',
  'job.snapshot',
] as const

describe('v2StreamContract', () => {
  it('accepts skipped preflight rows as terminal v2 batch items', () => {
    assert.equal(isBatchItemState('skipped'), true)
  })

  it('defines the exact 12 persisted v2_events types without stage.changed', () => {
    assert.equal(API_V2_STREAM_CONTRACT_VERSION, 2)
    assert.equal(API_V2_PERSISTED_EVENT_TYPES.length, 12)
    assert.deepEqual([...API_V2_PERSISTED_EVENT_TYPES], [...EXPECTED_PERSISTED_TYPES])
    assert.equal((API_V2_PERSISTED_EVENT_TYPES as readonly string[]).includes('stage.changed'), false)
  })

  it('accepts all 12 persisted event types and defaults batch_seq when omitted', () => {
    for (let i = 0; i < EXPECTED_PERSISTED_TYPES.length; i += 1) {
      const eventType = EXPECTED_PERSISTED_TYPES[i]!
      const parsed = parseApiV2EventEnvelope({
        protocol_version: 2,
        batch_id: BATCH_A,
        job_id: i < 2 ? null : JOB_1,
        seq: i + 1,
        at: AT,
        type: eventType,
        data: {},
      })
      assert.ok(parsed, `Expected ${eventType} to parse`)
      assert.equal(parsed.type, eventType)
      assert.equal(parsed.seq, i + 1)
      assert.equal(parsed.batch_seq, i + 1)
      assert.equal(parsed.job_seq, null)
    }
  })

  it('rejects stage.changed and unknown event types', () => {
    for (const type of ['stage.changed', 'job.unknown', 'auth.ok', 'error', 'job.completed']) {
      assert.equal(parseApiV2EventEnvelope({
        protocol_version: 2,
        batch_id: BATCH_A,
        job_id: JOB_1,
        seq: 1,
        batch_seq: 1,
        at: AT,
        type,
        data: {},
      }), null)
    }
  })

  it('enforces strictly positive safe integers and seq === batch_seq consistency', () => {
    const base = {
      protocol_version: 2,
      batch_id: BATCH_A,
      job_id: JOB_1,
      at: AT,
      type: 'job.state',
      data: { job_id: JOB_1, state: 'upscaling' },
    }
    assert.equal(parseApiV2EventEnvelope({ ...base, seq: 0, batch_seq: 0 }), null)
    assert.equal(parseApiV2EventEnvelope({ ...base, seq: -1, batch_seq: -1 }), null)
    assert.equal(parseApiV2EventEnvelope({ ...base, seq: 1.5, batch_seq: 1.5 }), null)
    assert.equal(parseApiV2EventEnvelope({ ...base, seq: Number.MAX_SAFE_INTEGER + 1 }), null)
    assert.equal(parseApiV2EventEnvelope({ ...base, seq: 2, batch_seq: 0 }), null)
    assert.equal(parseApiV2EventEnvelope({ ...base, seq: 2, batch_seq: -5 }), null)
    assert.equal(parseApiV2EventEnvelope({ ...base, seq: 2, batch_seq: 3 }), null)
    assert.equal(parseApiV2EventEnvelope({ ...base, seq: 2, batch_seq: 2, job_seq: 0 }), null)
    assert.equal(parseApiV2EventEnvelope({ ...base, seq: 2, batch_seq: 2, job_seq: -1 }), null)
    assert.equal(parseApiV2EventEnvelope({ ...base, seq: 2, batch_seq: 2, batch_id: null }), null)
    assert.equal(parseApiV2EventEnvelope({ ...base, seq: 2, batch_seq: 2, batch_id: '  ' }), null)
    assert.equal(parseApiV2EventEnvelope({ ...base, seq: 2, batch_seq: 2, job_id: '' }), null)
    assert.equal(parseApiV2EventEnvelope({ ...base, seq: 2, batch_seq: 2, at: 'not-a-date' }), null)
    assert.equal(parseApiV2EventEnvelope({ ...base, seq: 2, batch_seq: 2, data: [] }), null)
    assert.equal(parseApiV2EventEnvelope({ ...base, protocol_version: 1, seq: 2, batch_seq: 2 }), null)

    const valid = parseApiV2EventEnvelope({ ...base, seq: 4, batch_seq: 4, job_seq: 2 })
    assert.ok(valid)
    assert.equal(valid.seq, 4)
    assert.equal(valid.batch_seq, 4)
    assert.equal(valid.job_seq, 2)
  })

  it('preserves resume_eligible tristate on job.stopped payloads', () => {
    assert.equal(parseJobStoppedData({ resume_eligible: true }).resume_eligible, true)
    assert.equal(parseJobStoppedData({ resume_eligible: false }).resume_eligible, false)
    assert.equal(parseJobStoppedData({}).resume_eligible, null)
    assert.equal(parseJobStoppedData({ resume_eligible: 'yes' }).resume_eligible, null)
    assert.equal(parseJobStoppedData({ completed_percent: 150 }).completed_percent, null)
    assert.equal(parseJobStoppedData({ completed_percent: 42 }).completed_percent, 42)
  })

  it('does not fabricate verification metadata on output.partial_ready payloads', () => {
    const missing = parsePartialOutputReadyData({ output_path: 'C:\\out\\partial.mp4' })
    assert.ok(missing)
    assert.equal(missing.verification_verdict, null)
    assert.equal(missing.playable, null)
    assert.equal(parsePartialOutputReadyData({}), null)
  })

  it('is 1:1 compatible with NIR-003 subscribeEvents typed envelopes without index signatures', () => {
    // Mirrors NIR-003 typed event shape with NO `[key: string]: unknown` index signature.
    interface Nir003ProgressData {
      job_id?: string
      model_id: string
      current_frame: number | null
      current_window?: number | null
      completed_windows: number | null
      total_windows: number | null
      effective_resolution: string | null
      effective_device: string | null
    }
    type Nir003Event = {
      protocol_version: 2
      batch_id: string
      job_id: string | null
      seq: number
      batch_seq: number
      job_seq: number | null
      at: string
      type: 'upscale.progress'
      data: Nir003ProgressData
    }
    interface Nir003Client {
      subscribeEvents(options: {
        batchIds: readonly string[]
        jobIds?: never
        afterSeq?: number
        afterSeqByBatch?: Readonly<Record<string, number>>
        onEvent: (event: Nir003Event) => void
        onStatus?: (status: ApiV2SubscriptionState, message: string) => void
        onError?: (error: ApiV2Error) => void
        onInvalidEvent?: (info: { reason: string; eventType?: string }) => void
        onAuthenticated?: (sessionId: string) => void
      }): {
        close(): void
        getStatus(): ApiV2SubscriptionState
        getCursors(): Record<string, number>
      }
    }

    const receivedStatuses: ApiV2SubscriptionState[] = []
    let receivedSeq = 0
    const mockNir003Client: Nir003Client = {
      subscribeEvents(options) {
        options.onStatus?.('connecting', 'connecting')
        options.onStatus?.('authenticating', 'authenticating')
        options.onAuthenticated?.('session-1')
        options.onStatus?.('connected', 'connected')
        options.onEvent({
          protocol_version: 2,
          batch_id: options.batchIds[0]!,
          job_id: JOB_1,
          seq: 1,
          batch_seq: 1,
          job_seq: 1,
          at: AT,
          type: 'upscale.progress',
          data: {
            job_id: JOB_1,
            model_id: 'model-a',
            current_frame: 10,
            completed_windows: 1,
            total_windows: 4,
            effective_resolution: '1920x1080',
            effective_device: 'cuda:0',
          },
        })
        return {
          close: () => options.onStatus?.('closed', 'closed'),
          getStatus: () => 'connected',
          getCursors: () => ({ [options.batchIds[0]!]: 1 }),
        }
      },
    }

    const subscriber: ApiV2EventsSubscriber = mockNir003Client
    const sub = subscriber.subscribeEvents({
      batchIds: [BATCH_A],
      afterSeqByBatch: { [BATCH_A]: 0 },
      onEvent: (event) => {
        receivedSeq = event.batch_seq
      },
      onStatus: (status) => {
        receivedStatuses.push(status)
      },
    })
    assert.equal(receivedSeq, 1)
    assert.deepEqual(receivedStatuses, ['connecting', 'authenticating', 'connected'])
    assert.equal(sub.getStatus?.(), 'connected')
    assert.deepEqual(sub.getCursors?.(), { [BATCH_A]: 1 })
    sub.close()
    assert.equal(receivedStatuses.at(-1), 'closed')
  })

  it('accepts createUpscaleApiV2Client directly as ApiV2EventsSubscriber without adapters', () => {
    const token = 'studio-integration-secret-token-42'
    const sockets: Array<{
      url: string
      sent: string[]
      listeners: Map<string, Set<(...args: unknown[]) => void>>
      emit(type: string, arg?: unknown): void
    }> = []

    class TestSocket implements WsV2SocketLike {
      readonly listeners = new Map<string, Set<(...args: unknown[]) => void>>()
      readonly sent: string[] = []
      readonly url: string

      constructor(url: string) {
        this.url = url
        sockets.push(this)
      }

      addEventListener(type: 'open', listener: () => void): void
      addEventListener(type: 'message', listener: (event: WsV2MessageEventLike) => void): void
      addEventListener(type: 'error', listener: () => void): void
      addEventListener(type: 'close', listener: (event: WsV2CloseEventLike) => void): void
      addEventListener(type: string, listener: (...args: unknown[]) => void): void {
        const set = this.listeners.get(type) ?? new Set()
        set.add(listener)
        this.listeners.set(type, set)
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

      close(): void {}

      emit(type: string, arg?: unknown): void {
        for (const fn of Array.from(this.listeners.get(type) ?? [])) {
          fn(arg)
        }
      }
    }

    // Disconnected client must never open a WebSocket or report connected.
    const disconnected: ApiV2EventsSubscriber = createUpscaleApiV2Client({
      baseUrl: null,
      token: null,
      webSocketImpl: TestSocket,
    })
    const disconnectedStatuses: ApiV2SubscriptionState[] = []
    const disconnectedErrors: ApiV2Error[] = []
    const disconnectedSub = disconnected.subscribeEvents({
      batchIds: [BATCH_A],
      onEvent: () => {
        throw new Error('Disconnected client must not emit events')
      },
      onStatus: (status) => {
        disconnectedStatuses.push(status)
      },
      onError: (error) => {
        disconnectedErrors.push(error)
      },
    })
    assert.equal(sockets.length, 0)
    assert.deepEqual(disconnectedStatuses, ['failed'])
    assert.equal(disconnectedErrors.length, 1)
    assert.equal(disconnectedErrors[0]?.code, 'engine_not_available')
    disconnectedSub.close()

    // Connected client passes directly into ApiV2EventsSubscriber, sends auth frame only,
    // never puts the bearer token in URLs/messages/errors, and drives v2QueueState updates.
    const subscriber: ApiV2EventsSubscriber = createUpscaleApiV2Client({
      baseUrl: 'http://127.0.0.1:49152',
      token,
      webSocketImpl: TestSocket,
    })
    let batches = {
      [BATCH_A]: createBatchViewFromCreateResponse({
        batch_id: BATCH_A,
        state: 'queued',
        accepted_count: 1,
        rejected_count: 0,
        items: [{ input: 'C:\\in\\clip.mkv', job_id: JOB_1, state: 'queued', error: null }],
      }, { outputRoot: 'C:\\out', mode: 'upscale_only' }),
    }
    const statusMessages: string[] = []
    const statuses: ApiV2SubscriptionState[] = []
    const errors: ApiV2Error[] = []
    const sub = subscriber.subscribeEvents({
      batchIds: [BATCH_A],
      afterSeqByBatch: { [BATCH_A]: 0 },
      onEvent: (event) => {
        batches = applyApiV2EventToBatches(batches, event)
      },
      onStatus: (status, message) => {
        statuses.push(status)
        statusMessages.push(message)
      },
      onError: (error) => {
        errors.push(error)
      },
    })
    assert.equal(sockets.length, 1)
    const socket = sockets[0]!
    assert.equal(socket.url, 'ws://127.0.0.1:49152/api/v2/events')
    assert.equal(socket.url.includes(token), false)

    socket.emit('open')
    assert.deepEqual(JSON.parse(socket.sent[0]!), {
      type: 'auth',
      protocol_version: 2,
      token,
    })
    socket.emit('message', { data: JSON.stringify({ type: 'auth.ok', session_id: 'sess-1' }) })
    assert.deepEqual(JSON.parse(socket.sent[1]!), {
      type: 'subscribe',
      batch_ids: [BATCH_A],
      after_seq: 0,
    })
    socket.emit('message', {
      data: JSON.stringify({
        protocol_version: 2,
        batch_id: BATCH_A,
        job_id: JOB_1,
        seq: 1,
        batch_seq: 1,
        job_seq: 1,
        at: AT,
        type: 'upscale.progress',
        data: {
          job_id: JOB_1,
          model_id: 'model-a',
          current_frame: 12,
          completed_windows: 2,
          total_windows: 4,
          effective_resolution: '1920x1080',
          effective_device: 'cuda:0',
        },
      }),
    })
    socket.emit('message', {
      data: JSON.stringify({
        protocol_version: 2,
        type: 'error',
        error: { code: 'request_failed', message: `Rejected ${token}` },
      }),
    })

    assert.deepEqual(statuses, ['connecting', 'authenticating', 'connected'])
    assert.equal(batches[BATCH_A]?.event_cursor, 1)
    assert.equal(batches[BATCH_A]?.items[0]?.progress?.current_frame, 12)
    assert.equal(batches[BATCH_A]?.items[0]?.progress?.completed_windows, 2)
    assert.equal(errors.length, 1)
    assert.equal(errors[0]?.message.includes(token), false)
    assert.equal(errors[0]?.message, 'Rejected [redacted]')
    assert.equal(statusMessages.some((msg) => msg.includes(token)), false)
    sub.close()
    assert.equal(statuses.at(-1), 'closed')
  })
})
