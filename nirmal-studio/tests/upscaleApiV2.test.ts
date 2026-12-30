import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  SUBTITLE_CHECKPOINT,
  DEFAULT_RESTORATION_SETTINGS_V2,
  WS_V2_MAX_SUBSCRIBE_IDS,
  createUpscaleApiV2Client,
  isCanonicalUuidV4,
  parseBatchCreateResponse,
  parseBatchSnapshot,
  parseCapabilitiesV2Response,
  parseHealthV2Response,
  parseWsV2Event,
  parseWsV2ServerFrame,
  serializeCreateBatchRequest,
  serializeCreateJobRequest,
  serializeRestorationSettings,
  validateCreateBatchRequest,
  validateCreateJobRequest,
  validateWsV2SubscribeTarget,
  type ApiV2Error,
  type CreateBatchRequest,
  type SubtitleSettings,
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

const SAMPLE_OUTPUT = {
  output_root: 'C:\\output',
  temp_root: null,
  container: 'auto' as const,
  codec: 'h264' as const,
  quality: 'same_as_source' as const,
  overwrite: 'reject' as const,
  color_policy: 'sdr_bt709_only' as const,
}

const SAMPLE_UPSCALE = {
  family: 'temporal' as const,
  model_id: 'realesrgan-x2',
  quality_preset: 'balanced' as const,
  scale: { kind: 'factor' as const, value: 2.0 as const },
  target_policy: 'preserve_aspect' as const,
  temporal_stability: 'native' as const,
  detail_synthesis: 'balanced' as const,
  device_policy: 'auto' as const,
  device_ids: [],
  tile_size: null,
  tile_overlap: null,
  segmentation: {
    enabled: 'auto' as const,
    target_part_duration_seconds: 300,
    hard_cut_snap_tolerance_seconds: 30,
    keep_parts: true,
  },
}

const SAMPLE_RESTORATION = {
  detector_id: 'rfdetr-seg-medium' as const,
  model_id: 'kiyo-ltx-v1.2',
  sensitivity: 'normal' as const,
  prior_demosaic_sensitivity: 'normal' as const,
  minimum_area_percent: 2.0,
  gap_bridge_frames: 18,
  context_padding_frames: 12,
  respect_hard_cuts: true,
  protect_faces: true,
  restore_even_if_uncensored: false,
  rescue_mode: 'auto_guided' as const,
  ltx_strength: null,
  ltx_window_frames: null,
  ltx_overlap_frames: null,
  tail_reflect_pad_frames: null,
  full_frame: false,
  lora_paths: [],
  quantization: 'auto' as const,
  tea_cache: { mode: 'auto' as const, threshold: null },
  verification: {
    residual_block_threshold: 0.25,
    minimum_sharpness_gain: 0.1,
    max_retries: 2,
  },
  device_policy: 'auto' as const,
  device_ids: [],
  gpu_memory_cap_percent: 90,
  ram_cap_bytes: null,
  gpu_time_cap_seconds: null,
}

describe('NIR-014/NIR-015 subtitle API v2 contract', () => {
  it('serializes subtitle_only with null profile_id/restoration/upscale and only checkpoint/device wire fields', () => {
    assert.equal(SUBTITLE_CHECKPOINT, 'faster-whisper-small')
    const request: CreateBatchRequest = {
      sources: [{ kind: 'file', path: 'C:\\media\\clip.mkv' }],
      recursive: false,
      on_error: 'continue',
      mode: 'subtitle_only',
      profile_id: null,
      restoration_settings: null,
      upscale: null,
      subtitle: { checkpoint: 'faster-whisper-small', device: 'cuda' },
      output: SAMPLE_OUTPUT,
    }
    assert.deepEqual(validateCreateBatchRequest(request), [])
    const serialized = serializeCreateBatchRequest(request)
    assert.equal(serialized.profile_id, null)
    assert.deepEqual(Object.keys(serialized.subtitle!).sort(), ['checkpoint', 'device'])
    assert.deepEqual(serialized, request)
  })

  it('rejects unsupported legacy checkpoints (auto, large-v3, medium, tiny) without calling fetch', async () => {
    let fetchCalls = 0
    const client = createUpscaleApiV2Client({
      baseUrl: BASE_URL,
      token: TOKEN,
      fetchImpl: async () => {
        fetchCalls += 1
        throw new Error('fetch must not be called for invalid checkpoints')
      },
    })

    for (const legacy of ['auto', 'large-v3', 'medium', 'tiny'] as const) {
      const badSubtitle = { checkpoint: legacy, device: 'auto' } as unknown as SubtitleSettings
      const batchReq: CreateBatchRequest = {
        sources: [{ kind: 'file', path: 'C:\\media\\clip.mkv' }],
        recursive: false,
        on_error: 'continue',
        mode: 'subtitle_only',
        profile_id: null,
        restoration_settings: null,
        upscale: null,
        subtitle: badSubtitle,
        output: SAMPLE_OUTPUT,
      }
      const batchErrors = validateCreateBatchRequest(batchReq)
      assert.ok(batchErrors.some((err) => err.details?.field === 'subtitle.checkpoint' && /unknown_checkpoint/.test(err.message)))

      const batchRes = await client.createBatch(batchReq)
      assert.equal(batchRes.ok, false)
      if (!batchRes.ok) {
        assert.equal(batchRes.error.code, 'validation_error')
        assert.match(batchRes.error.message, /unknown_checkpoint/)
      }

      const jobReq = {
        source: { kind: 'file' as const, path: 'C:\\media\\clip.mkv' },
        mode: 'subtitle_only' as const,
        restoration_settings: null,
        upscale: null,
        subtitle: badSubtitle,
        output: SAMPLE_OUTPUT,
      }
      const jobErrors = validateCreateJobRequest(jobReq)
      assert.ok(jobErrors.some((err) => err.details?.field === 'subtitle.checkpoint' && /unknown_checkpoint/.test(err.message)))

      const jobRes = await client.createJob(jobReq)
      assert.equal(jobRes.ok, false)
    }
    assert.equal(fetchCalls, 0)
  })

  it('requires profile_id to be null and serializes profile_id=null for all subtitle modes', () => {
    const cases: Array<{
      mode: CreateBatchRequest['mode']
      restoration_settings: CreateBatchRequest['restoration_settings']
      upscale: CreateBatchRequest['upscale']
    }> = [
      { mode: 'subtitle_only', restoration_settings: null, upscale: null },
      { mode: 'restore_only_and_subtitle', restoration_settings: SAMPLE_RESTORATION, upscale: null },
      { mode: 'upscale_only_and_subtitle', restoration_settings: null, upscale: SAMPLE_UPSCALE },
      { mode: 'restore_then_upscale_and_subtitle', restoration_settings: SAMPLE_RESTORATION, upscale: SAMPLE_UPSCALE },
    ]
    for (const entry of cases) {
      const withProfile: CreateBatchRequest = {
        sources: [{ kind: 'file', path: 'C:\\media\\clip.mkv' }],
        recursive: false,
        on_error: 'continue',
        mode: entry.mode,
        profile_id: 'restoration-profile-1',
        restoration_settings: entry.restoration_settings,
        upscale: entry.upscale,
        subtitle: { checkpoint: 'faster-whisper-small', device: 'auto' },
        output: SAMPLE_OUTPUT,
      }
      const errors = validateCreateBatchRequest(withProfile)
      assert.ok(
        errors.some((err) => err.details?.field === 'profile_id' && /profile_id to be null/.test(err.message)),
        `expected profile_id rejection for ${entry.mode}`,
      )

      const withoutProfile: CreateBatchRequest = {
        sources: [{ kind: 'file', path: 'C:\\media\\clip.mkv' }],
        recursive: false,
        on_error: 'continue',
        mode: entry.mode,
        restoration_settings: entry.restoration_settings,
        upscale: entry.upscale,
        subtitle: { checkpoint: 'faster-whisper-small', device: 'cpu' },
        output: SAMPLE_OUTPUT,
      }
      const serialized = serializeCreateBatchRequest(withoutProfile)
      assert.equal(serialized.profile_id, null)
      assert.deepEqual(serialized.subtitle, { checkpoint: 'faster-whisper-small', device: 'cpu' })
      assert.deepEqual(Object.keys(serialized.subtitle!).sort(), ['checkpoint', 'device'])
    }
  })

  it('rejects workflow-only keys and forwards supported explicit subtitle options', () => {
    const dirtySubtitle = {
      checkpoint: 'faster-whisper-small',
      device: 'auto',
      source_language: 'ja',
      output_language: 'en',
      skip_if_subtitles_exist: true,
    } as unknown as SubtitleSettings
    const request: CreateBatchRequest = {
      sources: [{ kind: 'file', path: 'C:\\media\\clip.mkv' }],
      recursive: false,
      on_error: 'continue',
      mode: 'subtitle_only',
      profile_id: null,
      restoration_settings: null,
      upscale: null,
      subtitle: dirtySubtitle,
      output: SAMPLE_OUTPUT,
    }
    const fields = validateCreateBatchRequest(request).map((err) => err.details?.field)
    assert.deepEqual(fields, [
      'subtitle.output_language',
      'subtitle.skip_if_subtitles_exist',
    ])
    assert.deepEqual(serializeCreateBatchRequest(request).subtitle, {
      checkpoint: 'faster-whisper-small',
      device: 'auto',
      source_language: 'ja',
    })
    assert.deepEqual(serializeCreateJobRequest({
      source: { kind: 'file', path: 'C:\\media\\clip.mkv' },
      mode: 'subtitle_only',
      restoration_settings: null,
      upscale: null,
      subtitle: dirtySubtitle,
      output: SAMPLE_OUTPUT,
    }).subtitle, { checkpoint: 'faster-whisper-small', device: 'auto', source_language: 'ja' })
  })

  it('rejects invented restoration fields while preserving the strict v2 settings shape', () => {
    const dirtyRestoration = { ...SAMPLE_RESTORATION, invented_setting: true } as unknown as CreateBatchRequest['restoration_settings']
    const errors = validateCreateBatchRequest({
      sources: [{ kind: 'file', path: 'C:\\media\\clip.mkv' }],
      recursive: false,
      on_error: 'continue',
      mode: 'restore_only',
      profile_id: null,
      restoration_settings: dirtyRestoration,
      upscale: null,
      output: SAMPLE_OUTPUT,
    })
    assert.ok(errors.some((error) => error.details?.field === 'restoration_settings.invented_setting'))
  })

  it('accepts restore_only_and_subtitle and upscale_only_and_subtitle with contract-shaped settings', () => {
    const restoreSubErrors = validateCreateBatchRequest({
      sources: [{ kind: 'file', path: 'C:\\media\\clip.mkv' }],
      recursive: false,
      on_error: 'continue',
      mode: 'restore_only_and_subtitle',
      restoration_settings: SAMPLE_RESTORATION,
      upscale: null,
      subtitle: { checkpoint: 'faster-whisper-small', device: 'auto' },
      output: SAMPLE_OUTPUT,
    })
    assert.deepEqual(restoreSubErrors, [])

    const upscaleSubErrors = validateCreateJobRequest({
      source: { kind: 'file', path: 'C:\\media\\clip.mkv' },
      mode: 'upscale_only_and_subtitle',
      restoration_settings: null,
      upscale: SAMPLE_UPSCALE,
      subtitle: { checkpoint: 'faster-whisper-small', device: 'cpu' },
      output: SAMPLE_OUTPUT,
    })
    assert.deepEqual(upscaleSubErrors, [])
  })

  it('serializes and submits all seven modes through both batch and job endpoints', async () => {
    const modeCases: Array<{
      mode: CreateBatchRequest['mode']
      restoration: boolean
      upscale: boolean
      subtitle: boolean
    }> = [
      { mode: 'upscale_only', restoration: false, upscale: true, subtitle: false },
      { mode: 'restore_only', restoration: true, upscale: false, subtitle: false },
      { mode: 'restore_then_upscale', restoration: true, upscale: true, subtitle: false },
      { mode: 'subtitle_only', restoration: false, upscale: false, subtitle: true },
      { mode: 'restore_only_and_subtitle', restoration: true, upscale: false, subtitle: true },
      { mode: 'upscale_only_and_subtitle', restoration: false, upscale: true, subtitle: true },
      { mode: 'restore_then_upscale_and_subtitle', restoration: true, upscale: true, subtitle: true },
    ]
    const submittedBodies: Record<string, unknown>[] = []
    const client = createUpscaleApiV2Client({
      baseUrl: BASE_URL,
      token: TOKEN,
      fetchImpl: async (input, init) => {
        submittedBodies.push(JSON.parse(String(init?.body)) as Record<string, unknown>)
        const route = String(input)
        const payload = route.endsWith('/batches')
          ? { batch_id: BATCH_A, state: 'queued', accepted_count: 1, rejected_count: 0, items: [] }
          : { job_id: JOB_1, batch_id: BATCH_A, state: 'queued', created_at: AT, event_cursor: 0 }
        return { ok: true, status: 201, json: async () => payload } as Response
      },
    })

    for (const entry of modeCases) {
      const restoration = entry.restoration ? DEFAULT_RESTORATION_SETTINGS_V2 : null
      const upscale = entry.upscale ? SAMPLE_UPSCALE : null
      const subtitle = entry.subtitle ? { checkpoint: 'faster-whisper-small' as const, device: 'auto' as const } : null
      const batch: CreateBatchRequest = {
        sources: [{ kind: 'file', path: 'C:\\media\\clip.mkv' }],
        recursive: false,
        on_error: 'continue',
        mode: entry.mode,
        profile_id: null,
        restoration_settings: restoration,
        upscale,
        subtitle,
        output: SAMPLE_OUTPUT,
      }
      assert.deepEqual(validateCreateBatchRequest(batch), [], entry.mode + ' batch should match models_v2.py')
      assert.deepEqual(
        serializeCreateBatchRequest(batch).restoration_settings,
        restoration === null ? null : serializeRestorationSettings(restoration),
      )
      const batchResult = await client.createBatch(batch)
      assert.equal(batchResult.ok, true, entry.mode + ' batch should reach and parse the API')

      const job = {
        source: { kind: 'file' as const, path: 'C:\\media\\clip.mkv' },
        mode: entry.mode,
        restoration_settings: restoration,
        upscale,
        subtitle,
        output: SAMPLE_OUTPUT,
      }
      assert.deepEqual(validateCreateJobRequest(job), [], entry.mode + ' job should match models_v2.py')
      const serializedJob = serializeCreateJobRequest(job)
      assert.deepEqual(
        serializedJob.restoration_settings,
        restoration === null ? null : serializeRestorationSettings(restoration),
      )
      const jobResult = await client.createJob(job)
      assert.equal(jobResult.ok, true, entry.mode + ' job should reach and parse the API')
    }

    assert.equal(submittedBodies.length, modeCases.length * 2)
    for (let index = 0; index < modeCases.length; index += 1) {
      const entry = modeCases[index]!
      const batchBody = submittedBodies[index * 2]!
      const jobBody = submittedBodies[index * 2 + 1]!
      assert.equal(batchBody.mode, entry.mode)
      assert.equal(jobBody.mode, entry.mode)
      assert.equal(batchBody.restoration_settings !== null, entry.restoration)
      assert.equal(jobBody.restoration_settings !== null, entry.restoration)
      assert.equal(batchBody.upscale !== null, entry.upscale)
      assert.equal(jobBody.upscale !== null, entry.upscale)
      assert.equal(batchBody.subtitle !== null, entry.subtitle)
      assert.equal(jobBody.subtitle !== null, entry.subtitle)
      assert.equal(batchBody.profile_id, null)
    }
  })

  it('validates restore_then_upscale_and_subtitle and rejects missing restoration/upscale', () => {
    const missingErrors = validateCreateBatchRequest({
      sources: [{ kind: 'file', path: 'C:\\media\\clip.mkv' }],
      recursive: false,
      on_error: 'continue',
      mode: 'restore_then_upscale_and_subtitle',
      restoration_settings: null,
      upscale: null,
      subtitle: { checkpoint: 'faster-whisper-small', device: 'auto' },
      output: SAMPLE_OUTPUT,
    })
    assert.deepEqual(missingErrors.map((error) => error.details?.field), ['restoration_settings', 'upscale'])

    assert.deepEqual(validateCreateBatchRequest({
      sources: [{ kind: 'file', path: 'C:\\media\\clip.mkv' }],
      recursive: false,
      on_error: 'continue',
      mode: 'restore_then_upscale_and_subtitle',
      profile_id: null,
      restoration_settings: SAMPLE_RESTORATION,
      upscale: SAMPLE_UPSCALE,
      subtitle: { checkpoint: 'faster-whisper-small', device: 'auto' },
      output: SAMPLE_OUTPUT,
    }), [])
  })

  it('rejects non-null subtitle on non-subtitle modes', () => {
    const errors = validateCreateBatchRequest({
      sources: [{ kind: 'file', path: 'C:\\media\\clip.mkv' }],
      recursive: false,
      on_error: 'continue',
      mode: 'upscale_only',
      profile_id: null,
      restoration_settings: null,
      upscale: SAMPLE_UPSCALE,
      subtitle: { checkpoint: 'faster-whisper-small', device: 'auto' },
      output: SAMPLE_OUTPUT,
    })
    assert.equal(errors.some((error) => error.details?.field === 'subtitle'), true)
  })

  it('parses NIR-014 skipped items and skipped_count without creating a job', () => {
    const response = parseBatchCreateResponse({
      batch_id: BATCH_A,
      state: 'no_work',
      accepted_count: 0,
      rejected_count: 0,
      skipped_count: 1,
      items: [{
        input: 'C:\\media\\already-subtitled.mkv',
        job_id: null,
        state: 'skipped',
        error: null,
        reason: 'subtitle_stream_present',
      }],
    })
    assert.equal(response.state, 'no_work')
    assert.equal(response.skipped_count, 1)
    assert.equal(response.items[0]?.job_id, null)
    assert.equal(response.items[0]?.state, 'skipped')
    assert.equal(response.items[0]?.reason, 'subtitle_stream_present')
  })

  it('parses skipped_count in BatchSnapshot and reason/skipped_count in WS batch events', () => {
    const snapshot = parseBatchSnapshot({
      batch_id: BATCH_A,
      state: 'no_work',
      skipped_count: 2,
      items: [{
        input: 'C:\\media\\already-subtitled.mkv',
        job_id: null,
        state: 'skipped',
        error: null,
        reason: 'subtitle_stream_present',
      }],
    })
    assert.equal(snapshot.skipped_count, 2)
    assert.equal(snapshot.items?.[0]?.reason, 'subtitle_stream_present')
    assert.throws(() => parseBatchSnapshot({
      batch_id: BATCH_A,
      state: 'no_work',
      skipped_count: -1,
    }), /skipped_count/)

    const snapshotEvent = parseWsV2Event(makeEnvelope('batch.snapshot', {
      batch_id: BATCH_A,
      skipped_count: 1,
      counts: { queued: 0, skipped: 1 },
      manifest: [{
        input: 'C:\\media\\already-subtitled.mkv',
        job_id: null,
        state: 'skipped',
        error: null,
        reason: 'subtitle_stream_present',
      }],
    }))
    assert.equal(snapshotEvent.type, 'batch.snapshot')
    if (snapshotEvent.type === 'batch.snapshot') {
      assert.equal(snapshotEvent.data.skipped_count, 1)
      assert.equal(snapshotEvent.data.manifest[0]?.reason, 'subtitle_stream_present')
    }
    assert.throws(() => parseWsV2Event(makeEnvelope('batch.snapshot', {
      batch_id: BATCH_A,
      skipped_count: -1,
      counts: { skipped: 1 },
      manifest: [],
    })), /skipped_count/)

    const itemEvent = parseWsV2Event(makeEnvelope('batch.item', {
      batch_id: BATCH_A,
      input: 'C:\\media\\already-subtitled.mkv',
      job_id: null,
      state: 'skipped',
      error: null,
      reason: 'subtitle_stream_present',
    }))
    assert.equal(itemEvent.type, 'batch.item')
    if (itemEvent.type === 'batch.item') {
      assert.equal(itemEvent.data.reason, 'subtitle_stream_present')
    }
  })
})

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

describe('parseCapabilitiesV2Response pipeline blockers', () => {
  const basePayload = {
    protocol_version: 2,
    host: { platform: 'Windows-11', python: '3.12.0' },
    gpu_probe: { available: false, reason: 'nvidia-smi missing' },
    gpus: [],
    media_tools: {
      ffmpeg: { available: true, path: 'C:\\ffmpeg.exe', version: 'ffmpeg 7.1', reason: null },
      ffprobe: { available: true, path: 'C:\\ffprobe.exe', version: 'ffprobe 7.1', reason: null },
      ffmpeg_features: {
        hwaccels: ['cuda'],
        video_encoders: ['libx264'],
        nvenc_encoders: [],
        verified: true,
      },
    },
  }

  it('preserves reason_code, components, and blocking_components from core capabilities', () => {
    const parsed = parseCapabilitiesV2Response({
      ...basePayload,
      pipeline: {
        available: false,
        reason_code: 'v2_executor_unbound',
        reason: 'No V2Executor bound.',
        components: {
          executor: {
            implemented: false,
            v2_bound: false,
            ready: false,
            reason_code: 'v2_executor_unbound',
            reason: 'create_app omits V2Executor.',
          },
          upscale: {
            implemented: true,
            v2_bound: false,
            ready: false,
            reason_code: 'no_verified_selectable_model',
            reason: 'No verified model.',
          },
        },
        blocking_components: ['executor', 'upscale'],
      },
    })
    assert.equal(parsed.pipeline.available, false)
    assert.equal(parsed.pipeline.reason_code, 'v2_executor_unbound')
    assert.equal(parsed.pipeline.reason, 'No V2Executor bound.')
    assert.deepEqual(parsed.pipeline.blocking_components, ['executor', 'upscale'])
    assert.deepEqual(parsed.pipeline.components.executor, {
      implemented: false,
      v2_bound: false,
      ready: false,
      reason_code: 'v2_executor_unbound',
      reason: 'create_app omits V2Executor.',
    })
    assert.equal(parsed.pipeline.components.upscale?.implemented, true)
    assert.equal(parsed.pipeline.components.upscale?.v2_bound, false)
    assert.equal(parsed.pipeline.components.upscale?.ready, false)
  })

  it('defaults omitted optional pipeline fields and rejects malformed component shapes', () => {
    const minimal = parseCapabilitiesV2Response({
      ...basePayload,
      pipeline: { available: false, reason: 'legacy core' },
    })
    assert.equal(minimal.pipeline.reason_code, null)
    assert.deepEqual(minimal.pipeline.components, {})
    assert.deepEqual(minimal.pipeline.blocking_components, [])

    assert.throws(() => parseCapabilitiesV2Response({
      ...basePayload,
      pipeline: {
        available: false,
        reason: 'bad',
        components: { executor: { implemented: 'no', v2_bound: false, ready: false } },
      },
    }), /implemented, v2_bound, and ready booleans/)

    assert.throws(() => parseCapabilitiesV2Response({
      ...basePayload,
      pipeline: { available: false, reason: 'bad', blocking_components: [123] },
    }), /array of strings/)
  })

  it('preserves live pipeline.available and subtitle_ready signals', () => {
    const parsed = parseCapabilitiesV2Response({
      ...basePayload,
      subtitle_ready: true,
      pipeline: {
        available: true,
        reason: null,
        components: {
          subtitles: { implemented: true, v2_bound: true, ready: true },
        },
      },
    })
    assert.equal(parsed.pipeline.available, true)
    assert.equal(parsed.subtitle_ready, true)
    assert.equal(parsed.pipeline.components.subtitles?.ready, true)
    assert.deepEqual(parsed.pipeline.blocking_components, [])
  })

  it('accepts old capabilities payloads without pipeline or subtitle_ready and fails closed', () => {
    const legacy = parseCapabilitiesV2Response(basePayload)
    assert.equal(legacy.pipeline.available, false)
    assert.equal(legacy.pipeline.reason_code, 'pipeline_readiness_unreported')
    assert.equal(legacy.subtitle_ready, undefined)

    const partial = parseCapabilitiesV2Response({
      ...basePayload,
      subtitle_ready: true,
      pipeline: { reason: 'availability not reported by this server' },
    })
    assert.equal(partial.subtitle_ready, true)
    assert.equal(partial.pipeline.available, false)
  })

  it('parses explicit subtitle_ready from health and remains backward compatible when omitted', () => {
    const baseHealth = {
      protocol_version: 2,
      session_id: 'session-1',
      state: 'ready',
      http_ready: true,
      processing_workers_ready: true,
      available_engine_count: 1,
      core_version: '0.1.0',
    }
    assert.equal(parseHealthV2Response({ ...baseHealth, subtitle_ready: true }).subtitle_ready, true)
    assert.equal(parseHealthV2Response(baseHealth).subtitle_ready, undefined)
    assert.throws(() => parseHealthV2Response({ ...baseHealth, subtitle_ready: 'true' }), /subtitle_ready must be a boolean/)
    assert.throws(() => parseCapabilitiesV2Response({ ...basePayload, subtitle_ready: 'true' }), /subtitle_ready must be a boolean/)
  })
})
