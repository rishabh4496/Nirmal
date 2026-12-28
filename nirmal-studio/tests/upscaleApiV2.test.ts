import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  DEFAULT_SEGMENTATION_SETTINGS,
  PROTOCOL_VERSION_V2,
  applyWsV2EventToBatch,
  applyWsV2EventToBatches,
  createUpscaleApiV2Client,
  freezeCreateBatchRequest,
  serializeCreateBatchRequest,
  serializeCreateJobRequest,
  validateCreateBatchRequest,
  validateCreateJobRequest,
  validateSegmentationSettings,
  validateUpscaleSettings,
  type BatchSnapshot,
  type CreateBatchRequest,
  type CreateJobRequest,
  type UpscaleSettings,
  type WsV2Envelope,
} from '../src/lib/upscaleApiV2.ts'

function baseUpscaleSettings(overrides: Partial<UpscaleSettings> = {}): UpscaleSettings {
  return {
    family: 'temporal',
    model_id: 'auto',
    quality_preset: 'balanced',
    scale: { kind: 'factor', value: 2.0 },
    target_policy: 'preserve_aspect',
    temporal_stability: 'native',
    detail_synthesis: 'balanced',
    device_policy: 'auto',
    device_ids: [],
    tile_size: null,
    tile_overlap: null,
    segmentation: { ...DEFAULT_SEGMENTATION_SETTINGS },
    ...overrides,
  }
}

describe('RFC v2 segmentation defaults and validation', () => {
  it('uses exact RFC v2 defaults (>300s auto, 300s target, 30s tolerance, keep_parts true)', () => {
    assert.deepEqual(DEFAULT_SEGMENTATION_SETTINGS, {
      enabled: 'auto',
      target_part_duration_seconds: 300,
      hard_cut_snap_tolerance_seconds: 30,
      keep_parts: true,
    })
    assert.deepEqual(validateSegmentationSettings(DEFAULT_SEGMENTATION_SETTINGS), [])
  })

  it('validates boundaries and rejects invalid segmentation values', () => {
    assert.equal(
      validateSegmentationSettings({
        enabled: true,
        target_part_duration_seconds: 60,
        hard_cut_snap_tolerance_seconds: 0,
        keep_parts: false,
      }).length,
      0,
    )
    assert.equal(
      validateSegmentationSettings({
        enabled: false,
        target_part_duration_seconds: 1800,
        hard_cut_snap_tolerance_seconds: 60,
        keep_parts: true,
      }).length,
      0,
    )

    assert.ok(
      validateSegmentationSettings({
        enabled: 'sometimes' as unknown as 'auto',
        target_part_duration_seconds: 300,
        hard_cut_snap_tolerance_seconds: 30,
        keep_parts: true,
      }).length > 0,
    )
    assert.ok(
      validateSegmentationSettings({
        enabled: 'auto',
        target_part_duration_seconds: 59,
        hard_cut_snap_tolerance_seconds: 30,
        keep_parts: true,
      }).length > 0,
    )
    assert.ok(
      validateSegmentationSettings({
        enabled: 'auto',
        target_part_duration_seconds: 1801,
        hard_cut_snap_tolerance_seconds: 30,
        keep_parts: true,
      }).length > 0,
    )
    assert.ok(
      validateSegmentationSettings({
        enabled: 'auto',
        target_part_duration_seconds: 300.5,
        hard_cut_snap_tolerance_seconds: 30,
        keep_parts: true,
      }).length > 0,
    )
    assert.ok(
      validateSegmentationSettings({
        enabled: 'auto',
        target_part_duration_seconds: 300,
        hard_cut_snap_tolerance_seconds: -1,
        keep_parts: true,
      }).length > 0,
    )
    assert.ok(
      validateSegmentationSettings({
        enabled: 'auto',
        target_part_duration_seconds: 300,
        hard_cut_snap_tolerance_seconds: 61,
        keep_parts: true,
      }).length > 0,
    )

    const prefixed = validateUpscaleSettings(
      baseUpscaleSettings({
        segmentation: {
          enabled: 'auto',
          target_part_duration_seconds: 10,
          hard_cut_snap_tolerance_seconds: 30,
          keep_parts: true,
        },
      }),
    )
    assert.equal(prefixed[0].details?.field, 'segmentation.target_part_duration_seconds')
  })

  it('strips extra keys during strict batch request serialization', () => {
    const req = {
      sources: [{ kind: 'file', path: 'F:\\media\\movie.mkv', extra: true }],
      recursive: false,
      on_error: 'continue',
      mode: 'upscale_only',
      profile_id: null,
      restoration_settings: null,
      upscale: {
        ...baseUpscaleSettings(),
        segmentation: {
          ...DEFAULT_SEGMENTATION_SETTINGS,
          injected: 'drop-me',
        },
      },
      output: {
        output_root: 'F:\\Restored\\Upscaled',
        temp_root: null,
        container: 'auto',
        codec: 'h264',
        quality: 'same_as_source',
        overwrite: 'reject',
        color_policy: 'sdr_bt709_only',
      },
    } as unknown as CreateBatchRequest

    const serialized = serializeCreateBatchRequest(req)
    assert.ok(serialized.upscale !== null)
    assert.deepEqual(Object.keys(serialized.upscale.segmentation).sort(), [
      'enabled',
      'hard_cut_snap_tolerance_seconds',
      'keep_parts',
      'target_part_duration_seconds',
    ])
  })

  it('validates and serializes restore_only, upscale_only, and restore_then_upscale modes', () => {
    const baseOutput = {
      output_root: 'F:\\Restored\\Out',
      temp_root: null,
      container: 'auto' as const,
      codec: 'h264' as const,
      quality: 'same_as_source' as const,
      overwrite: 'reject' as const,
      color_policy: 'sdr_bt709_only' as const,
    }

    const restoreOnlyBatch: CreateBatchRequest = {
      sources: [{ kind: 'file', path: 'F:\\media\\movie.mkv' }],
      recursive: false,
      on_error: 'continue',
      mode: 'restore_only',
      profile_id: null,
      restoration_settings: { detector_id: 'rfdetr-seg-medium', sensitivity: 'normal' },
      upscale: null,
      output: baseOutput,
    }
    assert.deepEqual(validateCreateBatchRequest(restoreOnlyBatch), [])
    const serializedBatch = serializeCreateBatchRequest(restoreOnlyBatch)
    assert.equal(serializedBatch.mode, 'restore_only')
    assert.equal(serializedBatch.upscale, null)
    assert.deepEqual(serializedBatch.restoration_settings, {
      detector_id: 'rfdetr-seg-medium',
      sensitivity: 'normal',
    })

    const restoreOnlyJob: CreateJobRequest = {
      input: 'F:\\media\\movie.mkv',
      mode: 'restore_only',
      profile_id: null,
      restoration_settings: { sensitivity: 'high' },
      upscale: null,
      output: baseOutput,
    }
    assert.deepEqual(validateCreateJobRequest(restoreOnlyJob), [])
    assert.equal(serializeCreateJobRequest(restoreOnlyJob).upscale, null)

    // Rejects upscale settings on restore_only
    const badRestoreOnlyUpscale = validateCreateBatchRequest({
      ...restoreOnlyBatch,
      upscale: baseUpscaleSettings(),
    })
    assert.ok(badRestoreOnlyUpscale.some((e) => e.details?.field === 'upscale'))

    // Rejects missing restoration_settings and profile_id on restore_only
    const badRestoreOnlyMissing = validateCreateBatchRequest({
      ...restoreOnlyBatch,
      restoration_settings: null,
      profile_id: null,
    })
    assert.ok(badRestoreOnlyMissing.some((e) => e.details?.field === 'restoration_settings'))

    // Rejects null upscale on upscale_only and restore_then_upscale
    const badUpscaleOnly = validateCreateJobRequest({
      ...restoreOnlyJob,
      mode: 'upscale_only',
      restoration_settings: null,
      upscale: null,
    })
    assert.ok(badUpscaleOnly.some((e) => e.details?.field === 'upscale'))

    const badCombined = validateCreateJobRequest({
      ...restoreOnlyJob,
      mode: 'restore_then_upscale',
      upscale: null,
    })
    assert.ok(badCombined.some((e) => e.details?.field === 'upscale'))
  })
})

describe('API v2 stop, cancel alias, and discard routes', () => {
  it('calls exact RFC v2 HTTP endpoints and redacts tokens on failure', async () => {
    const calls: Array<{ url: string; method: string; body: string | undefined; auth: string }> = []
    const secret = 'tok-super-secret-12345'
    const client = createUpscaleApiV2Client({
      baseUrl: 'http://127.0.0.1:49201',
      token: secret,
      fetchImpl: async (input, init) => {
        const headers = new Headers(init?.headers)
        calls.push({
          url: String(input),
          method: init?.method ?? 'GET',
          body: typeof init?.body === 'string' ? init.body : undefined,
          auth: headers.get('Authorization') ?? '',
        })
        if (String(input).endsWith('/discard')) {
          return new Response(
            JSON.stringify({
              error: {
                code: 'conflict',
                message: `bad artifact with ${secret}`,
                retryable: false,
              },
            }),
            { status: 409, headers: { 'content-type': 'application/json' } },
          )
        }
        return new Response(JSON.stringify({ ok: true }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        })
      },
    })

    await client.stopBatch('batch-1')
    await client.cancelBatch('batch-1')
    await client.stopJob('job-9')
    await client.cancelJob('job-9')
    const discardRes = await client.discardJobArtifacts('job-9', ['part-temp-1', 'part-temp-1'])

    assert.equal(calls[0].url, 'http://127.0.0.1:49201/api/v2/batches/batch-1/stop')
    assert.equal(calls[0].method, 'POST')
    assert.equal(calls[1].url, 'http://127.0.0.1:49201/api/v2/batches/batch-1/cancel')
    assert.equal(calls[2].url, 'http://127.0.0.1:49201/api/v2/jobs/job-9/stop')
    assert.equal(calls[3].url, 'http://127.0.0.1:49201/api/v2/jobs/job-9/cancel')
    assert.equal(calls[4].url, 'http://127.0.0.1:49201/api/v2/jobs/job-9/discard')
    assert.deepEqual(JSON.parse(calls[4].body ?? '{}'), { artifact_ids: ['part-temp-1'] })
    assert.ok(calls.every((c) => c.auth === `Bearer ${secret}`))

    assert.equal(discardRes.ok, false)
    if (!discardRes.ok) {
      assert.equal(discardRes.error.message.includes(secret), false)
      assert.equal(discardRes.error.message.includes('[REDACTED]'), true)
    }

    const emptyDiscard = await client.discardJobArtifacts('job-9', [])
    assert.equal(emptyDiscard.ok, false)
    if (!emptyDiscard.ok) {
      assert.equal(emptyDiscard.error.code, 'validation_error')
    }
  })

  it('reports engine_not_available honestly when disconnected', async () => {
    const client = createUpscaleApiV2Client({ baseUrl: null, token: null })
    const res = await client.stopJob('job-1')
    assert.equal(res.ok, false)
    if (!res.ok) {
      assert.equal(res.status, null)
      assert.equal(res.error.code, 'engine_not_available')
    }
    assert.equal(client.createEventsAuthFrame(), null)
    assert.equal(client.buildEventsWebSocketUrl(), null)
  })
})

describe('Durable WS v2 event reducer', () => {
  const initialBatch: BatchSnapshot = {
    batch_id: 'batch-1',
    state: 'running',
    settings_revision: 1,
    accepted_count: 1,
    rejected_count: 0,
    items: [
      {
        input: 'F:\\media\\long.mkv',
        job_id: 'job-1',
        state: 'upscaling',
        error: null,
      },
    ],
  }

  it('applies part.progress, part.ready, output.partial_ready, job.stopping, and job.stopped durably', () => {
    let state: BatchSnapshot | null = initialBatch
    let seq: number | null = 10

    const apply = (ev: WsV2Envelope<unknown>) => {
      const result = applyWsV2EventToBatch(state, seq, ev)
      state = result.batch
      seq = result.lastSeq
      return result.applied
    }

    // Ignore stale cursor and wrong protocol version
    assert.equal(
      apply({
        protocol_version: PROTOCOL_VERSION_V2,
        job_id: 'job-1',
        seq: 10,
        at: '2026-12-29T00:00:00Z',
        type: 'part.progress',
        data: { part_id: 'p1', part_index: 0, start_frame: 0, end_frame: 8999, current_frame: 500, state: 'processing', progress_percent: 5.5 },
      }),
      false,
    )
    assert.equal(
      apply({
        protocol_version: 1 as unknown as 2,
        job_id: 'job-1',
        seq: 11,
        at: '2026-12-29T00:00:00Z',
        type: 'part.progress',
        data: {},
      }),
      false,
    )

    // part.progress must NOT expose an output_path before verification
    assert.equal(
      apply({
        protocol_version: PROTOCOL_VERSION_V2,
        job_id: 'job-1',
        seq: 11,
        at: '2026-12-29T00:00:01Z',
        type: 'part.progress',
        data: {
          part_id: 'p1',
          part_index: 0,
          start_frame: 0,
          end_frame: 8999,
          current_frame: 4500,
          state: 'processing',
          progress_percent: 50,
          output_path: 'F:\\temp\\should-stay-hidden.mkv',
        },
      }),
      true,
    )
    assert.equal(state?.items[0].parts?.[0].output_path, null)
    assert.deepEqual(state?.items[0].ready_part_paths, [])

    // part.ready exposes verified output path
    assert.equal(
      apply({
        protocol_version: PROTOCOL_VERSION_V2,
        job_id: 'job-1',
        seq: 12,
        at: '2026-12-29T00:01:00Z',
        type: 'part.ready',
        data: {
          part_id: 'p1',
          part_index: 0,
          state: 'ready',
          output_path: 'F:\\out\\long.part001.mkv',
          frame_count: 9000,
          first_pts: 0,
          last_pts: 8999,
          time_base: '1/30',
        },
      }),
      true,
    )
    assert.equal(state?.items[0].parts?.[0].output_path, 'F:\\out\\long.part001.mkv')
    assert.deepEqual(state?.items[0].ready_part_paths, ['F:\\out\\long.part001.mkv'])

    // job.stopping tracks draining & last committed frame
    assert.equal(
      apply({
        protocol_version: PROTOCOL_VERSION_V2,
        job_id: 'job-1',
        seq: 13,
        at: '2026-12-29T00:01:10Z',
        type: 'job.stopping',
        data: {
          draining: true,
          last_committed_frame: 8999,
          last_committed_pts: 8999,
        },
      }),
      true,
    )
    assert.equal(state?.items[0].state, 'stopping')
    assert.equal(state?.items[0].draining, true)
    assert.equal(state?.items[0].last_committed_frame, 8999)

    // partial_ready part must NOT fabricate 100% progress
    assert.equal(
      apply({
        protocol_version: PROTOCOL_VERSION_V2,
        job_id: 'job-1',
        seq: 14,
        at: '2026-12-29T00:01:20Z',
        type: 'part.ready',
        data: {
          part_id: 'p2',
          part_index: 1,
          state: 'partial_ready',
          output_path: 'F:\\out\\long.part002.partial.mkv',
          frame_count: 1200,
        },
      }),
      true,
    )
    assert.equal(state?.items[0].parts?.[1].progress_percent, null)
    assert.deepEqual(state?.items[0].ready_part_paths, [
      'F:\\out\\long.part001.mkv',
      'F:\\out\\long.part002.partial.mkv',
    ])

    // output.partial_ready publishes deterministic partial assembly
    assert.equal(
      apply({
        protocol_version: PROTOCOL_VERSION_V2,
        job_id: 'job-1',
        seq: 15,
        at: '2026-12-29T00:01:30Z',
        type: 'output.partial_ready',
        data: {
          output_path: 'F:\\out\\long.partial.mkv',
          included_part_ids: ['p1', 'p2'],
          start_frame: 0,
          end_frame: 10199,
          frame_count: 10200,
        },
      }),
      true,
    )
    assert.equal(state?.items[0].partial_output_path, 'F:\\out\\long.partial.mkv')

    // job.stopped preserves ready parts, partial output, and resume eligibility
    assert.equal(
      apply({
        protocol_version: PROTOCOL_VERSION_V2,
        job_id: 'job-1',
        seq: 16,
        at: '2026-12-29T00:01:35Z',
        type: 'job.stopped',
        data: {
          state: 'stopped',
          completed_percent: 56.7,
          ready_part_ids: ['p1'],
          partial_ready_part_ids: ['p2'],
          partial_output_path: 'F:\\out\\long.partial.mkv',
          resume_eligible: true,
          assembly_error: null,
        },
      }),
      true,
    )
    assert.equal(state?.items[0].state, 'stopped')
    assert.equal(state?.items[0].resume_eligible, true)
    assert.equal(state?.items[0].completed_percent, 56.7)
    assert.equal(state?.items[0].partial_output_path, 'F:\\out\\long.partial.mkv')
    assert.deepEqual(state?.items[0].ready_part_paths, [
      'F:\\out\\long.part001.mkv',
      'F:\\out\\long.part002.partial.mkv',
    ])
  })
})

describe('Multi-batch isolation and immutable settings snapshots', () => {
  it('prevents draft mutations from leaking into staged batches across all three modes', () => {
    const draftOutput = {
      output_root: 'F:\\Out\\A',
      temp_root: null,
      container: 'mkv' as const,
      codec: 'h264' as const,
      quality: 'same_as_source' as const,
      overwrite: 'reject' as const,
      color_policy: 'sdr_bt709_only' as const,
    }
    const draftSources = [{ kind: 'file' as const, path: 'F:\\media\\clip_a.mkv' }]
    const draftUpscale = baseUpscaleSettings({
      device_policy: 'explicit',
      device_ids: ['cuda:0'],
    })
    const draftRestore = {
      detector_id: 'rfdetr-seg-medium' as const,
      sensitivity: 'normal' as const,
      lora_paths: ['F:\\loras\\base.safetensors'],
    }

    const batchRestore = freezeCreateBatchRequest({
      sources: draftSources,
      recursive: false,
      on_error: 'continue',
      mode: 'restore_only',
      profile_id: null,
      restoration_settings: draftRestore,
      upscale: null,
      output: draftOutput,
    })
    const batchUpscale = freezeCreateBatchRequest({
      sources: draftSources,
      recursive: false,
      on_error: 'continue',
      mode: 'upscale_only',
      profile_id: null,
      restoration_settings: null,
      upscale: draftUpscale,
      output: draftOutput,
    })
    const batchCombined = freezeCreateBatchRequest({
      sources: draftSources,
      recursive: true,
      on_error: 'continue',
      mode: 'restore_then_upscale',
      profile_id: null,
      restoration_settings: draftRestore,
      upscale: draftUpscale,
      output: draftOutput,
    })

    // Mutate all draft inputs after freezing
    draftSources.push({ kind: 'file', path: 'F:\\media\\leaked.mkv' })
    draftOutput.output_root = 'F:\\Out\\LEAKED'
    draftUpscale.device_ids.push('cuda:1')
    draftUpscale.segmentation.target_part_duration_seconds = 1800
    draftRestore.lora_paths.push('F:\\loras\\leaked.safetensors')

    assert.equal(batchRestore.sources.length, 1)
    assert.equal(batchRestore.upscale, null)
    assert.equal(batchRestore.output.output_root, 'F:\\Out\\A')
    assert.deepEqual(batchRestore.restoration_settings?.lora_paths, ['F:\\loras\\base.safetensors'])
    assert.deepEqual(batchUpscale.upscale?.device_ids, ['cuda:0'])
    assert.equal(batchUpscale.upscale?.segmentation.target_part_duration_seconds, 300)
    assert.equal(batchCombined.recursive, true)
    assert.equal(batchCombined.mode, 'restore_then_upscale')
    assert.equal(Object.isFrozen(batchUpscale.upscale), true)
    assert.equal(Object.isFrozen(batchUpscale.upscale?.segmentation), true)
    assert.equal(Object.isFrozen(batchRestore.output), true)
  })

  it('routes durable WS v2 events strictly to the owning batch without touching siblings', () => {
    const initial: BatchSnapshot[] = [
      {
        batch_id: 'batch-demosaic',
        state: 'running',
        settings_revision: 1,
        accepted_count: 1,
        rejected_count: 0,
        items: [{ input: 'F:\\media\\d.mkv', job_id: 'job-d', state: 'restoring', error: null }],
        settings: {
          mode: 'restore_only',
          profile_id: null,
          restoration_settings: { sensitivity: 'normal' },
          upscale: null,
          output: {
            output_root: 'F:\\Out\\Demosaic',
            temp_root: null,
            container: 'mkv',
            codec: 'h264',
            quality: 'same_as_source',
            overwrite: 'reject',
            color_policy: 'sdr_bt709_only',
          },
        },
      },
      {
        batch_id: 'batch-upscale',
        state: 'running',
        settings_revision: 1,
        accepted_count: 1,
        rejected_count: 0,
        items: [{ input: 'F:\\media\\u.mkv', job_id: 'job-u', state: 'upscaling', error: null }],
        settings: {
          mode: 'upscale_only',
          profile_id: null,
          restoration_settings: null,
          upscale: baseUpscaleSettings(),
          output: {
            output_root: 'F:\\Out\\Upscale',
            temp_root: null,
            container: 'mp4',
            codec: 'hevc',
            quality: 'higher',
            overwrite: 'reject',
            color_policy: 'sdr_bt709_only',
          },
        },
      },
    ]

    const res1 = applyWsV2EventToBatches(initial, 1, {
      protocol_version: PROTOCOL_VERSION_V2,
      job_id: 'job-d',
      seq: 2,
      at: '2026-12-29T00:05:00Z',
      type: 'part.ready',
      data: {
        part_id: 'd-part-1',
        part_index: 0,
        state: 'ready',
        output_path: 'F:\\Out\\Demosaic\\d.part001.mkv',
        frame_count: 9000,
      },
    })
    assert.equal(res1.applied, true)
    assert.deepEqual(res1.batches[0].items[0].ready_part_paths, [
      'F:\\Out\\Demosaic\\d.part001.mkv',
    ])
    // Sibling upscale batch must be completely untouched (same object reference)
    assert.equal(res1.batches[1], initial[1])
    assert.equal(res1.batches[0].settings?.mode, 'restore_only')
    assert.equal(res1.batches[1].settings?.mode, 'upscale_only')

    // Stop event on job-u must not touch batch-demosaic
    const res2 = applyWsV2EventToBatches(res1.batches, res1.lastSeq, {
      protocol_version: PROTOCOL_VERSION_V2,
      job_id: 'job-u',
      seq: 3,
      at: '2026-12-29T00:06:00Z',
      type: 'job.stopped',
      data: {
        state: 'stopped',
        completed_percent: 42.0,
        ready_part_ids: [],
        partial_output_path: null,
        resume_eligible: true,
        assembly_error: null,
      },
    })
    assert.equal(res2.applied, true)
    assert.equal(res2.batches[0], res1.batches[0])
    assert.equal(res2.batches[1].items[0].state, 'stopped')
    assert.equal(res2.batches[1].items[0].resume_eligible, true)
  })
})
