import assert from 'node:assert/strict'
import { describe, it } from 'node:test'

import {
  CONVERT_PRESET_DEFAULTS,
  createDefaultConvertSettings,
  createDefaultOutputSettings,
  createDefaultSubtitleWorkflowSettings,
  createDefaultUpscaleSettings,
  type ConvertSettings,
} from '../src/components/upscale/types.ts'
import {
  CONVERT_PRESET_DEFAULTS as API_CONVERT_PRESET_DEFAULTS,
  DEFAULT_RESTORATION_SETTINGS_V2,
  createUpscaleApiV2Client,
  parseJobSnapshotV2,
  serializeCreateBatchRequest,
  serializeCreateJobRequest,
  validateConvertSettings,
  validateCreateBatchRequest,
  validateCreateJobRequest,
  validateOutputSettings,
  type CapabilitiesV2Response,
  type CreateBatchRequest,
  type CreateJobRequest,
} from '../src/lib/upscaleApiV2.ts'
import {
  buildPreviewFrameBody,
  parseFrameResponse,
  type PreviewFrameRequest,
  type PreviewRenderMode,
} from '../src/lib/previewClient.ts'
import {
  BUILTIN_CONVERT_PROFILES,
  applyProfileToDraft,
  buildProfileFromDraft,
  isStudioProfile,
  resolveModeFromStages,
  resolveModeFromToggles,
  togglesFromMode,
  type StudioDraftSnapshot,
} from '../src/lib/studioProfiles.ts'
import {
  MODE_LABELS,
  buildApiV2Readiness,
  buildBatchQueueModeSummary,
  buildModeRequestDraft,
  isSubtitleMode,
  modeNeedsConvert,
  modeNeedsRestoration,
  modeNeedsUpscale,
  type CapabilitiesProbe,
  type HealthProbe,
  type ModelsProbe,
} from '../src/components/upscale/subtitleWorkflow.ts'

const VALID_VIDEO = 'C:\\media\\clip.mp4'
const VALID_OUTPUT_ROOT = 'C:\\out'
const VALID_DATA_URL = 'data:image/png;base64,iVBORw0KGgo='

function baseOutput(overrides: Partial<ReturnType<typeof createDefaultOutputSettings>> = {}) {
  return { ...createDefaultOutputSettings(), output_root: VALID_OUTPUT_ROOT, ...overrides }
}

function makeCapabilities(opts: {
  pipelineAvailable?: boolean
  muxerReady?: boolean
  muxerBound?: boolean
  subtitleReady?: boolean
  restorationReady?: boolean
  upscaleReady?: boolean
} = {}): CapabilitiesV2Response {
  const {
    pipelineAvailable = false,
    muxerReady = true,
    muxerBound = true,
    subtitleReady = true,
    restorationReady = false,
    upscaleReady = false,
  } = opts
  return {
    protocol_version: 2,
    host: { platform: 'win32', python: '3.11' },
    gpu_probe: { available: true, reason: null },
    gpus: [],
    media_tools: {
      ffmpeg: { available: muxerReady, path: 'ffmpeg.exe', version: '7.1', reason: null },
      ffprobe: { available: muxerReady, path: 'ffprobe.exe', version: '7.1', reason: null },
      ffmpeg_features: { hwaccels: [], video_encoders: [], nvenc_encoders: [], verified: muxerReady },
    },
    subtitle_ready: subtitleReady,
    pipeline: {
      available: pipelineAvailable,
      reason_code: pipelineAvailable ? null : 'models_missing',
      reason: pipelineAvailable ? null : 'AI models missing',
      blocking_components: pipelineAvailable ? [] : ['ltx_worker', 'upscaler'],
      components: {
        muxer: {
          implemented: true,
          v2_bound: muxerBound,
          ready: muxerReady,
          reason_code: muxerReady ? null : 'muxer_runtime_missing',
          reason: muxerReady ? null : 'FFmpeg missing',
        },
        restore: {
          implemented: true,
          v2_bound: restorationReady,
          ready: restorationReady,
          reason_code: restorationReady ? null : 'restore_missing',
          reason: restorationReady ? null : 'missing',
        },
        upscaler: {
          implemented: true,
          v2_bound: upscaleReady,
          ready: upscaleReady,
          reason_code: upscaleReady ? null : 'upscale_missing',
          reason: upscaleReady ? null : 'missing',
        },
        subtitles: {
          implemented: true,
          v2_bound: subtitleReady,
          ready: subtitleReady,
          reason_code: subtitleReady ? null : 'subtitle_missing',
          reason: subtitleReady ? null : 'missing',
        },
      },
    },
  }
}

function makeDraft(mode: StudioDraftSnapshot['mode'] = 'convert_only', convertSettings?: ConvertSettings): StudioDraftSnapshot {
  return {
    mode,
    upscaleSettings: createDefaultUpscaleSettings(),
    restorationSettings: DEFAULT_RESTORATION_SETTINGS_V2,
    subtitleWorkflow: createDefaultSubtitleWorkflowSettings(),
    outputSettings: baseOutput(),
    ...(convertSettings === undefined ? {} : { convertSettings }),
  }
}

describe('ConvertSettings preset defaults', () => {
  it('defines all four perceptual converter preset defaults matching the frozen contract', () => {
    assert.deepEqual(CONVERT_PRESET_DEFAULTS, API_CONVERT_PRESET_DEFAULTS)

    assert.deepEqual(CONVERT_PRESET_DEFAULTS.cinema_projector, {
      preset: 'cinema_projector',
      codec: 'av1',
      bit_depth: 10,
      rate_mode: 'target_vmaf',
      target_vmaf: 95.0,
      target_size_mb: null,
      target_size_percent: null,
      crf: null,
      min_vmaf_floor: 93.0,
      encoder_preference: 'auto',
      audio_mode: 'aac_192k',
      deband: false,
      denoise: 'off',
      film_grain: 0,
      sharpen: 0,
      faststart: true,
    })

    assert.deepEqual(CONVERT_PRESET_DEFAULTS.max_compress_5x, {
      preset: 'max_compress_5x',
      codec: 'av1',
      bit_depth: 10,
      rate_mode: 'target_size',
      target_vmaf: 95.0,
      target_size_mb: null,
      target_size_percent: 20,
      crf: null,
      min_vmaf_floor: 93.0,
      encoder_preference: 'auto',
      audio_mode: 'aac_192k',
      deband: true,
      denoise: 'off',
      film_grain: 8,
      sharpen: 0,
      faststart: true,
    })

    assert.deepEqual(CONVERT_PRESET_DEFAULTS.universal_tv_mobile, {
      preset: 'universal_tv_mobile',
      codec: 'hevc',
      bit_depth: 10,
      rate_mode: 'target_vmaf',
      target_vmaf: 95.0,
      target_size_mb: null,
      target_size_percent: null,
      crf: null,
      min_vmaf_floor: 93.0,
      encoder_preference: 'auto',
      audio_mode: 'aac_192k',
      deband: false,
      denoise: 'off',
      film_grain: 0,
      sharpen: 0,
      faststart: true,
    })

    assert.deepEqual(CONVERT_PRESET_DEFAULTS.rtx_turbo_gpu, {
      preset: 'rtx_turbo_gpu',
      codec: 'av1',
      bit_depth: 10,
      rate_mode: 'target_vmaf',
      target_vmaf: 94.0,
      target_size_mb: null,
      target_size_percent: null,
      crf: null,
      min_vmaf_floor: 93.0,
      encoder_preference: 'nvenc',
      audio_mode: 'aac_192k',
      deband: false,
      denoise: 'off',
      film_grain: 0,
      sharpen: 0,
      faststart: true,
    })

    const copy = createDefaultConvertSettings('cinema_projector')
    copy.target_vmaf = 90
    assert.equal(CONVERT_PRESET_DEFAULTS.cinema_projector.target_vmaf, 95.0)
  })
})

describe('validateConvertSettings & API v2 convert serialization', () => {
  it('accepts all built-in convert presets', () => {
    for (const preset of Object.values(CONVERT_PRESET_DEFAULTS)) {
      assert.deepEqual(validateConvertSettings(preset), [], preset.preset)
    }
  })

  it('rejects 10-bit h264, non-av1 film_grain, target_size without bounds, and crf without value', () => {
    const h26410bit: ConvertSettings = { ...CONVERT_PRESET_DEFAULTS.cinema_projector, codec: 'h264', bit_depth: 10 }
    assert.ok(validateConvertSettings(h26410bit).some((e) => e.message.includes('10-bit')))

    const hevcGrain: ConvertSettings = { ...CONVERT_PRESET_DEFAULTS.universal_tv_mobile, film_grain: 6 }
    assert.ok(validateConvertSettings(hevcGrain).some((e) => e.message.includes('film_grain')))

    const emptySize: ConvertSettings = {
      ...CONVERT_PRESET_DEFAULTS.max_compress_5x,
      target_size_mb: null,
      target_size_percent: null,
    }
    assert.ok(validateConvertSettings(emptySize).some((e) => e.message.includes('target_size')))

    const missingCrf: ConvertSettings = {
      ...CONVERT_PRESET_DEFAULTS.cinema_projector,
      rate_mode: 'crf',
      crf: null,
    }
    assert.ok(validateConvertSettings(missingCrf).some((e) => e.message.includes('crf')))

    const extraKey = { ...CONVERT_PRESET_DEFAULTS.cinema_projector, bogus: true } as unknown as ConvertSettings
    assert.ok(validateConvertSettings(extraKey).length > 0)
  })

  it('allows preserve_source color_policy in OutputSettings', () => {
    assert.deepEqual(validateOutputSettings(baseOutput({ color_policy: 'preserve_source' })), [])
    assert.deepEqual(validateOutputSettings(baseOutput({ color_policy: 'sdr_bt709_only' })), [])
  })

  it('validates and serializes convert_only, convert_and_subtitle, and optional post-convert', () => {
    const convertOnlyJob: CreateJobRequest = {
      source: { kind: 'file', path: VALID_VIDEO },
      mode: 'convert_only',
      restoration_settings: null,
      upscale: null,
      subtitle: null,
      convert: CONVERT_PRESET_DEFAULTS.cinema_projector,
      output: baseOutput({ color_policy: 'preserve_source' }),
    }
    assert.deepEqual(validateCreateJobRequest(convertOnlyJob), [])
    const serializedJob = serializeCreateJobRequest(convertOnlyJob)
    assert.deepEqual(serializedJob.convert, CONVERT_PRESET_DEFAULTS.cinema_projector)
    assert.equal(serializedJob.output.color_policy, 'preserve_source')

    const convertAndSubBatch: CreateBatchRequest = {
      sources: [{ kind: 'file', path: VALID_VIDEO }],
      recursive: false,
      on_error: 'continue',
      mode: 'convert_and_subtitle',
      profile_id: null,
      restoration_settings: null,
      upscale: null,
      subtitle: { checkpoint: 'faster-whisper-small', device: 'auto' },
      convert: CONVERT_PRESET_DEFAULTS.max_compress_5x,
      output: baseOutput({ color_policy: 'preserve_source' }),
    }
    assert.deepEqual(validateCreateBatchRequest(convertAndSubBatch), [])
    const serializedBatch = serializeCreateBatchRequest(convertAndSubBatch)
    assert.deepEqual(serializedBatch.convert, CONVERT_PRESET_DEFAULTS.max_compress_5x)

    // Reject convert_only missing convert
    assert.ok(validateCreateJobRequest({ ...convertOnlyJob, convert: null }).some((e) => e.details?.field === 'convert'))
    // Reject convert_only with upscale
    assert.ok(validateCreateJobRequest({ ...convertOnlyJob, upscale: createDefaultUpscaleSettings() }).some((e) => e.details?.field === 'upscale'))
    // Reject convert_only with subtitle
    assert.ok(validateCreateJobRequest({ ...convertOnlyJob, subtitle: { checkpoint: 'faster-whisper-small', device: 'auto' } }).some((e) => e.details?.field === 'subtitle'))
    // Reject convert_and_subtitle missing subtitle
    assert.ok(validateCreateBatchRequest({ ...convertAndSubBatch, subtitle: null }).some((e) => e.details?.field === 'subtitle'))
    // Reject convert_and_subtitle with profile_id
    assert.ok(validateCreateBatchRequest({ ...convertAndSubBatch, profile_id: 'p1' }).some((e) => e.details?.field === 'profile_id'))
    // Reject subtitle_only with convert
    assert.ok(validateCreateJobRequest({
      source: { kind: 'file', path: VALID_VIDEO },
      mode: 'subtitle_only',
      restoration_settings: null,
      upscale: null,
      subtitle: { checkpoint: 'faster-whisper-small', device: 'auto' },
      convert: CONVERT_PRESET_DEFAULTS.cinema_projector,
      output: baseOutput(),
    }).some((e) => e.details?.field === 'convert'))

    // Optional post-convert on existing mode
    const upscalePostConvert: CreateJobRequest = {
      source: { kind: 'file', path: VALID_VIDEO },
      mode: 'upscale_only',
      restoration_settings: null,
      upscale: createDefaultUpscaleSettings(),
      convert: CONVERT_PRESET_DEFAULTS.rtx_turbo_gpu,
      output: baseOutput(),
    }
    assert.deepEqual(validateCreateJobRequest(upscalePostConvert), [])
    assert.deepEqual(serializeCreateJobRequest(upscalePostConvert).convert, CONVERT_PRESET_DEFAULTS.rtx_turbo_gpu)

    // Legacy requests omit convert key entirely when null or undefined
    const legacyNull: CreateJobRequest = {
      source: { kind: 'file', path: VALID_VIDEO },
      mode: 'upscale_only',
      restoration_settings: null,
      upscale: createDefaultUpscaleSettings(),
      convert: null,
      output: baseOutput(),
    }
    assert.equal('convert' in serializeCreateJobRequest(legacyNull), false)
    assert.equal('convert' in serializeCreateBatchRequest({
      sources: [{ kind: 'file', path: VALID_VIDEO }],
      recursive: false,
      on_error: 'continue',
      mode: 'upscale_only',
      profile_id: null,
      restoration_settings: null,
      upscale: createDefaultUpscaleSettings(),
      output: baseOutput(),
    }), false)
  })

  it('sends convert payload through client createJob without leaking invalid configs', async () => {
    let seenBody: Record<string, unknown> | null = null
    const client = createUpscaleApiV2Client({
      baseUrl: 'http://127.0.0.1:43210',
      token: 'tok',
      fetchImpl: async (_url, init) => {
        seenBody = JSON.parse(String(init?.body)) as Record<string, unknown>
        return new Response(JSON.stringify({
          job_id: 'j1',
          batch_id: 'b1',
          state: 'queued',
          created_at: '2026-12-30T00:00:00Z',
          event_cursor: 0,
        }), { status: 201, headers: { 'Content-Type': 'application/json' } })
      },
    })
    const res = await client.createJob({
      source: { kind: 'file', path: VALID_VIDEO },
      mode: 'convert_only',
      restoration_settings: null,
      upscale: null,
      convert: CONVERT_PRESET_DEFAULTS.universal_tv_mobile,
      output: baseOutput({ color_policy: 'preserve_source' }),
    })
    assert.equal(res.ok, true)
    assert.deepEqual(seenBody?.['convert'], CONVERT_PRESET_DEFAULTS.universal_tv_mobile)
  })

  it('parses optional ConvertResultSummary from metrics.convert or convert_summary without breaking legacy snapshots', () => {
    const legacy = parseJobSnapshotV2({ job_id: 'j0', state: 'completed' })
    assert.equal('convert_summary' in legacy, false)

    const summary = {
      input_bytes: 1_000_000_000,
      output_bytes: 200_000_000,
      compression_ratio: 5.0,
      chosen_crf: 26,
      vmaf_score: 95.2,
      xpsnr: 44.1,
      encoder_used: 'libsvtav1',
      bit_depth: 10,
      faststart_verified: true,
      vmaf_floor_warning: false,
    }
    const fromMetrics = parseJobSnapshotV2({ job_id: 'j1', state: 'completed', metrics: { convert: summary } })
    assert.deepEqual(fromMetrics.convert_summary, summary)

    const fromTopLevel = parseJobSnapshotV2({ job_id: 'j2', state: 'completed', convert_summary: summary })
    assert.deepEqual(fromTopLevel.convert_summary, summary)
  })
})

describe('previewClient convert mode and estimate parsing', () => {
  it('emits render_mode convert and convert_settings when requested, omitting when absent', () => {
    const modeCheck: PreviewRenderMode = 'convert'
    assert.equal(modeCheck, 'convert')

    const baseReq: PreviewFrameRequest = {
      path: VALID_VIDEO,
      frameIndex: 12,
      render: true,
      demosaic: { enabled: false, modelId: 'kiyo-v4', rescueMode: 'auto_guided', sensitivity: 'normal', quantization: 'auto' },
      upscale: { enabled: false, modelId: 'fast.span', family: 'fast', preset: 'fast', scaleFactor: 2.0 },
    }
    const legacyBody = buildPreviewFrameBody(baseReq)
    assert.equal(legacyBody.render_mode, 'original')
    assert.equal('convert_settings' in legacyBody, false)

    const convertBody = buildPreviewFrameBody({
      ...baseReq,
      convert_settings: CONVERT_PRESET_DEFAULTS.cinema_projector,
    })
    assert.equal(convertBody.render_mode, 'convert')
    assert.deepEqual(convertBody.convert_settings, CONVERT_PRESET_DEFAULTS.cinema_projector)
  })

  it('parses optional convert_estimate without breaking legacy responses', () => {
    const legacy = parseFrameResponse({
      frame_index: 5,
      original_data_url: VALID_DATA_URL,
      rendered_data_url: null,
      render_ms: 42,
      model_used: null,
    })
    assert.equal(legacy.ok, true)
    assert.equal('convert_estimate' in legacy.value, false)

    const estimate = {
      estimated_bytes: 185_000_000,
      estimated_ratio: 5.4,
      estimated_vmaf: 95.1,
      estimated_xpsnr: 43.8,
      chosen_crf: 27,
      encoder: 'libsvtav1',
    }
    const withEst = parseFrameResponse({
      frame_index: 5,
      original_data_url: VALID_DATA_URL,
      rendered_data_url: VALID_DATA_URL,
      render_ms: 120,
      model_used: 'libsvtav1',
      convert_estimate: estimate,
    })
    assert.equal(withEst.ok, true)
    assert.deepEqual(withEst.value.convert_estimate, estimate)
  })
})

describe('studioProfiles convert profiles and stage mapping', () => {
  it('ships four built-in perceptual converter profiles that pass strict schema validation', () => {
    assert.equal(BUILTIN_CONVERT_PROFILES.length, 4)
    assert.deepEqual(
      BUILTIN_CONVERT_PROFILES.map((p) => p.id),
      ['cinema-projector-av1', 'max-compress-5x', 'universal-tv-mobile-hevc', 'rtx-turbo-gpu'],
    )
    for (const profile of BUILTIN_CONVERT_PROFILES) {
      assert.equal(profile.builtin, true)
      assert.equal(profile.stages.convert, true)
      assert.ok(profile.convertSettings)
      assert.ok(isStudioProfile(profile, false), `${profile.id} passes schema`)
      assert.equal(resolveModeFromToggles(profile.stages), 'convert_only')
    }
  })

  it('maps convert toggles and preserves primary mode when paired with demosaic/upscale', () => {
    assert.equal(resolveModeFromStages({ demosaic: false, upscale: false, subtitles: false, convert: true }), 'convert_only')
    assert.equal(resolveModeFromStages({ demosaic: false, upscale: false, subtitles: true, convert: true }), 'convert_and_subtitle')
    assert.equal(resolveModeFromStages({ demosaic: true, upscale: false, subtitles: false, convert: true }), 'restore_only')
    assert.equal(resolveModeFromStages({ demosaic: false, upscale: true, subtitles: false, convert: true }), 'upscale_only')
    assert.equal(resolveModeFromStages({ demosaic: true, upscale: true, subtitles: true, convert: true }), 'restore_then_upscale_and_subtitle')

    assert.deepEqual(togglesFromMode('convert_only'), { demosaic: false, upscale: false, subtitles: false, convert: true })
    assert.deepEqual(togglesFromMode('convert_and_subtitle'), { demosaic: false, upscale: false, subtitles: true, convert: true })
  })

  it('keeps legacy profiles without convert valid and round-trips convertSettings through draft helpers', () => {
    const legacy = {
      id: 'custom-legacy',
      name: 'Legacy Profile',
      description: 'no convert fields',
      builtin: false,
      createdAt: '2026-01-01T00:00:00.000Z',
      stages: { demosaic: true, upscale: false, subtitles: false },
      restorationModelId: 'kiyo-v4',
      rescueMode: 'auto_guided',
      sensitivity: 'normal',
      quantization: 'auto',
      upscaleFamily: 'fast',
      upscaleModelId: 'fast.span',
      upscalePreset: 'fast',
      scaleFactor: 4.0,
      subtitleDevice: 'auto',
      container: 'auto',
      codec: 'h264',
    }
    assert.equal(isStudioProfile(legacy, true), true)

    const cinema = BUILTIN_CONVERT_PROFILES[0]!
    const applied = applyProfileToDraft(cinema, makeDraft('upscale_only'))
    assert.equal(applied.mode, 'convert_only')
    assert.deepEqual(applied.convertSettings, CONVERT_PRESET_DEFAULTS.cinema_projector)

    const captured = buildProfileFromDraft({
      id: 'custom-convert',
      name: 'My AV1',
      createdAt: '2026-12-30T00:00:00.000Z',
      draft: applied,
    })
    assert.equal(isStudioProfile(captured, true), true)
    assert.deepEqual(captured.convertSettings, CONVERT_PRESET_DEFAULTS.cinema_projector)
  })
})

describe('subtitleWorkflow labels and readiness gates for convert modes', () => {
  it('defines labels and mode predicates for convert_only and convert_and_subtitle', () => {
    assert.equal(MODE_LABELS.convert_only, 'Convert & Compress')
    assert.equal(MODE_LABELS.convert_and_subtitle, 'Convert & Compress + Subtitles')
    assert.equal(isSubtitleMode('convert_only'), false)
    assert.equal(isSubtitleMode('convert_and_subtitle'), true)
    assert.equal(modeNeedsConvert('convert_only'), true)
    assert.equal(modeNeedsConvert('convert_and_subtitle'), true)
    assert.equal(modeNeedsConvert('upscale_only'), false)
    assert.equal(modeNeedsRestoration('convert_only'), false)
    assert.equal(modeNeedsUpscale('convert_only'), false)

    const summary = buildBatchQueueModeSummary('convert_and_subtitle', createDefaultSubtitleWorkflowSettings(), 'mkv')
    assert.equal(summary.modeLabel, 'Convert & Compress + Subtitles')
    assert.equal(summary.includesSubtitles, true)
    assert.equal(summary.includesRestoration, false)
    assert.equal(summary.includesUpscale, false)

    const draft = buildModeRequestDraft({
      mode: 'convert_only',
      upscale: createDefaultUpscaleSettings(),
      subtitleWorkflow: createDefaultSubtitleWorkflowSettings(),
      output: baseOutput(),
      convertSettings: CONVERT_PRESET_DEFAULTS.cinema_projector,
    })
    assert.equal(draft.restoration_settings, null)
    assert.equal(draft.upscale, null)
    assert.equal(draft.subtitle, null)
    assert.deepEqual(draft.convert, CONVERT_PRESET_DEFAULTS.cinema_projector)
  })

  it('gates convert_only on muxer (not AI models) and convert_and_subtitle on muxer + subtitles', () => {
    const health: HealthProbe = { kind: 'valid', coreVersion: '1.3.1', processingWorkersReady: true, subtitleReady: true }
    const emptyModels: ModelsProbe = { kind: 'loaded', models: [] }
    const muxerReadyCaps: CapabilitiesProbe = {
      state: 'loaded',
      value: makeCapabilities({ pipelineAvailable: false, muxerReady: true, muxerBound: true, subtitleReady: true }),
    }
    const muxerBlockedCaps: CapabilitiesProbe = {
      state: 'loaded',
      value: makeCapabilities({ pipelineAvailable: false, muxerReady: false, muxerBound: true, subtitleReady: true }),
    }
    const subBlockedCaps: CapabilitiesProbe = {
      state: 'loaded',
      value: makeCapabilities({ pipelineAvailable: false, muxerReady: true, muxerBound: true, subtitleReady: false }),
    }

    const convertReady = buildApiV2Readiness(health, emptyModels, createDefaultUpscaleSettings(), 'convert_only', undefined, muxerReadyCaps)
    assert.equal(convertReady.ready, true, convertReady.summary)

    const convertBlocked = buildApiV2Readiness(health, emptyModels, createDefaultUpscaleSettings(), 'convert_only', undefined, muxerBlockedCaps)
    assert.equal(convertBlocked.ready, false)

    const convertSubReady = buildApiV2Readiness(health, emptyModels, createDefaultUpscaleSettings(), 'convert_and_subtitle', undefined, muxerReadyCaps)
    assert.equal(convertSubReady.ready, true, convertSubReady.summary)

    const convertSubBlockedNoSub = buildApiV2Readiness(
      { ...health, subtitleReady: false },
      emptyModels,
      createDefaultUpscaleSettings(),
      'convert_and_subtitle',
      undefined,
      subBlockedCaps,
    )
    assert.equal(convertSubBlockedNoSub.ready, false)

    const convertSubBlockedNoMuxer = buildApiV2Readiness(health, emptyModels, createDefaultUpscaleSettings(), 'convert_and_subtitle', undefined, muxerBlockedCaps)
    assert.equal(convertSubBlockedNoMuxer.ready, false)
  })
})
