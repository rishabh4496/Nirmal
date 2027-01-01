import assert from 'node:assert/strict'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, it } from 'node:test'
import { createServer } from 'vite'
import {
  BLUR_BACKENDS,
  DEFAULT_RESTORATION_SETTINGS_V2,
  sampleVideoArtifacts,
  serializeRestorationSettings,
  validateCreateJobRequest,
  type ArtifactSampleReport,
  type RestorationSettingsSubset,
} from '../src/lib/upscaleApiV2.ts'
import {
  SUBTITLE_CHECKPOINTS,
  buildApiV2Readiness,
  type CapabilitiesProbe,
  type HealthProbe,
  type ModelsProbe,
} from '../src/components/upscale/subtitleWorkflow.ts'
import {
  SUPPORTED_SUBTITLE_CHECKPOINTS,
  createDefaultOutputSettings,
  createDefaultSubtitleWorkflowSettings,
  createDefaultUpscaleSettings,
} from '../src/components/upscale/types.ts'

async function withStudioServer<T>(
  fn: (server: Awaited<ReturnType<typeof createServer>>) => Promise<T>,
): Promise<T> {
  const server = await createServer({
    root: new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'),
    logLevel: 'silent',
    appType: 'custom',
    server: { middlewareMode: true, hmr: false, ws: false },
  })
  try {
    return await fn(server)
  } finally {
    await server.close()
  }
}

const PNG_CROP = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO7+8b8AAAAASUVORK5CYII='

const SAMPLE_REPORT: ArtifactSampleReport = {
  source_path: 'F:\\Videos\\demo.mkv',
  duration_sec: 125.4,
  fps: 29.97,
  width: 1920,
  height: 1080,
  sampled_frame_count: 16,
  sampled_indices: [10, 120, 426, 980],
  detected_types: [
    {
      id: 'square_mosaic',
      label: 'Square Mosaic',
      description: 'Blocky pixelation grid censorship.',
      category: 'mosaic',
      target_span_kind: 'mosaic',
      default_selected: true,
      count: 9,
      max_confidence: 0.94,
      avg_confidence: 0.87,
      sample_frames: [
        {
          frame_index: 426,
          timestamp_sec: 14.2,
          confidence: 0.94,
          box: [100, 120, 340, 360],
          crop_data_url: PNG_CROP,
        },
      ],
    },
    {
      id: 'gaussian_blur',
      label: 'Gaussian Blur',
      description: 'Localized smooth defocus smear.',
      category: 'blur',
      target_span_kind: 'localized_blur',
      default_selected: true,
      count: 4,
      max_confidence: 0.81,
      avg_confidence: 0.76,
      sample_frames: [
        {
          frame_index: 980,
          timestamp_sec: 32.7,
          confidence: 0.81,
          box: [200, 220, 440, 460],
          crop_data_url: PNG_CROP,
        },
      ],
    },
  ],
  all_catalog_types: [
    {
      id: 'square_mosaic',
      label: 'Square Mosaic',
      description: 'Blocky pixelation grid censorship.',
      category: 'mosaic',
      target_span_kind: 'mosaic',
      default_selected: true,
    },
    {
      id: 'gaussian_blur',
      label: 'Gaussian Blur',
      description: 'Localized smooth defocus smear.',
      category: 'blur',
      target_span_kind: 'localized_blur',
      default_selected: true,
    },
    {
      id: 'motion_blur',
      label: 'Motion Blur',
      description: 'Directional camera or subject smear.',
      category: 'blur',
      target_span_kind: 'localized_blur',
      default_selected: false,
    },
  ],
  summary_message: 'Detected 2 artifact types across 16 sampled frames.',
}

const VALID_OUTPUT = {
  ...createDefaultOutputSettings(),
  output_root: 'C:\\output',
}

function makeRestoreJob(restoration_settings: RestorationSettingsSubset) {
  return {
    source: { kind: 'file' as const, path: 'C:\\media\\clip.mkv' },
    mode: 'restore_only' as const,
    restoration_settings,
    upscale: null,
    output: VALID_OUTPUT,
  }
}

describe('subtitleWorkflow readiness and 5-checkpoint fixes', () => {
  it('exposes all 5 MIT Faster-Whisper checkpoints matching types.ts', () => {
    assert.deepEqual(SUBTITLE_CHECKPOINTS, SUPPORTED_SUBTITLE_CHECKPOINTS)
    assert.deepEqual(SUBTITLE_CHECKPOINTS, [
      'faster-whisper-tiny',
      'faster-whisper-base',
      'faster-whisper-small',
      'faster-whisper-medium',
      'faster-whisper-large-v3-turbo',
    ])
  })

  it('allows subtitle_only readiness without video processing_workers_ready or pipeline.available', () => {
    const healthWithoutVideoWorkers: HealthProbe = {
      kind: 'valid',
      coreVersion: '1.3.1',
      processingWorkersReady: false,
      subtitleReady: true,
    }
    const emptyModels: ModelsProbe = { kind: 'loaded', models: [] }
    const videoPipelineUnavailable: CapabilitiesProbe = {
      state: 'loaded',
      value: {
        protocol_version: 2,
        host: { platform: 'Windows-11', python: '3.12' },
        gpu_probe: { available: false, reason: 'CPU only' },
        gpus: [],
        media_tools: {
          ffmpeg: { available: true, path: 'ffmpeg.exe', version: '7.1', reason: null },
          ffprobe: { available: true, path: 'ffprobe.exe', version: '7.1', reason: null },
          ffmpeg_features: { hwaccels: [], video_encoders: ['libx264'], nvenc_encoders: [], verified: true },
        },
        subtitle_ready: true,
        pipeline: {
          available: false,
          reason_code: 'gpu_weights_missing',
          reason: 'No video restoration/upscale weights installed.',
          blocking_components: ['restore', 'upscale'],
          components: {
            subtitles: { implemented: true, v2_bound: true, ready: true, reason_code: null, reason: null },
            restore: { implemented: true, v2_bound: true, ready: false, reason_code: 'weights_missing', reason: 'Missing' },
          },
        },
      },
    }

    const subtitleOnlyReadiness = buildApiV2Readiness(
      healthWithoutVideoWorkers,
      emptyModels,
      createDefaultUpscaleSettings(),
      'subtitle_only',
      {
        ...createDefaultSubtitleWorkflowSettings(),
        checkpoint: 'faster-whisper-large-v3-turbo',
      },
      videoPipelineUnavailable,
    )
    assert.equal(subtitleOnlyReadiness.ready, true, subtitleOnlyReadiness.summary)
    assert.equal(subtitleOnlyReadiness.checks.find((c) => c.id === 'processing-workers'), undefined)
    assert.equal(subtitleOnlyReadiness.checks.find((c) => c.id === 'pipeline-readiness'), undefined)
    assert.equal(
      subtitleOnlyReadiness.checks.find((c) => c.id === 'subtitle-engine-readiness')?.status,
      'ready',
    )

    // Video-bearing subtitle modes MUST still stay blocked when workers/pipeline are not ready.
    const upscaleSubReadiness = buildApiV2Readiness(
      healthWithoutVideoWorkers,
      emptyModels,
      createDefaultUpscaleSettings(),
      'upscale_only_and_subtitle',
      createDefaultSubtitleWorkflowSettings(),
      videoPipelineUnavailable,
    )
    assert.equal(upscaleSubReadiness.ready, false)
    assert.equal(upscaleSubReadiness.checks.find((c) => c.id === 'processing-workers')?.status, 'blocked')
    assert.equal(upscaleSubReadiness.checks.find((c) => c.id === 'pipeline-readiness')?.status, 'blocked')
  })
})

describe('selective blur & mosaic restoration API v2 fields and sampler client', () => {
  it('defaults selected_artifact_types to null and blur_backend to auto, omitting null selected_artifact_types on wire', () => {
    assert.equal(DEFAULT_RESTORATION_SETTINGS_V2.selected_artifact_types, null)
    assert.equal(DEFAULT_RESTORATION_SETTINGS_V2.blur_backend, 'auto')

    const serializedDefault = serializeRestorationSettings(DEFAULT_RESTORATION_SETTINGS_V2)
    assert.equal(Object.hasOwn(serializedDefault, 'selected_artifact_types'), false)
    assert.equal(serializedDefault.blur_backend, 'auto')
    assert.deepEqual(validateCreateJobRequest(makeRestoreJob(DEFAULT_RESTORATION_SETTINGS_V2)), [])
  })

  it('preserves selected_artifact_types and blur_backend in serialization and validator, and rejects unknown or invalid keys', () => {
    for (const blur_backend of BLUR_BACKENDS) {
      const settings: RestorationSettingsSubset = {
        ...DEFAULT_RESTORATION_SETTINGS_V2,
        selected_artifact_types: ['square_mosaic', 'gaussian_blur'],
        blur_backend,
      }
      assert.deepEqual(validateCreateJobRequest(makeRestoreJob(settings)), [], blur_backend)
      const serialized = serializeRestorationSettings(settings)
      assert.deepEqual(serialized.selected_artifact_types, ['square_mosaic', 'gaussian_blur'])
      assert.equal(serialized.blur_backend, blur_backend)
    }

    // Empty array is preserved (distinct from null)
    const emptySelected = serializeRestorationSettings({
      ...DEFAULT_RESTORATION_SETTINGS_V2,
      selected_artifact_types: [],
    })
    assert.deepEqual(emptySelected.selected_artifact_types, [])

    // Invalid blur_backend rejected
    const badBlurErrors = validateCreateJobRequest(makeRestoreJob({
      ...DEFAULT_RESTORATION_SETTINGS_V2,
      blur_backend: 'bogus_deblur' as unknown as RestorationSettingsSubset['blur_backend'],
    }))
    assert.ok(badBlurErrors.some((e) => e.details?.field === 'restoration_settings.blur_backend'))

    // Invalid selected_artifact_types rejected
    const badTypesErrors = validateCreateJobRequest(makeRestoreJob({
      ...DEFAULT_RESTORATION_SETTINGS_V2,
      selected_artifact_types: ['square_mosaic', ''] as string[],
    }))
    assert.ok(badTypesErrors.some((e) => e.details?.field === 'restoration_settings.selected_artifact_types'))

    // Unknown key rejected
    const unknownKeyErrors = validateCreateJobRequest(makeRestoreJob({
      ...DEFAULT_RESTORATION_SETTINGS_V2,
      unknown_selective_flag: true,
    } as unknown as RestorationSettingsSubset))
    assert.ok(unknownKeyErrors.some((e) => e.details?.field === 'restoration_settings.unknown_selective_flag'))
  })

  it('posts to /api/v1/preview/sample-artifacts with Bearer auth and parses ArtifactSampleReport', async () => {
    const calls: Array<{ url: string; init: RequestInit }> = []
    const fetchImpl = (async (input: string | URL | Request, init?: RequestInit) => {
      calls.push({ url: String(input), init: init ?? {} })
      return new Response(JSON.stringify(SAMPLE_REPORT), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    }) as unknown as typeof fetch

    const report = await sampleVideoArtifacts(
      { baseUrl: 'http://127.0.0.1:43127', token: 'secret-token-123' },
      'F:\\Videos\\demo.mkv',
      { numSamples: 16, seed: 42, fetchImpl },
    )

    assert.equal(calls.length, 1)
    assert.equal(calls[0]!.url, 'http://127.0.0.1:43127/api/v1/preview/sample-artifacts')
    assert.equal(calls[0]!.init.method, 'POST')
    assert.equal((calls[0]!.init.headers as Record<string, string>).Authorization, 'Bearer secret-token-123')
    assert.deepEqual(JSON.parse(String(calls[0]!.init.body)), {
      path: 'F:\\Videos\\demo.mkv',
      num_samples: 16,
      seed: 42,
    })
    assert.equal(report.sampled_frame_count, 16)
    assert.equal(report.detected_types.length, 2)
    assert.equal(report.all_catalog_types.length, 3)
    assert.equal(report.detected_types[0]!.sample_frames[0]!.crop_data_url, PNG_CROP)
  })
})

describe('ArtifactTypePickerModal and per-option UI controls SSR', () => {
  it('renders detected cards with thumbnails, timestamps, confidence, catalog drawer, and selection helpers', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/ArtifactTypePickerModal.tsx')
      assert.equal(mod.formatArtifactTimestamp(14.2), '00:14.2')
      assert.equal(mod.formatDurationMmSs(125.4), '02:05')

      const toggledOff = mod.toggleArtifactTypeId(SAMPLE_REPORT, null, 'gaussian_blur', false)
      assert.deepEqual(toggledOff, ['square_mosaic'])
      const toggledOn = mod.toggleArtifactTypeId(SAMPLE_REPORT, toggledOff, 'motion_blur', true)
      assert.deepEqual(toggledOn, ['square_mosaic', 'motion_blur'])

      const html = renderToStaticMarkup(createElement(mod.ArtifactTypePickerModal, {
        variant: 'modal',
        open: true,
        report: SAMPLE_REPORT,
        loading: false,
        error: null,
        selectedTypes: ['square_mosaic'],
        onChangeSelectedTypes: () => {},
        onSampleFrames: () => {},
        onApply: () => {},
        onClose: () => {},
      }))
      assert.match(html, /Sample Random Frames/)
      assert.match(html, /Sampled 16 random frames across 02:05/)
      assert.match(html, /Select All Detected/)
      assert.match(html, /Select All Types/)
      assert.match(html, /Clear/)
      assert.match(html, /Unselected blur\/mosaic types are skipped during restoration/)
      assert.match(html, /Square Mosaic/)
      assert.match(html, /Gaussian Blur/)
      assert.match(html, /00:14\.2/)
      assert.match(html, /94%/)
      assert.match(html, /Other Supported Blur &amp; Mosaic Types \(Not Seen in Sample\)/)
      assert.match(html, /Motion Blur/)
      assert.match(html, /Apply Selection/)
      assert.doesNotMatch(html, /role="switch"/)
    })
  })

  it('exposes precision in PresetModePanel and per-option controls in ProStudioWorkspace', async () => {
    await withStudioServer(async (server) => {
      const presetMod = await server.ssrLoadModule('/src/components/upscale/PresetModePanel.tsx')
      const planMod = await server.ssrLoadModule('/src/components/upscale/ExecutionPlanPanel.tsx')
      const workspaceMod = await server.ssrLoadModule('/src/components/ProStudioWorkspace.tsx')

      const presetHtml = renderToStaticMarkup(createElement(presetMod.PresetModePanel, {
        mode: 'upscale_only',
        settings: { ...createDefaultUpscaleSettings(), precision: 'fp16' },
        models: null,
        onModeChange: () => {},
        onSettingsChange: () => {},
      }))
      assert.match(presetHtml, /id="nirmal-upscale-precision"/)
      assert.match(presetHtml, /value="fp16"[^>]*selected=""/)
      assert.match(presetHtml, /value="convert_only"/)
      assert.match(presetHtml, /value="convert_and_subtitle"/)

      const planHtml = renderToStaticMarkup(createElement(planMod.ExecutionPlanPanel, {
        mode: 'subtitle_only',
        upscale: createDefaultUpscaleSettings(),
        subtitle: {
          ...createDefaultSubtitleWorkflowSettings(),
          checkpoint: 'faster-whisper-large-v3-turbo',
          source_language: 'ja',
          task: 'translate',
          vad_filter: true,
          sidecar_srt: true,
        },
        output: createDefaultOutputSettings(),
        sourceCount: 1,
        recursive: false,
        capabilities: { state: 'pending' },
      }))
      assert.match(planHtml, /faster-whisper-large-v3-turbo/)
      assert.doesNotMatch(planHtml, /not sent or probed/i)

      const noop = () => undefined
      const wsHtml = renderToStaticMarkup(createElement(workspaceMod.ProStudioWorkspace, {
        sources: [{ id: 'src-1', kind: 'file', path: 'F:\\Videos\\demo.mkv' }],
        mode: 'restore_then_upscale_and_subtitle',
        upscaleSettings: createDefaultUpscaleSettings(),
        restorationSettings: DEFAULT_RESTORATION_SETTINGS_V2,
        subtitleWorkflow: createDefaultSubtitleWorkflowSettings(),
        outputSettings: createDefaultOutputSettings(),
        connection: { connected: false, port: null, sessionToken: null, statusMessage: 'offline' },
        canSubmit: true,
        submitBlocker: null,
        onBrowseFiles: noop,
        onBrowseFolder: noop,
        onAddPaths: noop,
        onRemoveSource: noop,
        onClearSources: noop,
        onApplyProfile: noop,
        onModeChange: noop,
        onUpscaleSettingsChange: noop,
        onRestorationSettingsChange: noop,
        onSubtitleWorkflowChange: noop,
        onOutputSettingsChange: noop,
        onBrowseOutputRoot: noop,
        onStartSingle: noop,
        onSubmitBatch: noop,
      }))
      assert.match(wsHtml, /aria-label="Blur restoration backend"/)
      assert.match(wsHtml, /aria-label="Prior-demosaic sensitivity"/)
      assert.match(wsHtml, /aria-label="Upscale precision"/)
      assert.match(wsHtml, /aria-label="Subtitle task"/)
      assert.match(wsHtml, /aria-label="Subtitle source language"/)
      assert.match(wsHtml, /Detected Blurs &amp; Mosaics/)
    })
  })
})
