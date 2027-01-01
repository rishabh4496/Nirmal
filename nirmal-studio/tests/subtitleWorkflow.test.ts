import assert from 'node:assert/strict'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, it } from 'node:test'
import { createServer } from 'vite'
import {
  NIR013_PINNED_CHECKPOINT,
  NIR014_CONTRACT_SUBTITLE_MODES,
  SUBTITLE_CHECKPOINTS,
  SUBTITLE_MODES,
  SUBTITLE_WORKFLOW_POLICIES,
  UNSUPPORTED_RESTORE_UPSCALE_MODES,
  buildApiV2Readiness,
  buildBatchQueueModeSummary,
  buildModeRequestDraft,
  describeSubtitleContainerBehavior,
  describeWorkflowTemplate,
  isNir014ContractSubtitleMode,
  isSubtitleMode,
  isUnsupportedRestoreUpscaleMode,
  isValidSubtitleCheckpoint,
  modeNeedsRestoration,
  modeNeedsUpscale,
  subtitleReadinessChecks,
  toSubtitleWireSettings,
  type HealthProbe,
  type ModelsProbe,
} from '../src/components/upscale/subtitleWorkflow.ts'
import {
  createDefaultOutputSettings,
  createDefaultSubtitleWorkflowSettings,
  createDefaultUpscaleSettings,
  type SubtitleWorkflowSettings,
  type UpscaleMode,
} from '../src/components/upscale/types.ts'
import type { ModelDescriptorV2 } from '../src/lib/upscaleApiV2.ts'
import { DEFAULT_RESTORATION_SETTINGS_V2 } from '../src/lib/upscaleApiV2.ts'

const SELECTABLE_MODEL: ModelDescriptorV2 = {
  model_id: 'realesrgan-x2',
  display_name: 'Real-ESRGAN x2',
  family: 'temporal',
  supported_scales: [2.0],
  temporal_stability_modes: ['native'],
  detail_levels: ['balanced'],
  tile_support: true,
  precision_options: ['fp16'],
  temporal_context: 1,
  generative: false,
  source_repository: null,
  pinned_revision: null,
  artifact_filename: null,
  expected_bytes: null,
  sha256: null,
  code_license: null,
  checkpoint_license: null,
  notes: '',
  verification_state: 'verified',
  selectable: true,
}

const VALID_WORKERS_READY: HealthProbe = {
  kind: 'valid',
  coreVersion: '0.1.0',
  processingWorkersReady: true,
}

const VALID_WORKERS_NOT_READY: HealthProbe = {
  kind: 'valid',
  coreVersion: '0.1.0',
  processingWorkersReady: false,
}

const LOADED_SELECTABLE_MODELS: ModelsProbe = {
  kind: 'loaded',
  models: [SELECTABLE_MODEL],
}

const LOADED_EMPTY_MODELS: ModelsProbe = {
  kind: 'loaded',
  models: [],
}

const PIPELINE_READY_CAPABILITIES = {
  state: 'loaded' as const,
  value: {
    protocol_version: 2 as const,
    host: { platform: 'Windows-11', python: '3.12' },
    gpu_probe: { available: false, reason: null },
    gpus: [],
    media_tools: {
      ffmpeg: { available: true, path: 'C:\\ffmpeg.exe', version: '7.1', reason: null },
      ffprobe: { available: true, path: 'C:\\ffprobe.exe', version: '7.1', reason: null },
      ffmpeg_features: { hwaccels: [], video_encoders: ['libx264'], nvenc_encoders: [], verified: true },
    },
    subtitle_ready: true,
    pipeline: {
      available: true,
      reason_code: null,
      reason: null,
      components: {
        restore: { implemented: true, v2_bound: true, ready: true, reason_code: null, reason: null },
        subtitles: { implemented: true, v2_bound: true, ready: true, reason_code: null, reason: null },
      },
      blocking_components: [],
      modes: {
        restore_only: { available: true, blocking_components: [], restoration_models_ready: ['kiyo-ltx-v1.2', 'kiyo-v4'] },
        restore_then_upscale: { available: true, blocking_components: [], restoration_models_ready: ['kiyo-ltx-v1.2', 'kiyo-v4'] },
        restore_only_and_subtitle: { available: true, blocking_components: [], restoration_models_ready: ['kiyo-ltx-v1.2', 'kiyo-v4'] },
        restore_then_upscale_and_subtitle: { available: true, blocking_components: [], restoration_models_ready: ['kiyo-ltx-v1.2', 'kiyo-v4'] },
      },
    },
  },
}

describe('NIR-015 subtitle workflow contract', () => {
  it('supports all seven API v2 modes with all four subtitle combinations in the contract', () => {
    assert.deepEqual(SUBTITLE_MODES, [
      'subtitle_only',
      'restore_only_and_subtitle',
      'upscale_only_and_subtitle',
      'restore_then_upscale_and_subtitle',
    ])
    assert.deepEqual(NIR014_CONTRACT_SUBTITLE_MODES, [
      'subtitle_only',
      'restore_only_and_subtitle',
      'upscale_only_and_subtitle',
      'restore_then_upscale_and_subtitle',
    ])
    assert.equal(NIR013_PINNED_CHECKPOINT, 'faster-whisper-small')
    assert.deepEqual(SUBTITLE_CHECKPOINTS, [
      'faster-whisper-tiny',
      'faster-whisper-base',
      'faster-whisper-small',
      'faster-whisper-medium',
      'faster-whisper-large-v3-turbo',
    ])
    for (const checkpoint of SUBTITLE_CHECKPOINTS) {
      assert.equal(isValidSubtitleCheckpoint(checkpoint), true)
    }
    for (const legacy of ['auto', 'large-v3', 'medium', 'tiny', '', null, undefined]) {
      assert.equal(isValidSubtitleCheckpoint(legacy), false)
    }

    for (const mode of SUBTITLE_MODES) {
      assert.equal(isSubtitleMode(mode), true)
    }
    assert.equal(isSubtitleMode('restore_only'), false)
    assert.equal(isSubtitleMode('upscale_only'), false)
    assert.equal(isSubtitleMode('restore_then_upscale'), false)

    assert.equal(isNir014ContractSubtitleMode('subtitle_only'), true)
    assert.equal(isNir014ContractSubtitleMode('restore_then_upscale_and_subtitle'), true)
    assert.equal(isNir014ContractSubtitleMode('restore_only_and_subtitle'), true)
    assert.equal(isNir014ContractSubtitleMode('upscale_only_and_subtitle'), true)
    assert.deepEqual(UNSUPPORTED_RESTORE_UPSCALE_MODES, [])
    assert.equal(isUnsupportedRestoreUpscaleMode('restore_then_upscale'), false)
    assert.equal(isUnsupportedRestoreUpscaleMode('restore_then_upscale_and_subtitle'), false)

    assert.equal(modeNeedsRestoration('subtitle_only'), false)
    assert.equal(modeNeedsRestoration('upscale_only_and_subtitle'), false)
    assert.equal(modeNeedsRestoration('restore_only_and_subtitle'), true)
    assert.equal(modeNeedsRestoration('restore_then_upscale_and_subtitle'), true)

    assert.equal(modeNeedsUpscale('subtitle_only'), false)
    assert.equal(modeNeedsUpscale('restore_only_and_subtitle'), false)
    assert.equal(modeNeedsUpscale('upscale_only_and_subtitle'), true)
    assert.equal(modeNeedsUpscale('restore_then_upscale_and_subtitle'), true)
  })

  it('builds mode payloads without leaking non-contract keys into request.subtitle', () => {
    const upscale = createDefaultUpscaleSettings()
    const subtitleWorkflow = createDefaultSubtitleWorkflowSettings()
    const output = { ...createDefaultOutputSettings(), output_root: 'C:\\out', container: 'mkv' as const }

    const wireSubtitle = toSubtitleWireSettings(subtitleWorkflow)
    assert.deepEqual(Object.keys(wireSubtitle).sort(), ['checkpoint', 'device'])
    assert.deepEqual(wireSubtitle, { checkpoint: 'faster-whisper-small', device: 'auto' })

    const cases: Array<{
      mode: UpscaleMode
      expectUpscale: boolean
      expectSubtitle: boolean
      expectRestoration: boolean
    }> = [
      { mode: 'subtitle_only', expectUpscale: false, expectSubtitle: true, expectRestoration: false },
      { mode: 'restore_only_and_subtitle', expectUpscale: false, expectSubtitle: true, expectRestoration: true },
      { mode: 'upscale_only_and_subtitle', expectUpscale: true, expectSubtitle: true, expectRestoration: false },
      { mode: 'restore_then_upscale_and_subtitle', expectUpscale: true, expectSubtitle: true, expectRestoration: true },
      { mode: 'upscale_only', expectUpscale: true, expectSubtitle: false, expectRestoration: false },
      { mode: 'restore_only', expectUpscale: false, expectSubtitle: false, expectRestoration: true },
      { mode: 'restore_then_upscale', expectUpscale: true, expectSubtitle: false, expectRestoration: true },
    ]

    for (const testCase of cases) {
      const draft = buildModeRequestDraft({
        mode: testCase.mode,
        upscale,
        subtitleWorkflow,
        output,
      })
      assert.equal(draft.mode, testCase.mode)
      assert.equal(draft.profile_id, null)
      assert.equal(draft.restoration_settings !== null, testCase.expectRestoration)
      if (testCase.expectRestoration) assert.deepEqual(draft.restoration_settings, DEFAULT_RESTORATION_SETTINGS_V2)
      assert.equal(draft.upscale !== null, testCase.expectUpscale)
      assert.equal(draft.subtitle !== null, testCase.expectSubtitle)
      if (testCase.expectSubtitle) {
        assert.deepEqual(Object.keys(draft.subtitle!).sort(), ['checkpoint', 'device'])
        assert.deepEqual(draft.subtitle, { checkpoint: 'faster-whisper-small', device: 'auto' })
        assert.equal(draft.queueSettings.sourceLanguage, 'auto')
        assert.equal(draft.queueSettings.outputLanguage, 'en')
        assert.equal(draft.queueSettings.skipIfSubtitlesExist, true)
      } else {
        assert.equal(draft.queueSettings.sourceLanguage, null)
        assert.equal(draft.queueSettings.outputLanguage, null)
        assert.equal(draft.queueSettings.skipIfSubtitlesExist, null)
      }
      assert.equal(draft.queueSettings.outputContainer, 'mkv')
      assert.equal(draft.queueSettings.containerBehavior, describeSubtitleContainerBehavior('mkv'))
    }
  })

  it('carries output container behavior and skip-if-subtitles-exist in batch queue settings', () => {
    const subtitleWorkflow = {
      ...createDefaultSubtitleWorkflowSettings(),
      skip_if_subtitles_exist: false,
      checkpoint: 'faster-whisper-small' as const,
      device: 'cuda' as const,
    }
    const autoSummary = buildBatchQueueModeSummary('upscale_only_and_subtitle', subtitleWorkflow, 'auto')
    assert.equal(autoSummary.mode, 'upscale_only_and_subtitle')
    assert.equal(autoSummary.includesSubtitles, true)
    assert.equal(autoSummary.includesUpscale, true)
    assert.equal(autoSummary.includesRestoration, false)
    assert.equal(autoSummary.sourceLanguage, 'auto')
    assert.equal(autoSummary.outputLanguage, 'en')
    assert.equal(autoSummary.skipIfSubtitlesExist, false)
    assert.equal(autoSummary.outputContainer, 'auto')
    assert.match(autoSummary.containerBehavior, /prefers MP4.*mov_text.*falls back to MKV.*subrip, ass, webvtt/i)
    assert.match(autoSummary.containerBehavior, /fails closed/i)

    assert.match(describeSubtitleContainerBehavior('mp4'), /MP4: mov_text only/i)
    assert.match(describeSubtitleContainerBehavior('mp4'), /fail closed/i)
    assert.match(describeSubtitleContainerBehavior('mkv'), /MKV: subrip, ass, and webvtt only/i)
    assert.match(describeSubtitleContainerBehavior('mkv'), /fail closed/i)
  })

  it('omits stale upscale summaries for template modes without upscale', () => {
    const upscale = {
      ...createDefaultUpscaleSettings(),
      quality_preset: 'detail' as const,
      scale: { kind: 'factor' as const, value: 4.0 as const },
    }
    const subtitle = {
      ...createDefaultSubtitleWorkflowSettings(),
      checkpoint: 'faster-whisper-small' as const,
      device: 'cuda' as const,
    }
    const output = {
      ...createDefaultOutputSettings(),
      container: 'mp4' as const,
      codec: 'hevc' as const,
    }

    const subtitleOnly = describeWorkflowTemplate({ mode: 'subtitle_only', upscale, subtitle, output })
    assert.doesNotMatch(subtitleOnly, /detail|4×|HEVC/)
    assert.match(subtitleOnly, /subtitle only.*faster-whisper-small.*cuda.*MP4/)

    const restoreOnly = describeWorkflowTemplate({ mode: 'restore_only', upscale, subtitle, output })
    assert.doesNotMatch(restoreOnly, /detail|4×/)
    assert.match(restoreOnly, /restore only.*MP4 \/ HEVC/)

    const restoreSub = describeWorkflowTemplate({ mode: 'restore_only_and_subtitle', upscale, subtitle, output })
    assert.doesNotMatch(restoreSub, /detail|4×/)
    assert.match(restoreSub, /restore only and subtitle.*subtitles auto→en.*faster-whisper-small.*cuda.*MP4 \/ HEVC/)

    const upscaleSub = describeWorkflowTemplate({ mode: 'upscale_only_and_subtitle', upscale, subtitle, output })
    assert.match(upscaleSub, /upscale only and subtitle.*detail.*4×.*subtitles auto→en.*MP4 \/ HEVC/)

    const full = describeWorkflowTemplate({ mode: 'restore_then_upscale_and_subtitle', upscale, subtitle, output })
    assert.match(full, /restore then upscale and subtitle.*detail.*4×.*subtitles auto→en.*MP4 \/ HEVC/)
  })

  it('keeps subtitle policy labels truthful without claiming detection or probing passed', () => {
    assert.match(SUBTITLE_WORKFLOW_POLICIES.sourceLanguage.status, /requested/i)
    assert.match(SUBTITLE_WORKFLOW_POLICIES.sourceLanguage.detail, /Not detected yet/i)
    assert.match(SUBTITLE_WORKFLOW_POLICIES.outputLanguage.status, /English/)
    assert.match(SUBTITLE_WORKFLOW_POLICIES.existingSubtitles.skipDetail, /not probed yet/i)
    assert.match(SUBTITLE_WORKFLOW_POLICIES.existingSubtitles.noSkipDetail, /no override flag/i)
  })
})

describe('NIR-015 fail-closed readiness gates', () => {
  const allModes: readonly UpscaleMode[] = [
    'upscale_only',
    'restore_only',
    'restore_then_upscale',
    'subtitle_only',
    'restore_only_and_subtitle',
    'upscale_only_and_subtitle',
    'restore_then_upscale_and_subtitle',
  ]
  const selectedSettings = { ...createDefaultUpscaleSettings(), family: 'temporal' as const, model_id: 'realesrgan-x2' }

  it('unlocks all seven modes when live health, pipeline, model, and subtitle probes report ready', () => {
    for (const mode of allModes) {
      const readiness = buildApiV2Readiness(
        { ...VALID_WORKERS_READY, subtitleReady: true },
        LOADED_SELECTABLE_MODELS,
        selectedSettings,
        mode,
        createDefaultSubtitleWorkflowSettings(),
        PIPELINE_READY_CAPABILITIES,
      )
      assert.equal(readiness.ready, true, mode + ': ' + readiness.summary)
      assert.ok(readiness.checks.every((check) => check.status === 'ready'), mode + ' should have only ready checks')
      assert.equal(readiness.checks.find((check) => check.id === 'mode-availability'), undefined)
      if (modeNeedsUpscale(mode)) assert.equal(readiness.checks.find((check) => check.id === 'model-selection')?.status, 'ready')
      if (isSubtitleMode(mode)) assert.equal(readiness.checks.find((check) => check.id === 'subtitle-engine-readiness')?.status, 'ready')
    }

    const readinessFromCapabilitiesSubtitleSignal = buildApiV2Readiness(
      VALID_WORKERS_READY,
      LOADED_SELECTABLE_MODELS,
      selectedSettings,
      'subtitle_only',
      createDefaultSubtitleWorkflowSettings(),
      PIPELINE_READY_CAPABILITIES,
    )
    assert.equal(readinessFromCapabilitiesSubtitleSignal.ready, true)
  })

  it('fails closed when disconnected, and requires processing workers only for video-bearing modes', () => {
    for (const mode of allModes) {
      const disconnected = buildApiV2Readiness(
        { kind: 'unavailable', message: 'offline' },
        LOADED_SELECTABLE_MODELS,
        selectedSettings,
        mode,
        createDefaultSubtitleWorkflowSettings(),
        { state: 'failed', message: 'API v2 disconnected' },
      )
      assert.equal(disconnected.ready, false, mode + ' must stay blocked while disconnected')
      assert.equal(disconnected.checks.find((check) => check.id === 'api-v2-route')?.status, 'blocked')
      if (mode !== 'subtitle_only') {
        assert.equal(disconnected.checks.find((check) => check.id === 'processing-workers')?.status, 'blocked')
        assert.equal(disconnected.checks.find((check) => check.id === 'pipeline-readiness')?.status, 'blocked')
      }

      const workersNotReady = buildApiV2Readiness(
        VALID_WORKERS_NOT_READY,
        LOADED_SELECTABLE_MODELS,
        selectedSettings,
        mode,
        createDefaultSubtitleWorkflowSettings(),
        PIPELINE_READY_CAPABILITIES,
      )
      if (mode === 'subtitle_only') {
        assert.equal(workersNotReady.ready, true, 'subtitle_only does not require video processing workers')
      } else {
        assert.equal(workersNotReady.ready, false, mode + ' must stay blocked without processing workers')
        assert.equal(workersNotReady.checks.find((check) => check.id === 'processing-workers')?.status, 'blocked')
      }
    }
  })

  it('fails closed when pipeline is unavailable for video modes while allowing subtitle_only when subtitle_ready is true', () => {
    const pipelineBlocked = {
      ...PIPELINE_READY_CAPABILITIES,
      value: {
        ...PIPELINE_READY_CAPABILITIES.value,
        pipeline: {
          available: false,
          reason_code: 'v2_executor_unbound',
          reason: 'No V2Executor bound.',
          components: {},
          blocking_components: ['executor'],
        },
      },
    }
    for (const mode of allModes) {
      const result = buildApiV2Readiness(
        VALID_WORKERS_READY,
        LOADED_SELECTABLE_MODELS,
        selectedSettings,
        mode,
        createDefaultSubtitleWorkflowSettings(),
        pipelineBlocked,
      )
      if (mode === 'subtitle_only') {
        assert.equal(result.ready, true, 'subtitle_only must not require video pipeline.available')
      } else {
        assert.equal(result.ready, false, mode + ' must stay blocked when pipeline.available is false')
        assert.equal(result.checks.find((check) => check.id === 'pipeline-readiness')?.status, 'blocked')
        assert.match(result.checks.find((check) => check.id === 'pipeline-readiness')?.detail ?? '', /v2_executor_unbound/)
      }
    }

    const waiting = buildApiV2Readiness(VALID_WORKERS_READY, LOADED_SELECTABLE_MODELS, selectedSettings, 'restore_then_upscale')
    assert.equal(waiting.ready, false)
    assert.equal(waiting.checks.find((check) => check.id === 'pipeline-readiness')?.status, 'pending')
  })

  it('requires a selectable model for every mode that upscales', () => {
    for (const mode of allModes.filter(modeNeedsUpscale)) {
      const readiness = buildApiV2Readiness(
        VALID_WORKERS_READY,
        LOADED_EMPTY_MODELS,
        selectedSettings,
        mode,
        createDefaultSubtitleWorkflowSettings(),
        PIPELINE_READY_CAPABILITIES,
      )
      assert.equal(readiness.ready, false, mode + ' must stay blocked without a selectable model')
      assert.equal(readiness.checks.find((check) => check.id === 'model-selection')?.status, 'blocked')
    }
  })

  it('requires explicit subtitle readiness and a supported checkpoint for all subtitle modes', () => {
    const subtitleModes = allModes.filter(isSubtitleMode)
    for (const mode of subtitleModes) {
      const notSubtitleReady = buildApiV2Readiness(
        { ...VALID_WORKERS_READY, subtitleReady: false },
        LOADED_SELECTABLE_MODELS,
        selectedSettings,
        mode,
        createDefaultSubtitleWorkflowSettings(),
        PIPELINE_READY_CAPABILITIES,
      )
      assert.equal(notSubtitleReady.ready, false, mode + ' must require subtitle readiness')
      assert.equal(notSubtitleReady.checks.find((check) => check.id === 'subtitle-engine-readiness')?.status, 'blocked')

      for (const legacy of ['auto', 'large-v3', 'medium', 'tiny'] as const) {
        const invalidCheckpoint = buildApiV2Readiness(
          { ...VALID_WORKERS_READY, subtitleReady: true },
          LOADED_SELECTABLE_MODELS,
          selectedSettings,
          mode,
          { ...createDefaultSubtitleWorkflowSettings(), checkpoint: legacy } as unknown as SubtitleWorkflowSettings,
          PIPELINE_READY_CAPABILITIES,
        )
        assert.equal(invalidCheckpoint.ready, false)
        const engineCheck = invalidCheckpoint.checks.find((check) => check.id === 'subtitle-engine-readiness')
        assert.equal(engineCheck?.status, 'blocked')
        assert.match(engineCheck?.detail ?? '', /unknown_checkpoint/i)
        assert.ok((engineCheck?.detail ?? '').includes(legacy))
      }
    }
  })

  it('blocks subtitle submission when skip_if_subtitles_exist is disabled', () => {
    const readiness = buildApiV2Readiness(
      { ...VALID_WORKERS_READY, subtitleReady: true },
      LOADED_SELECTABLE_MODELS,
      selectedSettings,
      'subtitle_only',
      { ...createDefaultSubtitleWorkflowSettings(), skip_if_subtitles_exist: false },
      PIPELINE_READY_CAPABILITIES,
    )
    assert.equal(readiness.ready, false)
    assert.equal(readiness.checks.find((check) => check.id === 'subtitle-skip-policy')?.status, 'blocked')
  })

  it('keeps valid worker and model readiness insufficient when the v2 pipeline is unavailable', () => {
    const readiness = buildApiV2Readiness(
      VALID_WORKERS_READY,
      LOADED_SELECTABLE_MODELS,
      selectedSettings,
      'upscale_only',
      createDefaultSubtitleWorkflowSettings(),
      {
        state: 'loaded',
        value: {
          ...PIPELINE_READY_CAPABILITIES.value,
          pipeline: {
            available: false,
            reason_code: 'v2_executor_unbound',
            reason: 'No V2Executor bound.',
            components: {
              executor: { implemented: false, v2_bound: false, ready: false, reason_code: 'v2_executor_unbound', reason: 'Unbound.' },
            },
            blocking_components: ['executor'],
          },
        },
      },
    )
    assert.equal(readiness.ready, false)
    const pipeCheck = readiness.checks.find((check) => check.id === 'pipeline-readiness')
    assert.equal(pipeCheck?.status, 'blocked')
    assert.match(pipeCheck?.detail ?? '', /v2_executor_unbound/)
    assert.match(pipeCheck?.detail ?? '', /Blocking components: executor/)
  })

  it('keeps existing-subtitle policy fail-closed while health is pending or unavailable', () => {
    const pending = subtitleReadinessChecks('subtitle_only', { kind: 'pending' }, createDefaultSubtitleWorkflowSettings(), { state: 'pending' })
    const unavailable = subtitleReadinessChecks(
      'subtitle_only',
      { kind: 'unavailable', message: 'offline' },
      createDefaultSubtitleWorkflowSettings(),
      { state: 'failed', message: 'offline' },
    )
    assert.equal(pending.find((check) => check.id === 'subtitle-skip-policy')?.status, 'pending')
    assert.equal(unavailable.find((check) => check.id === 'subtitle-skip-policy')?.status, 'blocked')
    assert.match(unavailable.find((check) => check.id === 'subtitle-skip-policy')?.detail ?? '', /cannot be verified/i)
  })
})

function findElement(
  node: unknown,
  predicate: (el: { type: unknown; props: Record<string, unknown> }) => boolean,
): { type: unknown; props: Record<string, unknown> } | null {
  if (!node || typeof node !== 'object') return null
  if (Array.isArray(node)) {
    for (const child of node) {
      const found = findElement(child, predicate)
      if (found) return found
    }
    return null
  }
  const el = node as { type?: unknown; props?: Record<string, unknown> }
  if (el.props && predicate({ type: el.type, props: el.props })) {
    return { type: el.type, props: el.props }
  }
  if (el.props && 'children' in el.props) {
    return findElement(el.props.children, predicate)
  }
  return null
}

function makeRawTemplate(overrides: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    id: 'tpl-1',
    name: 'Test template',
    saved_at: '2026-12-29T12:00:00.000Z',
    mode: 'subtitle_only',
    upscale: createDefaultUpscaleSettings(),
    subtitle: createDefaultSubtitleWorkflowSettings(),
    output: createDefaultOutputSettings(),
    ...overrides,
  }
}

describe('SubtitleWorkflowPanel checkpoint selector UI', () => {
  it('links aria-describedby, displays unsupported legacy checkpoints, and resets safely', async () => {
    const server = await createServer({
      root: new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'),
      logLevel: 'silent',
      appType: 'custom',
      server: { middlewareMode: true, hmr: false, ws: false },
    })
    try {
      const mod = await server.ssrLoadModule('/src/components/upscale/SubtitleWorkflowPanel.tsx')
      const SubtitleWorkflowPanel = mod.SubtitleWorkflowPanel
      const defaultSettings = createDefaultSubtitleWorkflowSettings()
      const readiness = buildApiV2Readiness(
        VALID_WORKERS_READY,
        LOADED_SELECTABLE_MODELS,
        { ...createDefaultUpscaleSettings(), model_id: 'realesrgan-x2' },
        'subtitle_only',
        defaultSettings,
      )

      const html = renderToStaticMarkup(createElement(SubtitleWorkflowPanel, {
        mode: 'subtitle_only',
        settings: defaultSettings,
        outputContainer: 'auto',
        readinessChecks: readiness.checks,
        onSettingsChange: () => {},
        onOutputContainerChange: () => {},
      }))
      const selectMatch = html.match(/<select[^>]*id="nirmal-subtitle-checkpoint"[^>]*>([\s\S]*?)<\/select>/)
      assert.ok(selectMatch, 'expected checkpoint select element')
      const optionValues = [...selectMatch[1]!.matchAll(/<option[^>]*value="([^"]*)"/g)].map((m) => m[1])
      assert.deepEqual(optionValues, [
        'faster-whisper-tiny',
        'faster-whisper-base',
        'faster-whisper-small',
        'faster-whisper-medium',
        'faster-whisper-large-v3-turbo',
      ])
      assert.doesNotMatch(selectMatch[1]!, /value="(?:auto|large-v3|medium|tiny)"/)
      assert.match(selectMatch[0]!, /aria-invalid="false"/)
      assert.match(selectMatch[0]!, /aria-describedby="nirmal-subtitle-checkpoint-hint"/)
      assert.match(html, /id="nirmal-subtitle-checkpoint-hint"/)
      assert.doesNotMatch(html, /id="nirmal-subtitle-checkpoint-error"/)
      assert.doesNotMatch(html, /Reset to faster-whisper-small/)
      assert.match(html, /unknown_checkpoint/)

      const legacySettings = {
        ...defaultSettings,
        device: 'cpu' as const,
        skip_if_subtitles_exist: false,
        checkpoint: 'large-v3',
      } as unknown as SubtitleWorkflowSettings
      const legacyHtml = renderToStaticMarkup(createElement(SubtitleWorkflowPanel, {
        mode: 'subtitle_only',
        settings: legacySettings,
        outputContainer: 'auto',
        readinessChecks: readiness.checks,
        onSettingsChange: () => {},
        onOutputContainerChange: () => {},
      }))
      const legacySelectMatch = legacyHtml.match(/<select[^>]*id="nirmal-subtitle-checkpoint"[^>]*>([\s\S]*?)<\/select>/)
      assert.ok(legacySelectMatch, 'expected legacy checkpoint select element')
      assert.match(legacySelectMatch[0]!, /aria-invalid="true"/)
      assert.match(legacySelectMatch[0]!, /aria-describedby="nirmal-subtitle-checkpoint-error nirmal-subtitle-checkpoint-hint"/)
      assert.match(legacySelectMatch[1]!, /<option[^>]*disabled=""[^>]*value="large-v3"[^>]*>large-v3 \(unsupported legacy value\)|<option[^>]*value="large-v3"[^>]*disabled=""[^>]*>large-v3 \(unsupported legacy value\)/)
      assert.match(legacySelectMatch[1]!, /<option[^>]*value="faster-whisper-small"[^>]*>Small \(~485 MB\)/)
      assert.match(legacyHtml, /id="nirmal-subtitle-checkpoint-error"[^>]*role="alert"[^>]*>[\s\S]*Unsupported checkpoint \(large-v3\)[\s\S]*unknown_checkpoint/)
      assert.match(legacyHtml, /<button[^>]*type="button"[^>]*>Reset to faster-whisper-small<\/button>/)

      const capturedUpdates: SubtitleWorkflowSettings[] = []
      const legacyTree = SubtitleWorkflowPanel({
        mode: 'subtitle_only',
        settings: legacySettings,
        outputContainer: 'auto',
        readinessChecks: readiness.checks,
        onSettingsChange: (next: SubtitleWorkflowSettings) => capturedUpdates.push(next),
        onOutputContainerChange: () => {},
      })
      const resetButton = findElement(
        legacyTree,
        (el) => el.type === 'button' && el.props.type === 'button',
      )
      assert.ok(resetButton && typeof resetButton.props.onClick === 'function', 'expected reset button onClick')
      ;(resetButton.props.onClick as () => void)()
      assert.deepEqual(capturedUpdates, [{
        ...legacySettings,
        checkpoint: 'faster-whisper-small',
      }])

      const checkpointSelect = findElement(
        legacyTree,
        (el) => el.type === 'select' && el.props.id === 'nirmal-subtitle-checkpoint',
      )
      assert.ok(checkpointSelect && typeof checkpointSelect.props.onChange === 'function', 'expected checkpoint select onChange')
      ;(checkpointSelect.props.onChange as (event: { currentTarget: { value: string } }) => void)({
        currentTarget: { value: 'auto' },
      })
      assert.equal(capturedUpdates.length, 1)
      ;(checkpointSelect.props.onChange as (event: { currentTarget: { value: string } }) => void)({
        currentTarget: { value: 'faster-whisper-small' },
      })
      assert.deepEqual(capturedUpdates[1], {
        ...legacySettings,
        checkpoint: 'faster-whisper-small',
      })

      const emptyLegacyHtml = renderToStaticMarkup(createElement(SubtitleWorkflowPanel, {
        mode: 'subtitle_only',
        settings: { ...defaultSettings, checkpoint: '' } as unknown as SubtitleWorkflowSettings,
        outputContainer: 'auto',
        readinessChecks: readiness.checks,
        onSettingsChange: () => {},
        onOutputContainerChange: () => {},
      }))
      assert.match(emptyLegacyHtml, /\(empty\) \(unsupported legacy value\)/)
      assert.match(emptyLegacyHtml, /Unsupported checkpoint \(\(empty\)\)/)

      for (const mode of ['restore_only_and_subtitle', 'upscale_only_and_subtitle'] as const) {
        const combinedReadiness = buildApiV2Readiness(
          { ...VALID_WORKERS_READY, subtitleReady: true },
          LOADED_SELECTABLE_MODELS,
          { ...createDefaultUpscaleSettings(), family: 'temporal', model_id: 'realesrgan-x2' },
          mode,
          defaultSettings,
          PIPELINE_READY_CAPABILITIES,
        )
        const combinedHtml = renderToStaticMarkup(createElement(SubtitleWorkflowPanel, {
          mode,
          settings: defaultSettings,
          outputContainer: 'auto',
          readinessChecks: combinedReadiness.checks,
          onSettingsChange: () => {},
          onOutputContainerChange: () => {},
        }))
        assert.match(combinedHtml, /API v2 ready/)
        assert.match(combinedHtml, /Submission follows live pipeline, processing-worker/)
        assert.doesNotMatch(combinedHtml, /gated and blocked/)
        assert.doesNotMatch(combinedHtml, /not yet supported by the connected API v2 \/ NIR-014 backend contract/i)
        assert.doesNotMatch(combinedHtml, /not defined in the current API v2 backend contract/i)
      }

      const presetMod = await server.ssrLoadModule('/src/components/upscale/PresetModePanel.tsx')
      const planMod = await server.ssrLoadModule('/src/components/upscale/ExecutionPlanPanel.tsx')
      const presetHtml = renderToStaticMarkup(createElement(presetMod.PresetModePanel, {
        mode: 'restore_then_upscale',
        settings: createDefaultUpscaleSettings(),
        models: [SELECTABLE_MODEL],
        onModeChange: () => {},
        onSettingsChange: () => {},
      }))
      assert.match(presetHtml, /Restore \+ upscale \(unavailable\)/)
      assert.match(presetHtml, /Restore \+ upscale \+ subtitles \(unavailable\)/)

      const availablePresetHtml = renderToStaticMarkup(createElement(presetMod.PresetModePanel, {
        mode: 'restore_then_upscale',
        settings: createDefaultUpscaleSettings(),
        combinedModesSupported: true,
        models: [SELECTABLE_MODEL],
        onModeChange: () => {},
        onSettingsChange: () => {},
      }))
      assert.match(availablePresetHtml, /Restore \+ upscale/)
      assert.match(availablePresetHtml, /Restore \+ upscale \+ subtitles/)
      assert.doesNotMatch(availablePresetHtml, /Restore \+ upscale \(unavailable\)/)
      assert.doesNotMatch(availablePresetHtml, /Restore \+ upscale \+ subtitles \(unavailable\)/)

      const planHtml = renderToStaticMarkup(createElement(planMod.ExecutionPlanPanel, {
        mode: 'restore_then_upscale',
        upscale: createDefaultUpscaleSettings(),
        output: createDefaultOutputSettings(),
        sourceCount: 1,
        recursive: false,
        capabilities: {
          state: 'loaded',
          value: {
            protocol_version: 2,
            host: { platform: 'Windows-11', python: '3.12' },
            gpu_probe: { available: false, reason: 'none' },
            gpus: [],
            media_tools: {
              ffmpeg: { available: false, path: null, version: null, reason: 'missing' },
              ffprobe: { available: false, path: null, version: null, reason: 'missing' },
              ffmpeg_features: { hwaccels: [], video_encoders: [], nvenc_encoders: [], verified: false },
            },
            pipeline: {
              available: false,
              reason_code: 'v2_executor_unbound',
              reason: 'No V2Executor bound.',
              components: {
                executor: { implemented: false, v2_bound: false, ready: false, reason_code: 'v2_executor_unbound', reason: 'Unbound executor.' },
                upscale: { implemented: true, v2_bound: false, ready: false, reason_code: 'no_verified_selectable_model', reason: 'Unverified model.' },
              },
              blocking_components: ['executor', 'upscale', 'mystery_blocker'],
            },
          },
        },
      }))
      assert.match(planHtml, /v2_executor_unbound/)
      assert.match(planHtml, /no_verified_selectable_model/)
      assert.match(planHtml, /Blocking components: executor, upscale, mystery_blocker/)
      assert.match(planHtml, /implemented: no · v2 bound: no · ready: no/)
      assert.match(planHtml, /implemented: yes · v2 bound: no · ready: no/)
      assert.match(planHtml, /mystery_blocker/)
      assert.match(planHtml, /component details were not provided/i)
    } finally {
      await server.close()
    }
  })
})

describe('WorkflowTemplatePanel legacy template handling', () => {
  it('defaults omitted subtitle fields and rejects unsupported legacy checkpoints with drop feedback', async () => {
    const server = await createServer({
      root: new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'),
      logLevel: 'silent',
      appType: 'custom',
      server: { middlewareMode: true, hmr: false, ws: false },
    })
    try {
      const mod = await server.ssrLoadModule('/src/components/upscale/WorkflowTemplatePanel.tsx')
      const { parseWorkflowTemplate, parseStoredWorkflowTemplates, formatDroppedTemplatesNotice } = mod

      const valid = parseWorkflowTemplate(makeRawTemplate({
        id: 'tpl-valid',
        name: 'Valid',
        subtitle: {
          source_language: 'auto',
          output_language: 'en',
          skip_if_subtitles_exist: false,
          checkpoint: 'faster-whisper-small',
          device: 'cuda',
        },
      }))
      assert.ok(valid)
      assert.deepEqual(valid.subtitle, {
        source_language: 'auto',
        output_language: 'en',
        skip_if_subtitles_exist: false,
        checkpoint: 'faster-whisper-small',
        device: 'cuda',
      })

      const omittedSubtitle = makeRawTemplate({ id: 'tpl-default', name: 'Defaulted' })
      delete omittedSubtitle.subtitle
      const defaulted = parseWorkflowTemplate(omittedSubtitle)
      assert.ok(defaulted)
      assert.deepEqual(defaulted.subtitle, createDefaultSubtitleWorkflowSettings())

      const partialSubtitle = parseWorkflowTemplate(makeRawTemplate({
        id: 'tpl-partial',
        name: 'Partial',
        subtitle: {
          checkpoint: 'faster-whisper-small',
          device: 'cpu',
        },
      }))
      assert.ok(partialSubtitle)
      assert.deepEqual(partialSubtitle.subtitle, {
        source_language: 'auto',
        output_language: 'en',
        skip_if_subtitles_exist: true,
        checkpoint: 'faster-whisper-small',
        device: 'cpu',
      })

      for (const legacy of ['auto', 'large-v3', 'medium', 'tiny', '']) {
        assert.equal(parseWorkflowTemplate(makeRawTemplate({
          subtitle: { ...createDefaultSubtitleWorkflowSettings(), checkpoint: legacy },
        })), null)
      }

      for (const badSubtitle of [
        null,
        { ...createDefaultSubtitleWorkflowSettings(), device: 'tpu' },
        { ...createDefaultSubtitleWorkflowSettings(), source_language: 'ja' },
        { ...createDefaultSubtitleWorkflowSettings(), output_language: 'fr' },
        { ...createDefaultSubtitleWorkflowSettings(), skip_if_subtitles_exist: 'yes' },
      ]) {
        assert.equal(parseWorkflowTemplate(makeRawTemplate({ subtitle: badSubtitle })), null)
      }

      const mixed = parseStoredWorkflowTemplates(JSON.stringify([
        makeRawTemplate({ id: 'ok-1', name: 'Keep 1' }),
        omittedSubtitle,
        makeRawTemplate({
          id: 'bad-legacy-1',
          name: 'Legacy 1',
          subtitle: { ...createDefaultSubtitleWorkflowSettings(), checkpoint: 'large-v3' },
        }),
        makeRawTemplate({
          id: 'bad-legacy-2',
          name: 'Legacy 2',
          subtitle: { ...createDefaultSubtitleWorkflowSettings(), checkpoint: 'large-v3' },
        }),
        makeRawTemplate({
          id: 'bad-legacy-3',
          name: 'Legacy 3',
          subtitle: { ...createDefaultSubtitleWorkflowSettings(), checkpoint: 'auto' },
        }),
        { id: 'malformed' },
      ]))
      assert.deepEqual(mixed.templates.map((t: { id: string }) => t.id), ['ok-1', 'tpl-default'])
      assert.equal(mixed.droppedCount, 4)
      assert.deepEqual(mixed.droppedLegacyCheckpoints, ['large-v3', 'auto'])
      assert.equal(
        formatDroppedTemplatesNotice(mixed),
        '4 saved templates were ignored because they no longer match the current schema (unsupported legacy checkpoints: large-v3, auto; only faster-whisper-small is supported).',
      )
      assert.equal(
        formatDroppedTemplatesNotice({ templates: [], droppedCount: 1, droppedLegacyCheckpoints: ['tiny'] }),
        '1 saved template was ignored because it no longer matches the current schema (unsupported legacy checkpoint: tiny; only faster-whisper-small is supported).',
      )
      assert.equal(
        formatDroppedTemplatesNotice({ templates: [], droppedCount: 1, droppedLegacyCheckpoints: [] }),
        '1 saved template was ignored because it no longer matches the current schema.',
      )
      assert.equal(
        formatDroppedTemplatesNotice({ templates: [], droppedCount: 0, droppedLegacyCheckpoints: [] }),
        '',
      )

      assert.deepEqual(parseStoredWorkflowTemplates(null), {
        templates: [],
        droppedCount: 0,
        droppedLegacyCheckpoints: [],
      })
      assert.deepEqual(parseStoredWorkflowTemplates('{not-json'), {
        templates: [],
        droppedCount: 0,
        droppedLegacyCheckpoints: [],
      })
      assert.deepEqual(parseStoredWorkflowTemplates(JSON.stringify({ not: 'array' })), {
        templates: [],
        droppedCount: 0,
        droppedLegacyCheckpoints: [],
      })
    } finally {
      await server.close()
    }
  })
})
