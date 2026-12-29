import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  NIR013_PINNED_CHECKPOINT,
  NIR014_CONTRACT_SUBTITLE_MODES,
  SUBTITLE_MODES,
  SUBTITLE_WORKFLOW_POLICIES,
  buildApiV2Readiness,
  buildBatchQueueModeSummary,
  buildModeRequestDraft,
  describeSubtitleContainerBehavior,
  describeWorkflowTemplate,
  isNir014ContractSubtitleMode,
  isSubtitleMode,
  modeNeedsRestoration,
  modeNeedsUpscale,
  toSubtitleWireSettings,
  type HealthProbe,
  type ModelsProbe,
} from '../src/components/upscale/subtitleWorkflow.ts'
import {
  createDefaultOutputSettings,
  createDefaultSubtitleWorkflowSettings,
  createDefaultUpscaleSettings,
  type UpscaleMode,
} from '../src/components/upscale/types.ts'
import type { ModelDescriptorV2 } from '../src/lib/upscaleApiV2.ts'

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

describe('NIR-015 subtitle workflow contract', () => {
  it('supports all four subtitle modes and identifies NIR-014 contract coverage accurately', () => {
    assert.deepEqual(SUBTITLE_MODES, [
      'subtitle_only',
      'restore_only_and_subtitle',
      'upscale_only_and_subtitle',
      'restore_then_upscale_and_subtitle',
    ])
    assert.deepEqual(NIR014_CONTRACT_SUBTITLE_MODES, [
      'subtitle_only',
      'restore_then_upscale_and_subtitle',
    ])
    assert.equal(NIR013_PINNED_CHECKPOINT, 'faster-whisper-small')

    for (const mode of SUBTITLE_MODES) {
      assert.equal(isSubtitleMode(mode), true)
    }
    assert.equal(isSubtitleMode('restore_only'), false)
    assert.equal(isSubtitleMode('upscale_only'), false)
    assert.equal(isSubtitleMode('restore_then_upscale'), false)

    assert.equal(isNir014ContractSubtitleMode('subtitle_only'), true)
    assert.equal(isNir014ContractSubtitleMode('restore_then_upscale_and_subtitle'), true)
    assert.equal(isNir014ContractSubtitleMode('restore_only_and_subtitle'), false)
    assert.equal(isNir014ContractSubtitleMode('upscale_only_and_subtitle'), false)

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
    assert.deepEqual(wireSubtitle, { checkpoint: 'auto', device: 'auto' })

    const cases: Array<{
      mode: UpscaleMode
      expectUpscale: boolean
      expectSubtitle: boolean
    }> = [
      { mode: 'subtitle_only', expectUpscale: false, expectSubtitle: true },
      { mode: 'restore_only_and_subtitle', expectUpscale: false, expectSubtitle: true },
      { mode: 'upscale_only_and_subtitle', expectUpscale: true, expectSubtitle: true },
      { mode: 'restore_then_upscale_and_subtitle', expectUpscale: true, expectSubtitle: true },
      { mode: 'upscale_only', expectUpscale: true, expectSubtitle: false },
      { mode: 'restore_only', expectUpscale: false, expectSubtitle: false },
      { mode: 'restore_then_upscale', expectUpscale: true, expectSubtitle: false },
    ]

    for (const testCase of cases) {
      const draft = buildModeRequestDraft({
        mode: testCase.mode,
        upscale,
        subtitleWorkflow,
        output,
      })
      assert.equal(draft.mode, testCase.mode)
      assert.equal(draft.restoration_settings, null)
      assert.equal(draft.upscale !== null, testCase.expectUpscale)
      assert.equal(draft.subtitle !== null, testCase.expectSubtitle)
      if (testCase.expectSubtitle) {
        assert.deepEqual(draft.subtitle, { checkpoint: 'auto', device: 'auto' })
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
      checkpoint: 'medium' as const,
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
      checkpoint: 'medium' as const,
      device: 'cuda' as const,
    }
    const output = {
      ...createDefaultOutputSettings(),
      container: 'mp4' as const,
      codec: 'hevc' as const,
    }

    const subtitleOnly = describeWorkflowTemplate({ mode: 'subtitle_only', upscale, subtitle, output })
    assert.doesNotMatch(subtitleOnly, /detail|4×|HEVC/)
    assert.match(subtitleOnly, /subtitle only.*medium.*cuda.*MP4/)

    const restoreOnly = describeWorkflowTemplate({ mode: 'restore_only', upscale, subtitle, output })
    assert.doesNotMatch(restoreOnly, /detail|4×/)
    assert.match(restoreOnly, /restore only.*MP4 \/ HEVC/)

    const restoreSub = describeWorkflowTemplate({ mode: 'restore_only_and_subtitle', upscale, subtitle, output })
    assert.doesNotMatch(restoreSub, /detail|4×/)
    assert.match(restoreSub, /restore only and subtitle.*subtitles auto→en.*medium.*cuda.*MP4 \/ HEVC/)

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
  it('blocks subtitle_only even when workers are ready because no non-mutating subtitle probe exists', () => {
    const readiness = buildApiV2Readiness(
      VALID_WORKERS_READY,
      LOADED_SELECTABLE_MODELS,
      { ...createDefaultUpscaleSettings(), model_id: 'realesrgan-x2' },
      'subtitle_only',
      createDefaultSubtitleWorkflowSettings(),
    )
    assert.equal(readiness.ready, false)
    assert.equal(readiness.connectionLabel, 'Subtitle readiness blocked')
    assert.equal(readiness.checks.find((c) => c.id === 'model-selection'), undefined)
    assert.equal(readiness.checks.find((c) => c.id === 'restoration-settings'), undefined)
    assert.equal(readiness.checks.find((c) => c.id === 'subtitle-mode-support')?.status, 'blocked')
    assert.equal(readiness.checks.find((c) => c.id === 'subtitle-engine-readiness')?.status, 'blocked')
    assert.equal(readiness.checks.find((c) => c.id === 'subtitle-skip-policy')?.status, 'ready')
    assert.equal(readiness.checks.find((c) => c.id === 'subtitle-source-media')?.status, 'pending')
  })

  it('blocks restore_only_and_subtitle and upscale_only_and_subtitle as unsupported by backend contract', () => {
    const settings = { ...createDefaultUpscaleSettings(), model_id: 'realesrgan-x2' }
    for (const mode of ['restore_only_and_subtitle', 'upscale_only_and_subtitle'] as const) {
      const readiness = buildApiV2Readiness(
        VALID_WORKERS_READY,
        LOADED_SELECTABLE_MODELS,
        settings,
        mode,
        createDefaultSubtitleWorkflowSettings(),
      )
      assert.equal(readiness.ready, false)
      const modeCheck = readiness.checks.find((c) => c.id === 'subtitle-mode-support')
      assert.equal(modeCheck?.status, 'blocked')
      assert.match(modeCheck?.detail ?? '', /not defined in the current API v2 backend contract/i)
      assert.equal(readiness.checks.find((c) => c.id === 'subtitle-skip-policy')?.status, 'blocked')
      assert.equal(
        readiness.checks.some((c) => c.id === 'restoration-settings'),
        mode === 'restore_only_and_subtitle',
      )
      assert.equal(
        readiness.checks.some((c) => c.id === 'model-selection'),
        mode === 'upscale_only_and_subtitle',
      )
    }
  })

  it('does not report skip policy as backend-ready while health is pending or unavailable', () => {
    const pendingReadiness = buildApiV2Readiness(
      { kind: 'pending' },
      { kind: 'pending' },
      createDefaultUpscaleSettings(),
      'subtitle_only',
      createDefaultSubtitleWorkflowSettings(),
    )
    assert.equal(pendingReadiness.checks.find((c) => c.id === 'subtitle-skip-policy')?.status, 'pending')

    const unavailableReadiness = buildApiV2Readiness(
      { kind: 'unavailable', message: 'connection refused' },
      { kind: 'failed', message: 'offline' },
      createDefaultUpscaleSettings(),
      'subtitle_only',
      createDefaultSubtitleWorkflowSettings(),
    )
    assert.equal(unavailableReadiness.checks.find((c) => c.id === 'subtitle-skip-policy')?.status, 'blocked')

    const missingReadiness = buildApiV2Readiness(
      { kind: 'route-missing' },
      { kind: 'failed', message: '404' },
      createDefaultUpscaleSettings(),
      'subtitle_only',
      createDefaultSubtitleWorkflowSettings(),
    )
    assert.equal(missingReadiness.checks.find((c) => c.id === 'subtitle-skip-policy')?.status, 'blocked')
  })

  it('blocks restore_then_upscale_and_subtitle on workers, model, restoration settings, and subtitle engine', () => {
    const readiness = buildApiV2Readiness(
      VALID_WORKERS_NOT_READY,
      LOADED_EMPTY_MODELS,
      createDefaultUpscaleSettings(),
      'restore_then_upscale_and_subtitle',
      createDefaultSubtitleWorkflowSettings(),
    )
    assert.equal(readiness.ready, false)
    assert.equal(readiness.checks.find((c) => c.id === 'processing-workers')?.status, 'blocked')
    assert.equal(readiness.checks.find((c) => c.id === 'model-selection')?.status, 'blocked')
    assert.equal(readiness.checks.find((c) => c.id === 'restoration-settings')?.status, 'blocked')
    assert.equal(readiness.checks.find((c) => c.id === 'subtitle-mode-support')?.status, 'blocked')
    assert.equal(readiness.checks.find((c) => c.id === 'subtitle-engine-readiness')?.status, 'blocked')
  })

  it('blocks when skip_if_subtitles_exist is disabled because backend has no override flag', () => {
    const readiness = buildApiV2Readiness(
      VALID_WORKERS_READY,
      LOADED_SELECTABLE_MODELS,
      createDefaultUpscaleSettings(),
      'subtitle_only',
      { ...createDefaultSubtitleWorkflowSettings(), skip_if_subtitles_exist: false },
    )
    assert.equal(readiness.ready, false)
    assert.equal(readiness.checks.find((c) => c.id === 'subtitle-skip-policy')?.status, 'blocked')
  })

  it('keeps upscale_only readiness working only when workers and a selectable model are ready', () => {
    const blocked = buildApiV2Readiness(
      VALID_WORKERS_NOT_READY,
      LOADED_SELECTABLE_MODELS,
      { ...createDefaultUpscaleSettings(), model_id: 'realesrgan-x2' },
      'upscale_only',
    )
    assert.equal(blocked.ready, false)

    const ready = buildApiV2Readiness(
      VALID_WORKERS_READY,
      LOADED_SELECTABLE_MODELS,
      { ...createDefaultUpscaleSettings(), model_id: 'realesrgan-x2' },
      'upscale_only',
    )
    assert.equal(ready.ready, true)
    assert.equal(ready.connectionLabel, 'API v2 ready')
  })
})
