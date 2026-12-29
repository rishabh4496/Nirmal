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
    assert.deepEqual(SUBTITLE_CHECKPOINTS, ['faster-whisper-small'])
    assert.equal(isValidSubtitleCheckpoint('faster-whisper-small'), true)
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
    assert.deepEqual(wireSubtitle, { checkpoint: 'faster-whisper-small', device: 'auto' })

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
      assert.equal(draft.profile_id, null)
      assert.equal(draft.restoration_settings, null)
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

  it('blocks restore_only_and_subtitle and upscale_only_and_subtitle until readiness/executor support exists', () => {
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
      assert.doesNotMatch(modeCheck?.detail ?? '', /not defined in the current API v2 backend contract/i)
      assert.match(modeCheck?.detail ?? '', /readiness and executor support/i)
      assert.equal(readiness.checks.find((c) => c.id === 'subtitle-skip-policy')?.status, 'blocked')
      assert.match(
        readiness.checks.find((c) => c.id === 'subtitle-skip-policy')?.detail ?? '',
        /readiness or executor support/i,
      )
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

  it('marks restore_then_upscale modes unavailable and reports capabilities pipeline blockers', () => {
    assert.deepEqual(UNSUPPORTED_RESTORE_UPSCALE_MODES, [
      'restore_then_upscale',
      'restore_then_upscale_and_subtitle',
    ])
    assert.equal(isUnsupportedRestoreUpscaleMode('restore_then_upscale'), true)
    assert.equal(isUnsupportedRestoreUpscaleMode('restore_then_upscale_and_subtitle'), true)
    assert.equal(isUnsupportedRestoreUpscaleMode('upscale_only'), false)

    for (const mode of UNSUPPORTED_RESTORE_UPSCALE_MODES) {
      const readiness = buildApiV2Readiness(
        VALID_WORKERS_READY,
        LOADED_SELECTABLE_MODELS,
        { ...createDefaultUpscaleSettings(), model_id: 'realesrgan-x2' },
        mode,
      )
      assert.equal(readiness.ready, false)
      const modeCheck = readiness.checks.find((c) => c.id === 'mode-availability')
      assert.equal(modeCheck?.status, 'blocked')
      assert.match(modeCheck?.detail ?? '', /unavailable/i)
    }

    const blockedByCapabilities = buildApiV2Readiness(
      VALID_WORKERS_READY,
      LOADED_SELECTABLE_MODELS,
      { ...createDefaultUpscaleSettings(), model_id: 'realesrgan-x2' },
      'upscale_only',
      createDefaultSubtitleWorkflowSettings(),
      {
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
              executor: { implemented: false, v2_bound: false, ready: false, reason_code: 'v2_executor_unbound', reason: 'Unbound.' },
            },
            blocking_components: ['executor'],
          },
        },
      },
    )
    assert.equal(blockedByCapabilities.ready, false)
    const pipeCheck = blockedByCapabilities.checks.find((c) => c.id === 'pipeline-readiness')
    assert.equal(pipeCheck?.status, 'blocked')
    assert.match(pipeCheck?.detail ?? '', /v2_executor_unbound/)
    assert.match(pipeCheck?.detail ?? '', /Blocking components: executor/)
  })

  it('blocks untyped legacy subtitle checkpoints with unknown_checkpoint', () => {
    for (const legacy of ['auto', 'large-v3', 'medium', 'tiny'] as const) {
      const readiness = buildApiV2Readiness(
        VALID_WORKERS_READY,
        LOADED_SELECTABLE_MODELS,
        { ...createDefaultUpscaleSettings(), model_id: 'realesrgan-x2' },
        'subtitle_only',
        { ...createDefaultSubtitleWorkflowSettings(), checkpoint: legacy } as unknown as SubtitleWorkflowSettings,
      )
      assert.equal(readiness.ready, false)
      const engineCheck = readiness.checks.find((c) => c.id === 'subtitle-engine-readiness')
      assert.equal(engineCheck?.status, 'blocked')
      assert.match(engineCheck?.detail ?? '', /unknown_checkpoint/i)
      assert.ok((engineCheck?.detail ?? '').includes(legacy))
    }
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
      assert.deepEqual(optionValues, ['faster-whisper-small'])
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
      assert.match(legacySelectMatch[1]!, /<option[^>]*value="faster-whisper-small"[^>]*>faster-whisper-small \(pinned\)/)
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
          VALID_WORKERS_READY,
          LOADED_SELECTABLE_MODELS,
          { ...createDefaultUpscaleSettings(), model_id: 'realesrgan-x2' },
          mode,
          defaultSettings,
        )
        const combinedHtml = renderToStaticMarkup(createElement(SubtitleWorkflowPanel, {
          mode,
          settings: defaultSettings,
          outputContainer: 'auto',
          readinessChecks: combinedReadiness.checks,
          onSettingsChange: () => {},
          onOutputContainerChange: () => {},
        }))
        assert.match(combinedHtml, /Combined mode · gated/)
        assert.match(combinedHtml, /readiness and executor support/i)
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
      assert.match(presetHtml, /restore_then_upscale[\s\S]*unavailable until a v2 executor/)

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
      assert.match(planHtml, /restore_then_upscale[\s\S]*unavailable until a v2 executor/)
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
