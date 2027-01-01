import assert from 'node:assert/strict'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, it } from 'node:test'
import { createServer } from 'vite'
import {
  DEFAULT_RESTORATION_SETTINGS_V2,
  parseCapabilitiesV2Response,
  serializeRestorationSettings,
  validateCreateJobRequest,
  validateUpscaleSettings,
} from '../src/lib/upscaleApiV2.ts'
import {
  SUPPORTED_SUBTITLE_CHECKPOINTS,
  createDefaultOutputSettings,
  createDefaultUpscaleSettings,
  type SubtitleWorkflowSettings,
} from '../src/components/upscale/types.ts'
import {
  buildApiV2Readiness,
  evaluateDraftSourcesGate,
  isValidSubtitleCheckpoint,
  toSubtitleWireSettings,
  type CapabilitiesProbe,
} from '../src/components/upscale/subtitleWorkflow.ts'
import { buildPreviewFrameBody } from '../src/lib/previewClient.ts'
import {
  extractReadyModelIds,
  resolveReadyRestorationModel,
  resolveReadyUpscaleModel,
} from '../src/lib/studioProfiles.ts'
import { openValidatedOutputInExplorer } from '../src/lib/desktopFileOpener.ts'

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

describe('M2 Studio API and model wiring fixes', () => {
  it('omits null and undefined LTX restoration fields from the API payload', () => {
    const serialized = serializeRestorationSettings({
      ...DEFAULT_RESTORATION_SETTINGS_V2,
      ltx_strength: null,
      ltx_window_frames: undefined,
      ltx_overlap_frames: null,
      tail_reflect_pad_frames: undefined,
    })

    for (const key of ['ltx_strength', 'ltx_window_frames', 'ltx_overlap_frames', 'tail_reflect_pad_frames']) {
      assert.equal(Object.hasOwn(serialized, key), false, `${key} should be omitted`)
    }
  })

  it('creates immediately runnable fast 4x defaults', () => {
    const settings = createDefaultUpscaleSettings()
    assert.equal(settings.family, 'fast')
    assert.equal(settings.model_id, 'fast.span')
    assert.deepEqual(settings.scale, { kind: 'factor', value: 4.0 })
    assert.equal(settings.temporal_stability, 'off')
    assert.equal(settings.precision, 'auto')
    assert.deepEqual(validateUpscaleSettings(settings), [])
    assert.equal(createDefaultOutputSettings().encoder_preference, 'auto')
  })

  it('accepts the five pinned MIT Whisper checkpoints and rejects unknown IDs', () => {
    assert.deepEqual(SUPPORTED_SUBTITLE_CHECKPOINTS, [
      'faster-whisper-tiny',
      'faster-whisper-base',
      'faster-whisper-small',
      'faster-whisper-medium',
      'faster-whisper-large-v3-turbo',
    ])
    for (const checkpoint of SUPPORTED_SUBTITLE_CHECKPOINTS) {
      assert.equal(isValidSubtitleCheckpoint(checkpoint), true)
      const settings: SubtitleWorkflowSettings = {
        source_language: 'auto',
        output_language: 'en',
        skip_if_subtitles_exist: true,
        checkpoint,
        device: 'auto',
      }
      const requestSubtitle = toSubtitleWireSettings(settings)
      assert.equal(requestSubtitle.checkpoint, checkpoint)
      assert.deepEqual(validateCreateJobRequest({
        source: { kind: 'file', path: 'C:\\media\\clip.mkv' },
        mode: 'subtitle_only',
        restoration_settings: null,
        upscale: null,
        subtitle: requestSubtitle,
        output: {
          output_root: 'C:\\out',
          temp_root: null,
          container: 'mkv',
          codec: 'h264',
          quality: 'same_as_source',
          overwrite: 'reject',
          color_policy: 'sdr_bt709_only',
        },
      }), [])
    }
    assert.deepEqual(toSubtitleWireSettings({
      source_language: 'ja',
      output_language: 'en',
      skip_if_subtitles_exist: true,
      checkpoint: 'faster-whisper-small',
      device: 'cpu',
      vad_filter: false,
      task: 'translate',
      sidecar_srt: true,
    }), {
      checkpoint: 'faster-whisper-small',
      device: 'cpu',
      source_language: 'ja',
      vad_filter: false,
      task: 'translate',
      sidecar_srt: true,
    })
    for (const checkpoint of ['auto', 'tiny', 'medium', 'large-v3', 'faster-whisper-made-up', '']) {
      assert.equal(isValidSubtitleCheckpoint(checkpoint), false, `${checkpoint} should be rejected`)
    }
  })

  it('forwards enabled preview upscale scale_factor', () => {
    const body = buildPreviewFrameBody({
      path: 'C:\\media\\clip.mkv',
      frameIndex: 3,
      render: true,
      demosaic: {
        enabled: false,
        modelId: 'kiyo-v4',
        rescueMode: 'auto_guided',
        sensitivity: 'normal',
        quantization: 'auto',
      },
      upscale: {
        enabled: true,
        modelId: 'fast.span',
        family: 'fast',
        preset: 'balanced',
        scaleFactor: 2.0,
      },
    })
    assert.equal(body.scale_factor, 2.0)
  })

  it('blocks a selected restoration model missing from live mode readiness', () => {
    const capabilities = {
      state: 'loaded',
      value: parseCapabilitiesV2Response({
        protocol_version: 2,
        host: { platform: 'Windows', python: '3.12' },
        gpu_probe: { available: false, reason: null },
        gpus: [],
        media_tools: {
          ffmpeg: { available: true, path: null, version: null, reason: null },
          ffprobe: { available: true, path: null, version: null, reason: null },
          ffmpeg_features: { hwaccels: [], video_encoders: [], nvenc_encoders: [], verified: true },
        },
        pipeline: {
          available: true,
          reason_code: null,
          reason: null,
          components: {},
          blocking_components: [],
          modes: {
            restore_only: {
              available: true,
              blocking_components: [],
              restoration_models_ready: ['kiyo-v4'],
            },
          },
        },
      }),
    } as CapabilitiesProbe
    const readiness = buildApiV2Readiness(
      { kind: 'valid', coreVersion: 'test', processingWorkersReady: true },
      { kind: 'loaded', models: [] },
      createDefaultUpscaleSettings(),
      'restore_only',
      undefined,
      capabilities,
      { ...DEFAULT_RESTORATION_SETTINGS_V2, model_id: 'kiyo-ltx-v1.2' },
    )
    const check = readiness.checks.find((entry) => entry.id === 'restoration-model-selection')
    assert.equal(check?.status, 'blocked')
    assert.match(check?.detail ?? '', /kiyo-ltx-v1\.2/)
  })

  it('shows offline models as not installed and exposes the single-LoRA callback', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/ModelHubPanel.tsx')
      const catalog = mod.BUILTIN_MODEL_CATALOG as Array<{
        model_id: string
        installed: boolean
        verified: boolean
        ready: boolean
        vram_badge: string
        license_label: string
      }>
      assert.ok(catalog.length > 0)
      assert.ok(catalog.every((model) => !model.installed && !model.verified && !model.ready))

      const flash = catalog.find((model) => model.model_id === 'flashvsr-plus')
      const seed = catalog.find((model) => model.model_id === 'seedvr2-3b')
      assert.equal(flash?.vram_badge, '12 GB+ · Experimental')
      assert.match(flash?.license_label ?? '', /100% Free OSS/)
      assert.match(seed?.license_label ?? '', /100% Free OSS/)

      const loraPath = 'F:\\kukkiri\\models\\ltx-v1.2\\ltx-v1.2-lora.safetensors'
      let reportedPath: string | null | undefined
      const onActiveLoraChange = (path: string | null) => { reportedPath = path }
      mod.notifyActiveLoraChange(loraPath, onActiveLoraChange)
      assert.equal(reportedPath, loraPath)
      mod.notifyActiveLoraChange(null, onActiveLoraChange)
      assert.equal(reportedPath, null)

      const markup = renderToStaticMarkup(createElement(mod.ModelHubPanel, {
        coreBaseUrl: null,
        sessionToken: null,
        coreConnected: false,
        activeLoraPath: loraPath,
        onActiveLoraChange,
      }))
      assert.match(markup, /Not Installed/)
      assert.match(markup, /Non-Commercial §2\.2/)
      assert.match(markup, /Multi-LoRA stacking is not supported/)
      assert.match(markup, /I accept the Non-Commercial §2\.2 terms/)

      // A new PC has no developer folders, so nothing is preloaded that points at one.
      const fresh = renderToStaticMarkup(createElement(mod.ModelHubPanel, {
        coreBaseUrl: null, sessionToken: null, coreConnected: false, activeLoraPath: null, onActiveLoraChange,
      }))
      assert.match(fresh, /Built in to Kiyo LTX/)
      assert.doesNotMatch(fresh, /kukkiri\\models\\ltx/)
    })
  })
})

describe('ready installed model selection', () => {
  it('switches unavailable defaults to the preferred ready restoration and upscale models', () => {
    assert.equal(resolveReadyRestorationModel('kiyo-v4', ['kiyo-ltx-v1.2'], false), 'kiyo-ltx-v1.2')
    assert.equal(resolveReadyUpscaleModel('fast.span', ['fast.realplksr', 'fast.span'], false), 'fast.span')
  })

  it('preserves explicit user choices and saved profile model IDs that remain ready', () => {
    assert.equal(resolveReadyRestorationModel('kiyo-ltx-v1.2', ['kiyo-v4'], true), 'kiyo-ltx-v1.2')
    assert.equal(resolveReadyUpscaleModel('fast.detail-custom', ['fast.span'], true), 'fast.detail-custom')
    assert.equal(resolveReadyRestorationModel('kiyo-ltx-v1.2', ['kiyo-v4', 'kiyo-ltx-v1.2'], false), 'kiyo-ltx-v1.2')
    assert.equal(resolveReadyUpscaleModel('fast.realplksr', ['fast.span', 'fast.realplksr'], false), 'fast.realplksr')
  })

  it('keeps current IDs when capability lists are empty and extracts ready IDs from the snapshot', () => {
    assert.equal(resolveReadyRestorationModel('kiyo-v4', [], false), 'kiyo-v4')
    assert.equal(resolveReadyUpscaleModel('fast.span', undefined, false), 'fast.span')

    const capabilities = parseCapabilitiesV2Response({
      protocol_version: 2,
      host: { platform: 'Windows', python: '3.12' },
      gpu_probe: { available: false, reason: null },
      gpus: [],
      media_tools: {
        ffmpeg: { available: true, path: null, version: null, reason: null },
        ffprobe: { available: true, path: null, version: null, reason: null },
        ffmpeg_features: { hwaccels: [], video_encoders: [], nvenc_encoders: [], verified: true },
      },
      pipeline: {
        available: true,
        reason_code: null,
        reason: null,
        components: {},
        blocking_components: [],
        modes: {
          restore_only: {
            available: true,
            blocking_components: [],
            restoration_models_ready: ['kiyo-ltx-v1.2', 'kiyo-v4'],
          },
          restore_then_upscale: {
            available: true,
            blocking_components: [],
            restoration_models_ready: ['kiyo-v4'],
          },
        },
      },
    })
    const ready = extractReadyModelIds({
      ...capabilities,
      models: [
        { model_id: 'fast.span', family: 'fast', selectable: true },
        { model_id: 'fast.unverified', family: 'fast', selectable: false },
      ],
    })
    assert.deepEqual(ready, {
      restoration: ['kiyo-ltx-v1.2', 'kiyo-v4'],
      upscale: ['fast.span'],
    })
    assert.deepEqual(extractReadyModelIds(null), { restoration: [], upscale: [] })
  })
})

describe('draft source submission gate', () => {
  it('blocks empty drafts and paths that are still being checked', () => {
    assert.deepEqual(evaluateDraftSourcesGate([]), {
      allowed: false,
      message: 'Add at least one file or folder before submitting.',
    })
    const checking = evaluateDraftSourcesGate([{
      id: 'checking',
      kind: 'file',
      path: 'C:\\media\\clip.mkv',
      localCheck: { status: 'unchecked', message: 'Checking this path in the desktop shell.' },
    }])
    assert.deepEqual(checking, { allowed: false, message: 'Validating source file paths…' })
  })

  it('blocks failed, missing, unreadable, unchecked, and browser-only sources with file-specific guidance', () => {
    const failed = evaluateDraftSourcesGate([{
      id: 'missing',
      kind: 'file',
      path: 'C:\\media\\gone.mkv',
      localCheck: { status: 'missing', ok: false, message: 'File was not found.' },
    }])
    assert.equal(failed.allowed, false)
    assert.match(failed.message ?? '', /gone\.mkv/)
    assert.match(failed.message ?? '', /File was not found/)

    const unreadable = evaluateDraftSourcesGate([{
      id: 'unreadable',
      kind: 'file',
      path: '/media/locked.mkv',
      localCheck: { status: 'unreadable', message: 'Access was denied.' },
    }])
    assert.equal(unreadable.allowed, false)
    assert.match(unreadable.message ?? '', /locked\.mkv/)

    const unchecked = evaluateDraftSourcesGate([{
      id: 'unchecked',
      kind: 'directory',
      path: 'D:\\media',
      localCheck: { status: 'unchecked', message: 'Local path checks require the desktop shell.' },
    }])
    assert.equal(unchecked.allowed, false)
    assert.match(unchecked.message ?? '', /desktop app/)

    const browserOnly = evaluateDraftSourcesGate([{
      id: 'browser',
      kind: 'file',
      path: 'clip.mkv',
      localCheck: { status: 'unchecked', message: 'Local path checks require the desktop shell.' },
    }])
    assert.equal(browserOnly.allowed, false)
    assert.match(browserOnly.message ?? '', /absolute local disk path/)
  })

  it('allows successfully inspected absolute Windows and POSIX paths', () => {
    assert.deepEqual(evaluateDraftSourcesGate([
      { id: 'windows', kind: 'file', path: 'C:\\media\\clip.mkv', localCheck: { status: 'exists', ok: true } },
      { id: 'posix', kind: 'directory', path: '/mnt/media', localCheck: { status: 'exists' } },
    ]), { allowed: true, message: null })
  })
})

describe('desktop output opener', () => {
  it('rejects empty, UNC, and traversal paths without invoking Tauri', async () => {
    let calls = 0
    const invokeImpl = async () => { calls += 1 }
    for (const path of ['', '   ', '\\\\server\\share\\out.mp4', 'C:\\out\\..\\secret.mp4', '/out/../secret.mp4']) {
      const result = await openValidatedOutputInExplorer(path, invokeImpl)
      assert.equal(result.ok, false)
      assert.ok(result.message)
    }
    assert.equal(calls, 0)
  })

  it('invokes the Tauri output command with a valid path and reports invoke failures cleanly', async () => {
    let invoked: { command: string; path: string } | null = null
    const result = await openValidatedOutputInExplorer('C:\\out\\result.mp4', async (command, args) => {
      invoked = { command, path: args.path }
    })
    assert.deepEqual(invoked, { command: 'open_output_in_explorer', path: 'C:\\out\\result.mp4' })
    assert.deepEqual(result, { ok: true, message: 'Opened in Explorer.' })

    const failure = await openValidatedOutputInExplorer('C:\\out\\result.mp4', async () => {
      throw new Error('Explorer launch failed.')
    })
    assert.deepEqual(failure, { ok: false, message: 'Explorer launch failed.' })
  })

  it('returns a desktop-shell message in browser preview when no invoke is injected', async () => {
    const result = await openValidatedOutputInExplorer('C:\\out\\result.mp4')
    assert.equal(result.ok, false)
    assert.match(result.message, /desktop app/)
  })
})
