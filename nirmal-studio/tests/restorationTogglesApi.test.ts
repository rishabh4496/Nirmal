import assert from 'node:assert/strict'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, it } from 'node:test'
import { createServer } from 'vite'
import {
  BUILTIN_STUDIO_PROFILES,
  STUDIO_PROFILES_STORAGE_KEY,
  applyProfileToDraft,
  saveCustomProfile,
} from '../src/lib/studioProfiles.ts'
import {
  DEFAULT_RESTORATION_SETTINGS_V2,
  parseCapabilitiesV2Response,
  serializeCreateBatchRequest,
  serializeCreateJobRequest,
  serializeRestorationSettings,
  validateCreateBatchRequest,
  validateCreateJobRequest,
  type CreateBatchRequest,
  type CreateJobRequest,
  type RestorationSettingsSubset,
} from '../src/lib/upscaleApiV2.ts'
import {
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

const OUTPUT = {
  output_root: 'C:\\output',
  temp_root: null,
  container: 'auto' as const,
  codec: 'h264' as const,
  quality: 'same_as_source' as const,
  overwrite: 'reject' as const,
  color_policy: 'sdr_bt709_only' as const,
}

function restoration(overrides: Record<string, unknown> = {}): RestorationSettingsSubset {
  return { ...DEFAULT_RESTORATION_SETTINGS_V2, ...overrides } as RestorationSettingsSubset
}

function batch(overrides: Partial<CreateBatchRequest> = {}): CreateBatchRequest {
  return {
    sources: [{ kind: 'file', path: 'C:\\media\\clip.mkv' }],
    recursive: false,
    on_error: 'continue',
    mode: 'restore_only',
    restoration_settings: DEFAULT_RESTORATION_SETTINGS_V2,
    upscale: null,
    output: OUTPUT,
    ...overrides,
  }
}

function job(overrides: Partial<CreateJobRequest> = {}): CreateJobRequest {
  return {
    source: { kind: 'file', path: 'C:\\media\\clip.mkv' },
    mode: 'restore_only',
    restoration_settings: DEFAULT_RESTORATION_SETTINGS_V2,
    upscale: null,
    output: OUTPUT,
    ...overrides,
  }
}

describe('restoration specialist API v2 fields', () => {
  it('serializes the six optional settings while leaving legacy settings unchanged', () => {
    const settings = restoration({
      restore_general_enabled: false,
      face_enhancement_enabled: true,
      face_backend: 'codeformer',
      face_identity_lock_enabled: true,
      allow_non_commercial_identity_models: true,
      reference_face_path: 'F:\\faces\\anchor.png',
    })
    const serialized = serializeRestorationSettings(settings) as Record<string, unknown>
    const optionalKeys = new Set([
      'restore_general_enabled',
      'face_enhancement_enabled',
      'face_backend',
      'face_identity_lock_enabled',
      'allow_non_commercial_identity_models',
      'reference_face_path',
    ])
    assert.deepEqual(
      Object.fromEntries(Object.entries(serialized).filter(([key]) => optionalKeys.has(key))),
      {
        restore_general_enabled: false,
        face_enhancement_enabled: true,
        face_backend: 'codeformer',
        face_identity_lock_enabled: true,
        allow_non_commercial_identity_models: true,
        reference_face_path: 'F:\\faces\\anchor.png',
      },
    )

    const legacy = serializeRestorationSettings(DEFAULT_RESTORATION_SETTINGS_V2) as Record<string, unknown>
    for (const key of [
      'restore_general_enabled',
      'face_enhancement_enabled',
      'face_backend',
      'face_identity_lock_enabled',
      'allow_non_commercial_identity_models',
      'reference_face_path',
    ]) assert.equal(Object.hasOwn(legacy, key), false, `${key} stays absent for legacy settings`)

    const unset = serializeRestorationSettings(restoration({
      restore_general_enabled: null,
      face_enhancement_enabled: null,
      face_backend: null,
      face_identity_lock_enabled: null,
      allow_non_commercial_identity_models: null,
      reference_face_path: null,
    })) as Record<string, unknown>
    for (const key of optionalKeys) assert.equal(Object.hasOwn(unset, key), false, `${key} omits null`)
  })

  it('supports each performance mode on batch and job requests and omits it when unset', async () => {
    const {
      DEFAULT_PERFORMANCE_MODE,
      DEFAULT_RESTORATION_SPECIALIST_SETTINGS,
      PERFORMANCE_MODES,
    } = await import('../src/components/upscale/types.ts')
    assert.deepEqual(PERFORMANCE_MODES, ['turbo_trt', 'balanced', 'cinema'])
    assert.equal(DEFAULT_PERFORMANCE_MODE, 'balanced')
    assert.deepEqual(DEFAULT_RESTORATION_SPECIALIST_SETTINGS, {
      restore_general_enabled: true,
      face_enhancement_enabled: false,
      face_backend: 'gfpgan',
      face_identity_lock_enabled: false,
      allow_non_commercial_identity_models: false,
      reference_face_path: null,
    })

    for (const performance_mode of PERFORMANCE_MODES) {
      const batchRequest = batch({ performance_mode } as Partial<CreateBatchRequest>)
      const jobRequest = job({ performance_mode } as Partial<CreateJobRequest>)
      assert.deepEqual(validateCreateBatchRequest(batchRequest), [])
      assert.deepEqual(validateCreateJobRequest(jobRequest), [])
      assert.equal(serializeCreateBatchRequest(batchRequest).performance_mode, performance_mode)
      assert.equal(serializeCreateJobRequest(jobRequest).performance_mode, performance_mode)
    }

    assert.equal(Object.hasOwn(serializeCreateBatchRequest(batch()), 'performance_mode'), false)
    assert.equal(Object.hasOwn(serializeCreateJobRequest(job()), 'performance_mode'), false)
    assert.ok(validateCreateJobRequest(job({ performance_mode: 'invalid' } as Partial<CreateJobRequest>)).length > 0)
  })

  it('rejects non-boolean specialist toggles, unsupported backends, and all-disabled restoration', () => {
    for (const face_backend of ['auto', 'codeformer', 'gfpgan']) {
      assert.deepEqual(validateCreateJobRequest(job({ restoration_settings: restoration({ face_backend }) })), [])
    }
    const invalidSettings: Array<[RestorationSettingsSubset, string]> = [
      [restoration({ restore_general_enabled: 'false' }), 'restoration_settings.restore_general_enabled'],
      [restoration({ face_enhancement_enabled: 0 }), 'restoration_settings.face_enhancement_enabled'],
      [restoration({ face_identity_lock_enabled: null }), 'restoration_settings.face_identity_lock_enabled'],
      [restoration({ allow_non_commercial_identity_models: 'yes' }), 'restoration_settings.allow_non_commercial_identity_models'],
      [restoration({ face_backend: 'other' }), 'restoration_settings.face_backend'],
    ]
    for (const [restoration_settings, expectedField] of invalidSettings) {
      assert.ok(validateCreateJobRequest(job({ restoration_settings })).some(
        (error) => error.details?.field === expectedField,
      ), expectedField)
    }
    const allDisabled = restoration({
      restore_general_enabled: false,
      face_enhancement_enabled: false,
      face_identity_lock_enabled: false,
    })
    assert.ok(validateCreateJobRequest(job({ restoration_settings: allDisabled })).some(
      (error) => error.details?.field === 'restoration_settings',
    ))
  })

  it('requires non-commercial identity opt-in and rejects unsafe reference paths', () => {
    const identity = restoration({ face_identity_lock_enabled: true })
    assert.ok(validateCreateJobRequest(job({ restoration_settings: identity })).some(
      (error) => error.details?.field === 'restoration_settings.allow_non_commercial_identity_models',
    ))

    for (const reference_face_path of [
      '\\\\server\\share\\face.png',
      'https://example.invalid/face.png',
      'F:\\faces\\..\\other.png',
      'relative\\face.png',
    ]) {
      const settings = restoration({ reference_face_path })
      assert.ok(validateCreateJobRequest(job({ restoration_settings: settings })).some(
        (error) => error.details?.field === 'restoration_settings.reference_face_path',
      ), reference_face_path)
    }

    const allowed = restoration({ reference_face_path: 'F:\\faces\\anchor.png' })
    assert.deepEqual(validateCreateJobRequest(job({ restoration_settings: allowed })), [])
  })
})

describe('studio profile and Model Hub specialist safety', () => {
  it('does not persist identity-lock consent or reference paths in custom profiles', () => {
    const stored = new Map<string, string>()
    const previous = Object.getOwnPropertyDescriptor(globalThis, 'localStorage')
    Object.defineProperty(globalThis, 'localStorage', {
      configurable: true,
      value: {
        getItem: (key: string) => stored.get(key) ?? null,
        setItem: (key: string, value: string) => { stored.set(key, value) },
        removeItem: (key: string) => { stored.delete(key) },
      },
    })
    try {
      const profile = {
        ...BUILTIN_STUDIO_PROFILES[0]!,
        id: 'custom-safe-profile',
        builtin: false,
        face_identity_lock_enabled: true,
        allow_non_commercial_identity_models: true,
        reference_face_path: 'F:\\faces\\private.png',
        restorationSettings: {
          face_identity_lock_enabled: true,
          allow_non_commercial_identity_models: true,
          reference_face_path: 'F:\\faces\\private.png',
        },
      }
      const result = saveCustomProfile(profile as never)
      assert.equal(result.ok, true)
      const saved = JSON.parse(stored.get(STUDIO_PROFILES_STORAGE_KEY)!).profiles[0]
      assert.equal(Object.hasOwn(saved, 'face_identity_lock_enabled'), false)
      assert.equal(Object.hasOwn(saved, 'allow_non_commercial_identity_models'), false)
      assert.equal(Object.hasOwn(saved, 'reference_face_path'), false)
      assert.equal(Object.hasOwn(saved, 'restorationSettings'), false)
      assert.deepEqual(BUILTIN_STUDIO_PROFILES.map((entry) => entry.id), [
        'builtin-demosaic-kiyo-v4',
        'builtin-demosaic-ltx-fp8',
        'builtin-upscale-span-4x',
        'builtin-subtitles-en',
        'builtin-full-suite',
      ])
    } finally {
      if (previous) Object.defineProperty(globalThis, 'localStorage', previous)
      else delete (globalThis as { localStorage?: unknown }).localStorage
    }
  })

  it('clears identity-lock consent and reference paths when applying a profile', () => {
    const profile = BUILTIN_STUDIO_PROFILES[0]!
    const applied = applyProfileToDraft(profile, {
      mode: 'restore_only',
      upscaleSettings: createDefaultUpscaleSettings(),
      restorationSettings: {
        ...DEFAULT_RESTORATION_SETTINGS_V2,
        face_identity_lock_enabled: true,
        allow_non_commercial_identity_models: true,
        reference_face_path: 'F:\\faces\\private.png',
      },
      subtitleWorkflow: createDefaultSubtitleWorkflowSettings(),
      outputSettings: createDefaultOutputSettings(),
    })

    assert.equal(applied.restorationSettings.face_identity_lock_enabled, false)
    assert.equal(applied.restorationSettings.allow_non_commercial_identity_models, false)
    assert.equal(applied.restorationSettings.reference_face_path, null)
  })

  it('normalizes a dynamic specialist catalog item with its pin, license, and independent states', async () => {
    await withStudioServer(async (server) => {
      const hub = await server.ssrLoadModule('/src/components/ModelHubPanel.tsx')
      const model = hub.normalizeHubItem({
        model_id: 'face-specialist-fixture',
        display_name: 'Face Specialist Fixture',
        category: 'specialist',
        specialist: true,
        expected_artifacts: [{ sha256: 'abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789' }],
        license_id: 'GPL-3.0-only',
        license_label: 'GNU GPL v3',
        installed: true,
        verified: false,
        ready: false,
      })
      assert.equal(model.specialist, true)
      assert.match(model.sha256_badge, /abcdef01/i)
      assert.equal(model.license_label, 'GPL-3.0')
      assert.equal(typeof hub.SpecialistReadinessBadges, 'function')
      const markup = renderToStaticMarkup(createElement(hub.SpecialistReadinessBadges, { model }))
      assert.match(markup, /Installed/)
      assert.match(markup, /Not verified/)
      assert.match(markup, /Not ready/)
      assert.equal(hub.BUILTIN_MODEL_CATALOG.length, 11)
    })
  })

  it('shows observed runtime readiness while preserving offline and setup-needed labels', async () => {
    await withStudioServer(async (server) => {
      const gpu = await server.ssrLoadModule('/src/components/TopBarGpuPill.tsx')
      const connected = { connected: true, port: 43127, sessionToken: 'test-session-token' }
      const ready = { http_ready: true, processing_workers_ready: true }
      assert.equal(gpu.getTopBarGpuLabel({
        connection: connected,
        health: ready,
        capabilities: {
          performance_modes: {
            turbo_trt: { ready: true, available: true, reason_code: null },
            balanced: { ready: true, available: true, reason_code: null },
            cinema: { ready: false, available: false, reason_code: 'ltx_unavailable' },
          },
        },
      }), 'Core ready · TRT Ready')
      assert.equal(gpu.getTopBarGpuLabel({
        connection: connected,
        health: ready,
        capabilities: { performance_modes: ['turbo_trt'] },
      }), 'Core ready · TRT Ready')
      assert.equal(gpu.getTopBarGpuLabel({
        connection: connected,
        health: ready,
        capabilities: { onnx_cuda_ep: { available: true } },
      }), 'Core ready · CUDA EP')
      assert.equal(gpu.getTopBarGpuLabel({
        connection: connected,
        health: ready,
        capabilities: { gpu_probe: { available: true } },
      }), 'Core ready · CUDA')
      assert.equal(gpu.getTopBarGpuLabel({
        connection: connected,
        health: ready,
        capabilities: { gpu_probe: { available: false } },
      }), 'Core ready · CPU')
      assert.equal(gpu.getTopBarGpuLabel({
        connection: connected,
        health: { http_ready: true, processing_workers_ready: false },
        capabilities: { performance_modes: { turbo_trt: { ready: true } } },
      }), 'Core ready · Setup needed')
      assert.equal(gpu.getTopBarGpuLabel({
        connection: connected,
        health: ready,
        capabilities: {
          performance_modes: { turbo_trt: { ready: false } },
          onnx_cuda_ep: { available: true },
        },
      }), 'Core ready · CUDA EP')
    })
  })
})

describe('capabilities optional specialist fields', () => {
  it('parses optional runtime fields and still accepts legacy capabilities payloads', () => {
    const legacyPayload = {
      protocol_version: 2,
      host: { platform: 'Windows-11', python: '3.12.0' },
      gpu_probe: { available: false, reason: 'not detected' },
      gpus: [],
      media_tools: {
        ffmpeg: { available: true, path: null, version: null, reason: null },
        ffprobe: { available: true, path: null, version: null, reason: null },
        ffmpeg_features: { hwaccels: [], video_encoders: [], nvenc_encoders: [], verified: true },
      },
    }
    const legacy = parseCapabilitiesV2Response(legacyPayload)
    assert.equal(legacy.performance_modes, undefined)
    assert.equal(legacy.onnx_cuda_ep, undefined)

    const legacyModes = parseCapabilitiesV2Response({
      ...legacyPayload,
      performance_modes: ['turbo_trt', 'balanced', 'cinema'],
    })
    assert.deepEqual(legacyModes.performance_modes, ['turbo_trt', 'balanced', 'cinema'])

    const extended = parseCapabilitiesV2Response({
      ...legacyPayload,
      performance_modes: {
        turbo_trt: { ready: true, available: true, reason_code: null },
        balanced: { ready: true, available: true, reason_code: null },
        cinema: { ready: false, available: false, reason_code: 'ltx_unavailable' },
      },
      onnx_cuda_ep: { available: true, provider: 'CUDAExecutionProvider' },
      face_enhancement: { available: true, backends: ['codeformer', 'gfpgan'] },
      face_identity_lock: { available: false, license_id: 'GPL-3.0' },
    })
    assert.deepEqual(extended.performance_modes, {
      turbo_trt: { ready: true, available: true, reason_code: null },
      balanced: { ready: true, available: true, reason_code: null },
      cinema: { ready: false, available: false, reason_code: 'ltx_unavailable' },
    })
    assert.deepEqual(extended.onnx_cuda_ep, { available: true, provider: 'CUDAExecutionProvider' })
    assert.deepEqual(extended.face_enhancement, { available: true, backends: ['codeformer', 'gfpgan'] })
    assert.deepEqual(extended.face_identity_lock, { available: false, license_id: 'GPL-3.0' })
    assert.throws(() => parseCapabilitiesV2Response({
      ...legacyPayload,
      performance_modes: { unknown_mode: { ready: true } },
    }), /performance_modes/)
  })

  it('keeps restoration blockers active for every restoration mode in App submission flows', async () => {
    await withStudioServer(async (server) => {
      const app = await server.ssrLoadModule('/src/App.tsx')
      const panel = await server.ssrLoadModule('/src/components/RestorationSpecialistsPanel.tsx')
      const identityValue = {
        ...panel.DEFAULT_RESTORATION_SPECIALISTS,
        face_identity_lock_enabled: true,
      }
      const restorationModes = [
        'restore_only',
        'restore_then_upscale',
        'restore_only_and_subtitle',
        'restore_then_upscale_and_subtitle',
      ]
      for (const mode of restorationModes) {
        assert.match(app.getRestorationBlockerForMode(mode, identityValue, false), /non-commercial opt-in/)
      }
      assert.equal(app.getRestorationBlockerForMode('upscale_only', identityValue, false), null)
      assert.match(app.getRestorationBlockerForMode('restore_only', {
        ...panel.DEFAULT_RESTORATION_SPECIALISTS,
        face_identity_lock_enabled: true,
        allow_non_commercial_identity_models: true,
        identity_anchor_mode: 'custom_reference',
      }, false), /Select a reference face photo/)
      assert.match(app.getRestorationBlockerForMode('restore_only', {
        ...panel.DEFAULT_RESTORATION_SPECIALISTS,
        performance_mode: 'cinema',
      }, false), /Acknowledge LTX/)
      assert.equal(app.getRestorationBlockerForMode('restore_only', {
        ...panel.DEFAULT_RESTORATION_SPECIALISTS,
        performance_mode: 'cinema',
      }, true), null)
    })
  })

  it('keeps custom reference photos native-path-only', async () => {
    await withStudioServer(async (server) => {
      const workspace = await server.ssrLoadModule('/src/components/ProStudioWorkspace.tsx')
      const browserFile = new File(['image'], 'portrait.png', { type: 'image/png' })
      assert.equal(workspace.getNativeReferenceFacePath(browserFile), null)
      Object.defineProperty(browserFile, 'path', { value: 'F:\\faces\\portrait.png' })
      assert.equal(workspace.getNativeReferenceFacePath(browserFile), 'F:\\faces\\portrait.png')
    })
  })

  it('keeps both restoration roving tab stops reachable for unknown saved values', async () => {
    await withStudioServer(async (server) => {
      const panel = await server.ssrLoadModule('/src/components/RestorationSpecialistsPanel.tsx')
      const html = renderToStaticMarkup(createElement(panel.RestorationSpecialistsPanel, {
        value: {
          ...panel.DEFAULT_RESTORATION_SPECIALISTS,
          performance_mode: 'unknown-mode',
          identity_anchor_mode: 'unknown-anchor',
          face_identity_lock_enabled: true,
          allow_non_commercial_identity_models: true,
        },
        onChange: () => undefined,
      }))
      const radioButtons = [...html.matchAll(/<button\b[^>]*class="nrm-restoration-radio"[^>]*>/g)]
        .map((match) => match[0])
      assert.equal(radioButtons.length, 5)
      assert.match(radioButtons[0]!, /tabindex="0"/)
      assert.match(radioButtons[1]!, /tabindex="-1"/)
      assert.match(radioButtons[2]!, /tabindex="-1"/)
      assert.match(radioButtons[3]!, /tabindex="0"/)
      assert.match(radioButtons[4]!, /tabindex="-1"/)
    })
  })
})
