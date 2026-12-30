import assert from 'node:assert/strict'
import { after, before, describe, it } from 'node:test'
import { createRequire } from 'node:module'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const studioRoot = process.env.NIRMAL_STUDIO_SOURCE_ROOT?.trim()
  ? path.resolve(process.env.NIRMAL_STUDIO_SOURCE_ROOT)
  : fileURLToPath(new URL('..', import.meta.url))
const requireFromStudio = createRequire(path.join(studioRoot, 'package.json'))
const { createServer } = await import(pathToFileURL(requireFromStudio.resolve('vite')).href)

let server: Awaited<ReturnType<typeof createServer>> | undefined
let previewClient: Awaited<ReturnType<NonNullable<typeof server>['ssrLoadModule']>>
let upscaleApiV2: Awaited<ReturnType<NonNullable<typeof server>['ssrLoadModule']>>
let studioProfiles: Awaited<ReturnType<NonNullable<typeof server>['ssrLoadModule']>>
let convertStageCard: Awaited<ReturnType<NonNullable<typeof server>['ssrLoadModule']>>
let upscaleTypes: Awaited<ReturnType<NonNullable<typeof server>['ssrLoadModule']>>

before(async () => {
  server = await createServer({
    root: studioRoot,
    logLevel: 'silent',
    appType: 'custom',
    server: { middlewareMode: true, hmr: false, ws: false },
  })
  previewClient = await server.ssrLoadModule('/src/lib/previewClient.ts')
  upscaleApiV2 = await server.ssrLoadModule('/src/lib/upscaleApiV2.ts')
  studioProfiles = await server.ssrLoadModule('/src/lib/studioProfiles.ts')
  convertStageCard = await server.ssrLoadModule('/src/components/ConvertStageCard.tsx')
  upscaleTypes = await server.ssrLoadModule('/src/components/upscale/types.ts')
})

after(async () => {
  await server?.close()
})

function validProbePayload(overrides: Record<string, unknown> = {}) {
  return {
    width: 1920,
    height: 1080,
    fps: 24,
    frame_count: 240,
    duration_seconds: 10,
    codec: 'h264',
    ...overrides,
  }
}

function validFramePayload(vmafFloorWarning: unknown) {
  return {
    frame_index: 0,
    original_data_url: 'data:image/png;base64,iVBORw0KGgo=',
    convert_estimate: { vmaf_floor_warning: vmafFloorWarning },
  }
}

describe('CR2 convert fixes', () => {
  it('parses backend alias and canonical convert summary payloads', () => {
    assert.deepEqual(upscaleApiV2.parseConvertResultSummary({
      encoder: 'libsvtav1',
      estimated_ratio: 4.8,
      measured_vmaf: 94.2,
      measured_xpsnr: 41.7,
      output_bytes: 12_345,
    }), {
      input_bytes: null,
      output_bytes: 12_345,
      compression_ratio: 4.8,
      chosen_crf: null,
      vmaf_score: 94.2,
      xpsnr: 41.7,
      encoder_used: 'libsvtav1',
      bit_depth: null,
      faststart_verified: null,
      vmaf_floor_warning: null,
    })

    assert.deepEqual(upscaleApiV2.parseConvertResultSummary({
      encoder_used: 'av1_nvenc',
      compression_ratio: 5.1,
      vmaf_score: 95.4,
      xpsnr: 42.3,
      input_bytes: 61_440,
      bit_depth: 10,
    }), {
      input_bytes: 61_440,
      output_bytes: null,
      compression_ratio: 5.1,
      chosen_crf: null,
      vmaf_score: 95.4,
      xpsnr: 42.3,
      encoder_used: 'av1_nvenc',
      bit_depth: 10,
      faststart_verified: null,
      vmaf_floor_warning: null,
    })
  })

  it('maps optional probe size_bytes and rejects negative or fractional values', () => {
    const parsed = previewClient.parseProbeResponse(validProbePayload({ size_bytes: 123_456 }))
    assert.equal(parsed.ok, true)
    if (parsed.ok) assert.equal(parsed.value.sizeBytes, 123_456)

    for (const sizeBytes of [-1, 1.5]) {
      assert.equal(previewClient.parseProbeResponse(validProbePayload({ size_bytes: sizeBytes })).ok, false)
    }
  })

  it('normalizes boolean frame warnings and retains custom warning text', () => {
    const parsedWarning = previewClient.parseFrameResponse(validFramePayload(true))
    assert.equal(parsedWarning.ok, true)
    if (parsedWarning.ok) {
      assert.equal(typeof parsedWarning.value.convert_estimate?.vmaf_floor_warning, 'string')
      assert.ok(parsedWarning.value.convert_estimate?.vmaf_floor_warning)
    }

    for (const warning of [false, null]) {
      const parsed = previewClient.parseFrameResponse(validFramePayload(warning))
      assert.equal(parsed.ok, true)
      if (parsed.ok) assert.equal(parsed.value.convert_estimate?.vmaf_floor_warning, null)
    }

    const customWarning = 'Measured VMAF is below the selected floor.'
    const parsedCustom = previewClient.parseFrameResponse(validFramePayload(customWarning))
    assert.equal(parsedCustom.ok, true)
    if (parsedCustom.ok) assert.equal(parsedCustom.value.convert_estimate?.vmaf_floor_warning, customWarning)
  })

  it('keeps all four built-in presets equal on every ConvertSettings field', () => {
    const presetIds = [
      'cinema_projector',
      'max_compress_5x',
      'universal_tv_mobile',
      'rtx_turbo_gpu',
    ]
    const convertSettingsFields = [
      'preset',
      'codec',
      'bit_depth',
      'rate_mode',
      'target_vmaf',
      'target_size_mb',
      'target_size_percent',
      'crf',
      'min_vmaf_floor',
      'encoder_preference',
      'audio_mode',
      'deband',
      'denoise',
      'film_grain',
      'sharpen',
      'faststart',
    ].sort()

    const uiPresets = new Map(convertStageCard.CONVERT_PRESETS.map((preset: {
      id: string
      settings: Record<string, unknown>
    }) => [preset.id, { preset: preset.id, ...preset.settings }]))
    const defaults = upscaleTypes.CONVERT_PRESET_DEFAULTS
    const profilePresets = new Map(studioProfiles.BUILTIN_CONVERT_PROFILES.map((profile: {
      convertSettings?: { preset: string }
    }) => [profile.convertSettings?.preset, profile.convertSettings]))

    assert.deepEqual([...uiPresets.keys()].sort(), presetIds.slice().sort())
    assert.deepEqual(Object.keys(defaults).sort(), presetIds.slice().sort())
    assert.deepEqual([...profilePresets.keys()].sort(), presetIds.slice().sort())

    for (const presetId of presetIds) {
      const uiSettings = uiPresets.get(presetId)
      const defaultSettings = defaults[presetId]
      const profileSettings = profilePresets.get(presetId)
      assert.deepEqual(Object.keys(uiSettings).sort(), convertSettingsFields, `${presetId}: UI fields`)
      assert.deepEqual(uiSettings, defaultSettings, `${presetId}: UI matches defaults`)
      assert.deepEqual(profileSettings, defaultSettings, `${presetId}: profile matches defaults`)
    }
  })

  it('enables convert on a restore_only draft and preserves settings through profile round-trip', () => {
    const convertSettings = { ...upscaleTypes.CONVERT_PRESET_DEFAULTS.cinema_projector }
    const draft = {
      mode: 'restore_only',
      upscaleSettings: upscaleTypes.createDefaultUpscaleSettings(),
      restorationSettings: upscaleApiV2.DEFAULT_RESTORATION_SETTINGS_V2,
      subtitleWorkflow: upscaleTypes.createDefaultSubtitleWorkflowSettings(),
      outputSettings: { ...upscaleTypes.createDefaultOutputSettings(), output_root: 'C:\\out' },
      convertSettings,
    }
    const profile = studioProfiles.buildProfileFromDraft({
      id: 'restore-with-convert',
      name: 'Restore with convert',
      createdAt: '2026-12-30T00:00:00.000Z',
      draft,
    })

    assert.equal(profile.stages.convert, true)
    assert.deepEqual(profile.convertSettings, convertSettings)

    const restoredDraft = studioProfiles.applyProfileToDraft(profile, draft)
    assert.deepEqual(restoredDraft.convertSettings, convertSettings)
  })
})
