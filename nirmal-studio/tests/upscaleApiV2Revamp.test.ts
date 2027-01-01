import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { describe, it } from 'node:test'

import { createDefaultOutputSettings } from '../src/components/upscale/types.ts'
import {
  createUpscaleApiV2Client,
  DEFAULT_RESTORATION_SETTINGS_V2,
  parseCapabilitiesV2Response,
  parseGpuPreflightStatus,
  parseHealthV2Response,
  restoreStillImageV2,
  serializeRestorationSettings,
  validateCreateJobRequest,
  type CreateJobRequest,
  type RestorationSettingsSubset,
  type StillImageRestoreRequestV2,
} from '../src/lib/upscaleApiV2.ts'

const REVAMP_KEYS = [
  'coverage_mode', 'manual_strokes', 'face_fidelity', 'reference_frame_index', 'lora_modules', 'strict_auto_revert',
] as const

const stroke = {
  stroke_id: 's1', frame_index: 3, points: [[0.1, 0.2], [0.3, 0.4]] as Array<[number, number]>,
  radius_px: 24, erase: false, propagate_mode: 'bbox_track' as const, start_frame: 0, end_frame: 9,
}

const request = (settings: Partial<RestorationSettingsSubset> = {}): CreateJobRequest => ({
  source: { kind: 'file', path: 'F:\\Videos\\clip.mp4' },
  mode: 'restore_only',
  performance_mode: 'balanced',
  restoration_settings: { ...DEFAULT_RESTORATION_SETTINGS_V2, ...settings },
  upscale: null,
  subtitle: null,
  convert: null,
  output: { ...createDefaultOutputSettings(), output_root: 'F:\\Renders' },
})

const fields = (settings: Partial<RestorationSettingsSubset>) => (
  validateCreateJobRequest(request(settings)).map((error) => String(error.details?.field ?? error.message))
)

describe('revamp restoration fields', () => {
  it('defaults to auto spans with non-destructive verification', () => {
    assert.equal(DEFAULT_RESTORATION_SETTINGS_V2.coverage_mode, 'auto_spans')
    assert.equal(DEFAULT_RESTORATION_SETTINGS_V2.strict_auto_revert, false)
    assert.equal(DEFAULT_RESTORATION_SETTINGS_V2.face_fidelity, 0.7)
    assert.equal(DEFAULT_RESTORATION_SETTINGS_V2.reference_frame_index, null)
    assert.deepEqual(DEFAULT_RESTORATION_SETTINGS_V2.manual_strokes, [])
    assert.deepEqual(DEFAULT_RESTORATION_SETTINGS_V2.lora_modules, [])
    assert.deepEqual(validateCreateJobRequest(request()), [])
  })

  it('uses field names that nirmal-core declares', () => {
    const models = readFileSync(new URL('../../nirmal-core/nirmal/core/models_v2.py', import.meta.url), 'utf8')
    for (const key of REVAMP_KEYS) assert.match(models, new RegExp(`^    ${key}:`, 'm'), key)
  })

  it('serializes every revamp field and copies nested arrays', () => {
    const settings: RestorationSettingsSubset = {
      ...DEFAULT_RESTORATION_SETTINGS_V2,
      coverage_mode: 'manual_brush',
      manual_strokes: [stroke],
      face_fidelity: 0.25,
      reference_frame_index: 12,
      lora_modules: [{ path: 'F:\\Lora\\a.safetensors', strength: 1, enabled: true }],
      strict_auto_revert: true,
    }
    const wire = serializeRestorationSettings(settings)
    for (const key of REVAMP_KEYS) assert.deepEqual(wire[key], settings[key], key)
    assert.notEqual(wire.manual_strokes![0]!.points[0], stroke.points[0])
    assert.notEqual(wire.lora_modules![0], settings.lora_modules![0])
  })

  it('omits revamp keys for an older settings object', () => {
    const legacy: RestorationSettingsSubset = { ...DEFAULT_RESTORATION_SETTINGS_V2 }
    for (const key of REVAMP_KEYS) delete legacy[key]
    const wire = serializeRestorationSettings(legacy)
    for (const key of REVAMP_KEYS) assert.ok(!(key in wire), key)
    assert.deepEqual(validateCreateJobRequest(request(legacy)), [])
  })

  it('rejects the values nirmal-core rejects', () => {
    const invalid: Array<[Partial<RestorationSettingsSubset>, RegExp]> = [
      [{ coverage_mode: 'everything' as never }, /coverage_mode/],
      [{ face_fidelity: 1.5 }, /face_fidelity/],
      [{ reference_frame_index: -1 }, /reference_frame_index/],
      [{ strict_auto_revert: 'yes' as never }, /strict_auto_revert/],
      [{ manual_strokes: [{ ...stroke, points: [[2, 0]] }] }, /manual_strokes\[0\]/],
      [{ manual_strokes: [{ ...stroke, radius_px: 0 }] }, /manual_strokes\[0\]/],
      [{ manual_strokes: [{ ...stroke, start_frame: 9, end_frame: 1 }] }, /manual_strokes\[0\]/],
      [{ lora_modules: [{ path: 'relative.safetensors', strength: 1, enabled: true }] }, /lora_modules\[0\]/],
      [{ lora_modules: [{ path: 'F:\\Lora\\a.safetensors', strength: 3, enabled: true }] }, /lora_modules\[0\]/],
    ]
    for (const [settings, expected] of invalid) assert.match(fields(settings).join(' '), expected)
    assert.match(fields({ unknown_field: 1 } as never).join(' '), /unknown_field/)
  })
})

const preflight = {
  active_rung: 'RUNG_3_PYTORCH_CUDA_FP16',
  preferred_rung: 'RUNG_1_TENSORRT_RTX',
  cuda_available: true,
  diagnostic_cpu_fallback_allowed: false,
  diagnostic_cpu_active: false,
  device_name: 'NVIDIA GeForce RTX 4070',
  driver_version: '580.00',
  vram_total_mb: 12282,
  vram_free_mb: 10000,
  vram_tier: 'TIER_12GB_RTX4070',
  wddm_mode: 'WDDM',
  trt_rtx_available: false,
  ort_cuda_available: true,
  pynv_codec_available: false,
  degraded_reason: 'TensorRT-RTX is not installed.',
}

describe('GPU preflight on health and capabilities', () => {
  const health = {
    protocol_version: 2,
    session_id: 'session-1',
    state: 'ready',
    http_ready: true,
    processing_workers_ready: true,
    available_engine_count: 2,
    core_version: '2.0.0',
  }

  it('parses a complete preflight block', () => {
    assert.deepEqual(parseGpuPreflightStatus(preflight), preflight)
  })

  it('exposes it on health and keeps it optional', () => {
    assert.equal(parseHealthV2Response({ ...health, gpu_preflight: preflight }).gpu_preflight?.active_rung,
      'RUNG_3_PYTORCH_CUDA_FP16')
    assert.equal(parseHealthV2Response(health).gpu_preflight, undefined)
    assert.equal(parseHealthV2Response({ ...health, gpu_preflight: null }).gpu_preflight, undefined)
  })

  it('rejects unknown rungs and non-boolean flags', () => {
    assert.throws(() => parseGpuPreflightStatus({ ...preflight, active_rung: 'RUNG_9' }), /active_rung/)
    assert.throws(() => parseGpuPreflightStatus({ ...preflight, cuda_available: 'yes' }), /cuda_available/)
    assert.throws(() => parseCapabilitiesV2Response({ gpu_preflight: preflight }))
  })
})

describe('restoreStillImageV2', () => {
  const body: StillImageRestoreRequestV2 = {
    input_path: 'F:\\Videos\\photo.png',
    output_path: 'F:\\Renders\\photo_restored.png',
    performance_mode: 'balanced',
    restore_general_enabled: true,
    face_enhancement_enabled: false,
    face_backend: 'gfpgan',
    face_identity_lock_enabled: false,
    allow_non_commercial_identity_models: false,
    output_format: 'lossless',
  }
  const config = (fetchImpl: typeof fetch) => ({ baseUrl: 'http://127.0.0.1:8765', token: 'secret-token', fetchImpl })

  it('posts the body with the bearer token', async () => {
    const seen: Array<{ url: string; init: RequestInit }> = []
    const result = await restoreStillImageV2(config((async (url: unknown, init?: RequestInit) => {
      seen.push({ url: String(url), init: init! })
      return new Response(JSON.stringify({ output_path: body.output_path }))
    }) as typeof fetch), body)
    assert.equal(result.ok, true)
    assert.equal(seen[0]!.url, 'http://127.0.0.1:8765/api/v2/restore/image')
    assert.equal((seen[0]!.init.headers as Record<string, string>).Authorization, 'Bearer secret-token')
    assert.deepEqual(JSON.parse(seen[0]!.init.body as string), body)
  })

  it('validates paths before sending and never leaks the token', async () => {
    let calls = 0
    const failing = (async () => {
      calls += 1
      throw new Error('connect failed for secret-token')
    }) as typeof fetch
    const relative = await restoreStillImageV2(config(failing), { ...body, input_path: 'photo.png' })
    assert.equal(relative.ok, false)
    assert.equal(calls, 0)
    const offline = await restoreStillImageV2(config(failing), body)
    assert.equal(offline.ok, false)
    if (!offline.ok) assert.doesNotMatch(offline.error.message, /secret-token/)
  })

  it('still builds a client with the existing surface', () => {
    const client = createUpscaleApiV2Client({ baseUrl: 'http://127.0.0.1:8765', token: 't' })
    for (const method of ['createJob', 'createBatch', 'stopBatch', 'cancelBatch', 'resumeBatch'] as const) {
      assert.equal(typeof client[method], 'function')
    }
  })
})
