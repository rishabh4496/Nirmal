import assert from 'node:assert/strict'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, it } from 'node:test'
import { createServer } from 'vite'
import {
  createDefaultOutputSettings,
  createDefaultSubtitleWorkflowSettings,
  createDefaultUpscaleSettings,
  type DraftSourceItem,
  type UpscaleMode,
} from '../src/components/upscale/types.ts'
import { DEFAULT_RESTORATION_SETTINGS_V2 } from '../src/lib/upscaleApiV2.ts'
import type { CoreConnection } from '../src/lib/coreClient.ts'
import {
  BUILTIN_STUDIO_PROFILES,
  STUDIO_PROFILES_STORAGE_KEY,
  applyProfileToDraft,
  buildProfileFromDraft,
  deleteCustomProfile,
  isStudioProfile,
  loadCustomProfiles,
  resolveModeFromToggles,
  saveCustomProfile,
  toggleStageInMode,
  togglesFromMode,
  type StudioDraftSnapshot,
  type StudioProfile,
  type StudioProfileStages,
} from '../src/lib/studioProfiles.ts'
import {
  PREVIEW_TOKEN_HEADER,
  buildPreviewFrameBody,
  parseFrameResponse,
  parseProbeResponse,
  previewFrameTimeoutMs,
  probeVideoPreview,
  redactPreviewText,
  requestPlayableMediaStream,
  renderPreviewFrame,
  unloadPreviewModels,
  type PreviewFrameRequest,
} from '../src/lib/previewClient.ts'
import type { ProStudioWorkspaceProps } from '../src/components/ProStudioWorkspace.tsx'

const ALL_MODES: readonly UpscaleMode[] = [
  'restore_only',
  'upscale_only',
  'subtitle_only',
  'restore_then_upscale',
  'restore_only_and_subtitle',
  'upscale_only_and_subtitle',
  'restore_then_upscale_and_subtitle',
]

const STORAGE_GLOBAL = 'localStorage'
const TOKEN = 'tok-secret-XYZ-9731'
const CONNECTED: CoreConnection = { connected: true, port: 52817, sessionToken: TOKEN, statusMessage: 'connected' }
const DISCONNECTED: CoreConnection = { connected: false, port: null, sessionToken: null, statusMessage: 'offline' }

const PNG_DATA_URL = 'data:image/png;base64,iVBORw0KGgo='

async function withStudioServer<T>(fn: (server: Awaited<ReturnType<typeof createServer>>) => Promise<T>): Promise<T> {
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

function installMemoryStorage(): { store: Map<string, string>; restore: () => void } {
  const store = new Map<string, string>()
  const storage = {
    get length() {
      return store.size
    },
    key: (index: number) => [...store.keys()][index] ?? null,
    getItem: (key: string) => store.get(key) ?? null,
    setItem: (key: string, value: string) => {
      store.set(key, String(value))
    },
    removeItem: (key: string) => {
      store.delete(key)
    },
    clear: () => store.clear(),
  }
  const previous = Object.getOwnPropertyDescriptor(globalThis, STORAGE_GLOBAL)
  Object.defineProperty(globalThis, STORAGE_GLOBAL, { value: storage, configurable: true, writable: true })
  return {
    store,
    restore: () => {
      if (previous) {
        Object.defineProperty(globalThis, STORAGE_GLOBAL, previous)
      } else {
        Reflect.deleteProperty(globalThis, STORAGE_GLOBAL)
      }
    },
  }
}

function withMemoryStorage(fn: (store: Map<string, string>) => void): void {
  const { store, restore } = installMemoryStorage()
  try {
    fn(store)
  } finally {
    restore()
  }
}

function draftFor(mode: UpscaleMode): StudioDraftSnapshot {
  return {
    mode,
    upscaleSettings: createDefaultUpscaleSettings(),
    restorationSettings: { ...DEFAULT_RESTORATION_SETTINGS_V2 },
    subtitleWorkflow: createDefaultSubtitleWorkflowSettings(),
    outputSettings: createDefaultOutputSettings(),
  }
}

function sampleProfile(overrides: Partial<StudioProfile> = {}): StudioProfile {
  return {
    id: 'custom-test-1',
    name: 'My Cinema Pass',
    description: 'test profile',
    builtin: false,
    createdAt: '2026-06-01T10:00:00.000Z',
    stages: { demosaic: true, upscale: true, subtitles: false },
    restorationModelId: 'kiyo-ltx-v1.2',
    rescueMode: 'two_stage',
    sensitivity: 'high',
    quantization: 'nf4',
    upscaleFamily: 'temporal',
    upscaleModelId: 'fast.realplksr',
    upscalePreset: 'balanced',
    scaleFactor: 2.0,
    subtitleDevice: 'cpu',
    container: 'mp4',
    codec: 'hevc',
    ...overrides,
  }
}

describe('studioProfiles mix-and-match mapping', () => {
  it('maps every non-empty switch combination to the exact UpscaleMode', () => {
    const cases: Array<[StudioProfileStages, UpscaleMode]> = [
      [{ demosaic: true, upscale: false, subtitles: false }, 'restore_only'],
      [{ demosaic: false, upscale: true, subtitles: false }, 'upscale_only'],
      [{ demosaic: false, upscale: false, subtitles: true }, 'subtitle_only'],
      [{ demosaic: true, upscale: true, subtitles: false }, 'restore_then_upscale'],
      [{ demosaic: true, upscale: false, subtitles: true }, 'restore_only_and_subtitle'],
      [{ demosaic: false, upscale: true, subtitles: true }, 'upscale_only_and_subtitle'],
      [{ demosaic: true, upscale: true, subtitles: true }, 'restore_then_upscale_and_subtitle'],
    ]
    assert.equal(cases.length, 7)
    for (const [stages, expected] of cases) {
      assert.equal(resolveModeFromToggles(stages), expected, JSON.stringify(stages))
    }
  })

  it('returns null when every switch is off', () => {
    assert.equal(resolveModeFromToggles({ demosaic: false, upscale: false, subtitles: false }), null)
  })

  it('reverse-maps every pipeline mode back to its switch state', () => {
    for (const mode of ALL_MODES) {
      const toggles = togglesFromMode(mode)
      assert.equal(resolveModeFromToggles(toggles), mode, mode)
    }
    assert.deepEqual(togglesFromMode('restore_then_upscale_and_subtitle'), { demosaic: true, upscale: true, subtitles: true })
    assert.deepEqual(togglesFromMode('subtitle_only'), { demosaic: false, upscale: false, subtitles: true })
  })

  it('returns a fresh toggle object so callers cannot mutate the mapping', () => {
    const toggles = togglesFromMode('restore_only')
    toggles.demosaic = false
    assert.equal(togglesFromMode('restore_only').demosaic, true)
  })

  it('flips one switch at a time and refuses to switch off the last active stage', () => {
    assert.equal(toggleStageInMode('restore_only', 'upscale'), 'restore_then_upscale')
    assert.equal(toggleStageInMode('restore_then_upscale', 'demosaic'), 'upscale_only')
    assert.equal(toggleStageInMode('upscale_only_and_subtitle', 'upscale'), 'subtitle_only')
    assert.equal(toggleStageInMode('restore_only', 'demosaic'), null)
    assert.equal(toggleStageInMode('subtitle_only', 'subtitles'), null)
  })
})

describe('studioProfiles built-in profiles', () => {
  it('ships exactly the five curated profiles with the expected pipeline and models', () => {
    assert.equal(BUILTIN_STUDIO_PROFILES.length, 5)
    const byName = new Map(BUILTIN_STUDIO_PROFILES.map((profile) => [profile.name, profile]))
    assert.equal(new Set(BUILTIN_STUDIO_PROFILES.map((profile) => profile.id)).size, 5, 'ids are unique')

    const standalone = byName.get('Standalone Demosaic (Fast kiyo-v4)')
    assert.ok(standalone)
    assert.equal(resolveModeFromToggles(standalone.stages), 'restore_only')
    assert.equal(standalone.restorationModelId, 'kiyo-v4')
    assert.match(standalone.description, /150 MB/)

    const cinema = byName.get('Cinema Demosaic (LTX-2.5 22B)')
    assert.ok(cinema)
    assert.equal(resolveModeFromToggles(cinema.stages), 'restore_only')
    assert.equal(cinema.restorationModelId, 'kiyo-ltx-v1.2')
    assert.equal(cinema.quantization, 'fp8')

    const span = byName.get('Standalone 4× AI Upscale (SPAN)')
    assert.ok(span)
    assert.equal(resolveModeFromToggles(span.stages), 'upscale_only')
    assert.equal(span.upscaleModelId, 'fast.span')
    assert.equal(span.scaleFactor, 4.0)

    const subs = byName.get('Standalone English Subtitles')
    assert.ok(subs)
    assert.equal(resolveModeFromToggles(subs.stages), 'subtitle_only')

    const suite = byName.get('Full Restoration Suite (Demosaic + 4× + Subs)')
    assert.ok(suite)
    assert.equal(resolveModeFromToggles(suite.stages), 'restore_then_upscale_and_subtitle')
    assert.equal(suite.restorationModelId, 'kiyo-v4')
    assert.equal(suite.upscaleModelId, 'fast.span')
    assert.equal(suite.scaleFactor, 4.0)

    for (const profile of BUILTIN_STUDIO_PROFILES) {
      assert.equal(profile.builtin, true)
      assert.ok(isStudioProfile(profile, false), `${profile.name} passes the strict schema`)
    }
  })

  it('applies every setting from a profile onto the draft and preserves unrelated settings', () => {
    const draft = draftFor('upscale_only')
    draft.outputSettings = { ...draft.outputSettings, output_root: 'F:\\Out' }
    draft.upscaleSettings = { ...draft.upscaleSettings, tile_size: 512 }
    const suite = BUILTIN_STUDIO_PROFILES.find((profile) => profile.id === 'builtin-full-suite')
    assert.ok(suite)

    const applied = applyProfileToDraft(suite, draft)
    assert.equal(applied.mode, 'restore_then_upscale_and_subtitle')
    assert.equal(applied.restorationSettings.model_id, 'kiyo-v4')
    assert.equal(applied.upscaleSettings.model_id, 'fast.span')
    assert.deepEqual(applied.upscaleSettings.scale, { kind: 'factor', value: 4.0 })
    assert.equal(applied.upscaleSettings.tile_size, 512, 'unrelated upscale settings are preserved')
    assert.equal(applied.outputSettings.output_root, 'F:\\Out', 'output root is preserved')
    assert.equal(applied.subtitleWorkflow.device, suite.subtitleDevice)
  })
})

describe('studioProfiles custom storage', () => {
  it('saves, loads, replaces by id, and deletes custom profiles', () => {
    withMemoryStorage((store) => {
      const profile = sampleProfile()
      const saved = saveCustomProfile(profile)
      assert.equal(saved.ok, true)
      assert.deepEqual(loadCustomProfiles(), [profile])
      assert.ok(store.has(STUDIO_PROFILES_STORAGE_KEY), 'uses the v2 storage key')

      const replaced = saveCustomProfile({ ...profile, name: 'Renamed', scaleFactor: 4.0 })
      assert.equal(replaced.ok, true)
      assert.equal(loadCustomProfiles().length, 1, 'same id replaces instead of duplicating')
      assert.equal(loadCustomProfiles()[0]?.name, 'Renamed')

      const deleted = deleteCustomProfile(profile.id)
      assert.equal(deleted.ok, true)
      assert.deepEqual(loadCustomProfiles(), [])

      const unknown = deleteCustomProfile('does-not-exist')
      assert.equal(unknown.ok, true, 'deleting an unknown id is a no-op')
    })
  })

  it('falls back to an empty list on corrupt or wrong-schema storage', () => {
    withMemoryStorage((store) => {
      store.set(STUDIO_PROFILES_STORAGE_KEY, '{not json')
      assert.deepEqual(loadCustomProfiles(), [])

      store.set(STUDIO_PROFILES_STORAGE_KEY, JSON.stringify({ schemaVersion: 1, profiles: [sampleProfile()] }))
      assert.deepEqual(loadCustomProfiles(), [])

      store.set(STUDIO_PROFILES_STORAGE_KEY, JSON.stringify({ schemaVersion: 2, profiles: 'nope' }))
      assert.deepEqual(loadCustomProfiles(), [])

      store.set(STUDIO_PROFILES_STORAGE_KEY, JSON.stringify(null))
      assert.deepEqual(loadCustomProfiles(), [])
    })
  })

  it('drops invalid and duplicate entries but keeps valid ones', () => {
    withMemoryStorage((store) => {
      const good = sampleProfile({ id: 'good-1' })
      const badEnum = { ...sampleProfile({ id: 'bad-enum' }), scaleFactor: 3 }
      const builtinFlag = { ...sampleProfile({ id: 'bad-builtin' }), builtin: true }
      const noStages = { ...sampleProfile({ id: 'bad-stages' }), stages: { demosaic: false, upscale: false, subtitles: false } }
      const duplicate = sampleProfile({ id: 'good-1', name: 'Duplicate' })
      const second = sampleProfile({ id: 'good-2', name: 'Second' })
      store.set(
        STUDIO_PROFILES_STORAGE_KEY,
        JSON.stringify({ schemaVersion: 2, profiles: [good, badEnum, builtinFlag, noStages, null, duplicate, second] }),
      )
      const loaded = loadCustomProfiles()
      assert.deepEqual(loaded.map((profile) => profile.id), ['good-1', 'good-2'])
      assert.equal(loaded[0]?.name, good.name, 'first valid entry wins over the duplicate')
    })
  })

  it('refuses to save built-in, invalid, or non-storable profiles without writing', () => {
    withMemoryStorage((store) => {
      const builtinResult = saveCustomProfile({ ...BUILTIN_STUDIO_PROFILES[0]! })
      assert.equal(builtinResult.ok, false)
      const invalidResult = saveCustomProfile({ ...sampleProfile(), scaleFactor: 3 } as unknown as StudioProfile)
      assert.equal(invalidResult.ok, false)
      const emptyNameResult = saveCustomProfile({ ...sampleProfile(), name: '   ' })
      assert.equal(emptyNameResult.ok, false)
      assert.equal(store.size, 0, 'nothing was written')
    })
  })

  it('stays SSR-safe and fail-closed when localStorage is missing or throws', () => {
    const previous = Object.getOwnPropertyDescriptor(globalThis, STORAGE_GLOBAL)
    try {
      Reflect.deleteProperty(globalThis, STORAGE_GLOBAL)
      assert.deepEqual(loadCustomProfiles(), [])
      const missing = saveCustomProfile(sampleProfile())
      assert.equal(missing.ok, false)
      if (!missing.ok) assert.match(missing.error, /unavailable/)

      Object.defineProperty(globalThis, STORAGE_GLOBAL, {
        get() {
          throw new Error('SecurityError: storage blocked')
        },
        configurable: true,
      })
      assert.deepEqual(loadCustomProfiles(), [])
    } finally {
      if (previous) {
        Object.defineProperty(globalThis, STORAGE_GLOBAL, previous)
      } else {
        Reflect.deleteProperty(globalThis, STORAGE_GLOBAL)
      }
    }
  })

  it('reports a write failure without losing the previously stored list', () => {
    const previous = Object.getOwnPropertyDescriptor(globalThis, STORAGE_GLOBAL)
    const kept = sampleProfile({ id: 'kept-1' })
    const store = new Map<string, string>([[STUDIO_PROFILES_STORAGE_KEY, JSON.stringify({ schemaVersion: 2, profiles: [kept] })]])
    Object.defineProperty(globalThis, STORAGE_GLOBAL, {
      value: {
        getItem: (key: string) => store.get(key) ?? null,
        setItem: () => {
          throw new Error('QuotaExceededError')
        },
        removeItem: () => undefined,
      },
      configurable: true,
      writable: true,
    })
    try {
      const result = saveCustomProfile(sampleProfile({ id: 'new-1' }))
      assert.equal(result.ok, false)
      assert.deepEqual(result.profiles.map((profile) => profile.id), ['kept-1'])
    } finally {
      if (previous) {
        Object.defineProperty(globalThis, STORAGE_GLOBAL, previous)
      } else {
        Reflect.deleteProperty(globalThis, STORAGE_GLOBAL)
      }
    }
  })

  it('captures a draft and re-applies it losslessly', () => {
    const source = draftFor('restore_then_upscale_and_subtitle')
    source.restorationSettings = { ...source.restorationSettings, model_id: 'kiyo-ltx-v1.2', quantization: 'nf4', sensitivity: 'high' }
    source.upscaleSettings = { ...source.upscaleSettings, model_id: 'fast.realesrgan-x4plus', scale: { kind: 'factor', value: 1.5 }, quality_preset: 'detail' }
    source.subtitleWorkflow = { ...source.subtitleWorkflow, device: 'cuda' }
    source.outputSettings = { ...source.outputSettings, container: 'mp4', codec: 'av1' }

    const captured = buildProfileFromDraft({ id: 'custom-roundtrip', name: '  Round Trip  ', createdAt: '2026-06-02T00:00:00.000Z', draft: source })
    assert.equal(captured.name, 'Round Trip', 'name is trimmed')
    assert.equal(captured.builtin, false)
    assert.ok(isStudioProfile(captured, true))

    const target = draftFor('subtitle_only')
    const applied = applyProfileToDraft(captured, target)
    assert.equal(applied.mode, 'restore_then_upscale_and_subtitle')
    assert.equal(applied.restorationSettings.model_id, 'kiyo-ltx-v1.2')
    assert.equal(applied.restorationSettings.quantization, 'nf4')
    assert.equal(applied.upscaleSettings.model_id, 'fast.realesrgan-x4plus')
    assert.deepEqual(applied.upscaleSettings.scale, { kind: 'factor', value: 1.5 })
    assert.equal(applied.upscaleSettings.quality_preset, 'detail')
    assert.equal(applied.subtitleWorkflow.device, 'cuda')
    assert.equal(applied.outputSettings.codec, 'av1')
  })

  it('captures a target-size scale as the 2× default instead of storing an unrepresentable value', () => {
    const draft = draftFor('upscale_only')
    draft.upscaleSettings = { ...draft.upscaleSettings, scale: { kind: 'target', width: 1920, height: 1080 } }
    assert.equal(buildProfileFromDraft({ id: 'custom-target', name: 'Target', createdAt: '2026-06-02T00:00:00.000Z', draft }).scaleFactor, 2.0)
  })
})

describe('previewClient', () => {
  function mockFetch(respond: (url: string, init: RequestInit) => Response | Promise<Response>) {
    const calls: Array<{ url: string; init: RequestInit }> = []
    const fetchImpl = (async (input: string | URL | Request, init?: RequestInit) => {
      const url = String(input)
      calls.push({ url, init: init ?? {} })
      return respond(url, init ?? {})
    }) as unknown as typeof fetch
    return { calls, fetchImpl }
  }

  function json(status: number, body: unknown): Response {
    return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })
  }

  const probeBody = { width: 1920, height: 1080, fps: 23.976, frame_count: 1440, duration_seconds: 60.06, codec: 'h264' }
  const frameRequest: PreviewFrameRequest = {
    path: 'F:\\Videos\\clip.mkv',
    frameIndex: 42,
    render: true,
    demosaic: { enabled: true, modelId: 'kiyo-v4', rescueMode: 'auto_guided', sensitivity: 'normal', quantization: 'auto' },
    upscale: { enabled: false, modelId: 'fast.span', family: 'fast', preset: 'fast', scaleFactor: 4 },
  }

  it('probes through POST with the token only in the Authorization Bearer header', async () => {
    const { calls, fetchImpl } = mockFetch(() => json(200, probeBody))
    const result = await probeVideoPreview(CONNECTED, 'F:\\Videos\\clip.mkv', { fetchImpl })
    assert.equal(result.ok, true)
    if (result.ok) {
      assert.equal(result.value.frameCount, 1440)
      assert.equal(result.value.fps, 23.976)
      assert.equal(result.value.codec, 'h264')
    }
    assert.equal(calls.length, 1)
    const [call] = calls
    assert.ok(call)
    assert.equal(call.url, 'http://127.0.0.1:52817/api/v1/preview/probe')
    assert.equal(call.init.method, 'POST')
    const headers = call.init.headers as Record<string, string>
    assert.equal(headers[PREVIEW_TOKEN_HEADER], `Bearer ${TOKEN}`)
    assert.equal(call.url.includes(TOKEN), false, 'token never appears in the URL')
    assert.deepEqual(JSON.parse(String(call.init.body)), { path: 'F:\\Videos\\clip.mkv' })
  })

  it('sends the snake_case frame body matching nirmal-core preview.py', async () => {
    const { calls, fetchImpl } = mockFetch(() => json(200, { frame_index: 42, original_data_url: PNG_DATA_URL, rendered_data_url: PNG_DATA_URL, render_ms: 183.4, model_used: 'kiyo-v4' }))
    const result = await renderPreviewFrame(CONNECTED, frameRequest, { fetchImpl })
    assert.equal(result.ok, true)
    if (result.ok) {
      assert.equal(result.value.frameIndex, 42)
      assert.equal(result.value.renderMs, 183.4)
      assert.equal(result.value.activeModelId, 'kiyo-v4')
      assert.equal(result.value.renderedDataUrl, PNG_DATA_URL)
    }
    const [call] = calls
    assert.ok(call)
    assert.equal(call.url, 'http://127.0.0.1:52817/api/v1/preview/frame')
    const body = JSON.parse(String(call.init.body)) as Record<string, unknown>
    assert.deepEqual(body, buildPreviewFrameBody(frameRequest))
    assert.equal(body.frame_index, 42)
    assert.equal('timestamp_seconds' in body, false, 'frame-index requests must send only one selector')
    assert.equal(body.render_mode, 'demosaic')
    assert.equal(body.restoration_model_id, 'kiyo-v4')
    assert.equal(body.upscale_model_id, 'fast.span')
  })

  it('sends only timestamp_seconds for timestamp-selected frame requests', async () => {
    const timestampRequest: PreviewFrameRequest = {
      path: frameRequest.path,
      timestampSeconds: 1.75,
      render: false,
      demosaic: frameRequest.demosaic,
      upscale: frameRequest.upscale,
    }
    const { calls, fetchImpl } = mockFetch(() => json(200, {
      frame_index: 42,
      original_data_url: PNG_DATA_URL,
      rendered_data_url: null,
      render_ms: null,
      model_used: null,
    }))

    const result = await renderPreviewFrame(CONNECTED, timestampRequest, { fetchImpl })
    assert.equal(result.ok, true)
    const [call] = calls
    assert.ok(call)
    const body = JSON.parse(String(call.init.body)) as Record<string, unknown>
    assert.equal(body.timestamp_seconds, 1.75)
    assert.equal('frame_index' in body, false, 'timestamp requests must send only one selector')
  })

  it('keeps non-native playback in preparing state until a seekable proxy is ready and supports retry', async () => {
    const { calls, fetchImpl } = mockFetch(() => json(200, {
      stream_path: '/api/v1/preview/stream/opaque-ticket',
      media_type: 'video/mp4',
      transcoded: true,
      mode: 'preparing',
      status: 'preparing',
      message: 'Preparing a seekable playback copy…',
    }))
    const result = await requestPlayableMediaStream(CONNECTED, 'F:\\Videos\\long.mkv', {
      fetchImpl,
      retry: true,
    })
    assert.equal(result.ok, true)
    if (result.ok) {
      assert.equal(result.value.status, 'preparing')
      assert.equal(result.value.mode, 'preparing')
    }
    assert.deepEqual(JSON.parse(String(calls[0]?.init.body)), {
      path: 'F:\\Videos\\long.mkv',
      retry: true,
    })
  })

  it('gives LTX preview inference its worker timeout while keeping other previews bounded', () => {
    const ltxRequest: PreviewFrameRequest = {
      ...frameRequest,
      demosaic: { ...frameRequest.demosaic, modelId: 'kiyo-ltx-v1.2' },
    }
    assert.equal(previewFrameTimeoutMs(ltxRequest), 1_260_000)
    assert.equal(previewFrameTimeoutMs(frameRequest), 90_000)
    assert.equal(previewFrameTimeoutMs({ ...ltxRequest, render: false }), 90_000)
    assert.equal(previewFrameTimeoutMs({
      ...ltxRequest,
      demosaic: { ...ltxRequest.demosaic, enabled: false },
    }), 90_000)
  })

  it('returns only the original frame when render is false', async () => {
    const { fetchImpl } = mockFetch(() => json(200, { frame_index: 7, original_data_url: PNG_DATA_URL, rendered_data_url: null, render_ms: null, active_model_id: null }))
    const result = await renderPreviewFrame(CONNECTED, { ...frameRequest, frameIndex: 7, render: false }, { fetchImpl })
    assert.equal(result.ok, true)
    if (result.ok) {
      assert.equal(result.value.renderedDataUrl, null)
      assert.equal(result.value.renderMs, null)
    }
  })

  it('fails closed without sending a request when the core is disconnected or unauthenticated', async () => {
    const unusedFetch = mockFetch(() => json(200, probeBody))
    const cases: CoreConnection[] = [
      DISCONNECTED,
      { ...CONNECTED, connected: false },
      { ...CONNECTED, sessionToken: null },
      { ...CONNECTED, port: null },
      { ...CONNECTED, port: 70000 },
    ]
    for (const connection of cases) {
      const result = await probeVideoPreview(connection, 'F:\\clip.mkv', { fetchImpl: unusedFetch.fetchImpl })
      assert.equal(result.ok, false)
      if (!result.ok) {
        assert.equal(result.code, 'disconnected')
        assert.equal(result.retryable, false)
      }
    }
    assert.equal(unusedFetch.calls.length, 0, 'no network call was attempted')
    const unload = await unloadPreviewModels(DISCONNECTED, { fetchImpl: unusedFetch.fetchImpl })
    assert.equal(unload.ok, false)
    assert.equal(unusedFetch.calls.length, 0)
  })

  it('never leaks the session token through network error messages', async () => {
    const { fetchImpl } = mockFetch(() => {
      throw new TypeError(`fetch failed for http://127.0.0.1:52817 with ${TOKEN}`)
    })
    const result = await renderPreviewFrame(CONNECTED, frameRequest, { fetchImpl })
    assert.equal(result.ok, false)
    if (!result.ok) {
      assert.equal(result.code, 'unreachable')
      assert.equal(result.retryable, true)
      assert.equal(result.message.includes(TOKEN), false)
      assert.equal(result.message.includes('52817'), false)
    }
  })

  it('redacts a server message that echoes the token', async () => {
    const { fetchImpl } = mockFetch(() => json(500, { error: { code: 'internal', message: `bad session ${TOKEN}`, retryable: false } }))
    const result = await probeVideoPreview(CONNECTED, 'F:\\clip.mkv', { fetchImpl })
    assert.equal(result.ok, false)
    if (!result.ok) {
      assert.equal(result.code, 'rejected')
      assert.equal(result.message.includes(TOKEN), false)
      assert.match(result.message, /\[redacted\]/)
    }
  })

  it('maps HTTP failures to typed, honest codes', async () => {
    const unauthorized = await probeVideoPreview(CONNECTED, 'F:\\clip.mkv', { fetchImpl: mockFetch(() => json(401, {})).fetchImpl })
    assert.equal(!unauthorized.ok && unauthorized.code, 'unauthorized')

    const missingRoute = await probeVideoPreview(CONNECTED, 'F:\\clip.mkv', { fetchImpl: mockFetch(() => new Response('nope', { status: 404 })).fetchImpl })
    assert.equal(!missingRoute.ok && missingRoute.code, 'rejected')
    assert.match(!missingRoute.ok ? missingRoute.message : '', /does not provide the instant preview endpoint/)

    const warming = await renderPreviewFrame(CONNECTED, frameRequest, {
      fetchImpl: mockFetch(() => json(503, { error: { code: 'model_not_ready', message: 'GPU model is loading', retryable: true } })).fetchImpl,
    })
    assert.equal(!warming.ok && warming.code, 'not_ready')
    assert.equal(!warming.ok && warming.retryable, true)
    assert.equal(!warming.ok && warming.message, 'GPU model is loading')
  })

  it('rejects malformed success payloads instead of trusting them', async () => {
    const notJson = await probeVideoPreview(CONNECTED, 'F:\\clip.mkv', { fetchImpl: mockFetch(() => new Response('<html>', { status: 200 })).fetchImpl })
    assert.equal(!notJson.ok && notJson.code, 'invalid_response')

    const zeroFps = await probeVideoPreview(CONNECTED, 'F:\\clip.mkv', { fetchImpl: mockFetch(() => json(200, { ...probeBody, fps: 0 })).fetchImpl })
    assert.equal(!zeroFps.ok && zeroFps.code, 'invalid_response')

    const remoteImage = await renderPreviewFrame(CONNECTED, frameRequest, {
      fetchImpl: mockFetch(() => json(200, { frame_index: 42, original_data_url: 'http://evil.example/x.png', rendered_data_url: null, render_ms: null, active_model_id: null })).fetchImpl,
    })
    assert.equal(!remoteImage.ok && remoteImage.code, 'invalid_response')
  })

  it('honours caller cancellation and timeouts with distinct codes', async () => {
    const hanging = (_url: string, init: RequestInit) =>
      new Promise<Response>((_resolve, reject) => {
        const signal = init.signal
        if (signal?.aborted) {
          reject(new DOMException('aborted', 'AbortError'))
          return
        }
        signal?.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')))
      })

    const controller = new AbortController()
    controller.abort()
    const cancelled = await renderPreviewFrame(CONNECTED, frameRequest, { fetchImpl: mockFetch(hanging).fetchImpl, signal: controller.signal })
    assert.equal(!cancelled.ok && cancelled.code, 'cancelled')

    const timedOut = await renderPreviewFrame(CONNECTED, frameRequest, { fetchImpl: mockFetch(hanging).fetchImpl, timeoutMs: 5 })
    assert.equal(!timedOut.ok && timedOut.code, 'unreachable')
    assert.match(!timedOut.ok ? timedOut.message : '', /timed out/)
  })

  it('posts unload and reports whether models were released', async () => {
    const { calls, fetchImpl } = mockFetch(() => json(200, { released: true }))
    const result = await unloadPreviewModels(CONNECTED, { fetchImpl })
    assert.deepEqual(result, { ok: true, value: { released: true } })
    assert.equal(calls[0]?.url, 'http://127.0.0.1:52817/api/v1/preview/unload')
  })

  it('validates probe and frame parsers directly', () => {
    assert.equal(parseProbeResponse(null).ok, false)
    assert.equal(parseFrameResponse({ frame_index: -1, original_data_url: PNG_DATA_URL }).ok, false)
    assert.equal(parseFrameResponse({ frame_index: 0, original_data_url: PNG_DATA_URL, render_ms: -5 }).ok, false)
    assert.equal(parseFrameResponse({ frame_index: 0, original_data_url: PNG_DATA_URL, active_model_id: 9 }).ok, false)
    const parsed = parseFrameResponse({ frame_index: 3, original_data_url: PNG_DATA_URL })
    assert.deepEqual(parsed, {
      ok: true,
      value: { frameIndex: 3, originalDataUrl: PNG_DATA_URL, renderedDataUrl: null, renderMs: null, activeModelId: null },
    })
  })

  it('redacts tokens and bearer credentials and bounds message length', () => {
    assert.equal(redactPreviewText(`x ${TOKEN} y`, TOKEN), 'x [redacted] y')
    assert.equal(redactPreviewText('Authorization: Bearer abc.def', null), 'Authorization: Bearer [redacted]')
    assert.equal(redactPreviewText('a'.repeat(400), null).length, 301)
    assert.equal(redactPreviewText('keep me', ''), 'keep me')
  })
})

describe('ProStudioWorkspace pure helpers', () => {
  it('formats HH:MM:SS.mmm timecodes and honest frame readouts', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/ProStudioWorkspace.tsx')
      assert.equal(mod.formatTimecode(0, 24), '00:00:00.000')
      assert.equal(mod.formatTimecode(36, 24), '00:00:01.500')
      assert.equal(mod.formatTimecode(90000, 30), '00:50:00.000')
      assert.equal(mod.formatTimecode(5, 0), '--:--:--.---', 'unknown fps is never guessed')
      assert.equal(mod.formatFrameReadout(12, 1440, 24), '00:00:00.500 · Frame 12 / 1439')
      assert.equal(mod.formatFrameReadout(0, null, 0), '--:--:--.--- · Frame 0 / —')
    })
  })

  it('clamps frame, split, and playback values to their safe ranges', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/ProStudioWorkspace.tsx')
      assert.equal(mod.clampFrame(-4, 100), 0)
      assert.equal(mod.clampFrame(250, 100), 100)
      assert.equal(mod.clampFrame(Number.NaN, 100), 0)
      assert.equal(mod.clampSplitPercent(-1), 0)
      assert.equal(mod.clampSplitPercent(0), 0)
      assert.equal(mod.clampSplitPercent(100), 100)
      assert.equal(mod.clampSplitPercent(101), 100)
      assert.equal(mod.clampSplitPercent(42.4), 42)
      assert.equal(mod.playbackIntervalMs(24), 100)
      assert.equal(mod.playbackIntervalMs(0), 125)
      assert.equal(mod.scaleFactorOf({ kind: 'factor', value: 1.5 }), 1.5)
      assert.equal(mod.scaleFactorOf({ kind: 'target', width: 1280, height: 720 }), 2.0)
    })
  })

  it('labels every pipeline mode from the live mix-and-match result', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/ProStudioWorkspace.tsx')
      assert.equal(mod.pipelineModeLabel('restore_only', 4), 'Standalone Demosaic')
      assert.equal(mod.pipelineModeLabel('upscale_only', 4), 'Standalone AI Upscale')
      assert.equal(mod.pipelineModeLabel('subtitle_only', 4), 'Standalone Subtitles')
      assert.equal(mod.pipelineModeLabel('restore_then_upscale', 4), 'Demosaic + 4× Upscale')
      assert.equal(mod.pipelineModeLabel('restore_only_and_subtitle', 4), 'Demosaic + Subtitles')
      assert.equal(mod.pipelineModeLabel('upscale_only_and_subtitle', 1.5), '1.5× Upscale + Subtitles')
      assert.equal(mod.pipelineModeLabel('restore_then_upscale_and_subtitle', 4), 'Demosaic + 4× Upscale + Subtitles')
    })
  })
})

describe('ProStudioWorkspace SSR markup', () => {
  const source: DraftSourceItem = { id: 'src-1', kind: 'file', path: 'F:\\Videos\\clip.mkv' }

  function propsFor(overrides: Partial<ProStudioWorkspaceProps> = {}): ProStudioWorkspaceProps {
    const noop = () => undefined
    return {
      sources: [],
      mode: 'restore_only',
      upscaleSettings: createDefaultUpscaleSettings(),
      restorationSettings: { ...DEFAULT_RESTORATION_SETTINGS_V2 },
      subtitleWorkflow: createDefaultSubtitleWorkflowSettings(),
      outputSettings: createDefaultOutputSettings(),
      connection: DISCONNECTED,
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
      onOpenQueue: noop,
      onOpenScan: noop,
      onOpenModels: noop,
      ...overrides,
    }
  }

  async function render(props: ProStudioWorkspaceProps): Promise<string> {
    return withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/ProStudioWorkspace.tsx')
      return renderToStaticMarkup(createElement(mod.ProStudioWorkspace, props))
    })
  }

  it('renders the empty drag-and-drop canvas with browse, folder, and paste controls', async () => {
    const markup = await render(propsFor())
    assert.match(markup, /pro-drop-canvas/)
    assert.match(markup, /Browse Video/)
    assert.match(markup, /Add Folder/)
    assert.match(markup, /Paste Path/)
    assert.match(markup, /tabindex="-1"/, 'hidden file input is excluded from tab order')
    assert.doesNotMatch(markup, /pro-timeline-bar/)
  })

  it('lists a folder-only selection so it can still be removed from the empty canvas', async () => {
    const folder: DraftSourceItem = { id: 'dir-1', kind: 'directory', path: 'F:\\Videos\\batch' }
    const markup = await render(propsFor({ sources: [folder] }))
    assert.match(markup, /pro-drop-canvas/, 'no single file means the empty canvas')
    assert.match(markup, /aria-label="Loaded sources"/)
    assert.match(markup, /aria-label="Remove batch"/)
    assert.match(markup, /DIR/)
  })

  it('renders the loaded monitor with timeline, render controls, and view and zoom switches', async () => {
    const markup = await render(propsFor({ sources: [source] }))
    assert.match(markup, /pro-monitor-pane/)
    assert.doesNotMatch(markup, /pro-drop-canvas/)
    assert.match(markup, /pro-timeline-bar/)
    assert.match(markup, /aria-label="Frame scrubber"/)
    assert.match(markup, /Step back one frame/)
    assert.match(markup, /Step forward one frame/)
    assert.match(markup, /⚡ Render Frame/)
    assert.match(markup, /Auto-render on scrub/)
    for (const label of ['Split', 'Side-by-Side', 'Original', 'Rendered']) {
      assert.match(markup, new RegExp(`>${label}<`), `view mode ${label}`)
    }
    for (const zoom of ['100%', '200%', '400%']) {
      assert.match(markup, new RegExp(`>${zoom}<`), `zoom ${zoom}`)
    }
    assert.match(markup, /<video/, 'native player fallback is present while the core is offline')
    assert.match(markup, /--:--:--\.--- · Frame 0 \/ —/, 'readout is honest without probe data')
  })

  it('disables Render Frame while the core is offline', async () => {
    const markup = await render(propsFor({ sources: [source] }))
    assert.match(markup, /<button[^>]*class="pro-btn-primary pro-render-btn"[^>]*disabled=""/)
  })

  it('lists every built-in and profile chip without a delete control on built-ins', async () => {
    const markup = await render(propsFor())
    for (const profile of BUILTIN_STUDIO_PROFILES) {
      assert.ok(markup.includes(profile.name), `chip ${profile.name}`)
    }
    assert.match(markup, /\+ Save Profile/)
    assert.doesNotMatch(markup, /Delete profile Standalone/)
  })

  it('renders four mix-and-match switches (Demosaic, Upscale, Subtitles, Convert & Compress)', async () => {
    const fourX = { ...createDefaultUpscaleSettings(), scale: { kind: 'factor' as const, value: 4.0 as const } }
    const markup = await render(propsFor({ sources: [source], mode: 'restore_then_upscale_and_subtitle', upscaleSettings: fourX }))
    assert.equal(markup.match(/role="switch"/g)?.length, 4)
    assert.equal(markup.match(/aria-checked="true"/g)?.length, 3)
    assert.match(markup, /aria-label="Demosaic strategy"/)
    assert.match(markup, /aria-label="Upscale scale"/)
    assert.match(markup, /aria-label="Subtitle device"/)
    assert.match(markup, />Demosaic \+ 4× Upscale \+ Subtitles</)
  })

  it('expands only the cards whose switch is on', async () => {
    const markup = await render(propsFor({ sources: [source], mode: 'restore_only' }))
    assert.equal(markup.match(/aria-checked="true"/g)?.length, 1)
    assert.match(markup, /aria-label="Demosaic strategy"/)
    assert.doesNotMatch(markup, /aria-label="Upscale scale"/)
    assert.doesNotMatch(markup, /aria-label="Subtitle device"/)
    assert.match(markup, />Standalone Demosaic</)
  })

  it('locks the last active switch so the mode can never become empty', async () => {
    const markup = await render(propsFor({ sources: [source], mode: 'subtitle_only' }))
    assert.match(markup, /aria-label="Subtitles switch"[^>]*disabled=""/)
    assert.doesNotMatch(markup, /aria-label="Demosaic switch"[^>]*disabled=""/)
    assert.match(markup, />Standalone Subtitles</)
  })

  it('gates Start Processing to exactly one file and sizes the batch button from the loaded count', async () => {
    const single = await render(propsFor({ sources: [source] }))
    assert.match(single, /<button[^>]*class="pro-start-btn"(?![^>]*disabled)[^>]*>/)
    assert.match(single, /Submit Batch \(1\)/)

    const batch = await render(propsFor({ sources: [source, { ...source, id: 'src-2', path: 'F:\\Videos\\b.mp4' }] }))
    assert.match(batch, /<button[^>]*class="pro-start-btn"[^>]*disabled=""/)
    assert.match(batch, /Submit Batch \(2\)/)
  })

  it('shows the submit blocker as the single footer hint', async () => {
    const markup = await render(propsFor({ sources: [source], canSubmit: false, submitBlocker: 'Pick an output folder first.' }))
    assert.match(markup, /Pick an output folder first\./)
  })

  it('describes localized-only blur removal on the Remove Blur control and normalizes picked ROI boxes', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/ProStudioWorkspace.tsx')
      const markup = renderToStaticMarkup(createElement(mod.ProStudioWorkspace, propsFor({ sources: [source] })))
      assert.match(markup, /Remove Blur/)
      assert.match(markup, /localized smudged \/ prior-demosaiced or blurred regions/i)
      assert.deepEqual(
        mod.normalizedRoiBoxFromHighlight({
          box: [100, 50, 300, 250],
          frameWidth: 1000,
          frameHeight: 500,
        }),
        [0.1, 0.1, 0.2, 0.4],
      )
      assert.equal(
        mod.normalizedRoiBoxFromHighlight({
          box: null,
          frameWidth: 1000,
          frameHeight: 500,
        }),
        null,
      )
      assert.deepEqual(
        mod.manualSmudgeBoxFromPoint(0.5, 0.5, 1000, 500),
        [360, 180, 640, 320],
      )
      const smudgeTimeout = previewFrameTimeoutMs({
        path: 'F:\\Videos\\clip.mkv',
        frameIndex: 5,
        render: true,
        demosaic: { enabled: false, modelId: 'kiyo-ltx-v1.2', rescueMode: 'auto_guided', sensitivity: 'normal', quantization: 'auto' },
        upscale: { enabled: false, modelId: 'fast.span', family: 'fast', preset: 'fast', scaleFactor: 4 },
        blurRescue: { enabled: true, backend: 'auto' },
      })
      assert.equal(smudgeTimeout, 1_260_000)
      const bodyWithRescue = buildPreviewFrameBody({
        path: 'F:\\Videos\\clip.mkv',
        frameIndex: 5,
        render: true,
        demosaic: { enabled: false, modelId: 'kiyo-ltx-v1.2', rescueMode: 'two_stage', sensitivity: 'normal', quantization: 'auto' },
        upscale: { enabled: false, modelId: 'fast.span', family: 'fast', preset: 'fast', scaleFactor: 4 },
        blurRescue: { enabled: true, backend: 'auto' },
      })
      assert.equal(bodyWithRescue.rescue_mode, 'two_stage')
    })
  })
})
