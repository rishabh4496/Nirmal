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
  type OutputSettings,
} from '../src/components/upscale/types.ts'
import {
  DEFAULT_RESTORATION_SETTINGS_V2,
  parseJobSnapshotV2,
  serializeOutputSettings,
  validateOutputSettings,
} from '../src/lib/upscaleApiV2.ts'
import * as upscaleApiV2 from '../src/lib/upscaleApiV2.ts'
import {
  BUILTIN_STUDIO_PROFILES,
  STUDIO_PROFILES_STORAGE_KEY,
  applyProfileToDraft,
  buildProfileFromDraft,
  isStudioProfile,
  loadCustomProfiles,
  saveCustomProfile,
  type StudioDraftSnapshot,
  type StudioProfile,
} from '../src/lib/studioProfiles.ts'
import type { CoreConnection } from '../src/lib/coreClient.ts'
import type { ProStudioWorkspaceProps } from '../src/components/ProStudioWorkspace.tsx'

const STORAGE_GLOBAL = 'localStorage'
const DISCONNECTED: CoreConnection = { connected: false, port: null, sessionToken: null, statusMessage: 'offline' }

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

function withMemoryStorage(fn: (store: Map<string, string>) => void): void {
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
  try {
    fn(store)
  } finally {
    if (previous) {
      Object.defineProperty(globalThis, STORAGE_GLOBAL, previous)
    } else {
      Reflect.deleteProperty(globalThis, STORAGE_GLOBAL)
    }
  }
}

function makeOutput(overrides: Partial<OutputSettings> = {}): OutputSettings {
  return {
    output_root: 'F:\\Out',
    temp_root: null,
    container: 'auto',
    codec: 'h264',
    quality: 'same_as_source',
    overwrite: 'reject',
    color_policy: 'sdr_bt709_only',
    ...overrides,
  }
}

function draftFor(outputOverrides: Partial<OutputSettings> = {}): StudioDraftSnapshot {
  return {
    mode: 'restore_only',
    upscaleSettings: createDefaultUpscaleSettings(),
    restorationSettings: { ...DEFAULT_RESTORATION_SETTINGS_V2 },
    subtitleWorkflow: createDefaultSubtitleWorkflowSettings(),
    outputSettings: { ...createDefaultOutputSettings(), ...outputOverrides },
  }
}

function legacyProfile(overrides: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    id: 'custom-legacy-1',
    name: 'Legacy Profile',
    description: 'saved before splice_mode existed',
    builtin: false,
    createdAt: '2026-05-01T10:00:00.000Z',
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
    container: 'mkv',
    codec: 'h264',
    ...overrides,
  }
}

function proStudioProps(overrides: Partial<ProStudioWorkspaceProps> = {}): ProStudioWorkspaceProps {
  const noop = () => undefined
  const source: DraftSourceItem = { id: 'src-1', kind: 'file', path: 'F:\\Videos\\clip.mkv' }
  return {
    sources: [source],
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
    ...overrides,
  }
}

describe('splice_mode serialization and validation', () => {
  it('defaults createDefaultOutputSettings().splice_mode to auto', () => {
    assert.equal(createDefaultOutputSettings().splice_mode, 'auto')
  })

  it('omits splice_mode when undefined or auto', () => {
    const omitted = serializeOutputSettings(makeOutput())
    assert.equal(Object.hasOwn(omitted, 'splice_mode'), false)

    const auto = serializeOutputSettings(makeOutput({ splice_mode: 'auto' }))
    assert.equal(Object.hasOwn(auto, 'splice_mode'), false)
  })

  it('includes explicit smart_gop and full_reencode values', () => {
    const smart = serializeOutputSettings(makeOutput({ splice_mode: 'smart_gop' }))
    assert.equal(smart.splice_mode, 'smart_gop')

    const full = serializeOutputSettings(makeOutput({ splice_mode: 'full_reencode' }))
    assert.equal(full.splice_mode, 'full_reencode')
  })

  it('rejects unknown splice_mode values in both validator and serializer', () => {
    const invalid = makeOutput({ splice_mode: 'bogus_mode' as OutputSettings['splice_mode'] })
    const errors = validateOutputSettings(invalid)
    assert.ok(errors.some((error) => error.details?.field === 'output.splice_mode'))
    assert.throws(() => serializeOutputSettings(invalid), /splice_mode/)
  })

  it('parses optional truthful splice summary fields without breaking legacy job snapshots', () => {
    const legacy = parseJobSnapshotV2({
      job_id: 'job-legacy',
      state: 'completed',
      metrics: { elapsed_seconds: 12 },
    })
    assert.equal(legacy.job_id, 'job-legacy')
    assert.equal('splice_summary' in legacy, false)

    const enriched = parseJobSnapshotV2({
      job_id: 'job-smart',
      state: 'completed',
      packet_copied_frame_count: 144,
      reencoded_frame_count: 36,
      clean_passthrough_packet_copied: true,
      fallback_reasons: [],
    })
    assert.deepEqual(enriched.splice_summary, {
      packet_copied_frame_count: 144,
      reencoded_frame_count: 36,
      clean_passthrough_packet_copied: true,
      fallback_reasons: [],
    })

    const nested = parseJobSnapshotV2({
      job_id: 'job-nested',
      state: 'completed',
      assembly: {
        packet_copied_frame_count: 0,
        reencoded_frame_count: 180,
        clean_passthrough_packet_copied: false,
        fallback_reasons: ['codec_mismatch'],
      },
    })
    assert.deepEqual(nested.splice_summary, {
      packet_copied_frame_count: 0,
      reencoded_frame_count: 180,
      clean_passthrough_packet_copied: false,
      fallback_reasons: ['codec_mismatch'],
    })

    const nestedMetricsAssembly = parseJobSnapshotV2({
      job_id: 'job-metrics-assembly',
      state: 'completed',
      metrics: {
        assembly: {
          packet_copied_frame_count: 192,
          reencoded_frame_count: 48,
          clean_passthrough_packet_copied: true,
          fallback_reasons: [],
        },
      },
    })
    assert.deepEqual(nestedMetricsAssembly.splice_summary, {
      packet_copied_frame_count: 192,
      reencoded_frame_count: 48,
      clean_passthrough_packet_copied: true,
      fallback_reasons: [],
    })

    const parseSplice = (upscaleApiV2 as Record<string, unknown>).parseSpliceAssemblySummary
    assert.equal(typeof parseSplice, 'function')
    assert.throws(
      () => (parseSplice as (value: unknown) => unknown)({ packet_copied_frame_count: -5 }),
      /packet_copied_frame_count/,
    )
    assert.throws(
      () => (parseSplice as (value: unknown) => unknown)({ clean_passthrough_packet_copied: 'yes' }),
      /clean_passthrough_packet_copied/,
    )
    assert.throws(
      () => (parseSplice as (value: unknown) => unknown)({ fallback_reasons: [42] }),
      /fallback_reasons/,
    )
  })
})

describe('studioProfiles spliceMode compatibility', () => {
  it('loads legacy profiles missing spliceMode and defaults them to auto on apply', () => {
    withMemoryStorage((store) => {
      const legacy = legacyProfile()
      store.set(
        STUDIO_PROFILES_STORAGE_KEY,
        JSON.stringify({ schemaVersion: 2, profiles: [legacy] }),
      )
      const loaded = loadCustomProfiles()
      assert.equal(loaded.length, 1)
      assert.equal(loaded[0]?.id, 'custom-legacy-1')

      const applied = applyProfileToDraft(loaded[0]!, draftFor({ splice_mode: 'smart_gop' }))
      assert.equal(applied.outputSettings.splice_mode, 'auto')
    })
  })

  it('round-trips explicit spliceMode values and rejects invalid stored values', () => {
    withMemoryStorage((store) => {
      const captured = buildProfileFromDraft({
        id: 'custom-smart-1',
        name: 'Smart GOP Profile',
        createdAt: '2026-06-05T10:00:00.000Z',
        draft: draftFor({ splice_mode: 'smart_gop' }),
      })
      assert.equal(captured.spliceMode, 'smart_gop')
      assert.equal(saveCustomProfile(captured).ok, true)

      const loaded = loadCustomProfiles()
      assert.equal(loaded[0]?.spliceMode, 'smart_gop')
      assert.equal(applyProfileToDraft(loaded[0]!, draftFor({ splice_mode: 'full_reencode' })).outputSettings.splice_mode, 'smart_gop')

      const fullCaptured = buildProfileFromDraft({
        id: 'custom-full-1',
        name: 'Full Re-encode Profile',
        createdAt: '2026-06-06T10:00:00.000Z',
        draft: draftFor({ splice_mode: 'full_reencode' }),
      })
      assert.equal(saveCustomProfile(fullCaptured).ok, true)
      assert.equal(loadCustomProfiles().find((p) => p.id === 'custom-full-1')?.spliceMode, 'full_reencode')

      const invalid = legacyProfile({ id: 'custom-bad-splice', spliceMode: 'unsupported' })
      assert.equal(isStudioProfile(invalid, true), false)
      store.set(
        STUDIO_PROFILES_STORAGE_KEY,
        JSON.stringify({ schemaVersion: 2, profiles: [invalid] }),
      )
      assert.deepEqual(loadCustomProfiles(), [])
    })

    for (const builtin of BUILTIN_STUDIO_PROFILES) {
      assert.equal((builtin as StudioProfile & { spliceMode?: string }).spliceMode, 'auto')
    }
  })
})

describe('Smart Splicing SSR markup', () => {
  it('renders #nirmal-splice-mode with all 3 options, helper copy, mode note, and truthful readout in OutputPreflightPanel', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/upscale/OutputPreflightPanel.tsx')

      const restoreMarkup = renderToStaticMarkup(createElement(mod.OutputPreflightPanel, {
        settings: createDefaultOutputSettings(),
        preflightChecks: [],
        mode: 'restore_only',
        onSettingsChange: () => undefined,
      }))
      assert.match(restoreMarkup, /id="nirmal-splice-mode"/)
      assert.match(restoreMarkup, /Smart Splicing/)
      assert.match(restoreMarkup, /value="auto"[^>]*>Auto \(Smart GOP with safe fallback\)</)
      assert.match(restoreMarkup, /value="smart_gop"[^>]*>Smart GOP only \(fail if ineligible\)</)
      assert.match(restoreMarkup, /value="full_reencode"[^>]*>Full re-encode</)
      assert.match(restoreMarkup, /Stream-copies untouched clean GOPs bit-exact on Demosaic \/ Restore modes; upscaling feeds lossless RGB24 directly\./)
      assert.doesNotMatch(restoreMarkup, /Zero-Intermediate Direct RGB24 Feed/)

      const bothMarkup = renderToStaticMarkup(createElement(mod.OutputPreflightPanel, {
        settings: { ...createDefaultOutputSettings(), splice_mode: 'smart_gop' },
        preflightChecks: [],
        mode: 'restore_then_upscale',
        spliceSummary: {
          packet_copied_frame_count: 120,
          reencoded_frame_count: 24,
          clean_passthrough_packet_copied: true,
          fallback_reasons: [],
        },
        onSettingsChange: () => undefined,
      }))
      assert.match(bothMarkup, /Zero-Intermediate Direct RGB24 Feed/)
      assert.match(bothMarkup, /zero intermediate encode/i)
      assert.match(bothMarkup, /120/)
      assert.match(bothMarkup, /24/)
      assert.match(bothMarkup, /Bit-exact packet copy/)

      const upscaleOnlyMarkup = renderToStaticMarkup(createElement(mod.OutputPreflightPanel, {
        settings: createDefaultOutputSettings(),
        preflightChecks: [],
        mode: 'upscale_only',
        onSettingsChange: () => undefined,
      }))
      assert.match(upscaleOnlyMarkup, /Zero-Intermediate Direct RGB24 Feed/)
    })
  })

  it('renders #nirmal-splice-mode with all 3 options and honest mode note in ProStudioWorkspace', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/ProStudioWorkspace.tsx')

      const restoreMarkup = renderToStaticMarkup(createElement(
        mod.ProStudioWorkspace,
        proStudioProps({ mode: 'restore_only' }),
      ))
      assert.match(restoreMarkup, /id="nirmal-splice-mode"/)
      assert.match(restoreMarkup, /Smart Splicing/)
      assert.match(restoreMarkup, /value="auto"[^>]*>Auto \(Smart GOP with safe fallback\)</)
      assert.match(restoreMarkup, /value="smart_gop"[^>]*>Smart GOP only \(fail if ineligible\)</)
      assert.match(restoreMarkup, /value="full_reencode"[^>]*>Full re-encode</)
      assert.match(restoreMarkup, /Stream-copies untouched clean GOPs bit-exact on Demosaic \/ Restore modes; upscaling feeds lossless RGB24 directly\./)

      const bothMarkup = renderToStaticMarkup(createElement(
        mod.ProStudioWorkspace,
        proStudioProps({ mode: 'restore_then_upscale' }),
      ))
      assert.match(bothMarkup, /Zero-Intermediate Direct RGB24 Feed/)
      assert.match(bothMarkup, /zero intermediate encode/i)
    })
  })
})
