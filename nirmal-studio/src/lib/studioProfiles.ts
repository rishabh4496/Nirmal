/**
 * Pro Studio saved profiles and the mix-and-match mode mapping.
 *
 * Pure, SSR-safe logic only: no core calls and no UI. Custom profiles persist in
 * localStorage under `nirmal.studio.profiles.v2` with strict per-entry validation;
 * corrupt or unavailable storage falls back to an empty custom list.
 */
import type {
  OutputCodec,
  OutputContainer,
  OutputSettings,
  QualityPreset,
  SpliceMode,
  SubtitleDevice,
  SubtitleWorkflowSettings,
  UpscaleFamily,
  UpscaleMode,
  UpscaleSettings,
} from '../components/upscale/types'
import type { RestorationSettingsSubset } from './upscaleApiV2'

export const STUDIO_PROFILES_STORAGE_KEY = 'nirmal.studio.profiles.v2'
export const MAX_CUSTOM_STUDIO_PROFILES = 50
const STORAGE_SCHEMA_VERSION = 2

export const RESTORATION_MODEL_IDS = ['kiyo-v4', 'kiyo-ltx-v1.2'] as const
export type RestorationModelId = (typeof RESTORATION_MODEL_IDS)[number]

export const RESCUE_MODES = ['auto_guided', 'direct_diffusion', 'two_stage'] as const
export type RescueMode = (typeof RESCUE_MODES)[number]

export const SENSITIVITIES = ['normal', 'high'] as const
export type Sensitivity = (typeof SENSITIVITIES)[number]

export const QUANTIZATIONS = ['auto', 'fp8', 'int8', 'nf4', 'none'] as const
export type Quantization = (typeof QUANTIZATIONS)[number]

export const UPSCALE_FAMILIES: readonly UpscaleFamily[] = ['fast', 'temporal', 'generative']
export const QUALITY_PRESETS: readonly QualityPreset[] = ['fast', 'balanced', 'detail']
export const SCALE_FACTORS = [1.5, 2.0, 4.0] as const
export type ScaleFactor = (typeof SCALE_FACTORS)[number]
export const SUBTITLE_DEVICES: readonly SubtitleDevice[] = ['auto', 'cuda', 'cpu']
export const OUTPUT_CONTAINERS: readonly OutputContainer[] = ['auto', 'mkv', 'mp4']
export const OUTPUT_CODECS: readonly OutputCodec[] = ['h264', 'hevc', 'av1']
export const SPLICE_MODES: readonly SpliceMode[] = ['auto', 'smart_gop', 'full_reencode']

/** The three independent mix-and-match switches. Their combination determines the UpscaleMode. */
export interface StudioProfileStages {
  demosaic: boolean
  upscale: boolean
  subtitles: boolean
}

export type StudioStageId = keyof StudioProfileStages

export interface StudioProfile {
  id: string
  name: string
  description: string
  builtin: boolean
  createdAt: string
  stages: StudioProfileStages
  restorationModelId: RestorationModelId
  rescueMode: RescueMode
  sensitivity: Sensitivity
  quantization: Quantization
  upscaleFamily: UpscaleFamily
  /** Registry id such as `fast.span`, `fast.realplksr`, `fast.realesrgan-x4plus`, or `auto`. */
  upscaleModelId: string
  upscalePreset: QualityPreset
  scaleFactor: ScaleFactor
  subtitleDevice: SubtitleDevice
  container: OutputContainer
  codec: OutputCodec
  /** Optional so legacy saved profiles omitting spliceMode continue to load and default to 'auto'. */
  spliceMode?: SpliceMode
}

/** Draft state owned by App.tsx that a profile reads from and writes to. */
export interface StudioDraftSnapshot {
  mode: UpscaleMode
  upscaleSettings: UpscaleSettings
  restorationSettings: RestorationSettingsSubset
  subtitleWorkflow: SubtitleWorkflowSettings
  outputSettings: OutputSettings
}

const TOGGLES_BY_MODE: Readonly<Record<UpscaleMode, StudioProfileStages>> = {
  restore_only: { demosaic: true, upscale: false, subtitles: false },
  upscale_only: { demosaic: false, upscale: true, subtitles: false },
  subtitle_only: { demosaic: false, upscale: false, subtitles: true },
  restore_then_upscale: { demosaic: true, upscale: true, subtitles: false },
  restore_only_and_subtitle: { demosaic: true, upscale: false, subtitles: true },
  upscale_only_and_subtitle: { demosaic: false, upscale: true, subtitles: true },
  restore_then_upscale_and_subtitle: { demosaic: true, upscale: true, subtitles: true },
}

/**
 * Maps the three switches to the exact UpscaleMode. Returns null when every switch is off,
 * because no pipeline mode exists for an empty selection.
 */
export function resolveModeFromToggles(stages: StudioProfileStages): UpscaleMode | null {
  const { demosaic, upscale, subtitles } = stages
  if (!demosaic && !upscale && !subtitles) return null
  if (demosaic) {
    if (upscale) return subtitles ? 'restore_then_upscale_and_subtitle' : 'restore_then_upscale'
    return subtitles ? 'restore_only_and_subtitle' : 'restore_only'
  }
  if (upscale) return subtitles ? 'upscale_only_and_subtitle' : 'upscale_only'
  return 'subtitle_only'
}

/** Reverse of resolveModeFromToggles: the switch state implied by a pipeline mode. */
export function togglesFromMode(mode: UpscaleMode): StudioProfileStages {
  return { ...TOGGLES_BY_MODE[mode] }
}

/**
 * Flips one switch and returns the resulting mode. Returns null when the flip would leave
 * every switch off, so callers can keep the last active stage on.
 */
export function toggleStageInMode(mode: UpscaleMode, stage: StudioStageId): UpscaleMode | null {
  const current = togglesFromMode(mode)
  return resolveModeFromToggles({ ...current, [stage]: !current[stage] })
}

type ProfileSettings = Omit<StudioProfile, 'id' | 'name' | 'description' | 'builtin' | 'createdAt' | 'stages'>

const BUILTIN_CREATED_AT = '2026-01-01T00:00:00.000Z'

const BUILTIN_SETTINGS: ProfileSettings = {
  restorationModelId: 'kiyo-v4',
  rescueMode: 'auto_guided',
  sensitivity: 'normal',
  quantization: 'auto',
  upscaleFamily: 'fast',
  upscaleModelId: 'fast.span',
  upscalePreset: 'fast',
  scaleFactor: 4.0,
  subtitleDevice: 'auto',
  container: 'auto',
  codec: 'h264',
  spliceMode: 'auto',
}

function builtinProfile(
  id: string,
  name: string,
  description: string,
  stages: StudioProfileStages,
  overrides: Partial<ProfileSettings> = {},
): StudioProfile {
  return {
    ...BUILTIN_SETTINGS,
    ...overrides,
    id,
    name,
    description,
    builtin: true,
    createdAt: BUILTIN_CREATED_AT,
    stages: { ...stages },
  }
}

/** Curated, read-only starting points. They are never written to localStorage. */
export const BUILTIN_STUDIO_PROFILES: readonly StudioProfile[] = [
  builtinProfile(
    'builtin-demosaic-kiyo-v4',
    'Standalone Demosaic (Fast kiyo-v4)',
    'restore_only · kiyo-v4 · ~150 MB VRAM',
    { demosaic: true, upscale: false, subtitles: false },
    { restorationModelId: 'kiyo-v4' },
  ),
  builtinProfile(
    'builtin-demosaic-ltx-fp8',
    'Cinema Demosaic (LTX-2.5 22B)',
    'restore_only · kiyo-ltx-v1.2 · FP8 quantization',
    { demosaic: true, upscale: false, subtitles: false },
    { restorationModelId: 'kiyo-ltx-v1.2', quantization: 'fp8' },
  ),
  builtinProfile(
    'builtin-upscale-span-4x',
    'Standalone 4× AI Upscale (SPAN)',
    'upscale_only · fast.span · 4×',
    { demosaic: false, upscale: true, subtitles: false },
    { upscaleModelId: 'fast.span', scaleFactor: 4.0 },
  ),
  builtinProfile(
    'builtin-subtitles-en',
    'Standalone English Subtitles',
    'subtitle_only · faster-whisper-small · auto-detect → English SRT',
    { demosaic: false, upscale: false, subtitles: true },
  ),
  builtinProfile(
    'builtin-full-suite',
    'Full Restoration Suite (Demosaic + 4× + Subs)',
    'restore_then_upscale_and_subtitle · kiyo-v4 + fast.span 4× + faster-whisper-small',
    { demosaic: true, upscale: true, subtitles: true },
    { restorationModelId: 'kiyo-v4', upscaleModelId: 'fast.span', scaleFactor: 4.0 },
  ),
]

/** Applies a profile to the current draft. Settings the profile does not own are preserved. */
export function applyProfileToDraft(profile: StudioProfile, draft: StudioDraftSnapshot): StudioDraftSnapshot {
  return {
    mode: resolveModeFromToggles(profile.stages) ?? draft.mode,
    upscaleSettings: {
      ...draft.upscaleSettings,
      family: profile.upscaleFamily,
      model_id: profile.upscaleModelId,
      quality_preset: profile.upscalePreset,
      scale: { kind: 'factor', value: profile.scaleFactor },
    },
    restorationSettings: {
      ...draft.restorationSettings,
      model_id: profile.restorationModelId,
      rescue_mode: profile.rescueMode,
      sensitivity: profile.sensitivity,
      quantization: profile.quantization,
    },
    subtitleWorkflow: {
      ...draft.subtitleWorkflow,
      device: profile.subtitleDevice,
    },
    outputSettings: {
      ...draft.outputSettings,
      container: profile.container,
      codec: profile.codec,
      splice_mode: isOneOf(SPLICE_MODES, profile.spliceMode) ? profile.spliceMode : 'auto',
    },
  }
}

export interface BuildProfileInput {
  id: string
  name: string
  description?: string
  createdAt: string
  draft: StudioDraftSnapshot
}

/**
 * Captures the current draft as a custom profile. A target-size scale has no profile
 * equivalent, so it is captured as 2× (the default factor) rather than stored unrepresented.
 */
export function buildProfileFromDraft(input: BuildProfileInput): StudioProfile {
  const { draft } = input
  const scale = draft.upscaleSettings.scale
  const restorationModelId: RestorationModelId = isOneOf(RESTORATION_MODEL_IDS, draft.restorationSettings.model_id)
    ? draft.restorationSettings.model_id
    : 'kiyo-ltx-v1.2'
  const upscaleModelId = draft.upscaleSettings.model_id.trim() || 'auto'
  return {
    id: input.id,
    name: input.name.trim(),
    description: input.description ?? 'Saved from Pro Studio',
    builtin: false,
    createdAt: input.createdAt,
    stages: togglesFromMode(draft.mode),
    restorationModelId,
    rescueMode: draft.restorationSettings.rescue_mode,
    sensitivity: draft.restorationSettings.sensitivity,
    quantization: draft.restorationSettings.quantization,
    upscaleFamily: draft.upscaleSettings.family,
    upscaleModelId,
    upscalePreset: draft.upscaleSettings.quality_preset,
    scaleFactor: scale.kind === 'factor' ? scale.value : 2.0,
    subtitleDevice: draft.subtitleWorkflow.device,
    container: draft.outputSettings.container,
    codec: draft.outputSettings.codec,
    spliceMode: isOneOf(SPLICE_MODES, draft.outputSettings.splice_mode) ? draft.outputSettings.splice_mode : 'auto',
  }
}

export function createStudioProfileId(): string {
  const cryptoApi = (globalThis as { crypto?: { randomUUID?: () => string } }).crypto
  if (cryptoApi && typeof cryptoApi.randomUUID === 'function') {
    return `custom-${cryptoApi.randomUUID()}`
  }
  return `custom-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`
}

export type StudioProfileStoreResult =
  | { ok: true; profiles: StudioProfile[] }
  | { ok: false; error: string; profiles: StudioProfile[] }

/** Returns the stored custom profiles. Invalid entries are dropped; unreadable storage yields []. */
export function loadCustomProfiles(): StudioProfile[] {
  const storage = readStorage()
  if (!storage) return []
  let raw: string | null
  try {
    raw = storage.getItem(STUDIO_PROFILES_STORAGE_KEY)
  } catch {
    return []
  }
  if (!raw) return []
  let parsed: unknown
  try {
    parsed = JSON.parse(raw)
  } catch {
    return []
  }
  if (!isRecord(parsed) || parsed.schemaVersion !== STORAGE_SCHEMA_VERSION || !Array.isArray(parsed.profiles)) {
    return []
  }
  const seenIds = new Set<string>()
  const profiles: StudioProfile[] = []
  for (const entry of parsed.profiles) {
    if (!isStudioProfile(entry, true) || seenIds.has(entry.id)) continue
    seenIds.add(entry.id)
    profiles.push(entry)
    if (profiles.length >= MAX_CUSTOM_STUDIO_PROFILES) break
  }
  return profiles
}

/** Inserts or replaces a custom profile by id. Built-in profiles cannot be saved. */
export function saveCustomProfile(profile: StudioProfile): StudioProfileStoreResult {
  const current = loadCustomProfiles()
  if (!isStudioProfile(profile, true)) {
    return { ok: false, error: 'Profile is invalid and was not saved.', profiles: current }
  }
  const existingIndex = current.findIndex((candidate) => candidate.id === profile.id)
  const next = existingIndex >= 0
    ? current.map((candidate, index) => (index === existingIndex ? profile : candidate))
    : [...current, profile]
  if (next.length > MAX_CUSTOM_STUDIO_PROFILES) {
    return {
      ok: false,
      error: `Up to ${MAX_CUSTOM_STUDIO_PROFILES} custom profiles can be saved. Delete one first.`,
      profiles: current,
    }
  }
  return writeCustomProfiles(next, current)
}

/** Removes a custom profile by id. Unknown or built-in ids leave storage unchanged. */
export function deleteCustomProfile(id: string): StudioProfileStoreResult {
  const current = loadCustomProfiles()
  if (!current.some((candidate) => candidate.id === id)) {
    return { ok: true, profiles: current }
  }
  return writeCustomProfiles(current.filter((candidate) => candidate.id !== id), current)
}

function writeCustomProfiles(next: StudioProfile[], fallback: StudioProfile[]): StudioProfileStoreResult {
  const storage = readStorage()
  if (!storage) {
    return { ok: false, error: 'Local profile storage is unavailable in this session.', profiles: fallback }
  }
  try {
    storage.setItem(STUDIO_PROFILES_STORAGE_KEY, JSON.stringify({ schemaVersion: STORAGE_SCHEMA_VERSION, profiles: next }))
    return { ok: true, profiles: next }
  } catch {
    return { ok: false, error: 'Could not write profile storage. Check disk space and retry.', profiles: fallback }
  }
}

function readStorage(): Storage | null {
  try {
    const storage = (globalThis as { localStorage?: Storage }).localStorage
    return storage ?? null
  } catch {
    return null
  }
}

const LIMITS = { id: 80, name: 60, description: 200, modelId: 128, createdAt: 40 } as const

/** Strict schema check for untrusted storage data and save input. */
export function isStudioProfile(value: unknown, requireCustom: boolean): value is StudioProfile {
  if (!isRecord(value)) return false
  if (typeof value.builtin !== 'boolean') return false
  if (requireCustom && value.builtin) return false
  const stages = value.stages
  if (!isRecord(stages)) return false
  if (typeof stages.demosaic !== 'boolean' || typeof stages.upscale !== 'boolean' || typeof stages.subtitles !== 'boolean') {
    return false
  }
  if (!stages.demosaic && !stages.upscale && !stages.subtitles) return false
  return isBoundedText(value.id, LIMITS.id, 1)
    && isBoundedText(value.name, LIMITS.name, 1)
    && value.name.trim().length > 0
    && isBoundedText(value.description, LIMITS.description, 0)
    && isBoundedText(value.createdAt, LIMITS.createdAt, 1)
    && !Number.isNaN(Date.parse(value.createdAt))
    && isOneOf(RESTORATION_MODEL_IDS, value.restorationModelId)
    && isOneOf(RESCUE_MODES, value.rescueMode)
    && isOneOf(SENSITIVITIES, value.sensitivity)
    && isOneOf(QUANTIZATIONS, value.quantization)
    && isOneOf(UPSCALE_FAMILIES, value.upscaleFamily)
    && isBoundedText(value.upscaleModelId, LIMITS.modelId, 1)
    && isOneOf(QUALITY_PRESETS, value.upscalePreset)
    && isOneOf(SCALE_FACTORS, value.scaleFactor)
    && isOneOf(SUBTITLE_DEVICES, value.subtitleDevice)
    && isOneOf(OUTPUT_CONTAINERS, value.container)
    && isOneOf(OUTPUT_CODECS, value.codec)
    && (value.spliceMode === undefined || isOneOf(SPLICE_MODES, value.spliceMode))
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function isOneOf<T>(list: readonly T[], value: unknown): value is T {
  return list.some((candidate) => candidate === value)
}

function isBoundedText(value: unknown, max: number, min: number): value is string {
  return typeof value === 'string' && value.length >= min && value.length <= max
}
