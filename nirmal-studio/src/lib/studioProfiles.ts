/**
 * Pro Studio saved profiles and the mix-and-match mode mapping.
 *
 * Pure, SSR-safe logic only: no core calls and no UI. Custom profiles persist in
 * localStorage under `nirmal.studio.profiles.v2` with strict per-entry validation;
 * corrupt or unavailable storage falls back to an empty custom list.
 */
import type {
  ConvertAudioMode,
  ConvertDenoiseMode,
  ConvertEncoderPreference,
  ConvertPreset,
  ConvertRateMode,
  ConvertSettings,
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
import type {
  CapabilitiesV2Response,
  ModelDescriptorV2,
  RestorationSettingsSubset,
} from './upscaleApiV2'

export const STUDIO_PROFILES_STORAGE_KEY = 'nirmal.studio.profiles.v2'
export const MAX_CUSTOM_STUDIO_PROFILES = 50
const STORAGE_SCHEMA_VERSION = 2

export const RESTORATION_MODEL_IDS = ['kiyo-v4', 'kiyo-ltx-v1.2'] as const
export type RestorationModelId = (typeof RESTORATION_MODEL_IDS)[number]

/** API v2 readiness snapshot used by model selectors. `models` comes from /api/v2/models. */
export type CapabilitiesV2Snapshot = Pick<CapabilitiesV2Response, 'pipeline'> & {
  models?: readonly Pick<ModelDescriptorV2, 'model_id' | 'family' | 'selectable'>[]
}

export type ReadyModelIds = {
  restoration: string[]
  upscale: string[]
}

const PREFERRED_RESTORATION_MODEL_IDS = ['kiyo-v4', 'kiyo-ltx-v1.2'] as const
const PREFERRED_UPSCALE_MODEL_IDS = ['fast.span', 'fast.realplksr', 'fast.realesrgan-x4plus'] as const

/**
 * Selects a ready restoration model without overriding a user selection or a
 * current model that is already in the installed-and-ready list.
 */
export function resolveReadyRestorationModel(
  currentModelId: string,
  availableModels: readonly string[] | null | undefined,
  explicitUserSelection: boolean,
): string {
  if (explicitUserSelection) return currentModelId
  const readyModels = cleanModelIds(availableModels)
  if (readyModels.includes(currentModelId)) return currentModelId
  return PREFERRED_RESTORATION_MODEL_IDS.find((modelId) => readyModels.includes(modelId))
    ?? readyModels[0]
    ?? currentModelId
}

/**
 * Selects a ready upscale model without overriding a user selection or a
 * current model that is already in the installed-and-ready list.
 */
export function resolveReadyUpscaleModel(
  currentModelId: string,
  availableModels: readonly string[] | null | undefined,
  explicitUserSelection: boolean,
): string {
  if (explicitUserSelection) return currentModelId
  const readyModels = cleanModelIds(availableModels)
  if (readyModels.includes(currentModelId)) return currentModelId
  return PREFERRED_UPSCALE_MODEL_IDS.find((modelId) => readyModels.includes(modelId))
    ?? readyModels[0]
    ?? currentModelId
}

/** Extracts ready restoration IDs from mode readiness and selectable upscale IDs from the model list. */
export function extractReadyModelIds(capabilities: CapabilitiesV2Snapshot | null | undefined): ReadyModelIds {
  if (!capabilities) return { restoration: [], upscale: [] }

  const restoration = new Set<string>()
  const modes = capabilities.pipeline.modes
  if (modes) {
    for (const mode of Object.values(modes)) {
      for (const modelId of cleanModelIds(mode.restoration_models_ready)) restoration.add(modelId)
    }
  }

  const upscale = new Set<string>()
  for (const model of capabilities.models ?? []) {
    if (model.selectable && typeof model.model_id === 'string' && model.model_id.trim()) {
      upscale.add(model.model_id.trim())
    }
  }

  // Newer capability producers expose these IDs directly; keep support for
  // that shape so callers can use one snapshot without a parallel model list.
  const rawPipeline = capabilities.pipeline as unknown as Record<string, unknown>
  for (const modelId of cleanModelIds(rawPipeline.upscale_models_ready)) upscale.add(modelId)
  const rawComponents = rawPipeline.components
  if (isRecord(rawComponents) && isRecord(rawComponents.upscale)) {
    for (const modelId of cleanModelIds(rawComponents.upscale.verified_models)) upscale.add(modelId)
    for (const modelId of cleanModelIds(rawComponents.upscale.models_ready)) upscale.add(modelId)
  }

  return { restoration: [...restoration], upscale: [...upscale] }
}

function cleanModelIds(modelIds: unknown): string[] {
  if (!Array.isArray(modelIds)) return []
  const unique = new Set<string>()
  for (const modelId of modelIds) {
    if (typeof modelId === 'string' && modelId.trim()) unique.add(modelId.trim())
  }
  return [...unique]
}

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
const CONVERT_PRESETS: readonly ConvertPreset[] = [
  'cinema_projector',
  'max_compress_5x',
  'universal_tv_mobile',
  'rtx_turbo_gpu',
  'custom',
]
const CONVERT_RATE_MODES: readonly ConvertRateMode[] = ['target_vmaf', 'target_size', 'crf']
const CONVERT_ENCODER_PREFS: readonly ConvertEncoderPreference[] = ['auto', 'nvenc', 'cpu']
const CONVERT_AUDIO_MODES: readonly ConvertAudioMode[] = ['copy', 'aac_192k', 'opus_128k']
const CONVERT_DENOISE_MODES: readonly ConvertDenoiseMode[] = ['off', 'light_hqdn3d', 'vulkan_nlmeans']

/** The independent mix-and-match switches. Their combination determines the UpscaleMode. */
export interface StudioProfileStages {
  demosaic: boolean
  upscale: boolean
  subtitles: boolean
  convert?: boolean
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
  /** Optional perceptual converter settings; legacy profiles omit this field. */
  convertSettings?: ConvertSettings
}

/** Draft state owned by App.tsx that a profile reads from and writes to. */
export interface StudioDraftSnapshot {
  mode: UpscaleMode
  upscaleSettings: UpscaleSettings
  restorationSettings: RestorationSettingsSubset
  subtitleWorkflow: SubtitleWorkflowSettings
  outputSettings: OutputSettings
  convertSettings?: ConvertSettings
}

const TOGGLES_BY_MODE: Readonly<Record<UpscaleMode, StudioProfileStages>> = {
  restore_only: { demosaic: true, upscale: false, subtitles: false },
  upscale_only: { demosaic: false, upscale: true, subtitles: false },
  subtitle_only: { demosaic: false, upscale: false, subtitles: true },
  restore_then_upscale: { demosaic: true, upscale: true, subtitles: false },
  restore_only_and_subtitle: { demosaic: true, upscale: false, subtitles: true },
  upscale_only_and_subtitle: { demosaic: false, upscale: true, subtitles: true },
  restore_then_upscale_and_subtitle: { demosaic: true, upscale: true, subtitles: true },
  convert_only: { demosaic: false, upscale: false, subtitles: false, convert: true },
  convert_and_subtitle: { demosaic: false, upscale: false, subtitles: true, convert: true },
}

/**
 * Maps the stage switches to the exact UpscaleMode. Returns null when every switch is off.
 * Pairing convert with demosaic/upscale preserves the primary mode so convert attaches as post-compression.
 */
export function resolveModeFromToggles(stages: StudioProfileStages): UpscaleMode | null {
  const { demosaic, upscale, subtitles, convert = false } = stages
  if (!demosaic && !upscale && !subtitles && !convert) return null
  if (demosaic) {
    if (upscale) return subtitles ? 'restore_then_upscale_and_subtitle' : 'restore_then_upscale'
    return subtitles ? 'restore_only_and_subtitle' : 'restore_only'
  }
  if (upscale) return subtitles ? 'upscale_only_and_subtitle' : 'upscale_only'
  if (convert) return subtitles ? 'convert_and_subtitle' : 'convert_only'
  return 'subtitle_only'
}

export const resolveModeFromStages = resolveModeFromToggles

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

/**
 * Built-in perceptual converter profiles. Kept separate from BUILTIN_STUDIO_PROFILES so
 * existing consumers/tests expecting the 5 restoration/upscale/subtitle entries stay intact.
 */
export const BUILTIN_CONVERT_PROFILES: readonly StudioProfile[] = [
  builtinProfile(
    'cinema-projector-av1',
    'Cinema Projector (AV1 10-bit)',
    'convert_only · AV1 10-bit · VMAF 95.0 · faststart',
    { demosaic: false, upscale: false, subtitles: false, convert: true },
    {
      codec: 'av1',
      convertSettings: {
        preset: 'cinema_projector',
        codec: 'av1',
        bit_depth: 10,
        rate_mode: 'target_vmaf',
        target_vmaf: 95.0,
        target_size_mb: null,
        target_size_percent: null,
        crf: null,
        min_vmaf_floor: 93.0,
        encoder_preference: 'auto',
        audio_mode: 'aac_192k',
        deband: false,
        denoise: 'off',
        film_grain: 0,
        sharpen: 0,
        faststart: true,
      },
    },
  ),
  builtinProfile(
    'max-compress-5x',
    'Max Compress 5× (AV1 10-bit)',
    'convert_only · AV1 10-bit · 20% target size · deband + film grain 8',
    { demosaic: false, upscale: false, subtitles: false, convert: true },
    {
      codec: 'av1',
      convertSettings: {
        preset: 'max_compress_5x',
        codec: 'av1',
        bit_depth: 10,
        rate_mode: 'target_size',
        target_vmaf: 95.0,
        target_size_mb: null,
        target_size_percent: 20,
        crf: null,
        min_vmaf_floor: 93.0,
        encoder_preference: 'auto',
        audio_mode: 'aac_192k',
        deband: true,
        denoise: 'off',
        film_grain: 8,
        sharpen: 0,
        faststart: true,
      },
    },
  ),
  builtinProfile(
    'universal-tv-mobile-hevc',
    'Universal TV & Mobile (HEVC 10-bit)',
    'convert_only · HEVC 10-bit (hvc1) · VMAF 95.0 · faststart',
    { demosaic: false, upscale: false, subtitles: false, convert: true },
    {
      codec: 'hevc',
      convertSettings: {
        preset: 'universal_tv_mobile',
        codec: 'hevc',
        bit_depth: 10,
        rate_mode: 'target_vmaf',
        target_vmaf: 95.0,
        target_size_mb: null,
        target_size_percent: null,
        crf: null,
        min_vmaf_floor: 93.0,
        encoder_preference: 'auto',
        audio_mode: 'aac_192k',
        deband: false,
        denoise: 'off',
        film_grain: 0,
        sharpen: 0,
        faststart: true,
      },
    },
  ),
  builtinProfile(
    'rtx-turbo-gpu',
    'RTX Turbo GPU (AV1 NVENC)',
    'convert_only · AV1 10-bit · NVENC · VMAF 94.0',
    { demosaic: false, upscale: false, subtitles: false, convert: true },
    {
      codec: 'av1',
      convertSettings: {
        preset: 'rtx_turbo_gpu',
        codec: 'av1',
        bit_depth: 10,
        rate_mode: 'target_vmaf',
        target_vmaf: 94.0,
        target_size_mb: null,
        target_size_percent: null,
        crf: null,
        min_vmaf_floor: 93.0,
        encoder_preference: 'nvenc',
        audio_mode: 'aac_192k',
        deband: false,
        denoise: 'off',
        film_grain: 0,
        sharpen: 0,
        faststart: true,
      },
    },
  ),
]

/** Applies a profile to the current draft. Settings the profile does not own are preserved. */
export function applyProfileToDraft(profile: StudioProfile, draft: StudioDraftSnapshot): StudioDraftSnapshot {
  const nextConvertSettings = profile.convertSettings
    ? { ...profile.convertSettings }
    : draft.convertSettings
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
      face_identity_lock_enabled: false,
      allow_non_commercial_identity_models: false,
      reference_face_path: null,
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
    ...(nextConvertSettings === undefined ? {} : { convertSettings: nextConvertSettings }),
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
    stages: {
      ...togglesFromMode(draft.mode),
      ...(draft.convertSettings ? { convert: true } : {}),
    },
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
    ...(draft.convertSettings === undefined ? {} : { convertSettings: { ...draft.convertSettings } }),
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
    profiles.push(toStoredCustomProfile(entry))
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
  const safeProfile = toStoredCustomProfile(profile)
  const existingIndex = current.findIndex((candidate) => candidate.id === safeProfile.id)
  const next = existingIndex >= 0
    ? current.map((candidate, index) => (index === existingIndex ? safeProfile : candidate))
    : [...current, safeProfile]
  if (next.length > MAX_CUSTOM_STUDIO_PROFILES) {
    return {
      ok: false,
      error: `Up to ${MAX_CUSTOM_STUDIO_PROFILES} custom profiles can be saved. Delete one first.`,
      profiles: current,
    }
  }
  return writeCustomProfiles(next, current)
}

function toStoredCustomProfile(profile: StudioProfile): StudioProfile {
  const convert = profile.convertSettings
  return {
    id: profile.id,
    name: profile.name,
    description: profile.description,
    builtin: false,
    createdAt: profile.createdAt,
    stages: {
      demosaic: profile.stages.demosaic,
      upscale: profile.stages.upscale,
      subtitles: profile.stages.subtitles,
      ...(profile.stages.convert === undefined ? {} : { convert: profile.stages.convert }),
    },
    restorationModelId: profile.restorationModelId,
    rescueMode: profile.rescueMode,
    sensitivity: profile.sensitivity,
    quantization: profile.quantization,
    upscaleFamily: profile.upscaleFamily,
    upscaleModelId: profile.upscaleModelId,
    upscalePreset: profile.upscalePreset,
    scaleFactor: profile.scaleFactor,
    subtitleDevice: profile.subtitleDevice,
    container: profile.container,
    codec: profile.codec,
    ...(profile.spliceMode === undefined ? {} : { spliceMode: profile.spliceMode }),
    ...(convert === undefined
      ? {}
      : {
          convertSettings: {
            preset: convert.preset,
            codec: convert.codec,
            bit_depth: convert.bit_depth,
            rate_mode: convert.rate_mode,
            target_vmaf: convert.target_vmaf,
            target_size_mb: convert.target_size_mb,
            target_size_percent: convert.target_size_percent,
            crf: convert.crf,
            min_vmaf_floor: convert.min_vmaf_floor,
            encoder_preference: convert.encoder_preference,
            audio_mode: convert.audio_mode,
            deband: convert.deband,
            denoise: convert.denoise,
            film_grain: convert.film_grain,
            sharpen: convert.sharpen,
            faststart: convert.faststart,
          },
        }),
  }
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
  if (stages.convert !== undefined && typeof stages.convert !== 'boolean') {
    return false
  }
  if (!stages.demosaic && !stages.upscale && !stages.subtitles && !stages.convert) return false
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
    && (value.convertSettings === undefined || isConvertSettings(value.convertSettings))
}

function isConvertSettings(value: unknown): value is ConvertSettings {
  if (!isRecord(value)) return false
  const isNullableFinite = (v: unknown): boolean => v === null || (typeof v === 'number' && Number.isFinite(v))
  return isOneOf(CONVERT_PRESETS, value.preset)
    && isOneOf(OUTPUT_CODECS, value.codec)
    && (value.bit_depth === 8 || value.bit_depth === 10)
    && isOneOf(CONVERT_RATE_MODES, value.rate_mode)
    && typeof value.target_vmaf === 'number' && Number.isFinite(value.target_vmaf)
    && isNullableFinite(value.target_size_mb)
    && isNullableFinite(value.target_size_percent)
    && (value.crf === null || Number.isInteger(value.crf))
    && typeof value.min_vmaf_floor === 'number' && Number.isFinite(value.min_vmaf_floor)
    && isOneOf(CONVERT_ENCODER_PREFS, value.encoder_preference)
    && isOneOf(CONVERT_AUDIO_MODES, value.audio_mode)
    && typeof value.deband === 'boolean'
    && isOneOf(CONVERT_DENOISE_MODES, value.denoise)
    && Number.isInteger(value.film_grain)
    && typeof value.sharpen === 'number' && Number.isFinite(value.sharpen)
    && typeof value.faststart === 'boolean'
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
