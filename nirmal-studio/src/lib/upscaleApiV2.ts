/** Strict client-side contract for the local Nirmal API v2 upscaler routes. */

export const PROTOCOL_VERSION_V2 = 2 as const

export const STAGE_ORDER_V2 = [
  'scan',
  'restore',
  'verify',
  'upscale',
  'assemble',
  'output_verify',
] as const

export type UpscaleMode = 'restore_only' | 'upscale_only' | 'restore_then_upscale'
export type UpscaleFamily = 'fast' | 'temporal' | 'generative'
export type QualityPreset = 'fast' | 'balanced' | 'detail'
export type UpscaleScale =
  | { kind: 'factor'; value: 1.5 | 2.0 | 4.0 }
  | { kind: 'target'; width: number; height: number }
export type TargetPolicy = 'preserve_aspect' | 'crop' | 'pad'
export type TemporalStability = 'native' | 'off' | 'flow_confidence'
export type DetailSynthesis = 'conservative' | 'balanced' | 'high'
export type DevicePolicy = 'auto' | 'explicit'
export type OutputContainer = 'auto' | 'mp4' | 'mkv'
export type OutputCodec = 'h264' | 'hevc' | 'av1'
export type OutputQuality = 'same_as_source' | 'higher'
export type OverwritePolicy = 'reject' | 'replace'
export type ColorPolicy = 'sdr_bt709_only'
export type UpscaleSource = { kind: 'file' | 'directory'; path: string }
export type CreateJobSource = { kind: 'file'; path: string }
/** Wire format accepted by nirmal-core models_v2.SegmentationSettings.enabled. */
export type SegmentingEnabled = 'auto' | boolean
/** Input format accepted from UI controls ('auto' | 'true' | 'false') or wire callers. */
export type SegmentingEnabledInput = 'auto' | 'true' | 'false' | boolean

export interface SegmentationSettings {
  enabled: SegmentingEnabledInput
  target_part_duration_seconds: number
  hard_cut_snap_tolerance_seconds: number
  keep_parts: boolean
}

export interface SerializedSegmentationSettings {
  enabled: SegmentingEnabled
  target_part_duration_seconds: number
  hard_cut_snap_tolerance_seconds: number
  keep_parts: boolean
}

export interface UpscaleSettings {
  family: UpscaleFamily
  model_id: string
  quality_preset: QualityPreset
  scale: UpscaleScale
  target_policy: TargetPolicy
  temporal_stability: TemporalStability
  detail_synthesis: DetailSynthesis
  device_policy: DevicePolicy
  device_ids: string[]
  tile_size: number | null
  tile_overlap: number | null
  segmentation: SegmentationSettings
}

export interface SerializedUpscaleSettings extends Omit<UpscaleSettings, 'segmentation'> {
  segmentation: SerializedSegmentationSettings
}

export interface OutputSettings {
  output_root: string
  temp_root: string | null
  container: OutputContainer
  codec: OutputCodec
  quality: OutputQuality
  overwrite: OverwritePolicy
  color_policy: ColorPolicy
}

/** Restoration-only subset accepted by the v2 request models. */
export interface RestorationSettingsSubset {
  detector_id: 'rfdetr-seg-medium'
  model_id: string
  sensitivity: 'normal' | 'high'
  prior_demosaic_sensitivity: 'normal' | 'high'
  minimum_area_percent: number
  gap_bridge_frames: number
  context_padding_frames: number
  respect_hard_cuts: boolean
  protect_faces: boolean
  restore_even_if_uncensored: boolean
  rescue_mode: 'auto_guided' | 'direct_diffusion' | 'two_stage'
  ltx_strength: number | null
  ltx_window_frames: number | null
  ltx_overlap_frames: number | null
  tail_reflect_pad_frames: number | null
  full_frame: boolean
  lora_paths: string[]
  quantization: 'auto' | 'fp8' | 'int8' | 'nf4' | 'none'
  tea_cache: { mode: 'auto' | 'enabled' | 'disabled'; threshold: number | null }
  verification: {
    residual_block_threshold: number
    minimum_sharpness_gain: number
    max_retries: number
  }
  device_policy: DevicePolicy
  device_ids: string[]
  gpu_memory_cap_percent: number
  ram_cap_bytes: number | null
  gpu_time_cap_seconds: number | null
}

export interface CreateBatchRequest {
  sources: UpscaleSource[]
  recursive: boolean
  on_error: 'continue'
  mode: UpscaleMode
  profile_id?: string | null
  restoration_settings: RestorationSettingsSubset | null
  upscale: UpscaleSettings | null
  segmentation?: SegmentationSettings | null
  output: OutputSettings
}

export interface SerializedCreateBatchRequest {
  sources: UpscaleSource[]
  recursive: boolean
  on_error: 'continue'
  mode: UpscaleMode
  profile_id: string | null
  restoration_settings: RestorationSettingsSubset | null
  upscale: SerializedUpscaleSettings | null
  segmentation?: SerializedSegmentationSettings | null
  output: OutputSettings
}

export interface CreateJobRequest {
  source: CreateJobSource
  mode: UpscaleMode
  restoration_settings: RestorationSettingsSubset | null
  upscale: UpscaleSettings | null
  segmentation?: SegmentationSettings | null
  output: OutputSettings
}

export interface SerializedCreateJobRequest {
  source: CreateJobSource
  mode: UpscaleMode
  restoration_settings: RestorationSettingsSubset | null
  upscale: SerializedUpscaleSettings | null
  segmentation?: SerializedSegmentationSettings | null
  output: OutputSettings
}

export type ApiV2ErrorCode =
  | 'validation_error'
  | 'unsupported_color_profile'
  | 'unsupported_mode'
  | 'model_unverified'
  | 'model_incompatible'
  | 'output_collision'
  | 'checkpoint_identity_mismatch'
  | 'engine_not_available'
  | 'workers_not_ready'
  | 'batch_item_rejected'
  | 'invalid_response'
  | 'request_failed'
  | (string & {})

export interface ApiV2Error {
  code: ApiV2ErrorCode
  message: string
  retryable?: boolean
  details?: Record<string, unknown>
}

export interface ApiV2ErrorEnvelope {
  error: ApiV2Error
}

export type BatchItemState =
  | 'queued'
  | 'rejected'
  | 'probing'
  | 'scanning'
  | 'restoring'
  | 'verifying'
  | 'upscaling'
  | 'assembling'
  | 'output_verifying'
  | 'paused'
  | 'stopping'
  | 'stopped'
  | 'cancelling'
  | 'completed'
  | 'failed'
  | 'cancelled'

export interface BatchItem {
  input: string
  job_id: string | null
  state: BatchItemState
  error: ApiV2Error | null
}

export interface BatchCreateResponse {
  batch_id: string
  state: string
  accepted_count: number
  rejected_count: number
  items: BatchItem[]
}

export interface BatchSnapshot {
  batch_id: string
  state: string
  created_at?: string
  settings_revision?: number | null
  settings?: Record<string, unknown>
  output?: Record<string, unknown>
  sources?: UpscaleSource[]
  expansion?: Record<string, unknown>
  manifest?: unknown[]
  counts?: Record<string, number>
  event_cursor?: number
  accepted_count?: number
  rejected_count?: number
  items?: BatchItem[]
  recursive?: boolean
  mode?: UpscaleMode
}

export interface JobCreateResponseV2 {
  job_id: string
  batch_id: string
  state: BatchItemState
  created_at: string
  event_cursor: number
}

export interface JobSnapshotV2 {
  job_id: string
  batch_id?: string | null
  item_ordinal?: number
  input?: string
  state: BatchItemState
  stage?: StageKeyV2 | null
  created_at?: string
  updated_at?: string
  request?: Record<string, unknown>
  progress?: UpscaleProgressEventData | Record<string, unknown> | null
  effective_engine_settings?: Record<string, unknown> | null
  outputs?: unknown[]
  metrics?: Record<string, unknown> | null
  output_path?: string | null
  error?: ApiV2Error | null
  requested_action?: string | null
  event_cursor?: number
  stages?: unknown[]
  settings_revision?: number | null
  segment_plan?: unknown
  parts?: unknown[]
  ready_part_paths?: string[]
  partial_output_path?: string | null
  resume_eligible?: boolean
}

export interface HealthV2Response {
  protocol_version: 2
  session_id: string
  state: string
  http_ready: boolean
  processing_workers_ready: boolean
  available_engine_count: number
  core_version: string
}

export interface ModelDescriptorV2 {
  model_id: string
  display_name: string
  family: UpscaleFamily
  supported_scales: number[]
  temporal_stability_modes: TemporalStability[]
  detail_levels: DetailSynthesis[]
  tile_support: boolean
  precision_options: string[]
  temporal_context: number
  generative: boolean
  source_repository: string | null
  pinned_revision: string | null
  artifact_filename: string | null
  expected_bytes: number | null
  sha256: string | null
  code_license: string | null
  checkpoint_license: string | null
  notes: string
  verification_state: string
  selectable: boolean
}

export interface ModelListResponseV2 {
  models: ModelDescriptorV2[]
}

export type StageKeyV2 = typeof STAGE_ORDER_V2[number]
export type StageOrderV2 = typeof STAGE_ORDER_V2

export type WsV2EventType =
  | 'auth.ok'
  | 'error'
  | 'job.snapshot'
  | 'job.state'
  | 'stage.changed'
  | 'batch.snapshot'
  | 'batch.item'
  | 'upscale.progress'
  | 'upscale.profile'
  | 'output_verification.result'
  | 'part.progress'
  | 'part.ready'
  | 'output.partial_ready'
  | 'job.stopping'
  | 'job.stopped'
  | 'job.failed'
  | 'job.cancelled'
  | 'job.completed'

export interface WsV2Envelope<TData = unknown> {
  protocol_version: 2
  job_id?: string | null
  batch_id?: string | null
  seq: number
  at: string
  type: WsV2EventType
  data: TData
}

export interface WsV2AuthFrame {
  type: 'auth'
  protocol_version: 2
  token: string
}

export interface UpscaleProgressEventData {
  job_id?: string
  model_id: string
  current_frame: number | null
  current_window?: number | null
  completed_windows: number | null
  total_windows: number | null
  effective_resolution: string | null
  effective_device: string | null
}

export interface UpscaleProfileEventData {
  job_id?: string
  model_id: string
  vram_bytes: number | null
  ram_bytes: number | null
  elapsed_seconds: number | null
  selected_device: string | null
  device_rationale: string | null
}

export interface OutputVerificationEventData {
  job_id?: string
  verdict: 'pass' | 'borderline' | 'fail'
  checks: Array<{
    name: string
    verdict: 'pass' | 'borderline' | 'fail'
    measured: number | string | boolean | null
    expected?: number | string | boolean | null
    detail?: string | null
  }>
}

export type ApiResult<T> =
  | { ok: true; status: number; data: T }
  | { ok: false; status: number | null; error: ApiV2Error }

export interface UpscaleApiV2Config {
  baseUrl: string | null
  token: string | null
  fetchImpl?: typeof fetch
}

export interface UpscaleApiV2Client {
  health(): Promise<ApiResult<HealthV2Response>>
  createBatch(request: CreateBatchRequest): Promise<ApiResult<BatchCreateResponse>>
  createJob(request: CreateJobRequest): Promise<ApiResult<JobCreateResponseV2>>
  getBatch(batchId: string): Promise<ApiResult<BatchSnapshot>>
  pauseBatch(batchId: string): Promise<ApiResult<BatchSnapshot>>
  resumeBatch(batchId: string): Promise<ApiResult<BatchSnapshot>>
  stopBatch(batchId: string): Promise<ApiResult<BatchSnapshot>>
  cancelBatch(batchId: string): Promise<ApiResult<BatchSnapshot>>
  getJob(jobId: string): Promise<ApiResult<JobSnapshotV2>>
  pauseJob(jobId: string): Promise<ApiResult<JobSnapshotV2>>
  resumeJob(jobId: string): Promise<ApiResult<JobSnapshotV2>>
  stopJob(jobId: string): Promise<ApiResult<JobSnapshotV2>>
  cancelJob(jobId: string): Promise<ApiResult<JobSnapshotV2>>
  listModels(): Promise<ApiResult<ModelDescriptorV2[]>>
  /** Returns null when no in-memory token is available; the token is never put in a URL. */
  createEventsAuthFrame(): WsV2AuthFrame | null
  buildEventsWebSocketUrl(): string | null
}

const unavailableError = (): ApiV2Error => ({
  code: 'engine_not_available',
  message: 'Core backend API v2 is not connected (missing loopback session).',
  retryable: false,
})

const MODEL_ID_RE = /^[a-z0-9][a-z0-9._-]{0,127}$/
const MAX_LOCAL_PATH_LEN = 4096
const MAX_DEVICE_ID_LEN = 256
const VALID_FAMILIES: readonly UpscaleFamily[] = ['fast', 'temporal', 'generative']
const VALID_PRESETS: readonly QualityPreset[] = ['fast', 'balanced', 'detail']
const VALID_TARGET_POLICIES: readonly TargetPolicy[] = ['preserve_aspect', 'crop', 'pad']
const VALID_TEMPORAL: readonly TemporalStability[] = ['native', 'off', 'flow_confidence']
const VALID_DETAIL: readonly DetailSynthesis[] = ['conservative', 'balanced', 'high']
const VALID_CONTAINERS: readonly OutputContainer[] = ['auto', 'mp4', 'mkv']
const VALID_CODECS: readonly OutputCodec[] = ['h264', 'hevc', 'av1']
const VALID_QUALITIES: readonly OutputQuality[] = ['same_as_source', 'higher']
const VALID_OVERWRITE: readonly OverwritePolicy[] = ['reject', 'replace']
const VALID_MODES: readonly UpscaleMode[] = ['restore_only', 'upscale_only', 'restore_then_upscale']
const VALID_BATCH_ITEM_STATES: readonly BatchItemState[] = [
  'queued',
  'rejected',
  'probing',
  'scanning',
  'restoring',
  'verifying',
  'upscaling',
  'assembling',
  'output_verifying',
  'paused',
  'stopping',
  'stopped',
  'cancelling',
  'completed',
  'failed',
  'cancelled',
]

export function isValidLocalAbsolutePath(value: string): boolean {
  if (typeof value !== 'string' || value.trim().length === 0 || value.length > MAX_LOCAL_PATH_LEN) return false
  if (value.includes('\0')) return false
  if (/^[a-zA-Z][a-zA-Z0-9+.-]*:\/\//.test(value)) return false
  if (value.startsWith('\\\\') || value.startsWith('//')) return false
  if (value.split(/[\\/]/).includes('..')) return false
  return /^[a-zA-Z]:[\\/]/.test(value) || value.startsWith('/')
}

export function validateSegmentationSettings(
  settings: SegmentationSettings,
  fieldPrefix = 'segmentation',
): ApiV2Error[] {
  const errors: ApiV2Error[] = []
  if (!isRecord(settings)) {
    errors.push(validationError(fieldPrefix, 'segmentation settings are required.'))
    return errors
  }
  if (!isValidSegmentingEnabled(settings.enabled)) {
    errors.push(validationError(`${fieldPrefix}.enabled`, 'enabled must be auto, true, false, or a boolean.'))
  }
  if (!Number.isInteger(settings.target_part_duration_seconds)
    || settings.target_part_duration_seconds < 60
    || settings.target_part_duration_seconds > 1800) {
    errors.push(validationError(`${fieldPrefix}.target_part_duration_seconds`, 'target duration must be an integer from 60 through 1800.'))
  }
  if (!Number.isInteger(settings.hard_cut_snap_tolerance_seconds)
    || settings.hard_cut_snap_tolerance_seconds < 0
    || settings.hard_cut_snap_tolerance_seconds > 60) {
    errors.push(validationError(`${fieldPrefix}.hard_cut_snap_tolerance_seconds`, 'hard-cut tolerance must be an integer from 0 through 60.'))
  }
  if (typeof settings.keep_parts !== 'boolean') {
    errors.push(validationError(`${fieldPrefix}.keep_parts`, 'keep_parts must be a boolean.'))
  }
  return errors
}

export function validateUpscaleSettings(settings: UpscaleSettings): ApiV2Error[] {
  const errors: ApiV2Error[] = []
  if (!VALID_FAMILIES.includes(settings.family)) errors.push(validationError('family', 'family is not supported.'))
  if (typeof settings.model_id !== 'string' || settings.model_id.trim() === '') {
    errors.push(validationError('model_id', 'model_id must be a non-empty string.'))
  } else if (settings.model_id === 'auto') {
    errors.push(validationError('model_id', 'model_id "auto" requires explicit selection from selectable models.'))
  } else if (!MODEL_ID_RE.test(settings.model_id)) {
    errors.push(validationError('model_id', 'model_id must be a registered-style lowercase identifier.'))
  }
  if (!VALID_PRESETS.includes(settings.quality_preset)) errors.push(validationError('quality_preset', 'quality_preset is not supported.'))
  if (settings.scale?.kind === 'factor') {
    if (![1.5, 2.0, 4.0].includes(settings.scale.value)) errors.push(validationError('scale.value', 'factor must be 1.5, 2.0, or 4.0.'))
  } else if (settings.scale?.kind === 'target') {
    if (!isPositiveInteger(settings.scale.width) || !isPositiveInteger(settings.scale.height)) {
      errors.push(validationError('scale', 'target width and height must be positive integers.'))
    }
  } else {
    errors.push(validationError('scale.kind', 'scale must use factor or target form.'))
  }
  if (!VALID_TARGET_POLICIES.includes(settings.target_policy)) errors.push(validationError('target_policy', 'target_policy is not supported.'))
  if (!VALID_TEMPORAL.includes(settings.temporal_stability)) errors.push(validationError('temporal_stability', 'temporal_stability is not supported.'))
  if (!VALID_DETAIL.includes(settings.detail_synthesis)) errors.push(validationError('detail_synthesis', 'detail_synthesis is not supported.'))
  errors.push(...validateDevicePolicy(settings.device_policy, settings.device_ids, ''))
  if (!bothNullOrPositiveIntegers(settings.tile_size, settings.tile_overlap)) {
    errors.push(validationError('tile_size', 'tile_size and tile_overlap must both be null or both positive integers.'))
  }
  errors.push(...validateSegmentationSettings(settings.segmentation, 'segmentation'))
  return errors
}

export function validateOutputSettings(settings: OutputSettings): ApiV2Error[] {
  const errors: ApiV2Error[] = []
  if (!isValidLocalAbsolutePath(settings.output_root)) errors.push(validationError('output.output_root', 'output_root must be an absolute local path.'))
  if (settings.temp_root !== null && !isValidLocalAbsolutePath(settings.temp_root)) {
    errors.push(validationError('output.temp_root', 'temp_root must be null or an absolute local path.'))
  }
  if (!VALID_CONTAINERS.includes(settings.container)) errors.push(validationError('output.container', 'container is not supported.'))
  if (!VALID_CODECS.includes(settings.codec)) errors.push(validationError('output.codec', 'codec is not supported.'))
  if (!VALID_QUALITIES.includes(settings.quality)) errors.push(validationError('output.quality', 'quality is not supported.'))
  if (!VALID_OVERWRITE.includes(settings.overwrite)) errors.push(validationError('output.overwrite', 'overwrite is not supported.'))
  if (settings.color_policy !== 'sdr_bt709_only') errors.push(validationError('output.color_policy', 'color_policy must be sdr_bt709_only.'))
  return errors
}

export function validateCreateBatchRequest(request: CreateBatchRequest): ApiV2Error[] {
  const errors: ApiV2Error[] = []
  if (!Array.isArray(request.sources) || request.sources.length === 0) {
    errors.push(validationError('sources', 'at least one source is required.'))
  } else {
    request.sources.forEach((source, index) => {
      if (!isRecord(source)) {
        errors.push(validationError(`sources.${index}`, 'source must be an object.'))
        return
      }
      if (source.kind !== 'file' && source.kind !== 'directory') errors.push(validationError(`sources.${index}.kind`, 'source kind must be file or directory.'))
      if (!isValidLocalAbsolutePath(source.path)) errors.push(validationError(`sources.${index}.path`, 'source path must be absolute and local.'))
    })
  }
  if (typeof request.recursive !== 'boolean') errors.push(validationError('recursive', 'recursive must be a boolean.'))
  if (request.on_error !== 'continue') errors.push(validationError('on_error', 'on_error must be continue.'))
  errors.push(...validateModeSettings(request.mode, request.profile_id ?? null, request.restoration_settings, request.upscale, true))
  errors.push(...validateTopLevelSegmentation(request.segmentation, request.upscale))
  errors.push(...validateOutputSettings(request.output))
  return errors
}

export function validateCreateJobRequest(request: CreateJobRequest): ApiV2Error[] {
  const errors: ApiV2Error[] = []
  const raw = request as unknown as Record<string, unknown>
  if (isRecord(raw)) {
    if ('input' in raw) errors.push(validationError('input', 'input is not accepted; use source: { kind: "file", path }.'))
    if ('profile_id' in raw) errors.push(validationError('profile_id', 'profile_id is not accepted for POST /api/v2/jobs.'))
  }
  if (!isRecord(request.source)) {
    errors.push(validationError('source', 'source must be an object with kind "file" and an absolute local path.'))
  } else {
    if (request.source.kind !== 'file') errors.push(validationError('source.kind', 'source.kind must be file for POST /api/v2/jobs.'))
    if (!isValidLocalAbsolutePath(request.source.path)) errors.push(validationError('source.path', 'source.path must be an absolute local file path.'))
  }
  errors.push(...validateModeSettings(request.mode, null, request.restoration_settings, request.upscale, false))
  errors.push(...validateTopLevelSegmentation(request.segmentation, request.upscale))
  errors.push(...validateOutputSettings(request.output))
  return errors
}

export function serializeSegmentationEnabled(value: SegmentingEnabledInput): SegmentingEnabled {
  if (value === 'auto') return 'auto'
  if (value === true || value === 'true') return true
  if (value === false || value === 'false') return false
  throw new Error('segmentation.enabled must be auto, true, false, or a boolean.')
}

export function serializeSegmentationSettings(settings: SegmentationSettings): SerializedSegmentationSettings {
  return {
    enabled: serializeSegmentationEnabled(settings.enabled),
    target_part_duration_seconds: settings.target_part_duration_seconds,
    hard_cut_snap_tolerance_seconds: settings.hard_cut_snap_tolerance_seconds,
    keep_parts: settings.keep_parts,
  }
}

export function serializeUpscaleSettings(settings: UpscaleSettings): SerializedUpscaleSettings {
  return {
    family: settings.family,
    model_id: settings.model_id,
    quality_preset: settings.quality_preset,
    scale: settings.scale.kind === 'factor'
      ? { kind: 'factor', value: settings.scale.value }
      : { kind: 'target', width: settings.scale.width, height: settings.scale.height },
    target_policy: settings.target_policy,
    temporal_stability: settings.temporal_stability,
    detail_synthesis: settings.detail_synthesis,
    device_policy: settings.device_policy,
    device_ids: settings.device_policy === 'auto' ? [] : [...settings.device_ids],
    tile_size: settings.tile_size,
    tile_overlap: settings.tile_overlap,
    segmentation: serializeSegmentationSettings(settings.segmentation),
  }
}

export function serializeOutputSettings(settings: OutputSettings): OutputSettings {
  return {
    output_root: settings.output_root,
    temp_root: settings.temp_root,
    container: settings.container,
    codec: settings.codec,
    quality: settings.quality,
    overwrite: settings.overwrite,
    color_policy: settings.color_policy,
  }
}

export function serializeRestorationSettings(settings: RestorationSettingsSubset): RestorationSettingsSubset {
  return {
    detector_id: settings.detector_id,
    model_id: settings.model_id,
    sensitivity: settings.sensitivity,
    prior_demosaic_sensitivity: settings.prior_demosaic_sensitivity,
    minimum_area_percent: settings.minimum_area_percent,
    gap_bridge_frames: settings.gap_bridge_frames,
    context_padding_frames: settings.context_padding_frames,
    respect_hard_cuts: settings.respect_hard_cuts,
    protect_faces: settings.protect_faces,
    restore_even_if_uncensored: settings.restore_even_if_uncensored,
    rescue_mode: settings.rescue_mode,
    ltx_strength: settings.ltx_strength,
    ltx_window_frames: settings.ltx_window_frames,
    ltx_overlap_frames: settings.ltx_overlap_frames,
    tail_reflect_pad_frames: settings.tail_reflect_pad_frames,
    full_frame: settings.full_frame,
    lora_paths: [...settings.lora_paths],
    quantization: settings.quantization,
    tea_cache: { mode: settings.tea_cache.mode, threshold: settings.tea_cache.threshold },
    verification: {
      residual_block_threshold: settings.verification.residual_block_threshold,
      minimum_sharpness_gain: settings.verification.minimum_sharpness_gain,
      max_retries: settings.verification.max_retries,
    },
    device_policy: settings.device_policy,
    device_ids: settings.device_policy === 'auto' ? [] : [...settings.device_ids],
    gpu_memory_cap_percent: settings.gpu_memory_cap_percent,
    ram_cap_bytes: settings.ram_cap_bytes,
    gpu_time_cap_seconds: settings.gpu_time_cap_seconds,
  }
}

export function serializeCreateBatchRequest(request: CreateBatchRequest): SerializedCreateBatchRequest {
  const base: SerializedCreateBatchRequest = {
    sources: request.sources.map((source) => ({ kind: source.kind, path: source.path })),
    recursive: request.recursive,
    on_error: request.on_error,
    mode: request.mode,
    profile_id: request.profile_id ?? null,
    restoration_settings: request.restoration_settings === null ? null : serializeRestorationSettings(request.restoration_settings),
    upscale: request.upscale === null ? null : serializeUpscaleSettings(request.upscale),
    output: serializeOutputSettings(request.output),
  }
  if (request.segmentation !== undefined) {
    base.segmentation = request.segmentation === null ? null : serializeSegmentationSettings(request.segmentation)
  }
  return base
}

export function serializeCreateJobRequest(request: CreateJobRequest): SerializedCreateJobRequest {
  const base: SerializedCreateJobRequest = {
    source: { kind: 'file', path: request.source.path },
    mode: request.mode,
    restoration_settings: request.restoration_settings === null ? null : serializeRestorationSettings(request.restoration_settings),
    upscale: request.upscale === null ? null : serializeUpscaleSettings(request.upscale),
    output: serializeOutputSettings(request.output),
  }
  if (request.segmentation !== undefined) {
    base.segmentation = request.segmentation === null ? null : serializeSegmentationSettings(request.segmentation)
  }
  return base
}

export function parseHealthV2Response(payload: unknown): HealthV2Response {
  if (!isRecord(payload)) throw new Error('Expected JSON object from /api/v2/health.')
  if (payload.protocol_version !== PROTOCOL_VERSION_V2) throw new Error('health.protocol_version must be 2.')
  if (!isNonEmptyString(payload.session_id)) throw new Error('health.session_id must be a non-empty string.')
  if (!isNonEmptyString(payload.state)) throw new Error('health.state must be a non-empty string.')
  if (typeof payload.http_ready !== 'boolean') throw new Error('health.http_ready must be a boolean.')
  if (typeof payload.processing_workers_ready !== 'boolean') throw new Error('health.processing_workers_ready must be a boolean.')
  if (!isNonNegativeInteger(payload.available_engine_count)) throw new Error('health.available_engine_count must be a non-negative integer.')
  if (!isNonEmptyString(payload.core_version)) throw new Error('health.core_version must be a non-empty string.')
  return {
    protocol_version: PROTOCOL_VERSION_V2,
    session_id: payload.session_id,
    state: payload.state,
    http_ready: payload.http_ready,
    processing_workers_ready: payload.processing_workers_ready,
    available_engine_count: payload.available_engine_count,
    core_version: payload.core_version,
  }
}

export function parseModelDescriptorV2(payload: unknown, index: number): ModelDescriptorV2 {
  const field = `models[${index}]`
  if (!isRecord(payload)) throw new Error(`${field} must be an object.`)
  if (!isNonEmptyString(payload.model_id)) throw new Error(`${field}.model_id must be a non-empty string.`)
  if (typeof payload.display_name !== 'string') throw new Error(`${field}.display_name must be a string.`)
  if (!VALID_FAMILIES.includes(payload.family as UpscaleFamily)) throw new Error(`${field}.family is not supported.`)
  if (!Array.isArray(payload.supported_scales) || payload.supported_scales.some((v) => typeof v !== 'number' || !Number.isFinite(v))) {
    throw new Error(`${field}.supported_scales must be an array of finite numbers.`)
  }
  if (!Array.isArray(payload.temporal_stability_modes) || payload.temporal_stability_modes.some((v) => !VALID_TEMPORAL.includes(v as TemporalStability))) {
    throw new Error(`${field}.temporal_stability_modes contains an unsupported value.`)
  }
  if (!Array.isArray(payload.detail_levels) || payload.detail_levels.some((v) => !VALID_DETAIL.includes(v as DetailSynthesis))) {
    throw new Error(`${field}.detail_levels contains an unsupported value.`)
  }
  if (typeof payload.tile_support !== 'boolean') throw new Error(`${field}.tile_support must be a boolean.`)
  if (!Array.isArray(payload.precision_options) || payload.precision_options.some((v) => typeof v !== 'string')) {
    throw new Error(`${field}.precision_options must be an array of strings.`)
  }
  if (!isNonNegativeInteger(payload.temporal_context)) throw new Error(`${field}.temporal_context must be a non-negative integer.`)
  if (typeof payload.generative !== 'boolean') throw new Error(`${field}.generative must be a boolean.`)
  const expectedBytes = payload.expected_bytes
  if (expectedBytes !== null && !isNonNegativeInteger(expectedBytes)) {
    throw new Error(`${field}.expected_bytes must be a non-negative integer or null.`)
  }
  if (typeof payload.notes !== 'string') throw new Error(`${field}.notes must be a string.`)
  if (!isNonEmptyString(payload.verification_state)) throw new Error(`${field}.verification_state must be a non-empty string.`)
  if (typeof payload.selectable !== 'boolean') throw new Error(`${field}.selectable must be a boolean.`)
  return {
    model_id: payload.model_id,
    display_name: payload.display_name,
    family: payload.family as UpscaleFamily,
    supported_scales: [...payload.supported_scales] as number[],
    temporal_stability_modes: [...payload.temporal_stability_modes] as TemporalStability[],
    detail_levels: [...payload.detail_levels] as DetailSynthesis[],
    tile_support: payload.tile_support,
    precision_options: [...payload.precision_options] as string[],
    temporal_context: payload.temporal_context,
    generative: payload.generative,
    source_repository: requireNullableString(payload.source_repository, `${field}.source_repository`),
    pinned_revision: requireNullableString(payload.pinned_revision, `${field}.pinned_revision`),
    artifact_filename: requireNullableString(payload.artifact_filename, `${field}.artifact_filename`),
    expected_bytes: expectedBytes,
    sha256: requireNullableString(payload.sha256, `${field}.sha256`),
    code_license: requireNullableString(payload.code_license, `${field}.code_license`),
    checkpoint_license: requireNullableString(payload.checkpoint_license, `${field}.checkpoint_license`),
    notes: payload.notes,
    verification_state: payload.verification_state,
    selectable: payload.selectable,
  }
}

export function parseModelListResponse(payload: unknown): ModelDescriptorV2[] {
  if (!isRecord(payload) || !Array.isArray(payload.models)) {
    throw new Error('Expected { models: [...] } from /api/v2/models.')
  }
  return payload.models.map((entry, index) => parseModelDescriptorV2(entry, index))
}

export function parseJobCreateResponseV2(payload: unknown): JobCreateResponseV2 {
  if (!isRecord(payload)) throw new Error('Expected JSON object from POST /api/v2/jobs.')
  if (!isNonEmptyString(payload.job_id)) throw new Error('job_id must be a non-empty string.')
  if (!isNonEmptyString(payload.batch_id)) throw new Error('batch_id must be a non-empty string.')
  if (!isValidBatchItemState(payload.state)) throw new Error('state is not a recognized v2 job state.')
  if (!isNonEmptyString(payload.created_at)) throw new Error('created_at must be a non-empty string.')
  if (!isNonNegativeInteger(payload.event_cursor)) throw new Error('event_cursor must be a non-negative integer.')
  return {
    job_id: payload.job_id,
    batch_id: payload.batch_id,
    state: payload.state,
    created_at: payload.created_at,
    event_cursor: payload.event_cursor,
  }
}

export function parseBatchCreateResponse(payload: unknown): BatchCreateResponse {
  if (!isRecord(payload)) throw new Error('Expected JSON object from POST /api/v2/batches.')
  if (!isNonEmptyString(payload.batch_id)) throw new Error('batch_id must be a non-empty string.')
  if (!isNonEmptyString(payload.state)) throw new Error('state must be a non-empty string.')
  if (!isNonNegativeInteger(payload.accepted_count)) throw new Error('accepted_count must be a non-negative integer.')
  if (!isNonNegativeInteger(payload.rejected_count)) throw new Error('rejected_count must be a non-negative integer.')
  if (!Array.isArray(payload.items)) throw new Error('items must be an array.')
  const items = payload.items.map((item, index) => parseBatchItem(item, `items[${index}]`))
  return {
    batch_id: payload.batch_id,
    state: payload.state,
    accepted_count: payload.accepted_count,
    rejected_count: payload.rejected_count,
    items,
  }
}

export function parseBatchSnapshot(payload: unknown): BatchSnapshot {
  if (!isRecord(payload)) throw new Error('Expected JSON object for batch snapshot.')
  if (!isNonEmptyString(payload.batch_id)) throw new Error('batch_id must be a non-empty string.')
  if (!isNonEmptyString(payload.state)) throw new Error('state must be a non-empty string.')
  if (payload.items !== undefined && !Array.isArray(payload.items)) throw new Error('items must be an array when present.')
  return {
    ...(payload as Record<string, unknown>),
    batch_id: payload.batch_id,
    state: payload.state,
    ...(payload.items === undefined ? {} : { items: (payload.items as unknown[]).map((item, index) => parseBatchItem(item, `items[${index}]`)) }),
  }
}

export function parseJobSnapshotV2(payload: unknown): JobSnapshotV2 {
  if (!isRecord(payload)) throw new Error('Expected JSON object for job snapshot.')
  if (!isNonEmptyString(payload.job_id)) throw new Error('job_id must be a non-empty string.')
  if (!isValidBatchItemState(payload.state)) throw new Error('state is not a recognized v2 job state.')
  return {
    ...(payload as Record<string, unknown>),
    job_id: payload.job_id,
    state: payload.state,
  }
}

export function createUpscaleApiV2Client(config: UpscaleApiV2Config): UpscaleApiV2Client {
  const baseUrl = normalizeLoopbackBaseUrl(config.baseUrl)
  const token = typeof config.token === 'string' && config.token.length > 0 ? config.token : null
  const fetchImpl = config.fetchImpl ?? fetch
  const unavailable = (): ApiResult<never> => ({ ok: false, status: null, error: unavailableError() })

  async function request<T>(
    method: string,
    route: string,
    body: unknown,
    parser: (payload: unknown) => T,
  ): Promise<ApiResult<T>> {
    if (baseUrl === null || token === null) return unavailable()
    try {
      const response = await fetchImpl(`${baseUrl}${route}`, {
        method,
        headers: {
          Accept: 'application/json',
          'Content-Type': 'application/json; charset=utf-8',
          Authorization: `Bearer ${token}`,
        },
        ...(body === undefined ? {} : { body: JSON.stringify(body) }),
      })
      const payload = await response.json().catch(() => undefined) as unknown
      if (!response.ok) {
        return {
          ok: false,
          status: response.status,
          error: redactError(parseApiError(payload, response.status), token),
        }
      }
      if (payload === undefined) {
        return {
          ok: false,
          status: response.status,
          error: redactError({
            code: 'invalid_response',
            message: `Invalid response: ${route} returned non-JSON content.`,
            retryable: false,
          }, token),
        }
      }
      try {
        return { ok: true, status: response.status, data: parser(payload) }
      } catch (parseError) {
        const message = parseError instanceof Error ? parseError.message : String(parseError)
        return {
          ok: false,
          status: response.status,
          error: redactError({
            code: 'invalid_response',
            message: `Invalid response: ${message}`,
            retryable: false,
          }, token),
        }
      }
    } catch (error) {
      const message = redactText(error instanceof Error ? error.message : String(error), token)
      return {
        ok: false,
        status: null,
        error: { code: 'engine_not_available', message: message || 'Core backend API v2 is unavailable.', retryable: true },
      }
    }
  }

  return {
    health: () => request('GET', '/api/v2/health', undefined, parseHealthV2Response),
    createBatch: async (requestBody) => {
      const errors = validateCreateBatchRequest(requestBody)
      if (errors.length > 0) return localValidationFailure(errors)
      return request('POST', '/api/v2/batches', serializeCreateBatchRequest(requestBody), parseBatchCreateResponse)
    },
    createJob: async (requestBody) => {
      const errors = validateCreateJobRequest(requestBody)
      if (errors.length > 0) return localValidationFailure(errors)
      return request('POST', '/api/v2/jobs', serializeCreateJobRequest(requestBody), parseJobCreateResponseV2)
    },
    getBatch: (batchId) => request('GET', `/api/v2/batches/${encodeURIComponent(batchId)}`, undefined, parseBatchSnapshot),
    pauseBatch: (batchId) => request('POST', `/api/v2/batches/${encodeURIComponent(batchId)}/pause`, undefined, parseBatchSnapshot),
    resumeBatch: (batchId) => request('POST', `/api/v2/batches/${encodeURIComponent(batchId)}/resume`, undefined, parseBatchSnapshot),
    stopBatch: (batchId) => request('POST', `/api/v2/batches/${encodeURIComponent(batchId)}/stop`, undefined, parseBatchSnapshot),
    cancelBatch: (batchId) => request('POST', `/api/v2/batches/${encodeURIComponent(batchId)}/cancel`, undefined, parseBatchSnapshot),
    getJob: (jobId) => request('GET', `/api/v2/jobs/${encodeURIComponent(jobId)}`, undefined, parseJobSnapshotV2),
    pauseJob: (jobId) => request('POST', `/api/v2/jobs/${encodeURIComponent(jobId)}/pause`, undefined, parseJobSnapshotV2),
    resumeJob: (jobId) => request('POST', `/api/v2/jobs/${encodeURIComponent(jobId)}/resume`, undefined, parseJobSnapshotV2),
    stopJob: (jobId) => request('POST', `/api/v2/jobs/${encodeURIComponent(jobId)}/stop`, undefined, parseJobSnapshotV2),
    cancelJob: (jobId) => request('POST', `/api/v2/jobs/${encodeURIComponent(jobId)}/cancel`, undefined, parseJobSnapshotV2),
    listModels: () => request('GET', '/api/v2/models', undefined, parseModelListResponse),
    createEventsAuthFrame: () => baseUrl === null || token === null
      ? null
      : { type: 'auth', protocol_version: PROTOCOL_VERSION_V2, token },
    buildEventsWebSocketUrl: () => baseUrl === null || token === null
      ? null
      : baseUrl.replace(/^http:/, 'ws:') + '/api/v2/events',
  }
}

function validateDevicePolicy(devicePolicy: unknown, deviceIds: unknown, prefix: string): ApiV2Error[] {
  const errors: ApiV2Error[] = []
  const policyField = prefix ? `${prefix}.device_policy` : 'device_policy'
  const idsField = prefix ? `${prefix}.device_ids` : 'device_ids'
  if (devicePolicy !== 'auto' && devicePolicy !== 'explicit') {
    errors.push(validationError(policyField, 'device_policy is not supported.'))
  }
  if (!Array.isArray(deviceIds)) {
    errors.push(validationError(idsField, 'device_ids must be an array of capability IDs.'))
  } else if (devicePolicy === 'explicit') {
    if (deviceIds.length === 0) {
      errors.push(validationError(idsField, 'explicit device selection requires at least one device_id.'))
    } else if (deviceIds.some((id) => typeof id !== 'string' || id.trim() === '' || id.length > MAX_DEVICE_ID_LEN)) {
      errors.push(validationError(idsField, 'device_ids must contain non-empty capability IDs (max 256 chars).'))
    } else if (new Set(deviceIds).size !== deviceIds.length) {
      errors.push(validationError(idsField, 'explicit device selection requires unique device_ids.'))
    }
  }
  return errors
}

function validateTopLevelSegmentation(
  segmentation: SegmentationSettings | null | undefined,
  upscale: UpscaleSettings | null,
): ApiV2Error[] {
  if (segmentation === undefined || segmentation === null) return []
  const errors = validateSegmentationSettings(segmentation, 'segmentation')
  if (errors.length > 0 || upscale === null || !isRecord(upscale) || !isRecord(upscale.segmentation)) return errors
  if (validateSegmentationSettings(upscale.segmentation, 'upscale.segmentation').length > 0) return errors
  const top = serializeSegmentationSettings(segmentation)
  const nested = serializeSegmentationSettings(upscale.segmentation)
  if (top.enabled !== nested.enabled
    || top.target_part_duration_seconds !== nested.target_part_duration_seconds
    || top.hard_cut_snap_tolerance_seconds !== nested.hard_cut_snap_tolerance_seconds
    || top.keep_parts !== nested.keep_parts) {
    errors.push(validationError('segmentation', 'top-level and upscale segmentation settings must match.'))
  }
  return errors
}

function validateModeSettings(
  mode: UpscaleMode,
  profileId: string | null,
  restorationSettings: RestorationSettingsSubset | null,
  upscale: UpscaleSettings | null,
  allowProfileId: boolean,
): ApiV2Error[] {
  const errors: ApiV2Error[] = []
  if (!VALID_MODES.includes(mode)) errors.push(validationError('mode', 'mode is not supported.'))
  if (allowProfileId && profileId !== null && (typeof profileId !== 'string' || profileId.trim().length === 0)) {
    errors.push(validationError('profile_id', 'profile_id must be a non-empty string or null.'))
  }
  if (mode === 'upscale_only') {
    if (allowProfileId && profileId !== null) {
      errors.push(validationError('profile_id', 'upscale_only requires profile_id to be null.'))
    }
    if (restorationSettings !== null) {
      errors.push(validationError('restoration_settings', 'upscale_only requires restoration_settings to be null.'))
    }
  } else if (restorationSettings === null) {
    errors.push(validationError('restoration_settings', `${mode} requires restoration_settings.`))
  } else if (!isRecord(restorationSettings)) {
    errors.push(validationError('restoration_settings', 'restoration_settings must be an object.'))
  } else {
    errors.push(...validateDevicePolicy(restorationSettings.device_policy, restorationSettings.device_ids, 'restoration_settings'))
    if (restorationSettings.detector_id !== 'rfdetr-seg-medium') {
      errors.push(validationError('restoration_settings.detector_id', 'detector_id must be rfdetr-seg-medium.'))
    }
    if (typeof restorationSettings.model_id !== 'string' || !MODEL_ID_RE.test(restorationSettings.model_id)) {
      errors.push(validationError('restoration_settings.model_id', 'restoration_settings.model_id must be a registered-style lowercase identifier.'))
    }
  }
  if (mode === 'restore_only') {
    if (upscale !== null) errors.push(validationError('upscale', 'restore_only requires upscale to be null.'))
  } else if (upscale === null) {
    errors.push(validationError('upscale', 'this mode requires upscale settings.'))
  } else {
    errors.push(...validateUpscaleSettings(upscale))
  }
  return errors
}

function parseBatchItem(payload: unknown, field: string): BatchItem {
  if (!isRecord(payload)) throw new Error(`${field} must be an object.`)
  if (typeof payload.input !== 'string') throw new Error(`${field}.input must be a string.`)
  if (payload.job_id !== null && typeof payload.job_id !== 'string') throw new Error(`${field}.job_id must be a string or null.`)
  if (!isValidBatchItemState(payload.state)) throw new Error(`${field}.state is not a recognized batch item state.`)
  let error: ApiV2Error | null = null
  if (payload.error !== null && payload.error !== undefined) {
    if (!isRecord(payload.error)) throw new Error(`${field}.error must be an object or null.`)
    error = {
      code: typeof payload.error.code === 'string' ? payload.error.code : 'request_failed',
      message: typeof payload.error.message === 'string' ? payload.error.message : 'Batch item failed.',
      ...(typeof payload.error.retryable === 'boolean' ? { retryable: payload.error.retryable } : {}),
      ...(isRecord(payload.error.details) ? { details: payload.error.details } : {}),
    }
  }
  return {
    input: payload.input,
    job_id: payload.job_id,
    state: payload.state,
    error,
  }
}

function localValidationFailure(errors: ApiV2Error[]): ApiResult<never> {
  return {
    ok: false,
    status: null,
    error: {
      code: 'validation_error',
      message: errors.map((error) => `${error.details?.field ?? 'request'}: ${error.message}`).join(' '),
      retryable: false,
      details: { errors },
    },
  }
}

function validationError(field: string, message: string): ApiV2Error {
  return { code: 'validation_error', message, retryable: false, details: { field } }
}

function isValidSegmentingEnabled(value: unknown): value is SegmentingEnabledInput {
  return value === 'auto' || value === 'true' || value === 'false' || typeof value === 'boolean'
}

function isValidBatchItemState(value: unknown): value is BatchItemState {
  return typeof value === 'string' && VALID_BATCH_ITEM_STATES.includes(value as BatchItemState)
}

function isPositiveInteger(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value > 0
}

function isNonNegativeInteger(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0
}

function isNonEmptyString(value: unknown): value is string {
  return typeof value === 'string' && value.trim().length > 0
}

function requireNullableString(value: unknown, field: string): string | null {
  if (value === null) return null
  if (typeof value === 'string') return value
  throw new Error(`${field} must be a string or null.`)
}

function bothNullOrPositiveIntegers(left: number | null, right: number | null): boolean {
  return (left === null && right === null) || (isPositiveInteger(left) && isPositiveInteger(right))
}

function normalizeLoopbackBaseUrl(value: string | null): string | null {
  if (typeof value !== 'string' || value.length === 0) return null
  try {
    const parsed = new URL(value)
    if (parsed.protocol !== 'http:' || parsed.username !== '' || parsed.password !== '') return null
    if (parsed.hostname !== '127.0.0.1' && parsed.hostname !== 'localhost') return null
    if (parsed.port.length === 0 || parsed.pathname !== '/' || parsed.search.length > 0 || parsed.hash.length > 0) return null
    return parsed.origin
  } catch {
    return null
  }
}

function parseApiError(payload: unknown, status: number): ApiV2Error {
  if (isRecord(payload) && isRecord(payload.error)) {
    const raw = payload.error
    return {
      code: typeof raw.code === 'string' ? raw.code : 'request_failed',
      message: typeof raw.message === 'string' ? raw.message : `Core request failed (${status}).`,
      ...(typeof raw.retryable === 'boolean' ? { retryable: raw.retryable } : {}),
      ...(isRecord(raw.details) ? { details: raw.details } : {}),
    }
  }
  return { code: 'request_failed', message: `Core request failed (${status}).`, retryable: false }
}

function redactError(error: ApiV2Error, token: string): ApiV2Error {
  return {
    ...error,
    code: redactText(error.code, token),
    message: redactText(error.message, token),
    ...(error.details === undefined ? {} : { details: redactRecord(error.details, token) }),
  }
}

function redactRecord(record: Record<string, unknown>, token: string): Record<string, unknown> {
  return Object.fromEntries(Object.entries(record).map(([key, value]) => [key, redactValue(value, token)]))
}

function redactValue(value: unknown, token: string): unknown {
  if (typeof value === 'string') return redactText(value, token)
  if (Array.isArray(value)) return value.map((entry) => redactValue(entry, token))
  if (isRecord(value)) return redactRecord(value, token)
  return value
}

function redactText(value: string, token: string): string {
  return token.length === 0 ? value : value.split(token).join('[redacted]')
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}
