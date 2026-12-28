export const PROTOCOL_VERSION_V2 = 2 as const

export const STAGE_ORDER_V2 = [
  'scan',
  'restore',
  'verify',
  'upscale',
  'output_verify',
  'assemble',
] as const

export type StageKeyV2 = (typeof STAGE_ORDER_V2)[number]
export type StageOrderV2 = typeof STAGE_ORDER_V2

export type StageRunStateV2 = 'running' | 'paused' | 'completed' | 'failed' | 'skipped'

export type UpscaleMode = 'restore_only' | 'upscale_only' | 'restore_then_upscale'
export type UpscaleFamily = 'fast' | 'temporal' | 'generative'
export type QualityPreset = 'fast' | 'balanced' | 'detail'
export type UpscaleFactor = 1.5 | 2.0 | 4.0

export type UpscaleScale =
  | { kind: 'factor'; value: UpscaleFactor }
  | { kind: 'target'; width: number; height: number }

export type TargetPolicy = 'preserve_aspect' | 'crop' | 'pad'
export type TemporalStability = 'native' | 'off' | 'flow_confidence'
export type DetailSynthesis = 'conservative' | 'balanced' | 'high'
export type DevicePolicy = 'auto' | 'explicit'
export type SegmentationMode = 'auto' | boolean
export type OutputContainer = 'auto' | 'mp4' | 'mkv'
export type OutputCodec = 'h264' | 'hevc' | 'av1'
export type OutputQuality = 'same_as_source' | 'higher'
export type OverwritePolicy = 'reject' | 'replace'
export type ColorPolicy = 'sdr_bt709_only'
export type UpscaleSourceKind = 'file' | 'directory'

export interface SegmentationSettings {
  enabled: SegmentationMode
  target_part_duration_seconds: number
  hard_cut_snap_tolerance_seconds: number
  keep_parts: boolean
}

export const DEFAULT_SEGMENTATION_SETTINGS: SegmentationSettings = {
  enabled: 'auto',
  target_part_duration_seconds: 300,
  hard_cut_snap_tolerance_seconds: 30,
  keep_parts: true,
}

export interface UpscaleSource {
  kind: UpscaleSourceKind
  path: string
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

export interface OutputSettings {
  output_root: string
  temp_root: string | null
  container: OutputContainer
  codec: OutputCodec
  quality: OutputQuality
  overwrite: OverwritePolicy
  color_policy: ColorPolicy
}

export interface TeaCacheSettingsV2 {
  mode: 'auto' | 'enabled' | 'disabled'
  threshold: number | null
}

export interface VerificationSettingsV2 {
  residual_block_threshold: number
  minimum_sharpness_gain: number
  max_retries: number
}

/**
 * Strict restoration-only subset of v1 `JobSettings`.
 * V2 `output` is authoritative for final output and temp paths, so v1 output
 * fields (`output_codec`, `quality`, `output_root`, `temp_root`, `limit_1080p`,
 * `keep_full_frame_rate`, `vr_video`, `export_patch`, `post_job_action`) are excluded.
 */
export interface RestorationSettingsSubset {
  detector_id?: 'rfdetr-seg-medium'
  model_id?: string
  sensitivity?: 'normal' | 'high'
  prior_demosaic_sensitivity?: 'normal' | 'high'
  minimum_area_percent?: number
  gap_bridge_frames?: number
  context_padding_frames?: number
  respect_hard_cuts?: boolean
  protect_faces?: boolean
  restore_even_if_uncensored?: boolean
  rescue_mode?: 'auto_guided' | 'direct_diffusion' | 'two_stage'
  ltx_strength?: number | null
  ltx_window_frames?: number | null
  ltx_overlap_frames?: number | null
  tail_reflect_pad_frames?: number | null
  full_frame?: boolean
  lora_paths?: string[]
  quantization?: 'auto' | 'fp8' | 'int8' | 'nf4' | 'none'
  tea_cache?: TeaCacheSettingsV2
  verification?: VerificationSettingsV2
  device_policy?: DevicePolicy
  device_ids?: string[]
  gpu_memory_cap_percent?: number
  ram_cap_bytes?: number | null
  gpu_time_cap_seconds?: number | null
  weights_root?: string | null
}

export interface CreateBatchRequest {
  sources: UpscaleSource[]
  recursive: boolean
  on_error: 'continue'
  mode: UpscaleMode
  profile_id: string | null
  restoration_settings: RestorationSettingsSubset | null
  upscale: UpscaleSettings | null
  output: OutputSettings
}

export interface CreateJobRequest {
  input: string
  mode: UpscaleMode
  profile_id: string | null
  restoration_settings: RestorationSettingsSubset | null
  upscale: UpscaleSettings | null
  output: OutputSettings
}

export type ApiV2ErrorCode =
  | 'validation_error'
  | 'unauthorized'
  | 'not_found'
  | 'conflict'
  | 'unsupported_color_profile'
  | 'model_unverified'
  | 'model_incompatible'
  | 'output_collision'
  | 'checkpoint_identity_mismatch'
  | 'engine_not_available'
  | 'batch_item_rejected'
  | 'internal_error'
  | (string & {})

export interface ApiV2Error {
  code: ApiV2ErrorCode
  message: string
  retryable: boolean
  details?: Record<string, unknown>
}

export interface ApiV2ErrorEnvelope {
  error: ApiV2Error
}

export type ApiV2Result<T> =
  | { ok: true; status: number; data: T }
  | { ok: false; status: number | null; error: ApiV2Error }

export type JobStateV2 =
  | 'queued'
  | 'probing'
  | 'scanning'
  | 'restoring'
  | 'verifying'
  | 'upscaling'
  | 'output_verifying'
  | 'assembling'
  | 'paused'
  | 'stopping'
  | 'stopped'
  | 'cancelling'
  | 'completed'
  | 'failed'
  | 'cancelled'

export type BatchItemState = JobStateV2 | 'rejected'

export type PartState =
  | 'queued'
  | 'processing'
  | 'finalizing'
  | 'ready'
  | 'partial_ready'
  | 'failed'

export interface PartVerificationSummary {
  verdict?: OutputVerificationVerdict | string | null
  summary?: string | null
  checks?: OutputVerificationCheck[]
}

export interface PartManifest {
  part_id: string
  part_index: number
  start_frame: number | null
  end_frame: number | null
  first_pts?: string | number | null
  last_pts?: string | number | null
  time_base?: string | null
  context_start_frame?: number | null
  context_end_frame?: number | null
  state: PartState
  output_path: string | null
  content_hash?: string | null
  frame_count?: number | null
  current_frame?: number | null
  progress_percent?: number | null
  verification?: PartVerificationSummary | string | null
  error?: ApiV2Error | string | null
}

export interface PartialOutputInfo {
  output_path: string | null
  included_part_ids: string[]
  start_frame?: number | null
  end_frame?: number | null
  first_pts?: string | number | null
  last_pts?: string | number | null
  time_base?: string | null
  frame_count?: number | null
  verification?: PartVerificationSummary | string | null
  assembly_error?: string | null
}

export interface SegmentPlan {
  enabled: SegmentationMode
  target_part_duration_seconds: number
  hard_cut_snap_tolerance_seconds: number
  keep_parts: boolean
  part_count?: number | null
  total_frames?: number | null
}

export interface BatchItem {
  input: string
  job_id: string | null
  state: BatchItemState
  error: ApiV2Error | null
  output_path?: string | null
  segment_plan?: SegmentPlan | null
  parts?: PartManifest[]
  ready_part_paths?: string[]
  partial_output_path?: string | null
  partial_output?: PartialOutputInfo | null
  resume_eligible?: boolean | null
  completed_percent?: number | null
  last_committed_frame?: number | null
  last_committed_pts?: string | number | null
  assembly_error?: string | null
  draining?: boolean | null
  discardable_artifact_ids?: string[]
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
  settings_revision: number
  accepted_count: number
  rejected_count: number
  items: BatchItem[]
  created_at?: string
  updated_at?: string
  counts?: Record<string, number>
  manifest?: UpscaleSource[] | string[]
  settings?: {
    mode: UpscaleMode
    profile_id: string | null
    restoration_settings: RestorationSettingsSubset | null
    upscale: UpscaleSettings | null
    output: OutputSettings
  }
}

export interface StageRunRecordV2 {
  job_id: string
  stage: StageKeyV2
  attempt: number
  state: StageRunStateV2
  started_at: string
  finished_at: string | null
  checkpoint: Record<string, unknown> | null
  error: ApiV2Error | Record<string, unknown> | null
}

export interface JobSnapshotV2 {
  job_id: string
  batch_id?: string | null
  state: JobStateV2
  stage: StageKeyV2 | null
  created_at: string
  updated_at: string
  mode?: UpscaleMode
  request?: Record<string, unknown>
  resolved_media?: Record<string, unknown> | null
  progress?: Record<string, unknown>
  effective_settings?: Record<string, unknown> | null
  retry_count?: number
  output_path?: string | null
  outputs?: Record<string, unknown> | string[] | null
  segment_plan?: SegmentPlan | null
  parts?: PartManifest[]
  ready_part_paths?: string[]
  partial_output_path?: string | null
  partial_output?: PartialOutputInfo | null
  resume_eligible?: boolean | null
  completed_percent?: number | null
  last_committed_frame?: number | null
  last_committed_pts?: string | number | null
  assembly_error?: string | null
  draining?: boolean | null
  discardable_artifact_ids?: string[]
  metrics?: Record<string, unknown> | null
  error: ApiV2Error | Record<string, unknown> | null
  requested_action?: 'pause' | 'stop' | 'cancel' | null
  event_cursor: number
  stage_runs?: StageRunRecordV2[]
}

export interface ModelDescriptorV2 {
  model_id: string
  display_name?: string
  family: UpscaleFamily
  revision?: string | null
  hashes?: Record<string, string> | string[] | null
  license_id?: string | null
  license_status?: string | null
  license_evidence?: Record<string, unknown> | string | null
  os_compatibility?: string[] | Record<string, unknown> | null
  scale_constraints?: Record<string, unknown> | null
  temporal_support?: boolean | string[] | Record<string, unknown> | null
  tiling_support?: boolean | Record<string, unknown> | null
  required_hardware?: Record<string, unknown> | null
  verification_state: 'verified' | 'unverified' | 'mismatch' | 'missing' | (string & {})
}

export type WsV2EventType =
  | 'job.snapshot'
  | 'job.state'
  | 'stage.changed'
  | 'probe.completed'
  | 'scan.progress'
  | 'span.updated'
  | 'restore.progress'
  | 'verification.result'
  | 'assembly.progress'
  | 'telemetry.sample'
  | 'log'
  | 'job.completed'
  | 'job.failed'
  | 'job.cancelled'
  | 'job.stopping'
  | 'job.stopped'
  | 'batch.snapshot'
  | 'batch.item'
  | 'upscale.progress'
  | 'upscale.profile'
  | 'output_verification.result'
  | 'part.progress'
  | 'part.ready'
  | 'output.partial_ready'

export interface WsV2Envelope<T = Record<string, unknown>> {
  protocol_version: typeof PROTOCOL_VERSION_V2
  job_id: string
  seq: number
  at: string
  type: WsV2EventType
  data: T
}

export interface WsV2AuthFrame {
  type: 'auth'
  protocol_version: typeof PROTOCOL_VERSION_V2
  token: string
}

export interface UpscaleProgressEventData {
  job_id: string
  model_id: string
  current_frame: number | null
  current_window: number | null
  completed_windows: number
  total_windows: number
  effective_resolution: { width: number; height: number } | string | null
  device: string | null
}

export interface UpscaleProfileEventData {
  job_id?: string
  vram_bytes: number | null
  ram_bytes: number | null
  elapsed_seconds: number | null
  selected_device: string | null
  rationale: string | null
}

export type OutputVerificationVerdict = 'pass' | 'borderline' | 'fail'

export interface OutputVerificationCheck {
  name: string
  measured: number | string | boolean | null
  threshold?: number | string | null
  verdict: OutputVerificationVerdict
  note?: string | null
}

export interface OutputVerificationEventData {
  job_id?: string
  checks: OutputVerificationCheck[]
  verdict: OutputVerificationVerdict
}

export interface PartProgressEventData {
  job_id?: string
  part_id: string
  part_index: number
  start_frame: number | null
  end_frame: number | null
  current_frame: number | null
  state: PartState
  progress_percent: number | null
}

export interface PartReadyEventData {
  job_id?: string
  part_id: string
  part_index: number
  state?: 'ready' | 'partial_ready'
  output_path: string
  content_hash?: string | null
  frame_count?: number | null
  start_frame?: number | null
  end_frame?: number | null
  first_pts?: string | number | null
  last_pts?: string | number | null
  time_base?: string | null
  verification?: PartVerificationSummary | string | null
}

export interface OutputPartialReadyEventData {
  job_id?: string
  output_path: string
  included_part_ids: string[]
  start_frame?: number | null
  end_frame?: number | null
  first_pts?: string | number | null
  last_pts?: string | number | null
  time_base?: string | null
  frame_count?: number | null
  verification?: PartVerificationSummary | string | null
}

export interface JobStoppingEventData {
  job_id?: string
  draining: boolean
  last_committed_frame: number | null
  last_committed_pts: string | number | null
}

export interface JobStoppedEventData {
  job_id?: string
  state: 'stopped'
  completed_percent: number | null
  ready_part_ids: string[]
  partial_ready_part_ids?: string[]
  partial_output_path: string | null
  resume_eligible: boolean
  assembly_error: string | null
}

export interface UpscaleApiV2Config {
  baseUrl: string | null
  token: string | null
  fetchImpl?: typeof fetch
}

export interface UpscaleApiV2Client {
  createBatch(req: CreateBatchRequest): Promise<ApiV2Result<BatchCreateResponse>>
  createJob(req: CreateJobRequest): Promise<ApiV2Result<BatchCreateResponse | JobSnapshotV2>>
  getBatch(batchId: string): Promise<ApiV2Result<BatchSnapshot>>
  pauseBatch(batchId: string): Promise<ApiV2Result<BatchSnapshot>>
  resumeBatch(batchId: string): Promise<ApiV2Result<BatchSnapshot>>
  stopBatch(batchId: string): Promise<ApiV2Result<BatchSnapshot>>
  /** Compatibility alias for non-destructive graceful Stop (`POST /api/v2/batches/{id}/cancel`). */
  cancelBatch(batchId: string): Promise<ApiV2Result<BatchSnapshot>>
  getJob(jobId: string): Promise<ApiV2Result<JobSnapshotV2>>
  pauseJob(jobId: string): Promise<ApiV2Result<JobSnapshotV2>>
  resumeJob(jobId: string): Promise<ApiV2Result<JobSnapshotV2>>
  stopJob(jobId: string): Promise<ApiV2Result<JobSnapshotV2>>
  /** Compatibility alias for non-destructive graceful Stop (`POST /api/v2/jobs/{id}/cancel`). */
  cancelJob(jobId: string): Promise<ApiV2Result<JobSnapshotV2>>
  /** Separate explicit destructive artifact discard. Never invoked by Stop. */
  discardJobArtifacts(jobId: string, artifactIds: string[]): Promise<ApiV2Result<JobSnapshotV2>>
  listModels(): Promise<ApiV2Result<ModelDescriptorV2[]>>
  createEventsAuthFrame(): WsV2AuthFrame | null
  buildEventsWebSocketUrl(): string | null
}

const URI_SCHEME_RE = /^[a-zA-Z][a-zA-Z0-9+.-]*:\/\//
const WINDOWS_DRIVE_ABS_RE = /^[a-zA-Z]:[\\/]/
const MODEL_ID_RE = /^[a-z0-9][a-z0-9._-]{0,127}$/
const UUID_V4_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/

const VALID_FAMILIES = new Set<string>(['fast', 'temporal', 'generative'])
const VALID_QUALITY_PRESETS = new Set<string>(['fast', 'balanced', 'detail'])
const VALID_SCALE_FACTORS = new Set<number>([1.5, 2.0, 4.0])
const VALID_TARGET_POLICIES = new Set<string>(['preserve_aspect', 'crop', 'pad'])
const VALID_TEMPORAL_STABILITIES = new Set<string>(['native', 'off', 'flow_confidence'])
const VALID_DETAIL_SYNTHESIS = new Set<string>(['conservative', 'balanced', 'high'])
const VALID_DEVICE_POLICIES = new Set<string>(['auto', 'explicit'])
const VALID_CONTAINERS = new Set<string>(['auto', 'mp4', 'mkv'])
const VALID_CODECS = new Set<string>(['h264', 'hevc', 'av1'])
const VALID_OUTPUT_QUALITIES = new Set<string>(['same_as_source', 'higher'])
const VALID_OVERWRITE_POLICIES = new Set<string>(['reject', 'replace'])
const VALID_MODES = new Set<string>(['restore_only', 'upscale_only', 'restore_then_upscale'])
const VALID_SOURCE_KINDS = new Set<string>(['file', 'directory'])
const VALID_SENSITIVITIES = new Set<string>(['normal', 'high'])
const VALID_RESCUE_MODES = new Set<string>(['auto_guided', 'direct_diffusion', 'two_stage'])
const VALID_QUANTIZATIONS = new Set<string>(['auto', 'fp8', 'int8', 'nf4', 'none'])
const VALID_TEACACHE_MODES = new Set<string>(['auto', 'enabled', 'disabled'])

function validationError(message: string, field: string): ApiV2Error {
  return {
    code: 'validation_error',
    message,
    retryable: false,
    details: { field },
  }
}

function isPositiveInteger(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && Number.isSafeInteger(value) && value > 0
}

function isNonNegativeInteger(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && Number.isSafeInteger(value) && value >= 0
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value)
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function prefixErrors(prefix: string, errors: ApiV2Error[]): ApiV2Error[] {
  return errors.map((err) => {
    const field = err.details?.field
    if (typeof field === 'string') {
      return {
        ...err,
        details: { ...err.details, field: `${prefix}.${field}` },
      }
    }
    return err
  })
}

export function isValidLocalAbsolutePath(value: string): boolean {
  if (typeof value !== 'string' || value.trim().length === 0) {
    return false
  }
  if (value.includes('\0')) {
    return false
  }
  if (URI_SCHEME_RE.test(value)) {
    return false
  }
  if (value.startsWith('\\\\') || value.startsWith('//')) {
    return false
  }
  return WINDOWS_DRIVE_ABS_RE.test(value) || value.startsWith('/')
}

export function validateUpscaleSettings(settings: UpscaleSettings): ApiV2Error[] {
  const errors: ApiV2Error[] = []

  if (!VALID_FAMILIES.has(settings.family)) {
    errors.push(validationError('family must be fast, temporal, or generative.', 'family'))
  }

  if (
    typeof settings.model_id !== 'string' ||
    (settings.model_id !== 'auto' && !MODEL_ID_RE.test(settings.model_id))
  ) {
    errors.push(
      validationError('model_id must be "auto" or a valid lowercase model identifier.', 'model_id'),
    )
  }

  if (!VALID_QUALITY_PRESETS.has(settings.quality_preset)) {
    errors.push(
      validationError('quality_preset must be fast, balanced, or detail.', 'quality_preset'),
    )
  }

  if (!isPlainObject(settings.scale)) {
    errors.push(validationError('scale must be a factor or target object.', 'scale'))
  } else if (settings.scale.kind === 'factor') {
    const value = settings.scale.value
    if (typeof value !== 'number' || !VALID_SCALE_FACTORS.has(value)) {
      errors.push(validationError('scale.value must be 1.5, 2.0, or 4.0.', 'scale.value'))
    }
  } else if (settings.scale.kind === 'target') {
    if (!isPositiveInteger(settings.scale.width)) {
      errors.push(validationError('scale.width must be a positive integer.', 'scale.width'))
    }
    if (!isPositiveInteger(settings.scale.height)) {
      errors.push(validationError('scale.height must be a positive integer.', 'scale.height'))
    }
  } else {
    errors.push(validationError('scale.kind must be "factor" or "target".', 'scale.kind'))
  }

  if (!VALID_TARGET_POLICIES.has(settings.target_policy)) {
    errors.push(
      validationError('target_policy must be preserve_aspect, crop, or pad.', 'target_policy'),
    )
  }

  if (!VALID_TEMPORAL_STABILITIES.has(settings.temporal_stability)) {
    errors.push(
      validationError(
        'temporal_stability must be native, off, or flow_confidence.',
        'temporal_stability',
      ),
    )
  }

  if (!VALID_DETAIL_SYNTHESIS.has(settings.detail_synthesis)) {
    errors.push(
      validationError(
        'detail_synthesis must be conservative, balanced, or high.',
        'detail_synthesis',
      ),
    )
  }

  if (!VALID_DEVICE_POLICIES.has(settings.device_policy)) {
    errors.push(validationError('device_policy must be auto or explicit.', 'device_policy'))
  }

  if (!Array.isArray(settings.device_ids)) {
    errors.push(validationError('device_ids must be an array of strings.', 'device_ids'))
  } else {
    const seen = new Set<string>()
    let hasInvalid = false
    let hasDuplicate = false
    for (const id of settings.device_ids) {
      if (typeof id !== 'string' || id.trim().length === 0) {
        hasInvalid = true
      } else if (seen.has(id)) {
        hasDuplicate = true
      } else {
        seen.add(id)
      }
    }
    if (hasInvalid) {
      errors.push(validationError('device_ids entries must be non-empty strings.', 'device_ids'))
    }
    if (hasDuplicate) {
      errors.push(validationError('device_ids must be unique.', 'device_ids'))
    }
    if (settings.device_policy === 'explicit' && settings.device_ids.length === 0) {
      errors.push(
        validationError('explicit device_policy requires at least one device_id.', 'device_ids'),
      )
    }
  }

  const tileSizeNull = settings.tile_size === null
  const tileOverlapNull = settings.tile_overlap === null
  if (tileSizeNull !== tileOverlapNull) {
    errors.push(
      validationError(
        'tile_size and tile_overlap must both be null or both be positive integers.',
        'tile_size',
      ),
    )
  } else if (!tileSizeNull) {
    if (!isPositiveInteger(settings.tile_size)) {
      errors.push(validationError('tile_size must be a positive integer or null.', 'tile_size'))
    }
    if (!isPositiveInteger(settings.tile_overlap)) {
      errors.push(
        validationError('tile_overlap must be a positive integer or null.', 'tile_overlap'),
      )
    }
  }

  errors.push(...prefixErrors('segmentation', validateSegmentationSettings(settings.segmentation)))

  return errors
}

export function validateSegmentationSettings(segmentation: SegmentationSettings): ApiV2Error[] {
  const errors: ApiV2Error[] = []
  if (!isPlainObject(segmentation)) {
    return [validationError('segmentation must be an object.', 'segmentation')]
  }

  const enabled = segmentation.enabled
  if (enabled !== 'auto' && typeof enabled !== 'boolean') {
    errors.push(validationError('enabled must be "auto", true, or false.', 'enabled'))
  }

  const target = segmentation.target_part_duration_seconds
  if (
    typeof target !== 'number' ||
    !Number.isInteger(target) ||
    !Number.isSafeInteger(target) ||
    target < 60 ||
    target > 1800
  ) {
    errors.push(
      validationError(
        'target_part_duration_seconds must be an integer between 60 and 1800.',
        'target_part_duration_seconds',
      ),
    )
  }

  const tolerance = segmentation.hard_cut_snap_tolerance_seconds
  if (
    typeof tolerance !== 'number' ||
    !Number.isInteger(tolerance) ||
    !Number.isSafeInteger(tolerance) ||
    tolerance < 0 ||
    tolerance > 60
  ) {
    errors.push(
      validationError(
        'hard_cut_snap_tolerance_seconds must be an integer between 0 and 60.',
        'hard_cut_snap_tolerance_seconds',
      ),
    )
  }

  if (typeof segmentation.keep_parts !== 'boolean') {
    errors.push(validationError('keep_parts must be a boolean.', 'keep_parts'))
  }

  return errors
}

export function validateOutputSettings(output: OutputSettings): ApiV2Error[] {
  const errors: ApiV2Error[] = []

  if (!isValidLocalAbsolutePath(output.output_root)) {
    errors.push(validationError('output_root must be an absolute local directory.', 'output_root'))
  }

  if (output.temp_root !== null && !isValidLocalAbsolutePath(output.temp_root)) {
    errors.push(
      validationError('temp_root must be an absolute local directory or null.', 'temp_root'),
    )
  }

  if (!VALID_CONTAINERS.has(output.container)) {
    errors.push(validationError('container must be auto, mp4, or mkv.', 'container'))
  }

  if (!VALID_CODECS.has(output.codec)) {
    errors.push(validationError('codec must be h264, hevc, or av1.', 'codec'))
  }

  if (!VALID_OUTPUT_QUALITIES.has(output.quality)) {
    errors.push(validationError('quality must be same_as_source or higher.', 'quality'))
  }

  if (!VALID_OVERWRITE_POLICIES.has(output.overwrite)) {
    errors.push(validationError('overwrite must be reject or replace.', 'overwrite'))
  }

  if (output.color_policy !== 'sdr_bt709_only') {
    errors.push({
      code: 'unsupported_color_profile',
      message: 'Only color_policy "sdr_bt709_only" is currently supported.',
      retryable: false,
      details: { field: 'color_policy' },
    })
  }

  return errors
}

function validateRestorationSettingsSubset(settings: RestorationSettingsSubset): ApiV2Error[] {
  const errors: ApiV2Error[] = []

  if (settings.detector_id !== undefined && settings.detector_id !== 'rfdetr-seg-medium') {
    errors.push(validationError('detector_id must be rfdetr-seg-medium.', 'detector_id'))
  }
  if (settings.model_id !== undefined && !MODEL_ID_RE.test(settings.model_id)) {
    errors.push(
      validationError('model_id must be a valid lowercase identifier.', 'model_id'),
    )
  }
  if (settings.sensitivity !== undefined && !VALID_SENSITIVITIES.has(settings.sensitivity)) {
    errors.push(validationError('sensitivity must be normal or high.', 'sensitivity'))
  }
  if (
    settings.prior_demosaic_sensitivity !== undefined &&
    !VALID_SENSITIVITIES.has(settings.prior_demosaic_sensitivity)
  ) {
    errors.push(
      validationError(
        'prior_demosaic_sensitivity must be normal or high.',
        'prior_demosaic_sensitivity',
      ),
    )
  }
  if (
    settings.minimum_area_percent !== undefined &&
    (!isFiniteNumber(settings.minimum_area_percent) ||
      settings.minimum_area_percent < 0 ||
      settings.minimum_area_percent > 100)
  ) {
    errors.push(
      validationError('minimum_area_percent must be between 0 and 100.', 'minimum_area_percent'),
    )
  }
  if (
    settings.gap_bridge_frames !== undefined &&
    !isNonNegativeInteger(settings.gap_bridge_frames)
  ) {
    errors.push(
      validationError('gap_bridge_frames must be a non-negative integer.', 'gap_bridge_frames'),
    )
  }
  if (
    settings.context_padding_frames !== undefined &&
    !isNonNegativeInteger(settings.context_padding_frames)
  ) {
    errors.push(
      validationError(
        'context_padding_frames must be a non-negative integer.',
        'context_padding_frames',
      ),
    )
  }
  if (settings.rescue_mode !== undefined && !VALID_RESCUE_MODES.has(settings.rescue_mode)) {
    errors.push(
      validationError(
        'rescue_mode must be auto_guided, direct_diffusion, or two_stage.',
        'rescue_mode',
      ),
    )
  }
  if (
    settings.ltx_strength !== undefined &&
    settings.ltx_strength !== null &&
    (!isFiniteNumber(settings.ltx_strength) ||
      settings.ltx_strength < 0.5 ||
      settings.ltx_strength > 1.4)
  ) {
    errors.push(validationError('ltx_strength must be between 0.50 and 1.40.', 'ltx_strength'))
  }
  if (
    settings.ltx_window_frames !== undefined &&
    settings.ltx_window_frames !== null &&
    !isPositiveInteger(settings.ltx_window_frames)
  ) {
    errors.push(
      validationError('ltx_window_frames must be a positive integer.', 'ltx_window_frames'),
    )
  }
  if (
    settings.ltx_overlap_frames !== undefined &&
    settings.ltx_overlap_frames !== null &&
    !isPositiveInteger(settings.ltx_overlap_frames)
  ) {
    errors.push(
      validationError('ltx_overlap_frames must be a positive integer.', 'ltx_overlap_frames'),
    )
  }
  if (
    settings.tail_reflect_pad_frames !== undefined &&
    settings.tail_reflect_pad_frames !== null &&
    !isNonNegativeInteger(settings.tail_reflect_pad_frames)
  ) {
    errors.push(
      validationError(
        'tail_reflect_pad_frames must be a non-negative integer.',
        'tail_reflect_pad_frames',
      ),
    )
  }
  if (settings.lora_paths !== undefined) {
    if (!Array.isArray(settings.lora_paths)) {
      errors.push(validationError('lora_paths must be an array of local paths.', 'lora_paths'))
    } else if (settings.lora_paths.some((p) => !isValidLocalAbsolutePath(p))) {
      errors.push(validationError('lora_paths must contain absolute local paths.', 'lora_paths'))
    }
  }
  if (settings.quantization !== undefined && !VALID_QUANTIZATIONS.has(settings.quantization)) {
    errors.push(
      validationError('quantization must be auto, fp8, int8, nf4, or none.', 'quantization'),
    )
  }
  if (settings.tea_cache !== undefined) {
    if (!isPlainObject(settings.tea_cache) || !VALID_TEACACHE_MODES.has(String(settings.tea_cache.mode))) {
      errors.push(
        validationError('tea_cache.mode must be auto, enabled, or disabled.', 'tea_cache.mode'),
      )
    } else if (
      settings.tea_cache.threshold !== null &&
      (!isFiniteNumber(settings.tea_cache.threshold) ||
        settings.tea_cache.threshold < 0 ||
        settings.tea_cache.threshold > 1)
    ) {
      errors.push(
        validationError('tea_cache.threshold must be between 0 and 1 or null.', 'tea_cache.threshold'),
      )
    }
  }
  if (settings.verification !== undefined) {
    const v = settings.verification
    if (
      !isFiniteNumber(v.residual_block_threshold) ||
      v.residual_block_threshold < 0 ||
      v.residual_block_threshold > 1
    ) {
      errors.push(
        validationError(
          'verification.residual_block_threshold must be between 0 and 1.',
          'verification.residual_block_threshold',
        ),
      )
    }
    if (!isFiniteNumber(v.minimum_sharpness_gain) || v.minimum_sharpness_gain < 0) {
      errors.push(
        validationError(
          'verification.minimum_sharpness_gain must be non-negative.',
          'verification.minimum_sharpness_gain',
        ),
      )
    }
    if (!isNonNegativeInteger(v.max_retries) || v.max_retries > 2) {
      errors.push(
        validationError('verification.max_retries must be an integer in 0..2.', 'verification.max_retries'),
      )
    }
  }
  if (settings.device_policy !== undefined && !VALID_DEVICE_POLICIES.has(settings.device_policy)) {
    errors.push(validationError('device_policy must be auto or explicit.', 'device_policy'))
  }
  if (settings.device_ids !== undefined) {
    const unique = new Set(settings.device_ids)
    if (!Array.isArray(settings.device_ids) || unique.size !== settings.device_ids.length) {
      errors.push(validationError('device_ids must be an array of unique strings.', 'device_ids'))
    }
  }
  if (
    settings.device_policy === 'explicit' &&
    (!Array.isArray(settings.device_ids) || settings.device_ids.length === 0)
  ) {
    errors.push(
      validationError('explicit device_policy requires at least one device_id.', 'device_ids'),
    )
  }
  if (
    settings.gpu_memory_cap_percent !== undefined &&
    (!isPositiveInteger(settings.gpu_memory_cap_percent) || settings.gpu_memory_cap_percent > 90)
  ) {
    errors.push(
      validationError(
        'gpu_memory_cap_percent must be an integer in 1..90.',
        'gpu_memory_cap_percent',
      ),
    )
  }
  if (
    settings.ram_cap_bytes !== undefined &&
    settings.ram_cap_bytes !== null &&
    !isPositiveInteger(settings.ram_cap_bytes)
  ) {
    errors.push(validationError('ram_cap_bytes must be a positive integer or null.', 'ram_cap_bytes'))
  }
  if (
    settings.gpu_time_cap_seconds !== undefined &&
    settings.gpu_time_cap_seconds !== null &&
    !isPositiveInteger(settings.gpu_time_cap_seconds)
  ) {
    errors.push(
      validationError(
        'gpu_time_cap_seconds must be a positive integer or null.',
        'gpu_time_cap_seconds',
      ),
    )
  }
  if (
    settings.weights_root !== undefined &&
    settings.weights_root !== null &&
    !isValidLocalAbsolutePath(settings.weights_root)
  ) {
    errors.push(
      validationError('weights_root must be an absolute local directory or null.', 'weights_root'),
    )
  }

  return errors
}

function validateModeAndRestoration(
  mode: UpscaleMode,
  profileId: string | null,
  restorationSettings: RestorationSettingsSubset | null,
  upscale: UpscaleSettings | null,
): ApiV2Error[] {
  const errors: ApiV2Error[] = []

  if (!VALID_MODES.has(mode)) {
    errors.push(
      validationError('mode must be restore_only, upscale_only, or restore_then_upscale.', 'mode'),
    )
  }

  if (profileId !== null && (typeof profileId !== 'string' || !UUID_V4_RE.test(profileId))) {
    errors.push(validationError('profile_id must be null or a lowercase UUIDv4.', 'profile_id'))
  }

  if (mode === 'upscale_only') {
    if (restorationSettings !== null) {
      errors.push(
        validationError(
          'restoration_settings must be null when mode is upscale_only.',
          'restoration_settings',
        ),
      )
    }
    if (upscale === null) {
      errors.push(
        validationError('upscale settings are required when mode is upscale_only.', 'upscale'),
      )
    }
  } else if (mode === 'restore_only' || mode === 'restore_then_upscale') {
    if (mode === 'restore_only' && upscale !== null) {
      errors.push(
        validationError('upscale must be null when mode is restore_only.', 'upscale'),
      )
    }
    if (mode === 'restore_then_upscale' && upscale === null) {
      errors.push(
        validationError(
          'upscale settings are required when mode is restore_then_upscale.',
          'upscale',
        ),
      )
    }
    if (restorationSettings === null && profileId === null) {
      errors.push(
        validationError(
          `${mode} requires restoration_settings or a profile_id.`,
          'restoration_settings',
        ),
      )
    } else if (restorationSettings !== null) {
      if (!isPlainObject(restorationSettings)) {
        errors.push(
          validationError(
            'restoration_settings must be an object or null.',
            'restoration_settings',
          ),
        )
      } else {
        errors.push(
          ...prefixErrors(
            'restoration_settings',
            validateRestorationSettingsSubset(restorationSettings),
          ),
        )
      }
    }
  }

  return errors
}

export function validateCreateBatchRequest(req: CreateBatchRequest): ApiV2Error[] {
  const errors: ApiV2Error[] = []

  if (!Array.isArray(req.sources) || req.sources.length === 0) {
    errors.push(validationError('sources must be a non-empty array.', 'sources'))
  } else {
    req.sources.forEach((source, index) => {
      if (!isPlainObject(source)) {
        errors.push(validationError('source entry must be an object.', `sources[${index}]`))
        return
      }
      if (!VALID_SOURCE_KINDS.has(source.kind)) {
        errors.push(
          validationError('source kind must be file or directory.', `sources[${index}].kind`),
        )
      }
      if (!isValidLocalAbsolutePath(source.path)) {
        errors.push(
          validationError(
            'source path must be an absolute local path.',
            `sources[${index}].path`,
          ),
        )
      }
    })
  }

  if (typeof req.recursive !== 'boolean') {
    errors.push(validationError('recursive must be a boolean.', 'recursive'))
  }

  if (req.on_error !== 'continue') {
    errors.push(validationError('on_error must be "continue".', 'on_error'))
  }

  errors.push(
    ...validateModeAndRestoration(req.mode, req.profile_id, req.restoration_settings, req.upscale),
  )
  if (req.upscale !== null) {
    errors.push(...prefixErrors('upscale', validateUpscaleSettings(req.upscale)))
  }
  errors.push(...prefixErrors('output', validateOutputSettings(req.output)))

  return errors
}

export function validateCreateJobRequest(req: CreateJobRequest): ApiV2Error[] {
  const errors: ApiV2Error[] = []

  if (!isValidLocalAbsolutePath(req.input)) {
    errors.push(validationError('input must be an absolute local file path.', 'input'))
  }

  errors.push(
    ...validateModeAndRestoration(req.mode, req.profile_id, req.restoration_settings, req.upscale),
  )
  if (req.upscale !== null) {
    errors.push(...prefixErrors('upscale', validateUpscaleSettings(req.upscale)))
  }
  errors.push(...prefixErrors('output', validateOutputSettings(req.output)))

  return errors
}

export function serializeSegmentationSettings(
  segmentation: SegmentationSettings,
): SegmentationSettings {
  return {
    enabled: segmentation.enabled,
    target_part_duration_seconds: segmentation.target_part_duration_seconds,
    hard_cut_snap_tolerance_seconds: segmentation.hard_cut_snap_tolerance_seconds,
    keep_parts: segmentation.keep_parts,
  }
}

export function serializeUpscaleSettings(settings: UpscaleSettings): UpscaleSettings {
  const scale: UpscaleScale =
    settings.scale.kind === 'factor'
      ? { kind: 'factor', value: settings.scale.value }
      : { kind: 'target', width: settings.scale.width, height: settings.scale.height }

  return {
    family: settings.family,
    model_id: settings.model_id,
    quality_preset: settings.quality_preset,
    scale,
    target_policy: settings.target_policy,
    temporal_stability: settings.temporal_stability,
    detail_synthesis: settings.detail_synthesis,
    device_policy: settings.device_policy,
    device_ids: [...settings.device_ids],
    tile_size: settings.tile_size,
    tile_overlap: settings.tile_overlap,
    segmentation: serializeSegmentationSettings(settings.segmentation),
  }
}

export function serializeOutputSettings(output: OutputSettings): OutputSettings {
  return {
    output_root: output.output_root,
    temp_root: output.temp_root,
    container: output.container,
    codec: output.codec,
    quality: output.quality,
    overwrite: output.overwrite,
    color_policy: output.color_policy,
  }
}

export function serializeRestorationSettingsSubset(
  settings: RestorationSettingsSubset,
): RestorationSettingsSubset {
  const out: RestorationSettingsSubset = {}

  if (settings.detector_id !== undefined) out.detector_id = settings.detector_id
  if (settings.model_id !== undefined) out.model_id = settings.model_id
  if (settings.sensitivity !== undefined) out.sensitivity = settings.sensitivity
  if (settings.prior_demosaic_sensitivity !== undefined) {
    out.prior_demosaic_sensitivity = settings.prior_demosaic_sensitivity
  }
  if (settings.minimum_area_percent !== undefined) {
    out.minimum_area_percent = settings.minimum_area_percent
  }
  if (settings.gap_bridge_frames !== undefined) out.gap_bridge_frames = settings.gap_bridge_frames
  if (settings.context_padding_frames !== undefined) {
    out.context_padding_frames = settings.context_padding_frames
  }
  if (settings.respect_hard_cuts !== undefined) out.respect_hard_cuts = settings.respect_hard_cuts
  if (settings.protect_faces !== undefined) out.protect_faces = settings.protect_faces
  if (settings.restore_even_if_uncensored !== undefined) {
    out.restore_even_if_uncensored = settings.restore_even_if_uncensored
  }
  if (settings.rescue_mode !== undefined) out.rescue_mode = settings.rescue_mode
  if (settings.ltx_strength !== undefined) out.ltx_strength = settings.ltx_strength
  if (settings.ltx_window_frames !== undefined) out.ltx_window_frames = settings.ltx_window_frames
  if (settings.ltx_overlap_frames !== undefined) {
    out.ltx_overlap_frames = settings.ltx_overlap_frames
  }
  if (settings.tail_reflect_pad_frames !== undefined) {
    out.tail_reflect_pad_frames = settings.tail_reflect_pad_frames
  }
  if (settings.full_frame !== undefined) out.full_frame = settings.full_frame
  if (settings.lora_paths !== undefined) out.lora_paths = [...settings.lora_paths]
  if (settings.quantization !== undefined) out.quantization = settings.quantization
  if (settings.tea_cache !== undefined) {
    out.tea_cache = {
      mode: settings.tea_cache.mode,
      threshold: settings.tea_cache.threshold,
    }
  }
  if (settings.verification !== undefined) {
    out.verification = {
      residual_block_threshold: settings.verification.residual_block_threshold,
      minimum_sharpness_gain: settings.verification.minimum_sharpness_gain,
      max_retries: settings.verification.max_retries,
    }
  }
  if (settings.device_policy !== undefined) out.device_policy = settings.device_policy
  if (settings.device_ids !== undefined) out.device_ids = [...settings.device_ids]
  if (settings.gpu_memory_cap_percent !== undefined) {
    out.gpu_memory_cap_percent = settings.gpu_memory_cap_percent
  }
  if (settings.ram_cap_bytes !== undefined) out.ram_cap_bytes = settings.ram_cap_bytes
  if (settings.gpu_time_cap_seconds !== undefined) {
    out.gpu_time_cap_seconds = settings.gpu_time_cap_seconds
  }
  if (settings.weights_root !== undefined) out.weights_root = settings.weights_root

  return out
}

export function serializeCreateBatchRequest(req: CreateBatchRequest): CreateBatchRequest {
  return {
    sources: req.sources.map((s) => ({ kind: s.kind, path: s.path })),
    recursive: req.recursive,
    on_error: req.on_error,
    mode: req.mode,
    profile_id: req.profile_id,
    restoration_settings:
      req.restoration_settings === null
        ? null
        : serializeRestorationSettingsSubset(req.restoration_settings),
    upscale: req.upscale === null ? null : serializeUpscaleSettings(req.upscale),
    output: serializeOutputSettings(req.output),
  }
}

export function serializeCreateJobRequest(req: CreateJobRequest): CreateJobRequest {
  return {
    input: req.input,
    mode: req.mode,
    profile_id: req.profile_id,
    restoration_settings:
      req.restoration_settings === null
        ? null
        : serializeRestorationSettingsSubset(req.restoration_settings),
    upscale: req.upscale === null ? null : serializeUpscaleSettings(req.upscale),
    output: serializeOutputSettings(req.output),
  }
}

function parseLoopbackBaseUrl(baseUrl: string): URL | null {
  let parsed: URL
  try {
    parsed = new URL(baseUrl)
  } catch {
    return null
  }
  if (parsed.protocol !== 'http:') {
    return null
  }
  if (parsed.username !== '' || parsed.password !== '') {
    return null
  }
  if (parsed.hostname !== '127.0.0.1' && parsed.hostname !== 'localhost') {
    return null
  }
  if (parsed.port === '') {
    return null
  }
  const port = Number(parsed.port)
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    return null
  }
  if (parsed.pathname !== '/' && parsed.pathname !== '') {
    return null
  }
  if (parsed.search !== '' || parsed.hash !== '') {
    return null
  }
  return parsed
}

function redactToken(text: string, token: string | null): string {
  if (!token || token.length === 0) {
    return text
  }
  return text.split(token).join('[REDACTED]')
}

function redactUnknown(value: unknown, token: string | null): unknown {
  if (!token || token.length === 0) {
    return value
  }
  if (typeof value === 'string') {
    return redactToken(value, token)
  }
  if (Array.isArray(value)) {
    return value.map((item) => redactUnknown(item, token))
  }
  if (isPlainObject(value)) {
    const out: Record<string, unknown> = {}
    for (const [k, v] of Object.entries(value)) {
      out[k] = redactUnknown(v, token)
    }
    return out
  }
  return value
}

function parseErrorEnvelope(
  body: unknown,
  status: number,
  token: string | null,
): ApiV2Error {
  if (isPlainObject(body) && isPlainObject(body.error)) {
    const err = body.error
    const code = typeof err.code === 'string' && err.code.length > 0 ? err.code : 'internal_error'
    const message =
      typeof err.message === 'string' && err.message.length > 0
        ? redactToken(err.message, token)
        : `API v2 request failed with status ${status}.`
    const retryable = err.retryable === true
    const details = isPlainObject(err.details)
      ? (redactUnknown(err.details, token) as Record<string, unknown>)
      : undefined
    return details === undefined ? { code, message, retryable } : { code, message, retryable, details }
  }

  return {
    code:
      status === 401
        ? 'unauthorized'
        : status === 404
          ? 'not_found'
          : status === 409
            ? 'conflict'
            : status === 400
              ? 'validation_error'
              : 'internal_error',
    message: `API v2 request failed with HTTP ${status}.`,
    retryable: status >= 500 || status === 503,
  }
}

const NOT_CONNECTED_ERROR: ApiV2Error = {
  code: 'engine_not_available',
  message: 'Core backend API v2 is not connected (missing loopback session).',
  retryable: false,
}

export function createUpscaleApiV2Client(config: UpscaleApiV2Config): UpscaleApiV2Client {
  const token =
    typeof config.token === 'string' && config.token.trim().length > 0 ? config.token.trim() : null
  const rawBaseUrl =
    typeof config.baseUrl === 'string' && config.baseUrl.trim().length > 0
      ? config.baseUrl.trim()
      : null
  const parsedBaseUrl = rawBaseUrl !== null ? parseLoopbackBaseUrl(rawBaseUrl) : null
  const origin = parsedBaseUrl !== null ? `http://${parsedBaseUrl.hostname}:${parsedBaseUrl.port}` : null
  const fetchFn: typeof fetch =
    config.fetchImpl ?? ((input, init) => globalThis.fetch(input, init))

  async function request<T>(
    method: 'GET' | 'POST',
    path: string,
    body?: unknown,
  ): Promise<ApiV2Result<T>> {
    if (rawBaseUrl === null || token === null) {
      return { ok: false, status: null, error: NOT_CONNECTED_ERROR }
    }
    if (origin === null) {
      return {
        ok: false,
        status: null,
        error: {
          code: 'validation_error',
          message:
            'API v2 baseUrl must be a loopback origin (http://127.0.0.1:<port> or http://localhost:<port>) without credentials.',
          retryable: false,
          details: { field: 'baseUrl' },
        },
      }
    }

    const headers: Record<string, string> = {
      Authorization: `Bearer ${token}`,
      'Content-Type': 'application/json; charset=utf-8',
      Accept: 'application/json',
    }

    const init: RequestInit =
      body === undefined
        ? { method, headers }
        : { method, headers, body: JSON.stringify(body) }

    let response: Response
    try {
      response = await fetchFn(`${origin}${path}`, init)
    } catch (err) {
      const detail = err instanceof Error ? err.message : String(err)
      return {
        ok: false,
        status: null,
        error: {
          code: 'engine_not_available',
          message: redactToken(`Failed to reach core backend API v2: ${detail}`, token),
          retryable: true,
        },
      }
    }

    let parsedBody: unknown = null
    try {
      const text = await response.text()
      if (text.trim().length > 0) {
        parsedBody = JSON.parse(text)
      }
    } catch {
      parsedBody = null
    }

    if (!response.ok) {
      return {
        ok: false,
        status: response.status,
        error: parseErrorEnvelope(parsedBody, response.status, token),
      }
    }

    return {
      ok: true,
      status: response.status,
      data: parsedBody as T,
    }
  }

  function validateIdParam(id: string, field: string): ApiV2Error | null {
    if (typeof id !== 'string' || id.trim().length === 0) {
      return validationError(`${field} must be a non-empty string.`, field)
    }
    return null
  }

  function collapseValidationErrors(errors: ApiV2Error[]): ApiV2Error {
    if (errors.length === 1) {
      return errors[0]
    }
    return {
      code: errors[0].code,
      message: errors[0].message,
      retryable: false,
      details: {
        field: errors[0].details?.field,
        errors: errors.map((e) => ({
          code: e.code,
          message: e.message,
          field: e.details?.field ?? null,
        })),
      },
    }
  }

  return {
    async createBatch(req: CreateBatchRequest): Promise<ApiV2Result<BatchCreateResponse>> {
      const errors = validateCreateBatchRequest(req)
      if (errors.length > 0) {
        return { ok: false, status: null, error: collapseValidationErrors(errors) }
      }
      return request<BatchCreateResponse>('POST', '/api/v2/batches', serializeCreateBatchRequest(req))
    },

    async createJob(req: CreateJobRequest): Promise<ApiV2Result<BatchCreateResponse | JobSnapshotV2>> {
      const errors = validateCreateJobRequest(req)
      if (errors.length > 0) {
        return { ok: false, status: null, error: collapseValidationErrors(errors) }
      }
      return request<BatchCreateResponse | JobSnapshotV2>(
        'POST',
        '/api/v2/jobs',
        serializeCreateJobRequest(req),
      )
    },

    async getBatch(batchId: string): Promise<ApiV2Result<BatchSnapshot>> {
      const idErr = validateIdParam(batchId, 'batch_id')
      if (idErr) return { ok: false, status: null, error: idErr }
      return request<BatchSnapshot>('GET', `/api/v2/batches/${encodeURIComponent(batchId)}`)
    },

    async pauseBatch(batchId: string): Promise<ApiV2Result<BatchSnapshot>> {
      const idErr = validateIdParam(batchId, 'batch_id')
      if (idErr) return { ok: false, status: null, error: idErr }
      return request<BatchSnapshot>('POST', `/api/v2/batches/${encodeURIComponent(batchId)}/pause`)
    },

    async resumeBatch(batchId: string): Promise<ApiV2Result<BatchSnapshot>> {
      const idErr = validateIdParam(batchId, 'batch_id')
      if (idErr) return { ok: false, status: null, error: idErr }
      return request<BatchSnapshot>('POST', `/api/v2/batches/${encodeURIComponent(batchId)}/resume`)
    },

    async stopBatch(batchId: string): Promise<ApiV2Result<BatchSnapshot>> {
      const idErr = validateIdParam(batchId, 'batch_id')
      if (idErr) return { ok: false, status: null, error: idErr }
      return request<BatchSnapshot>('POST', `/api/v2/batches/${encodeURIComponent(batchId)}/stop`)
    },

    async cancelBatch(batchId: string): Promise<ApiV2Result<BatchSnapshot>> {
      const idErr = validateIdParam(batchId, 'batch_id')
      if (idErr) return { ok: false, status: null, error: idErr }
      return request<BatchSnapshot>('POST', `/api/v2/batches/${encodeURIComponent(batchId)}/cancel`)
    },

    async getJob(jobId: string): Promise<ApiV2Result<JobSnapshotV2>> {
      const idErr = validateIdParam(jobId, 'job_id')
      if (idErr) return { ok: false, status: null, error: idErr }
      return request<JobSnapshotV2>('GET', `/api/v2/jobs/${encodeURIComponent(jobId)}`)
    },

    async pauseJob(jobId: string): Promise<ApiV2Result<JobSnapshotV2>> {
      const idErr = validateIdParam(jobId, 'job_id')
      if (idErr) return { ok: false, status: null, error: idErr }
      return request<JobSnapshotV2>('POST', `/api/v2/jobs/${encodeURIComponent(jobId)}/pause`)
    },

    async resumeJob(jobId: string): Promise<ApiV2Result<JobSnapshotV2>> {
      const idErr = validateIdParam(jobId, 'job_id')
      if (idErr) return { ok: false, status: null, error: idErr }
      return request<JobSnapshotV2>('POST', `/api/v2/jobs/${encodeURIComponent(jobId)}/resume`)
    },

    async stopJob(jobId: string): Promise<ApiV2Result<JobSnapshotV2>> {
      const idErr = validateIdParam(jobId, 'job_id')
      if (idErr) return { ok: false, status: null, error: idErr }
      return request<JobSnapshotV2>('POST', `/api/v2/jobs/${encodeURIComponent(jobId)}/stop`)
    },

    async cancelJob(jobId: string): Promise<ApiV2Result<JobSnapshotV2>> {
      const idErr = validateIdParam(jobId, 'job_id')
      if (idErr) return { ok: false, status: null, error: idErr }
      return request<JobSnapshotV2>('POST', `/api/v2/jobs/${encodeURIComponent(jobId)}/cancel`)
    },

    async discardJobArtifacts(
      jobId: string,
      artifactIds: string[],
    ): Promise<ApiV2Result<JobSnapshotV2>> {
      const idErr = validateIdParam(jobId, 'job_id')
      if (idErr) return { ok: false, status: null, error: idErr }
      if (
        !Array.isArray(artifactIds) ||
        artifactIds.length === 0 ||
        artifactIds.some((id) => typeof id !== 'string' || id.trim().length === 0)
      ) {
        return {
          ok: false,
          status: null,
          error: validationError(
            'artifact_ids must be a non-empty array of enumerated artifact IDs.',
            'artifact_ids',
          ),
        }
      }
      return request<JobSnapshotV2>(
        'POST',
        `/api/v2/jobs/${encodeURIComponent(jobId)}/discard`,
        { artifact_ids: [...new Set(artifactIds)] },
      )
    },

    async listModels(): Promise<ApiV2Result<ModelDescriptorV2[]>> {
      return request<ModelDescriptorV2[]>('GET', '/api/v2/models')
    },

    createEventsAuthFrame(): WsV2AuthFrame | null {
      if (token === null) {
        return null
      }
      return {
        type: 'auth',
        protocol_version: PROTOCOL_VERSION_V2,
        token,
      }
    },

    buildEventsWebSocketUrl(): string | null {
      if (parsedBaseUrl === null) {
        return null
      }
      return `ws://${parsedBaseUrl.hostname}:${parsedBaseUrl.port}/api/v2/events`
    },
  }
}

export interface AppliedWsV2EventResult {
  applied: boolean
  lastSeq: number | null
  batch: BatchSnapshot | null
}

function isReadyPartState(state: PartState): state is 'ready' | 'partial_ready' {
  return state === 'ready' || state === 'partial_ready'
}

function upsertPartManifest(existing: PartManifest[] | undefined, next: PartManifest): PartManifest[] {
  const list = existing ? [...existing] : []
  const idx = list.findIndex((p) => p.part_id === next.part_id)
  if (idx >= 0) {
    list[idx] = { ...list[idx], ...next }
  } else {
    list.push(next)
  }
  list.sort((a, b) => a.part_index - b.part_index)
  return list
}

function collectReadyPartPaths(parts: PartManifest[]): string[] {
  const seen = new Set<string>()
  const out: string[] = []
  for (const part of parts) {
    if (isReadyPartState(part.state) && typeof part.output_path === 'string' && part.output_path.length > 0) {
      if (!seen.has(part.output_path)) {
        seen.add(part.output_path)
        out.push(part.output_path)
      }
    }
  }
  return out
}

/**
 * Pure durable event reducer for WebSocket v2 events.
 * - Rejects non-v2 events and stale/duplicate sequence cursors (`seq <= lastSeq`).
 * - Never fabricates missing fields or exposes `output_path` for unverified/non-ready parts.
 * - Handles `batch.snapshot`, `batch.item`, `part.progress`, `part.ready`,
 *   `output.partial_ready`, `job.stopping`, and `job.stopped` durably.
 */
export function applyWsV2EventToBatch(
  batch: BatchSnapshot | null,
  lastSeq: number | null,
  event: WsV2Envelope<unknown>,
): AppliedWsV2EventResult {
  if (!isPlainObject(event) || event.protocol_version !== PROTOCOL_VERSION_V2) {
    return { applied: false, lastSeq, batch }
  }
  if (typeof event.seq !== 'number' || !Number.isInteger(event.seq) || event.seq < 0) {
    return { applied: false, lastSeq, batch }
  }
  if (lastSeq !== null && event.seq <= lastSeq) {
    return { applied: false, lastSeq, batch }
  }

  const nextSeq = event.seq
  const data = isPlainObject(event.data) ? event.data : null
  if (!data) {
    return { applied: false, lastSeq: nextSeq, batch }
  }

  if (event.type === 'batch.snapshot') {
    if (typeof data.batch_id === 'string' && Array.isArray(data.items)) {
      const nextBatch = data as unknown as BatchSnapshot
      return {
        applied: true,
        lastSeq: nextSeq,
        batch: {
          ...nextBatch,
          items: nextBatch.items.map((item) => {
            const safeParts = Array.isArray(item.parts)
              ? item.parts.map((part) => ({
                  ...part,
                  output_path: isReadyPartState(part.state) ? part.output_path ?? null : null,
                }))
              : undefined
            return {
              ...item,
              parts: safeParts,
              ready_part_paths: safeParts ? collectReadyPartPaths(safeParts) : item.ready_part_paths,
            }
          }),
        },
      }
    }
    return { applied: false, lastSeq: nextSeq, batch }
  }

  if (!batch) {
    return { applied: false, lastSeq: nextSeq, batch: null }
  }

  if (event.type === 'batch.item') {
    const targetJobId = typeof data.job_id === 'string' ? data.job_id : null
    const targetInput = typeof data.input === 'string' ? data.input : null
    const nextItems = batch.items.map((item) => {
      const match =
        (targetJobId !== null && item.job_id === targetJobId) ||
        (targetInput !== null && item.input === targetInput)
      if (!match) return item
      const updated = { ...item, ...(data as Partial<BatchItem>) }
      if (Array.isArray(updated.parts)) {
        updated.parts = updated.parts.map((part) => ({
          ...part,
          output_path: isReadyPartState(part.state) ? part.output_path ?? null : null,
        }))
        updated.ready_part_paths = collectReadyPartPaths(updated.parts)
      }
      return updated
    })
    return { applied: true, lastSeq: nextSeq, batch: { ...batch, items: nextItems } }
  }

  const targetJobId =
    typeof data.job_id === 'string' && data.job_id.length > 0 ? data.job_id : event.job_id
  const idx = batch.items.findIndex((item) => item.job_id === targetJobId)
  if (idx < 0) {
    return { applied: false, lastSeq: nextSeq, batch }
  }

  const item = batch.items[idx]
  let updatedItem: BatchItem = item

  if (event.type === 'part.progress') {
    const p = data as unknown as PartProgressEventData
    if (typeof p.part_id === 'string' && typeof p.part_index === 'number') {
      const existingPart = item.parts?.find((part) => part.part_id === p.part_id)
      const safeOutputPath =
        existingPart && isReadyPartState(p.state) ? existingPart.output_path : null
      const nextParts = upsertPartManifest(item.parts, {
        part_id: p.part_id,
        part_index: p.part_index,
        start_frame: p.start_frame ?? existingPart?.start_frame ?? null,
        end_frame: p.end_frame ?? existingPart?.end_frame ?? null,
        current_frame: p.current_frame ?? null,
        state: p.state,
        progress_percent:
          typeof p.progress_percent === 'number' && Number.isFinite(p.progress_percent)
            ? p.progress_percent
            : null,
        output_path: safeOutputPath,
      })
      updatedItem = {
        ...item,
        parts: nextParts,
        ready_part_paths: collectReadyPartPaths(nextParts),
      }
    }
  } else if (event.type === 'part.ready') {
    const p = data as unknown as PartReadyEventData
    if (
      typeof p.part_id === 'string' &&
      typeof p.part_index === 'number' &&
      typeof p.output_path === 'string' &&
      p.output_path.length > 0
    ) {
      const existingPart = item.parts?.find((part) => part.part_id === p.part_id)
      const state: PartState = p.state === 'partial_ready' ? 'partial_ready' : 'ready'
      const nextParts = upsertPartManifest(item.parts, {
        part_id: p.part_id,
        part_index: p.part_index,
        start_frame: p.start_frame ?? existingPart?.start_frame ?? null,
        end_frame: p.end_frame ?? existingPart?.end_frame ?? null,
        first_pts: p.first_pts ?? existingPart?.first_pts ?? null,
        last_pts: p.last_pts ?? existingPart?.last_pts ?? null,
        time_base: p.time_base ?? existingPart?.time_base ?? null,
        state,
        output_path: p.output_path,
        content_hash: p.content_hash ?? existingPart?.content_hash ?? null,
        frame_count: p.frame_count ?? existingPart?.frame_count ?? null,
        progress_percent: state === 'ready' ? 100 : (existingPart?.progress_percent ?? null),
        verification: p.verification ?? existingPart?.verification ?? null,
      })
      updatedItem = {
        ...item,
        parts: nextParts,
        ready_part_paths: collectReadyPartPaths(nextParts),
      }
    }
  } else if (event.type === 'output.partial_ready') {
    const p = data as unknown as OutputPartialReadyEventData
    if (typeof p.output_path === 'string' && p.output_path.length > 0) {
      updatedItem = {
        ...item,
        partial_output_path: p.output_path,
        partial_output: {
          output_path: p.output_path,
          included_part_ids: Array.isArray(p.included_part_ids) ? [...p.included_part_ids] : [],
          start_frame: p.start_frame ?? null,
          end_frame: p.end_frame ?? null,
          first_pts: p.first_pts ?? null,
          last_pts: p.last_pts ?? null,
          time_base: p.time_base ?? null,
          frame_count: p.frame_count ?? null,
          verification: p.verification ?? null,
        },
      }
    }
  } else if (event.type === 'job.stopping') {
    const p = data as unknown as JobStoppingEventData
    updatedItem = {
      ...item,
      state: 'stopping',
      draining: p.draining === true,
      last_committed_frame: p.last_committed_frame ?? item.last_committed_frame ?? null,
      last_committed_pts: p.last_committed_pts ?? item.last_committed_pts ?? null,
    }
  } else if (event.type === 'job.stopped') {
    const p = data as unknown as JobStoppedEventData
    const readyIds = new Set([
      ...(Array.isArray(p.ready_part_ids) ? p.ready_part_ids : []),
      ...(Array.isArray(p.partial_ready_part_ids) ? p.partial_ready_part_ids : []),
    ])
    const preservedParts = item.parts
      ? item.parts.filter((part) => readyIds.size === 0 || readyIds.has(part.part_id) || isReadyPartState(part.state))
      : undefined
    const nextPartialPath =
      typeof p.partial_output_path === 'string' && p.partial_output_path.length > 0
        ? p.partial_output_path
        : null
    updatedItem = {
      ...item,
      state: 'stopped',
      draining: false,
      completed_percent:
        typeof p.completed_percent === 'number' && Number.isFinite(p.completed_percent)
          ? p.completed_percent
          : null,
      partial_output_path: nextPartialPath,
      resume_eligible: p.resume_eligible === true,
      assembly_error: typeof p.assembly_error === 'string' ? p.assembly_error : null,
      parts: item.parts,
      ready_part_paths: preservedParts ? collectReadyPartPaths(preservedParts) : item.ready_part_paths,
    }
  } else {
    return { applied: false, lastSeq: nextSeq, batch }
  }

  if (updatedItem === item) {
    return { applied: false, lastSeq: nextSeq, batch }
  }

  const nextItems = [...batch.items]
  nextItems[idx] = updatedItem
  return { applied: true, lastSeq: nextSeq, batch: { ...batch, items: nextItems } }
}

/**
 * Creates a deeply cloned, frozen `CreateBatchRequest` snapshot so later edits
 * to the draft editor or sibling batches can never leak into this batch.
 */
export function freezeCreateBatchRequest(req: CreateBatchRequest): CreateBatchRequest {
  const serialized = serializeCreateBatchRequest(req)
  if (serialized.upscale !== null) {
    Object.freeze(serialized.upscale.scale)
    Object.freeze(serialized.upscale.device_ids)
    Object.freeze(serialized.upscale.segmentation)
    Object.freeze(serialized.upscale)
  }
  if (serialized.restoration_settings !== null) {
    if (serialized.restoration_settings.lora_paths) {
      Object.freeze(serialized.restoration_settings.lora_paths)
    }
    if (serialized.restoration_settings.device_ids) {
      Object.freeze(serialized.restoration_settings.device_ids)
    }
    if (serialized.restoration_settings.tea_cache) {
      Object.freeze(serialized.restoration_settings.tea_cache)
    }
    if (serialized.restoration_settings.verification) {
      Object.freeze(serialized.restoration_settings.verification)
    }
    Object.freeze(serialized.restoration_settings)
  }
  Object.freeze(serialized.output)
  serialized.sources.forEach((source) => Object.freeze(source))
  Object.freeze(serialized.sources)
  return Object.freeze(serialized)
}

export interface AppliedWsV2BatchesEventResult {
  applied: boolean
  lastSeq: number | null
  batches: BatchSnapshot[]
}

/**
 * Routes a durable WS v2 event strictly to the owning batch inside a
 * multi-batch queue so events for one batch never mutate sibling batches.
 */
export function applyWsV2EventToBatches(
  batches: BatchSnapshot[],
  lastSeq: number | null,
  event: WsV2Envelope<unknown>,
): AppliedWsV2BatchesEventResult {
  if (!isPlainObject(event) || event.protocol_version !== PROTOCOL_VERSION_V2) {
    return { applied: false, lastSeq, batches }
  }
  if (typeof event.seq !== 'number' || !Number.isInteger(event.seq) || event.seq < 0) {
    return { applied: false, lastSeq, batches }
  }
  if (lastSeq !== null && event.seq <= lastSeq) {
    return { applied: false, lastSeq, batches }
  }

  const data = isPlainObject(event.data) ? event.data : null
  if (!data) {
    return { applied: false, lastSeq: event.seq, batches }
  }

  if (event.type === 'batch.snapshot') {
    if (typeof data.batch_id !== 'string' || !Array.isArray(data.items)) {
      return { applied: false, lastSeq: event.seq, batches }
    }
    const existingIdx = batches.findIndex((b) => b.batch_id === data.batch_id)
    const existing = existingIdx >= 0 ? batches[existingIdx] : null
    const res = applyWsV2EventToBatch(existing, lastSeq, event)
    if (!res.applied || !res.batch) {
      return { applied: false, lastSeq: res.lastSeq, batches }
    }
    const nextBatch: BatchSnapshot =
      existing?.settings && !res.batch.settings
        ? { ...res.batch, settings: existing.settings }
        : res.batch
    const nextBatches = [...batches]
    if (existingIdx >= 0) {
      nextBatches[existingIdx] = nextBatch
    } else {
      nextBatches.push(nextBatch)
    }
    return { applied: true, lastSeq: res.lastSeq, batches: nextBatches }
  }

  const targetBatchId = typeof data.batch_id === 'string' ? data.batch_id : null
  const targetJobId =
    typeof data.job_id === 'string' && data.job_id.length > 0 ? data.job_id : event.job_id
  const targetIdx = batches.findIndex(
    (b) =>
      (targetBatchId !== null && b.batch_id === targetBatchId) ||
      b.items.some((item) => item.job_id !== null && item.job_id === targetJobId),
  )
  if (targetIdx < 0) {
    return { applied: false, lastSeq: event.seq, batches }
  }

  const target = batches[targetIdx]
  const res = applyWsV2EventToBatch(target, lastSeq, event)
  if (!res.applied || !res.batch) {
    return { applied: false, lastSeq: res.lastSeq, batches }
  }

  const nextBatches = [...batches]
  nextBatches[targetIdx] = res.batch
  return { applied: true, lastSeq: res.lastSeq, batches: nextBatches }
}
