/** Strict client-side contract for the local Nirmal API v2 upscaler routes. */

import type { CoreConnection } from './coreClient'
import {
  PERFORMANCE_MODES,
  type FaceEnhancementBackend,
  type PerformanceMode,
} from '../components/upscale/types.ts'
import type {
  CoverageMode,
  GpuPreflightStatus,
  LoraModulePayload,
  ManualBrushStroke,
} from './telemetry_types.ts'

export { PERFORMANCE_MODES }
export type { FaceEnhancementBackend, PerformanceMode }
export type { CoverageMode, GpuPreflightStatus, LoraModulePayload, ManualBrushStroke }

export const PROTOCOL_VERSION_V2 = 2 as const

export const STAGE_ORDER_V2 = [
  'scan',
  'restore',
  'verify',
  'upscale',
  'assemble',
  'output_verify',
] as const

export type UpscaleMode =
  | 'restore_only'
  | 'upscale_only'
  | 'restore_then_upscale'
  | 'subtitle_only'
  | 'restore_only_and_subtitle'
  | 'upscale_only_and_subtitle'
  | 'restore_then_upscale_and_subtitle'
  | 'convert_only'
  | 'convert_and_subtitle'
export const SUBTITLE_CHECKPOINT = 'faster-whisper-small' as const
export const SUPPORTED_SUBTITLE_CHECKPOINTS = [
  'faster-whisper-tiny',
  'faster-whisper-base',
  'faster-whisper-small',
  'faster-whisper-medium',
  'faster-whisper-large-v3-turbo',
] as const
export type SubtitleCheckpoint = typeof SUPPORTED_SUBTITLE_CHECKPOINTS[number]
export type SubtitleDevice = 'auto' | 'cuda' | 'cpu'
export interface SubtitleSettings {
  checkpoint: SubtitleCheckpoint
  device: SubtitleDevice
  vad_filter?: boolean
  source_language?: string
  task?: 'transcribe' | 'translate'
  sidecar_srt?: boolean
}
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
export type ColorPolicy = 'sdr_bt709_only' | 'preserve_source'
export type ConvertPreset =
  | 'cinema_projector'
  | 'max_compress_5x'
  | 'universal_tv_mobile'
  | 'rtx_turbo_gpu'
  | 'custom'
export type ConvertRateMode = 'target_vmaf' | 'target_size' | 'crf'
export type ConvertEncoderPreference = 'auto' | 'nvenc' | 'cpu'
export type ConvertAudioMode = 'copy' | 'aac_192k' | 'opus_128k'
export type ConvertDenoiseMode = 'off' | 'light_hqdn3d' | 'vulkan_nlmeans'

export interface ConvertSettings {
  preset: ConvertPreset
  codec: 'av1' | 'hevc' | 'h264'
  bit_depth: 8 | 10
  rate_mode: ConvertRateMode
  target_vmaf: number
  target_size_mb: number | null
  target_size_percent: number | null
  crf: number | null
  min_vmaf_floor: number
  encoder_preference: ConvertEncoderPreference
  audio_mode: ConvertAudioMode
  deband: boolean
  denoise: ConvertDenoiseMode
  film_grain: number
  sharpen: number
  faststart: boolean
}

export interface ConvertResultSummary {
  input_bytes: number | null
  output_bytes: number | null
  compression_ratio: number | null
  chosen_crf: number | null
  vmaf_score: number | null
  xpsnr: number | null
  encoder_used: string | null
  bit_depth: number | null
  faststart_verified: boolean | null
  vmaf_floor_warning: boolean | null
}

export const CONVERT_PRESET_DEFAULTS: Record<Exclude<ConvertPreset, 'custom'>, ConvertSettings> = {
  cinema_projector: {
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
  max_compress_5x: {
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
  universal_tv_mobile: {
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
  rtx_turbo_gpu: {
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
}
export const SPLICE_MODES = ['auto', 'smart_gop', 'full_reencode'] as const
export type SpliceMode = typeof SPLICE_MODES[number]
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
  precision?: 'auto' | 'fp16' | 'fp32'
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
  encoder_preference?: 'auto' | 'nvenc' | 'cpu'
  splice_mode?: SpliceMode
}

export interface SpliceAssemblySummary {
  packet_copied_frame_count: number | null
  reencoded_frame_count: number | null
  clean_passthrough_packet_copied: boolean | null
  fallback_reasons: string[]
}

export type BlurBackend = 'auto' | 'restormer_defocus' | 'restormer_motion' | 'off'
export const BLUR_BACKENDS = ['auto', 'restormer_defocus', 'restormer_motion', 'off'] as const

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
  ltx_strength?: number | null
  ltx_window_frames?: number | null
  ltx_overlap_frames?: number | null
  tail_reflect_pad_frames?: number | null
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
  non_commercial_accepted?: boolean
  restore_general_enabled?: boolean
  face_enhancement_enabled?: boolean
  face_backend?: FaceEnhancementBackend
  face_identity_lock_enabled?: boolean
  allow_non_commercial_identity_models?: boolean
  reference_face_path?: string | null
  selected_artifact_types?: string[] | null
  blur_backend?: BlurBackend
  /**
   * Normalized `[x, y, width, height]` region of interest. Optional and sent only when a crop is set.
   * nirmal-core must accept this field before a crop can run a job; until then the request is rejected.
   */
  roi_box?: [number, number, number, number] | null
  /** Revamp v2 fields; omitted by older clients, defaulted by nirmal-core models_v2. */
  coverage_mode?: CoverageMode
  manual_strokes?: ManualBrushStroke[]
  face_fidelity?: number
  reference_frame_index?: number | null
  lora_modules?: LoraModulePayload[]
  strict_auto_revert?: boolean
  /**
   * Inclusive `[inFrame, outFrame]` trim of the source clip (0 <= inFrame <= outFrame).
   * Sent only when a real trim is active; nirmal-core must accept it (sibling backend branch).
   */
  trim_range_frames?: [number, number]
  /** Inclusive `[startFrame, endFrame]` spans excluded from restoration. Sent only when non-empty. */
  excluded_frame_ranges?: Array<[number, number]>
}

export type RestorationSettingsV2 = RestorationSettingsSubset

/** Conservative API v2 defaults matching nirmal-core models_v2.RestorationSettings. */
export const DEFAULT_RESTORATION_SETTINGS_V2: RestorationSettingsSubset = {
  detector_id: 'rfdetr-seg-medium',
  model_id: 'kiyo-ltx-v1.2',
  sensitivity: 'normal',
  prior_demosaic_sensitivity: 'normal',
  minimum_area_percent: 2.0,
  gap_bridge_frames: 18,
  context_padding_frames: 12,
  respect_hard_cuts: true,
  protect_faces: true,
  restore_even_if_uncensored: false,
  rescue_mode: 'auto_guided',
  ltx_strength: null,
  ltx_window_frames: null,
  ltx_overlap_frames: null,
  tail_reflect_pad_frames: null,
  full_frame: false,
  lora_paths: [],
  quantization: 'auto',
  tea_cache: { mode: 'auto', threshold: null },
  verification: {
    residual_block_threshold: 0.15,
    minimum_sharpness_gain: 0.1,
    max_retries: 2,
  },
  device_policy: 'auto',
  device_ids: [],
  gpu_memory_cap_percent: 90,
  ram_cap_bytes: null,
  gpu_time_cap_seconds: null,
  selected_artifact_types: null,
  blur_backend: 'auto',
  coverage_mode: 'auto_spans',
  manual_strokes: [],
  face_fidelity: 0.7,
  reference_frame_index: null,
  lora_modules: [],
  strict_auto_revert: false,
}

export interface CreateBatchRequest {
  sources: UpscaleSource[]
  recursive: boolean
  on_error: 'continue'
  mode: UpscaleMode
  performance_mode?: PerformanceMode
  profile_id?: string | null
  restoration_settings: RestorationSettingsSubset | null
  upscale: UpscaleSettings | null
  subtitle?: SubtitleSettings | null
  convert?: ConvertSettings | null
  segmentation?: SegmentationSettings | null
  output: OutputSettings
}

export interface SerializedCreateBatchRequest {
  sources: UpscaleSource[]
  recursive: boolean
  on_error: 'continue'
  mode: UpscaleMode
  performance_mode?: PerformanceMode
  profile_id: string | null
  restoration_settings: RestorationSettingsSubset | null
  upscale: SerializedUpscaleSettings | null
  subtitle?: SubtitleSettings | null
  convert?: ConvertSettings
  segmentation?: SerializedSegmentationSettings | null
  output: OutputSettings
}

export interface CreateJobRequest {
  source: CreateJobSource
  mode: UpscaleMode
  performance_mode?: PerformanceMode
  restoration_settings: RestorationSettingsSubset | null
  upscale: UpscaleSettings | null
  subtitle?: SubtitleSettings | null
  convert?: ConvertSettings | null
  segmentation?: SegmentationSettings | null
  output: OutputSettings
}

export interface SerializedCreateJobRequest {
  source: CreateJobSource
  mode: UpscaleMode
  performance_mode?: PerformanceMode
  restoration_settings: RestorationSettingsSubset | null
  upscale: SerializedUpscaleSettings | null
  subtitle?: SubtitleSettings | null
  convert?: ConvertSettings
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
  | 'subtitle_engine_not_available'
  | 'subtitle_already_present'
  | 'subtitle_container_incompatible'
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
  | 'skipped'

export interface BatchItem {
  input: string
  job_id: string | null
  state: BatchItemState
  error: ApiV2Error | null
  reason?: string | null
}

export interface BatchCreateResponse {
  batch_id: string
  state: string
  accepted_count: number
  rejected_count: number
  skipped_count?: number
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
  skipped_count?: number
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
  packet_copied_frame_count?: number | null
  reencoded_frame_count?: number | null
  clean_passthrough_packet_copied?: boolean | null
  fallback_reasons?: string[]
  splice_summary?: SpliceAssemblySummary | null
  convert_summary?: ConvertResultSummary | null
}

export interface HealthV2Response {
  protocol_version: 2
  session_id: string
  state: string
  http_ready: boolean
  processing_workers_ready: boolean
  /** Omitted by older API v2 servers; omission never implies subtitle readiness. */
  subtitle_ready?: boolean
  available_engine_count: number
  core_version: string
  /** Present when the server was asked to include GPU preflight, or by newer servers. */
  gpu_preflight?: GpuPreflightStatus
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

export interface MediaToolCapabilityV2 {
  available: boolean
  path: string | null
  version: string | null
  reason: string | null
}

export interface PipelineComponentCapabilityV2 {
  implemented: boolean
  v2_bound: boolean
  ready: boolean
  reason_code: string | null
  reason: string | null
}

export interface PipelineModeCapabilityV2 {
  available: boolean
  blocking_components: string[]
  restoration_models_ready?: string[]
}

export interface PipelineCapabilityV2 {
  available: boolean
  reason_code: string | null
  reason: string | null
  components: Record<string, PipelineComponentCapabilityV2>
  blocking_components: string[]
  modes?: Record<string, PipelineModeCapabilityV2>
}

export interface CapabilitiesV2Response {
  protocol_version: 2
  host: { platform: string; python: string }
  gpu_probe: { available: boolean; reason: string | null }
  gpus: Array<{
    capability_id: string
    name: string
    compute_capability: string | null
    vram_total_bytes: number | null
    vram_free_bytes: number | null
  }>
  media_tools: {
    ffmpeg: MediaToolCapabilityV2
    ffprobe: MediaToolCapabilityV2
    ffmpeg_features: {
      hwaccels: string[]
      video_encoders: string[]
      nvenc_encoders: string[]
      verified: boolean
    }
  }
  /** Optional explicit subtitle runtime signal from newer API v2 servers. */
  subtitle_ready?: boolean
  performance_modes?: PerformanceMode[] | Partial<Record<PerformanceMode, {
    ready: boolean
    available?: boolean
    reason_code?: string | null
  }>>
  onnx_cuda_ep?: unknown
  face_enhancement?: unknown
  face_identity_lock?: unknown
  gpu_preflight?: GpuPreflightStatus
  pipeline: PipelineCapabilityV2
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

/** Maximum number of batch_ids or job_ids accepted by /api/v2/events per subscribe frame. */
export const WS_V2_MAX_SUBSCRIBE_IDS = 128 as const

/** Event types persisted in v2_events (nirmal-core schema.py CHECK constraint). */
export const WS_V2_PERSISTED_EVENT_TYPES = [
  'batch.snapshot',
  'batch.item',
  'upscale.progress',
  'upscale.profile',
  'output_verification.result',
  'part.progress',
  'part.ready',
  'output.partial_ready',
  'job.stopping',
  'job.stopped',
  'job.state',
  'job.snapshot',
] as const

export type WsV2PersistedEventType = typeof WS_V2_PERSISTED_EVENT_TYPES[number]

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

export interface WsV2AuthOkFrame {
  type: 'auth.ok'
  session_id: string
}

export interface WsV2ErrorFrame {
  protocol_version: 2
  type: 'error'
  error: ApiV2Error
}

export type WsV2SubscribeFrame =
  | { type: 'subscribe'; batch_ids: string[]; after_seq: number }
  | { type: 'subscribe'; job_ids: string[]; after_seq: number }

export interface BatchManifestItem extends BatchItem {
  size_bytes?: number | null
  mtime_ns?: number | null
}

export interface BatchSnapshotEventData {
  batch_id: string
  settings_revision?: number | null
  action?: string
  skipped_count?: number
  manifest: BatchManifestItem[]
  counts: Record<string, number>
}

export interface BatchItemEventData extends BatchItem {
  batch_id: string
}

export interface JobStateEventData {
  job_id: string
  state: BatchItemState
  action?: string
}

export interface JobStoppingEventData {
  job_id: string
  state: 'stopping'
  draining: boolean
  last_committed_frame: number | null
  last_committed_pts: number | null
}

export interface JobStoppedEventData {
  job_id: string
  state: 'stopped'
  completed_percent: number
  ready_part_ids: string[]
  partial_ready_part_ids: string[]
  partial_output_path: string | null
  resume_eligible: boolean
  assembly_error: ApiV2Error | null
  committed_part_ids?: string[]
}

export interface JobPartVerificationResult {
  verdict: 'pass' | 'borderline' | 'fail'
  playable: boolean
  frame_count: number
  first_pts: number
  last_pts: number
  time_base_num: number
  time_base_den: number
}

export interface PartReadyEventData {
  part_id: string
  job_id: string
  part_index: number
  start_frame: number
  end_frame: number
  first_pts: number
  last_pts: number
  time_base_num: number
  time_base_den: number
  engine_context_start: number
  engine_context_end: number
  state: 'ready' | 'partial_ready'
  output_relpath: string
  sha256: string
  frame_count: number
  verification_result: JobPartVerificationResult
  failure_details: Record<string, unknown> | null
  created_at: string
  updated_at: string
}

export interface OutputPartialReadyEventData {
  job_id: string
  output_path: string
  included_part_ids: string[]
  start_frame: number
  end_frame: number
  first_pts: number
  last_pts: number
  time_base_num: number
  time_base_den: number
  frame_count: number
  verification: {
    verdict: 'pass' | 'borderline' | 'fail'
    playable: boolean
  }
}

/**
 * No backend producer currently emits part.progress in nirmal-core; keep its payload
 * typed as an opaque JSON object rather than guessing unverified field names.
 */
export type PartProgressEventData = Record<string, unknown>

export interface WsV2EventEnvelopeBase {
  protocol_version: 2
  batch_id: string
  job_id: string | null
  seq: number
  batch_seq: number
  job_seq: number | null
  at: string
}

export type WsV2Event =
  | (WsV2EventEnvelopeBase & { type: 'batch.snapshot'; data: BatchSnapshotEventData })
  | (WsV2EventEnvelopeBase & { type: 'batch.item'; data: BatchItemEventData })
  | (WsV2EventEnvelopeBase & { type: 'job.state'; data: JobStateEventData })
  | (WsV2EventEnvelopeBase & { type: 'job.snapshot'; data: JobSnapshotV2 })
  | (WsV2EventEnvelopeBase & { type: 'job.stopping'; data: JobStoppingEventData })
  | (WsV2EventEnvelopeBase & { type: 'job.stopped'; data: JobStoppedEventData })
  | (WsV2EventEnvelopeBase & { type: 'upscale.progress'; data: UpscaleProgressEventData })
  | (WsV2EventEnvelopeBase & { type: 'upscale.profile'; data: UpscaleProfileEventData })
  | (WsV2EventEnvelopeBase & { type: 'output_verification.result'; data: OutputVerificationEventData })
  | (WsV2EventEnvelopeBase & { type: 'part.progress'; data: PartProgressEventData })
  | (WsV2EventEnvelopeBase & { type: 'part.ready'; data: PartReadyEventData })
  | (WsV2EventEnvelopeBase & { type: 'output.partial_ready'; data: OutputPartialReadyEventData })

export type WsV2ParsedServerFrame =
  | { kind: 'auth.ok'; frame: WsV2AuthOkFrame }
  | { kind: 'error'; frame: WsV2ErrorFrame }
  | { kind: 'event'; event: WsV2Event }
  | { kind: 'invalid'; reason: string; eventType?: string }

export interface WsV2MessageEventLike {
  data: unknown
}

export interface WsV2CloseEventLike {
  code?: number
  reason?: string
}

export interface WsV2SocketLike {
  addEventListener(type: 'open', listener: () => void): void
  addEventListener(type: 'message', listener: (event: WsV2MessageEventLike) => void): void
  addEventListener(type: 'error', listener: () => void): void
  addEventListener(type: 'close', listener: (event: WsV2CloseEventLike) => void): void
  removeEventListener(type: 'open', listener: () => void): void
  removeEventListener(type: 'message', listener: (event: WsV2MessageEventLike) => void): void
  removeEventListener(type: 'error', listener: () => void): void
  removeEventListener(type: 'close', listener: (event: WsV2CloseEventLike) => void): void
  send(data: string): void
  close(code?: number, reason?: string): void
}

export type WsV2SocketConstructor = new (url: string) => WsV2SocketLike

export type WsV2SubscriptionStatus =
  | 'connecting'
  | 'authenticating'
  | 'connected'
  | 'reconnecting'
  | 'failed'
  | 'closed'

export type WsV2SubscriptionTarget =
  | { batchIds: readonly string[]; jobIds?: never }
  | { jobIds: readonly string[]; batchIds?: never }

export interface WsV2InvalidEventInfo {
  reason: string
  eventType?: string
}

export interface WsV2SubscriptionOptions {
  /** Initial batch_seq cursor applied to targets without an explicit entry in afterSeqByBatch. Defaults to 0. */
  afterSeq?: number
  /** Optional per-batch initial cursors (batch_id -> batch_seq). */
  afterSeqByBatch?: Readonly<Record<string, number>>
  /** Deliver batch-level events (job_id === null) when subscribing by jobIds. Defaults to false. */
  includeBatchEventsForJobs?: boolean
  /** Initial reconnect delay in milliseconds. Defaults to 500. */
  initialReconnectDelayMs?: number
  /** Maximum reconnect delay in milliseconds. Defaults to 10000. */
  maxReconnectDelayMs?: number
  /** Maximum consecutive reconnect attempts before failing. Defaults to Infinity. */
  maxReconnectAttempts?: number
  onEvent: (event: WsV2Event) => void
  onStatus?: (status: WsV2SubscriptionStatus, message: string) => void
  onError?: (error: ApiV2Error) => void
  onInvalidEvent?: (info: WsV2InvalidEventInfo) => void
  onAuthenticated?: (sessionId: string) => void
}

export type WsV2SubscribeOptions = WsV2SubscriptionTarget & WsV2SubscriptionOptions

export interface WsV2Subscription {
  close(): void
  getStatus(): WsV2SubscriptionStatus
  getCursors(): Record<string, number>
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
  webSocketImpl?: WsV2SocketConstructor
}

export interface UpscaleApiV2Client {
  health(): Promise<ApiResult<HealthV2Response>>
  capabilities(): Promise<ApiResult<CapabilitiesV2Response>>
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
  /** Opens an authenticated /api/v2/events subscription with per-batch cursor resume and backoff reconnect. */
  subscribeEvents(options: WsV2SubscribeOptions): WsV2Subscription
}

const unavailableError = (): ApiV2Error => ({
  code: 'engine_not_available',
  message: 'Core backend API v2 is not connected (missing loopback session).',
  retryable: false,
})

const MODEL_ID_RE = /^[a-z0-9][a-z0-9._-]{0,127}$/
const CANONICAL_UUID4_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/
const MAX_LOCAL_PATH_LEN = 4096
const MAX_DEVICE_ID_LEN = 256
const DEFAULT_WS_RECONNECT_INITIAL_MS = 500
const DEFAULT_WS_RECONNECT_MAX_MS = 10_000
const VALID_VERDICTS: readonly ('pass' | 'borderline' | 'fail')[] = ['pass', 'borderline', 'fail']
const VALID_PERSISTED_EVENT_TYPE_SET: ReadonlySet<string> = new Set(WS_V2_PERSISTED_EVENT_TYPES)
const KNOWN_EVENT_TYPE_LABEL_SET: ReadonlySet<string> = new Set([
  'auth.ok',
  'error',
  'stage.changed',
  'job.failed',
  'job.cancelled',
  'job.completed',
  ...WS_V2_PERSISTED_EVENT_TYPES,
])
const VALID_FAMILIES: readonly UpscaleFamily[] = ['fast', 'temporal', 'generative']
const VALID_PRESETS: readonly QualityPreset[] = ['fast', 'balanced', 'detail']
const VALID_TARGET_POLICIES: readonly TargetPolicy[] = ['preserve_aspect', 'crop', 'pad']
const VALID_TEMPORAL: readonly TemporalStability[] = ['native', 'off', 'flow_confidence']
const VALID_DETAIL: readonly DetailSynthesis[] = ['conservative', 'balanced', 'high']
const VALID_CONTAINERS: readonly OutputContainer[] = ['auto', 'mp4', 'mkv']
const VALID_CODECS: readonly OutputCodec[] = ['h264', 'hevc', 'av1']
const VALID_QUALITIES: readonly OutputQuality[] = ['same_as_source', 'higher']
const VALID_OVERWRITE: readonly OverwritePolicy[] = ['reject', 'replace']
const VALID_MODES: readonly UpscaleMode[] = [
  'restore_only',
  'upscale_only',
  'restore_then_upscale',
  'subtitle_only',
  'restore_only_and_subtitle',
  'upscale_only_and_subtitle',
  'restore_then_upscale_and_subtitle',
  'convert_only',
  'convert_and_subtitle',
]
const VALID_COLOR_POLICIES: readonly ColorPolicy[] = ['sdr_bt709_only', 'preserve_source']
const VALID_CONVERT_PRESETS: readonly ConvertPreset[] = [
  'cinema_projector',
  'max_compress_5x',
  'universal_tv_mobile',
  'rtx_turbo_gpu',
  'custom',
]
const VALID_CONVERT_RATE_MODES: readonly ConvertRateMode[] = ['target_vmaf', 'target_size', 'crf']
const VALID_CONVERT_AUDIO_MODES: readonly ConvertAudioMode[] = ['copy', 'aac_192k', 'opus_128k']
const VALID_CONVERT_DENOISE_MODES: readonly ConvertDenoiseMode[] = ['off', 'light_hqdn3d', 'vulkan_nlmeans']
const VALID_ENCODER_PREFERENCES: readonly ConvertEncoderPreference[] = ['auto', 'nvenc', 'cpu']
const CONVERT_ALLOWED_KEYS = new Set([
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
])
const VALID_SUBTITLE_CHECKPOINTS: readonly SubtitleCheckpoint[] = SUPPORTED_SUBTITLE_CHECKPOINTS
const VALID_SUBTITLE_DEVICES: readonly SubtitleDevice[] = ['auto', 'cuda', 'cpu']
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
  'skipped',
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
  } else if (settings.model_id !== 'auto' && !MODEL_ID_RE.test(settings.model_id)) {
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
  if (settings.precision !== undefined && !['auto', 'fp16', 'fp32'].includes(settings.precision)) {
    errors.push(validationError('precision', 'precision must be auto, fp16, or fp32.'))
  }
  errors.push(...validateDevicePolicy(settings.device_policy, settings.device_ids, ''))
  if (!bothNullOrPositiveIntegers(settings.tile_size, settings.tile_overlap)) {
    errors.push(validationError('tile_size', 'tile_size and tile_overlap must both be null or both positive integers.'))
  }
  errors.push(...validateSegmentationSettings(settings.segmentation, 'segmentation'))
  return errors
}

export function validateConvertSettings(
  settings: ConvertSettings,
  fieldPrefix = 'convert',
): ApiV2Error[] {
  const errors: ApiV2Error[] = []
  if (!isRecord(settings)) {
    errors.push(validationError(fieldPrefix, 'convert settings must be an object.'))
    return errors
  }
  for (const key of Object.keys(settings)) {
    if (!CONVERT_ALLOWED_KEYS.has(key)) {
      errors.push(validationError(`${fieldPrefix}.${key}`, 'field is not accepted by API v2 ConvertSettings.'))
    }
  }
  if (!VALID_CONVERT_PRESETS.includes(settings.preset)) {
    errors.push(validationError(`${fieldPrefix}.preset`, 'preset is not supported.'))
  }
  if (!VALID_CODECS.includes(settings.codec)) {
    errors.push(validationError(`${fieldPrefix}.codec`, 'codec must be av1, hevc, or h264.'))
  }
  if (settings.bit_depth !== 8 && settings.bit_depth !== 10) {
    errors.push(validationError(`${fieldPrefix}.bit_depth`, 'bit_depth must be 8 or 10.'))
  }
  if (!VALID_CONVERT_RATE_MODES.includes(settings.rate_mode)) {
    errors.push(validationError(`${fieldPrefix}.rate_mode`, 'rate_mode must be target_vmaf, target_size, or crf.'))
  }
  const inRange = (value: unknown, min: number, max: number): boolean => (
    typeof value === 'number' && Number.isFinite(value) && value >= min && value <= max
  )
  if (!inRange(settings.target_vmaf, 80.0, 99.5)) {
    errors.push(validationError(`${fieldPrefix}.target_vmaf`, 'target_vmaf must be a finite number from 80.0 to 99.5.'))
  }
  if (settings.target_size_mb !== null && !(typeof settings.target_size_mb === 'number' && Number.isFinite(settings.target_size_mb) && settings.target_size_mb > 0 && settings.target_size_mb <= 1_000_000)) {
    errors.push(validationError(`${fieldPrefix}.target_size_mb`, 'target_size_mb must be null or a finite number in (0, 1000000].'))
  }
  if (settings.target_size_percent !== null && !inRange(settings.target_size_percent, 5.0, 95.0)) {
    errors.push(validationError(`${fieldPrefix}.target_size_percent`, 'target_size_percent must be null or a finite number from 5.0 to 95.0.'))
  }
  if (settings.crf !== null && (!Number.isInteger(settings.crf) || settings.crf < 8 || settings.crf > 55)) {
    errors.push(validationError(`${fieldPrefix}.crf`, 'crf must be null or an integer from 8 to 55.'))
  }
  if (!inRange(settings.min_vmaf_floor, 75.0, 99.0)) {
    errors.push(validationError(`${fieldPrefix}.min_vmaf_floor`, 'min_vmaf_floor must be a finite number from 75.0 to 99.0.'))
  }
  if (!VALID_ENCODER_PREFERENCES.includes(settings.encoder_preference)) {
    errors.push(validationError(`${fieldPrefix}.encoder_preference`, 'encoder_preference must be auto, nvenc, or cpu.'))
  }
  if (!VALID_CONVERT_AUDIO_MODES.includes(settings.audio_mode)) {
    errors.push(validationError(`${fieldPrefix}.audio_mode`, 'audio_mode must be copy, aac_192k, or opus_128k.'))
  }
  if (typeof settings.deband !== 'boolean') {
    errors.push(validationError(`${fieldPrefix}.deband`, 'deband must be a boolean.'))
  }
  if (!VALID_CONVERT_DENOISE_MODES.includes(settings.denoise)) {
    errors.push(validationError(`${fieldPrefix}.denoise`, 'denoise must be off, light_hqdn3d, or vulkan_nlmeans.'))
  }
  if (!Number.isInteger(settings.film_grain) || settings.film_grain < 0 || settings.film_grain > 50) {
    errors.push(validationError(`${fieldPrefix}.film_grain`, 'film_grain must be an integer from 0 to 50.'))
  }
  if (!inRange(settings.sharpen, 0.0, 1.0)) {
    errors.push(validationError(`${fieldPrefix}.sharpen`, 'sharpen must be a finite number from 0.0 to 1.0.'))
  }
  if (typeof settings.faststart !== 'boolean') {
    errors.push(validationError(`${fieldPrefix}.faststart`, 'faststart must be a boolean.'))
  }
  if (settings.bit_depth === 10 && settings.codec === 'h264') {
    errors.push(validationError(`${fieldPrefix}.bit_depth`, '10-bit output requires av1 or hevc; h264 uses 8-bit High profile.'))
  }
  if (typeof settings.film_grain === 'number' && settings.film_grain > 0 && settings.codec !== 'av1') {
    errors.push(validationError(`${fieldPrefix}.film_grain`, 'film_grain synthesis is only supported for av1.'))
  }
  if (settings.rate_mode === 'target_size' && settings.target_size_mb === null && settings.target_size_percent === null) {
    errors.push(validationError(`${fieldPrefix}.rate_mode`, 'target_size mode requires target_size_mb or target_size_percent.'))
  }
  if (settings.rate_mode === 'crf' && settings.crf === null) {
    errors.push(validationError(`${fieldPrefix}.crf`, 'crf is required when rate_mode is crf.'))
  }
  return errors
}

export function serializeConvertSettings(settings: ConvertSettings): ConvertSettings {
  return {
    preset: settings.preset,
    codec: settings.codec,
    bit_depth: settings.bit_depth,
    rate_mode: settings.rate_mode,
    target_vmaf: settings.target_vmaf,
    target_size_mb: settings.target_size_mb,
    target_size_percent: settings.target_size_percent,
    crf: settings.crf,
    min_vmaf_floor: settings.min_vmaf_floor,
    encoder_preference: settings.encoder_preference,
    audio_mode: settings.audio_mode,
    deband: settings.deband,
    denoise: settings.denoise,
    film_grain: settings.film_grain,
    sharpen: settings.sharpen,
    faststart: settings.faststart,
  }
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
  if (!VALID_COLOR_POLICIES.includes(settings.color_policy)) errors.push(validationError('output.color_policy', 'color_policy must be sdr_bt709_only or preserve_source.'))
  if (settings.encoder_preference !== undefined && !['auto', 'nvenc', 'cpu'].includes(settings.encoder_preference)) {
    errors.push(validationError('output.encoder_preference', 'encoder_preference must be auto, nvenc, or cpu.'))
  }
  if (settings.splice_mode !== undefined && !SPLICE_MODES.includes(settings.splice_mode)) {
    errors.push(validationError('output.splice_mode', 'splice_mode must be auto, smart_gop, or full_reencode.'))
  }
  return errors
}

export function validateCreateBatchRequest(request: CreateBatchRequest): ApiV2Error[] {
  const errors: ApiV2Error[] = []
  if (request.performance_mode !== undefined && !PERFORMANCE_MODES.includes(request.performance_mode)) {
    errors.push(validationError('performance_mode', 'performance_mode is not supported.'))
  }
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
  errors.push(...validateModeSettings(request.mode, request.profile_id ?? null, request.restoration_settings, request.upscale, request.subtitle ?? null, request.convert ?? null, true))
  errors.push(...validateTopLevelSegmentation(request.segmentation, request.upscale))
  errors.push(...validateOutputSettings(request.output))
  return errors
}

export function validateCreateJobRequest(request: CreateJobRequest): ApiV2Error[] {
  const errors: ApiV2Error[] = []
  if (request.performance_mode !== undefined && !PERFORMANCE_MODES.includes(request.performance_mode)) {
    errors.push(validationError('performance_mode', 'performance_mode is not supported.'))
  }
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
  errors.push(...validateModeSettings(request.mode, null, request.restoration_settings, request.upscale, request.subtitle ?? null, request.convert ?? null, false))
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
    ...(settings.precision === undefined ? {} : { precision: settings.precision }),
  }
}

export function serializeOutputSettings(settings: OutputSettings): OutputSettings {
  if (settings.splice_mode !== undefined && !SPLICE_MODES.includes(settings.splice_mode)) {
    throw new Error('output.splice_mode must be auto, smart_gop, or full_reencode.')
  }
  return {
    output_root: settings.output_root,
    temp_root: settings.temp_root,
    container: settings.container,
    codec: settings.codec,
    quality: settings.quality,
    overwrite: settings.overwrite,
    color_policy: settings.color_policy,
    ...(settings.encoder_preference === undefined ? {} : { encoder_preference: settings.encoder_preference }),
    ...(settings.splice_mode === undefined || settings.splice_mode === 'auto' ? {} : { splice_mode: settings.splice_mode }),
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
    ...(settings.ltx_strength == null ? {} : { ltx_strength: settings.ltx_strength }),
    ...(settings.ltx_window_frames == null ? {} : { ltx_window_frames: settings.ltx_window_frames }),
    ...(settings.ltx_overlap_frames == null ? {} : { ltx_overlap_frames: settings.ltx_overlap_frames }),
    ...(settings.tail_reflect_pad_frames == null ? {} : { tail_reflect_pad_frames: settings.tail_reflect_pad_frames }),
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
    ...(settings.non_commercial_accepted === undefined ? {} : { non_commercial_accepted: settings.non_commercial_accepted }),
    ...(settings.restore_general_enabled == null ? {} : { restore_general_enabled: settings.restore_general_enabled }),
    ...(settings.face_enhancement_enabled == null ? {} : { face_enhancement_enabled: settings.face_enhancement_enabled }),
    ...(settings.face_backend == null ? {} : { face_backend: settings.face_backend }),
    ...(settings.face_identity_lock_enabled == null ? {} : { face_identity_lock_enabled: settings.face_identity_lock_enabled }),
    ...(settings.allow_non_commercial_identity_models == null
      ? {}
      : { allow_non_commercial_identity_models: settings.allow_non_commercial_identity_models }),
    ...(settings.reference_face_path == null ? {} : { reference_face_path: settings.reference_face_path }),
    ...(settings.selected_artifact_types == null
      ? {}
      : { selected_artifact_types: [...settings.selected_artifact_types] }),
    ...(settings.blur_backend == null ? {} : { blur_backend: settings.blur_backend }),
    ...(settings.roi_box == null ? {} : { roi_box: [...settings.roi_box] as [number, number, number, number] }),
    ...(settings.coverage_mode == null ? {} : { coverage_mode: settings.coverage_mode }),
    ...(settings.manual_strokes == null
      ? {}
      : {
          manual_strokes: settings.manual_strokes.map((stroke) => ({
            ...stroke,
            points: stroke.points.map(([x, y]): [number, number] => [x, y]),
          })),
        }),
    ...(settings.face_fidelity == null ? {} : { face_fidelity: settings.face_fidelity }),
    ...(settings.reference_frame_index == null ? {} : { reference_frame_index: settings.reference_frame_index }),
    ...(settings.lora_modules == null
      ? {}
      : { lora_modules: settings.lora_modules.map((module) => ({ ...module })) }),
    ...(settings.strict_auto_revert == null ? {} : { strict_auto_revert: settings.strict_auto_revert }),
    ...serializeFrameRangeFields(settings),
  }
}

/** True for an integer `[start, end]` pair with 0 <= start <= end. */
export function isFrameRangePair(value: unknown): value is [number, number] {
  return Array.isArray(value)
    && value.length === 2
    && value.every((frame) => Number.isInteger(frame) && frame >= 0)
    && value[0] <= value[1]
}

/** Trim and span exclusions are emitted only when active, so default payloads stay unchanged. */
function serializeFrameRangeFields(
  settings: RestorationSettingsSubset,
): Pick<RestorationSettingsSubset, 'trim_range_frames' | 'excluded_frame_ranges'> {
  const trim = isFrameRangePair(settings.trim_range_frames)
    ? { trim_range_frames: [settings.trim_range_frames[0], settings.trim_range_frames[1]] as [number, number] }
    : {}
  const excluded = (settings.excluded_frame_ranges ?? []).filter(isFrameRangePair)
  return {
    ...trim,
    ...(excluded.length === 0 ? {} : { excluded_frame_ranges: excluded.map(([start, end]): [number, number] => [start, end]) }),
  }
}

export function serializeSubtitleSettings(settings: SubtitleSettings): SubtitleSettings {
  return {
    checkpoint: settings.checkpoint,
    device: settings.device,
    ...(settings.vad_filter === undefined ? {} : { vad_filter: settings.vad_filter }),
    ...(settings.source_language === undefined ? {} : { source_language: settings.source_language }),
    ...(settings.task === undefined ? {} : { task: settings.task }),
    ...(settings.sidecar_srt === undefined ? {} : { sidecar_srt: settings.sidecar_srt }),
  }
}

export function serializeCreateBatchRequest(request: CreateBatchRequest): SerializedCreateBatchRequest {
  const base: SerializedCreateBatchRequest = {
    sources: request.sources.map((source) => ({ kind: source.kind, path: source.path })),
    recursive: request.recursive,
    on_error: request.on_error,
    mode: request.mode,
    ...(request.performance_mode === undefined ? {} : { performance_mode: request.performance_mode }),
    profile_id: request.profile_id ?? null,
    restoration_settings: request.restoration_settings === null ? null : serializeRestorationSettings(request.restoration_settings),
    upscale: request.upscale === null ? null : serializeUpscaleSettings(request.upscale),
    output: serializeOutputSettings(request.output),
  }
  if (request.subtitle !== undefined) {
    base.subtitle = request.subtitle === null ? null : serializeSubtitleSettings(request.subtitle)
  }
  if (request.convert !== undefined && request.convert !== null) {
    base.convert = serializeConvertSettings(request.convert)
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
    ...(request.performance_mode === undefined ? {} : { performance_mode: request.performance_mode }),
    restoration_settings: request.restoration_settings === null ? null : serializeRestorationSettings(request.restoration_settings),
    upscale: request.upscale === null ? null : serializeUpscaleSettings(request.upscale),
    output: serializeOutputSettings(request.output),
  }
  if (request.subtitle !== undefined) {
    base.subtitle = request.subtitle === null ? null : serializeSubtitleSettings(request.subtitle)
  }
  if (request.convert !== undefined && request.convert !== null) {
    base.convert = serializeConvertSettings(request.convert)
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
  if (payload.subtitle_ready !== undefined && typeof payload.subtitle_ready !== 'boolean') {
    throw new Error('health.subtitle_ready must be a boolean when provided.')
  }
  return {
    protocol_version: PROTOCOL_VERSION_V2,
    session_id: payload.session_id,
    state: payload.state,
    http_ready: payload.http_ready,
    processing_workers_ready: payload.processing_workers_ready,
    ...(payload.subtitle_ready === undefined ? {} : { subtitle_ready: payload.subtitle_ready }),
    available_engine_count: payload.available_engine_count,
    core_version: payload.core_version,
    ...(payload.gpu_preflight == null
      ? {}
      : { gpu_preflight: parseGpuPreflightStatus(payload.gpu_preflight, 'health.gpu_preflight') }),
  }
}

const GPU_RUNGS: ReadonlySet<string> = new Set([
  'RUNG_1_TENSORRT_RTX',
  'RUNG_2_TORCH_COMPILE_OR_ORT_CUDA',
  'RUNG_3_PYTORCH_CUDA_FP16',
  'RUNG_4_DIAGNOSTIC_CPU',
])

export function parseGpuPreflightStatus(payload: unknown, field = 'gpu_preflight'): GpuPreflightStatus {
  if (!isRecord(payload)) throw new Error(`${field} must be an object.`)
  for (const key of ['active_rung', 'preferred_rung'] as const) {
    if (!GPU_RUNGS.has(payload[key] as string)) throw new Error(`${field}.${key} is not a known acceleration rung.`)
  }
  for (const key of [
    'cuda_available', 'diagnostic_cpu_fallback_allowed', 'diagnostic_cpu_active',
    'trt_rtx_available', 'ort_cuda_available', 'pynv_codec_available',
  ] as const) {
    if (typeof payload[key] !== 'boolean') throw new Error(`${field}.${key} must be a boolean.`)
  }
  const text = (key: string): string | null => (typeof payload[key] === 'string' ? payload[key] as string : null)
  const amount = (key: string): number | null => (isFiniteNumber(payload[key]) ? payload[key] as number : null)
  return {
    active_rung: payload.active_rung as GpuPreflightStatus['active_rung'],
    preferred_rung: payload.preferred_rung as GpuPreflightStatus['preferred_rung'],
    cuda_available: payload.cuda_available as boolean,
    diagnostic_cpu_fallback_allowed: payload.diagnostic_cpu_fallback_allowed as boolean,
    diagnostic_cpu_active: payload.diagnostic_cpu_active as boolean,
    device_name: text('device_name'),
    driver_version: text('driver_version'),
    vram_total_mb: amount('vram_total_mb'),
    vram_free_mb: amount('vram_free_mb'),
    vram_tier: text('vram_tier') as GpuPreflightStatus['vram_tier'],
    wddm_mode: text('wddm_mode'),
    trt_rtx_available: payload.trt_rtx_available as boolean,
    ort_cuda_available: payload.ort_cuda_available as boolean,
    pynv_codec_available: payload.pynv_codec_available as boolean,
    degraded_reason: text('degraded_reason'),
  }
}

export function parseCapabilitiesV2Response(payload: unknown): CapabilitiesV2Response {
  if (!isRecord(payload)) throw new Error('Expected JSON object from /api/v2/capabilities.')
  if (payload.protocol_version !== PROTOCOL_VERSION_V2) throw new Error('capabilities.protocol_version must be 2.')
  if (payload.subtitle_ready !== undefined && typeof payload.subtitle_ready !== 'boolean') {
    throw new Error('capabilities.subtitle_ready must be a boolean when provided.')
  }
  let performanceModes: CapabilitiesV2Response['performance_modes']
  if (payload.performance_modes !== undefined) {
    if (Array.isArray(payload.performance_modes)) {
      if (payload.performance_modes.some((mode) => !PERFORMANCE_MODES.includes(mode as PerformanceMode))) {
        throw new Error('capabilities.performance_modes must contain only supported performance modes.')
      }
      performanceModes = [...payload.performance_modes] as PerformanceMode[]
    } else if (isRecord(payload.performance_modes)) {
      const parsed: Partial<Record<PerformanceMode, {
        ready: boolean
        available?: boolean
        reason_code?: string | null
      }>> = {}
      for (const [mode, readiness] of Object.entries(payload.performance_modes)) {
        const field = `capabilities.performance_modes.${mode}`
        if (!PERFORMANCE_MODES.includes(mode as PerformanceMode)) {
          throw new Error(`${field} uses an unsupported performance mode.`)
        }
        if (!isRecord(readiness) || typeof readiness.ready !== 'boolean') {
          throw new Error(`${field}.ready must be a boolean.`)
        }
        if (readiness.available !== undefined && typeof readiness.available !== 'boolean') {
          throw new Error(`${field}.available must be a boolean when provided.`)
        }
        if (readiness.reason_code !== undefined
          && readiness.reason_code !== null
          && typeof readiness.reason_code !== 'string') {
          throw new Error(`${field}.reason_code must be a string or null.`)
        }
        parsed[mode as PerformanceMode] = {
          ready: readiness.ready,
          ...(readiness.available === undefined ? {} : { available: readiness.available }),
          ...(readiness.reason_code === undefined ? {} : { reason_code: readiness.reason_code as string | null }),
        }
      }
      performanceModes = parsed
    } else {
      throw new Error('capabilities.performance_modes must be a supported mode array or readiness object.')
    }
  }
  if (!isRecord(payload.host) || !isNonEmptyString(payload.host.platform) || !isNonEmptyString(payload.host.python)) {
    throw new Error('capabilities.host must include platform and python strings.')
  }
  if (!isRecord(payload.gpu_probe) || typeof payload.gpu_probe.available !== 'boolean') {
    throw new Error('capabilities.gpu_probe.available must be a boolean.')
  }
  if (payload.gpu_probe.reason !== null && typeof payload.gpu_probe.reason !== 'string') {
    throw new Error('capabilities.gpu_probe.reason must be a string or null.')
  }
  if (!Array.isArray(payload.gpus)) throw new Error('capabilities.gpus must be an array.')
  const gpus = payload.gpus.map((entry, index) => {
    const field = `capabilities.gpus[${index}]`
    if (!isRecord(entry)) throw new Error(`${field} must be an object.`)
    if (!isNonEmptyString(entry.capability_id) || !isNonEmptyString(entry.name)) {
      throw new Error(`${field} must include capability_id and name.`)
    }
    if (entry.compute_capability !== null && typeof entry.compute_capability !== 'string') {
      throw new Error(`${field}.compute_capability must be a string or null.`)
    }
    for (const key of ['vram_total_bytes', 'vram_free_bytes'] as const) {
      if (entry[key] !== null && !isNonNegativeInteger(entry[key])) {
        throw new Error(`${field}.${key} must be a non-negative integer or null.`)
      }
    }
    return {
      capability_id: entry.capability_id,
      name: entry.name,
      compute_capability: entry.compute_capability as string | null,
      vram_total_bytes: entry.vram_total_bytes as number | null,
      vram_free_bytes: entry.vram_free_bytes as number | null,
    }
  })
  if (!isRecord(payload.media_tools)) throw new Error('capabilities.media_tools must be an object.')
  const parseTool = (value: unknown, field: string): MediaToolCapabilityV2 => {
    if (!isRecord(value) || typeof value.available !== 'boolean') {
      throw new Error(`${field} must include an available boolean.`)
    }
    for (const key of ['path', 'version', 'reason'] as const) {
      if (value[key] !== null && typeof value[key] !== 'string') {
        throw new Error(`${field}.${key} must be a string or null.`)
      }
    }
    return {
      available: value.available,
      path: value.path as string | null,
      version: value.version as string | null,
      reason: value.reason as string | null,
    }
  }
  const ffmpeg = parseTool(payload.media_tools.ffmpeg, 'capabilities.media_tools.ffmpeg')
  const ffprobe = parseTool(payload.media_tools.ffprobe, 'capabilities.media_tools.ffprobe')
  const features = payload.media_tools.ffmpeg_features
  if (!isRecord(features) || typeof features.verified !== 'boolean') {
    throw new Error('capabilities.media_tools.ffmpeg_features must include a verified boolean.')
  }
  const parseStrings = (value: unknown, field: string): string[] => {
    if (!Array.isArray(value) || value.some((entry) => typeof entry !== 'string')) {
      throw new Error(`${field} must be an array of strings.`)
    }
    return [...value] as string[]
  }
  const rawPipeline = payload.pipeline
  let pipeline: PipelineCapabilityV2
  if (rawPipeline === undefined) {
    // Older v2 servers may omit pipeline readiness. Normalize omission to an
    // explicit unavailable result so consumers stay backward-compatible and fail closed.
    pipeline = {
      available: false,
      reason_code: 'pipeline_readiness_unreported',
      reason: 'This API v2 server did not report pipeline readiness.',
      components: {},
      blocking_components: [],
    }
  } else {
    if (!isRecord(rawPipeline)) throw new Error('capabilities.pipeline must be an object when provided.')
    const pipelineAvailable = rawPipeline.available === undefined ? false : rawPipeline.available
    if (typeof pipelineAvailable !== 'boolean') throw new Error('capabilities.pipeline.available must be a boolean when provided.')
    if (rawPipeline.reason !== undefined && rawPipeline.reason !== null && typeof rawPipeline.reason !== 'string') {
      throw new Error('capabilities.pipeline.reason must be a string or null.')
    }
    if (rawPipeline.reason_code !== undefined
      && rawPipeline.reason_code !== null
      && typeof rawPipeline.reason_code !== 'string') {
      throw new Error('capabilities.pipeline.reason_code must be a string or null.')
    }
    const components: Record<string, PipelineComponentCapabilityV2> = {}
    if (rawPipeline.components !== undefined) {
      if (!isRecord(rawPipeline.components)) {
        throw new Error('capabilities.pipeline.components must be an object.')
      }
      for (const [name, rawComponent] of Object.entries(rawPipeline.components)) {
        const field = `capabilities.pipeline.components.${name}`
        if (!isRecord(rawComponent)) throw new Error(`${field} must be an object.`)
        if (typeof rawComponent.implemented !== 'boolean'
          || typeof rawComponent.v2_bound !== 'boolean'
          || typeof rawComponent.ready !== 'boolean') {
          throw new Error(`${field} must include implemented, v2_bound, and ready booleans.`)
        }
        if (rawComponent.reason_code !== undefined
          && rawComponent.reason_code !== null
          && typeof rawComponent.reason_code !== 'string') {
          throw new Error(`${field}.reason_code must be a string or null.`)
        }
        if (rawComponent.reason !== undefined
          && rawComponent.reason !== null
          && typeof rawComponent.reason !== 'string') {
          throw new Error(`${field}.reason must be a string or null.`)
        }
        components[name] = {
          implemented: rawComponent.implemented,
          v2_bound: rawComponent.v2_bound,
          ready: rawComponent.ready,
          reason_code: (rawComponent.reason_code ?? null) as string | null,
          reason: (rawComponent.reason ?? null) as string | null,
        }
      }
    }
    const blockingComponents = rawPipeline.blocking_components === undefined
      ? []
      : parseStrings(rawPipeline.blocking_components, 'capabilities.pipeline.blocking_components')
    let modes: Record<string, PipelineModeCapabilityV2> | undefined
    if (rawPipeline.modes !== undefined) {
      if (!isRecord(rawPipeline.modes)) throw new Error('capabilities.pipeline.modes must be an object when provided.')
      modes = {}
      for (const [name, rawMode] of Object.entries(rawPipeline.modes)) {
        const field = `capabilities.pipeline.modes.${name}`
        if (!isRecord(rawMode) || typeof rawMode.available !== 'boolean') {
          throw new Error(`${field} must include an available boolean.`)
        }
        const modeBlocking = rawMode.blocking_components === undefined
          ? []
          : parseStrings(rawMode.blocking_components, `${field}.blocking_components`)
        const restorationModelsReady = rawMode.restoration_models_ready === undefined
          ? undefined
          : parseStrings(rawMode.restoration_models_ready, `${field}.restoration_models_ready`)
        modes[name] = {
          available: rawMode.available,
          blocking_components: modeBlocking,
          ...(restorationModelsReady === undefined ? {} : { restoration_models_ready: restorationModelsReady }),
        }
      }
    }
    const pipelineAvailabilityUnreported = rawPipeline.available === undefined
    pipeline = {
      available: pipelineAvailable,
      reason_code: (rawPipeline.reason_code ?? (pipelineAvailabilityUnreported ? 'pipeline_readiness_unreported' : null)) as string | null,
      reason: (rawPipeline.reason ?? (pipelineAvailabilityUnreported ? 'Capabilities response did not include pipeline.available.' : null)) as string | null,
      components,
      blocking_components: blockingComponents,
      ...(modes === undefined ? {} : { modes }),
    }
  }
  return {
    protocol_version: PROTOCOL_VERSION_V2,
    host: { platform: payload.host.platform, python: payload.host.python },
    gpu_probe: { available: payload.gpu_probe.available, reason: payload.gpu_probe.reason as string | null },
    gpus,
    media_tools: {
      ffmpeg,
      ffprobe,
      ffmpeg_features: {
        hwaccels: parseStrings(features.hwaccels, 'capabilities.media_tools.ffmpeg_features.hwaccels'),
        video_encoders: parseStrings(features.video_encoders, 'capabilities.media_tools.ffmpeg_features.video_encoders'),
        nvenc_encoders: parseStrings(features.nvenc_encoders, 'capabilities.media_tools.ffmpeg_features.nvenc_encoders'),
        verified: features.verified,
      },
    },
    ...(payload.subtitle_ready === undefined ? {} : { subtitle_ready: payload.subtitle_ready }),
    ...(performanceModes === undefined ? {} : { performance_modes: performanceModes }),
    ...(payload.onnx_cuda_ep === undefined ? {} : { onnx_cuda_ep: payload.onnx_cuda_ep }),
    ...(payload.face_enhancement === undefined ? {} : { face_enhancement: payload.face_enhancement }),
    ...(payload.face_identity_lock === undefined ? {} : { face_identity_lock: payload.face_identity_lock }),
    ...(payload.gpu_preflight == null
      ? {}
      : { gpu_preflight: parseGpuPreflightStatus(payload.gpu_preflight, 'capabilities.gpu_preflight') }),
    pipeline,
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
  if (payload.skipped_count !== undefined && !isNonNegativeInteger(payload.skipped_count)) {
    throw new Error('skipped_count must be a non-negative integer when present.')
  }
  if (!Array.isArray(payload.items)) throw new Error('items must be an array.')
  const items = payload.items.map((item, index) => parseBatchItem(item, `items[${index}]`))
  return {
    batch_id: payload.batch_id,
    state: payload.state,
    accepted_count: payload.accepted_count,
    rejected_count: payload.rejected_count,
    ...(payload.skipped_count === undefined ? {} : { skipped_count: payload.skipped_count as number }),
    items,
  }
}

export function parseBatchSnapshot(payload: unknown): BatchSnapshot {
  if (!isRecord(payload)) throw new Error('Expected JSON object for batch snapshot.')
  if (!isNonEmptyString(payload.batch_id)) throw new Error('batch_id must be a non-empty string.')
  if (!isNonEmptyString(payload.state)) throw new Error('state must be a non-empty string.')
  if (payload.skipped_count !== undefined && !isNonNegativeInteger(payload.skipped_count)) {
    throw new Error('skipped_count must be a non-negative integer when present.')
  }
  if (payload.items !== undefined && !Array.isArray(payload.items)) throw new Error('items must be an array when present.')
  return {
    ...(payload as Record<string, unknown>),
    batch_id: payload.batch_id,
    state: payload.state,
    ...(payload.skipped_count === undefined ? {} : { skipped_count: payload.skipped_count as number }),
    ...(payload.items === undefined ? {} : { items: (payload.items as unknown[]).map((item, index) => parseBatchItem(item, `items[${index}]`)) }),
  }
}

const SPLICE_SUMMARY_KEYS = [
  'packet_copied_frame_count',
  'reencoded_frame_count',
  'clean_passthrough_packet_copied',
  'fallback_reasons',
] as const

function hasSpliceSummaryFields(record: Record<string, unknown>): boolean {
  return SPLICE_SUMMARY_KEYS.some((key) => Object.hasOwn(record, key))
}

export function parseSpliceAssemblySummary(payload: unknown): SpliceAssemblySummary | null {
  if (!isRecord(payload) || !hasSpliceSummaryFields(payload)) return null
  const copied = payload.packet_copied_frame_count
  if (copied !== undefined && copied !== null && !isNonNegativeInteger(copied)) {
    throw new Error('packet_copied_frame_count must be a non-negative integer or null.')
  }
  const reencoded = payload.reencoded_frame_count
  if (reencoded !== undefined && reencoded !== null && !isNonNegativeInteger(reencoded)) {
    throw new Error('reencoded_frame_count must be a non-negative integer or null.')
  }
  const cleanCopied = payload.clean_passthrough_packet_copied
  if (cleanCopied !== undefined && cleanCopied !== null && typeof cleanCopied !== 'boolean') {
    throw new Error('clean_passthrough_packet_copied must be a boolean or null.')
  }
  const reasons = payload.fallback_reasons
  if (reasons !== undefined && reasons !== null && !isStringArray(reasons)) {
    throw new Error('fallback_reasons must be an array of strings.')
  }
  return {
    packet_copied_frame_count: copied ?? null,
    reencoded_frame_count: reencoded ?? null,
    clean_passthrough_packet_copied: cleanCopied ?? null,
    fallback_reasons: reasons ? [...reasons] : [],
  }
}

const CONVERT_SUMMARY_KEYS = [
  'input_bytes',
  'output_bytes',
  'compression_ratio',
  'estimated_ratio',
  'chosen_crf',
  'vmaf_score',
  'measured_vmaf',
  'estimated_vmaf',
  'xpsnr',
  'measured_xpsnr',
  'estimated_xpsnr',
  'encoder_used',
  'encoder',
  'bit_depth',
  'faststart_verified',
  'vmaf_floor_warning',
] as const

function hasConvertSummaryFields(record: Record<string, unknown>): boolean {
  return CONVERT_SUMMARY_KEYS.some((key) => Object.hasOwn(record, key))
}

export function parseConvertResultSummary(payload: unknown): ConvertResultSummary | null {
  if (!isRecord(payload) || !hasConvertSummaryFields(payload)) return null
  const numOrNull = (value: unknown, field: string): number | null => {
    if (value === undefined || value === null) return null
    if (!isFiniteNumber(value)) throw new Error(`${field} must be a finite number or null.`)
    return value
  }
  const boolOrNull = (value: unknown, field: string): boolean | null => {
    if (value === undefined || value === null) return null
    if (typeof value !== 'boolean') throw new Error(`${field} must be a boolean or null.`)
    return value
  }
  const strOrNull = (value: unknown, field: string): string | null => {
    if (value === undefined || value === null) return null
    if (typeof value !== 'string') throw new Error(`${field} must be a string or null.`)
    return value
  }
  const rawRatio = payload.compression_ratio !== undefined && payload.compression_ratio !== null
    ? payload.compression_ratio
    : payload.estimated_ratio
  const rawVmaf = payload.vmaf_score !== undefined && payload.vmaf_score !== null
    ? payload.vmaf_score
    : payload.measured_vmaf !== undefined && payload.measured_vmaf !== null
      ? payload.measured_vmaf
      : payload.estimated_vmaf
  const rawXpsnr = payload.xpsnr !== undefined && payload.xpsnr !== null
    ? payload.xpsnr
    : payload.measured_xpsnr !== undefined && payload.measured_xpsnr !== null
      ? payload.measured_xpsnr
      : payload.estimated_xpsnr
  const rawEncoder = payload.encoder_used !== undefined && payload.encoder_used !== null
    ? payload.encoder_used
    : payload.encoder
  return {
    input_bytes: numOrNull(payload.input_bytes, 'convert_summary.input_bytes'),
    output_bytes: numOrNull(payload.output_bytes, 'convert_summary.output_bytes'),
    compression_ratio: numOrNull(rawRatio, 'convert_summary.compression_ratio'),
    chosen_crf: numOrNull(payload.chosen_crf, 'convert_summary.chosen_crf'),
    vmaf_score: numOrNull(rawVmaf, 'convert_summary.vmaf_score'),
    xpsnr: numOrNull(rawXpsnr, 'convert_summary.xpsnr'),
    encoder_used: strOrNull(rawEncoder, 'convert_summary.encoder_used'),
    bit_depth: numOrNull(payload.bit_depth, 'convert_summary.bit_depth'),
    faststart_verified: boolOrNull(payload.faststart_verified, 'convert_summary.faststart_verified'),
    vmaf_floor_warning: boolOrNull(payload.vmaf_floor_warning, 'convert_summary.vmaf_floor_warning'),
  }
}

export function parseJobSnapshotV2(payload: unknown): JobSnapshotV2 {
  if (!isRecord(payload)) throw new Error('Expected JSON object for job snapshot.')
  if (!isNonEmptyString(payload.job_id)) throw new Error('job_id must be a non-empty string.')
  if (!isValidBatchItemState(payload.state)) throw new Error('state is not a recognized v2 job state.')
  const spliceSource = hasSpliceSummaryFields(payload)
    ? payload
    : isRecord(payload.assembly) && hasSpliceSummaryFields(payload.assembly)
      ? payload.assembly
      : isRecord(payload.metrics) && isRecord(payload.metrics.assembly) && hasSpliceSummaryFields(payload.metrics.assembly)
        ? payload.metrics.assembly
        : isRecord(payload.metrics) && hasSpliceSummaryFields(payload.metrics)
          ? payload.metrics
          : isRecord(payload.splice_summary) && hasSpliceSummaryFields(payload.splice_summary)
            ? payload.splice_summary
            : null
  const spliceSummary = spliceSource === null ? null : parseSpliceAssemblySummary(spliceSource)
  const convertSource = isRecord(payload.metrics) && isRecord(payload.metrics.convert) && hasConvertSummaryFields(payload.metrics.convert)
    ? payload.metrics.convert
    : isRecord(payload.convert_summary) && hasConvertSummaryFields(payload.convert_summary)
      ? payload.convert_summary
      : null
  const convertSummary = convertSource === null ? null : parseConvertResultSummary(convertSource)
  return {
    ...(payload as Record<string, unknown>),
    job_id: payload.job_id,
    state: payload.state,
    ...(spliceSummary === null ? {} : { splice_summary: spliceSummary }),
    ...(convertSummary === null ? {} : { convert_summary: convertSummary }),
  }
}

export function isCanonicalUuidV4(value: unknown): value is string {
  return typeof value === 'string' && CANONICAL_UUID4_RE.test(value)
}

export function validateWsV2SubscribeTarget(
  options: WsV2SubscriptionTarget & Partial<WsV2SubscriptionOptions>,
): ApiV2Error | null {
  if (!isRecord(options)) {
    return validationError('subscription', 'Subscription options are required.')
  }
  const hasBatchIds = options.batchIds !== undefined
  const hasJobIds = options.jobIds !== undefined
  if (hasBatchIds === hasJobIds) {
    return validationError('subscription', 'Specify exactly one of batchIds or jobIds.')
  }
  const field = hasBatchIds ? 'batchIds' : 'jobIds'
  const rawIds = hasBatchIds ? options.batchIds : options.jobIds
  if (!Array.isArray(rawIds) || rawIds.length === 0) {
    return validationError(field, `${field} must be a non-empty array of canonical lowercase UUIDv4 strings.`)
  }
  const uniqueIds = Array.from(new Set(rawIds))
  if (uniqueIds.length > WS_V2_MAX_SUBSCRIBE_IDS) {
    return validationError(field, `${field} cannot exceed ${WS_V2_MAX_SUBSCRIBE_IDS} entries.`)
  }
  if (uniqueIds.some((id) => !isCanonicalUuidV4(id))) {
    return validationError(field, `${field} must contain only canonical lowercase UUIDv4 strings.`)
  }
  if (options.afterSeq !== undefined && !isNonNegativeInteger(options.afterSeq)) {
    return validationError('afterSeq', 'afterSeq must be a non-negative safe integer.')
  }
  if (options.afterSeqByBatch !== undefined) {
    if (!isRecord(options.afterSeqByBatch)) {
      return validationError('afterSeqByBatch', 'afterSeqByBatch must be an object mapping batch_id to batch_seq.')
    }
    for (const [batchId, cursor] of Object.entries(options.afterSeqByBatch)) {
      if (!isCanonicalUuidV4(batchId)) {
        return validationError('afterSeqByBatch', 'afterSeqByBatch keys must be canonical lowercase UUIDv4 strings.')
      }
      if (!isNonNegativeInteger(cursor)) {
        return validationError('afterSeqByBatch', 'afterSeqByBatch values must be non-negative safe integers.')
      }
    }
  }
  if (options.maxReconnectAttempts !== undefined && options.maxReconnectAttempts !== Number.POSITIVE_INFINITY) {
    if (!isNonNegativeInteger(options.maxReconnectAttempts)) {
      return validationError('maxReconnectAttempts', 'maxReconnectAttempts must be a non-negative safe integer or Infinity.')
    }
  }
  return null
}

export function parseWsV2Event(payload: unknown): WsV2Event {
  if (!isRecord(payload)) throw new Error('Event frame must be a JSON object.')
  if (payload.protocol_version !== PROTOCOL_VERSION_V2) throw new Error('Event protocol_version must be 2.')
  if (typeof payload.type !== 'string' || !VALID_PERSISTED_EVENT_TYPE_SET.has(payload.type)) {
    throw new Error('Unrecognized v2 event type.')
  }
  if (!isCanonicalUuidV4(payload.batch_id)) throw new Error('Event batch_id must be a canonical lowercase UUIDv4.')
  if (payload.job_id !== null && !isCanonicalUuidV4(payload.job_id)) {
    throw new Error('Event job_id must be null or a canonical lowercase UUIDv4.')
  }
  if (!isPositiveInteger(payload.seq)) throw new Error('Event seq must be a positive safe integer.')
  if (!isPositiveInteger(payload.batch_seq)) throw new Error('Event batch_seq must be a positive safe integer.')
  if (payload.seq !== payload.batch_seq) throw new Error('Event seq and batch_seq must match.')
  if (payload.job_seq !== null && !isPositiveInteger(payload.job_seq)) {
    throw new Error('Event job_seq must be null or a positive safe integer.')
  }
  if (!isNonEmptyString(payload.at)) throw new Error('Event at timestamp must be a non-empty string.')
  if (!isRecord(payload.data)) throw new Error('Event data must be a JSON object.')

  const base: WsV2EventEnvelopeBase = {
    protocol_version: PROTOCOL_VERSION_V2,
    batch_id: payload.batch_id,
    job_id: payload.job_id,
    seq: payload.seq,
    batch_seq: payload.batch_seq,
    job_seq: payload.job_seq,
    at: payload.at,
  }
  const eventType = payload.type as WsV2PersistedEventType
  const data = payload.data
  if (data.batch_id !== undefined && data.batch_id !== base.batch_id) {
    throw new Error('Event data.batch_id must match envelope batch_id.')
  }
  if (base.job_id !== null && data.job_id !== undefined && data.job_id !== base.job_id) {
    throw new Error('Event data.job_id must match envelope job_id.')
  }

  switch (eventType) {
    case 'batch.snapshot':
      return { ...base, type: 'batch.snapshot', data: parseBatchSnapshotEventData(data) }
    case 'batch.item':
      return { ...base, type: 'batch.item', data: parseBatchItemEventData(data) }
    case 'job.state':
      return { ...base, type: 'job.state', data: parseJobStateEventData(data) }
    case 'job.snapshot':
      return { ...base, type: 'job.snapshot', data: parseJobSnapshotV2(data) }
    case 'job.stopping':
      return { ...base, type: 'job.stopping', data: parseJobStoppingEventData(data) }
    case 'job.stopped':
      return { ...base, type: 'job.stopped', data: parseJobStoppedEventData(data) }
    case 'upscale.progress':
      return { ...base, type: 'upscale.progress', data: parseUpscaleProgressEventData(data) }
    case 'upscale.profile':
      return { ...base, type: 'upscale.profile', data: parseUpscaleProfileEventData(data) }
    case 'output_verification.result':
      return { ...base, type: 'output_verification.result', data: parseOutputVerificationEventData(data) }
    case 'part.progress':
      return { ...base, type: 'part.progress', data: { ...data } }
    case 'part.ready':
      return { ...base, type: 'part.ready', data: parsePartReadyEventData(data) }
    case 'output.partial_ready':
      return { ...base, type: 'output.partial_ready', data: parseOutputPartialReadyEventData(data) }
  }
}

export function parseWsV2ServerFrame(raw: unknown): WsV2ParsedServerFrame {
  let decoded: unknown = raw
  if (typeof raw === 'string') {
    try {
      decoded = JSON.parse(raw) as unknown
    } catch {
      return { kind: 'invalid', reason: 'WebSocket frame is not valid JSON.' }
    }
  }
  if (!isRecord(decoded)) {
    return { kind: 'invalid', reason: 'WebSocket frame must be a JSON object.' }
  }
  const eventType = safeEventTypeLabel(decoded.type)
  if (decoded.type === 'auth.ok') {
    if (!isNonEmptyString(decoded.session_id)) {
      return { kind: 'invalid', reason: 'auth.ok frame is missing session_id.', eventType: 'auth.ok' }
    }
    return { kind: 'auth.ok', frame: { type: 'auth.ok', session_id: decoded.session_id } }
  }
  if (decoded.type === 'error') {
    if (decoded.protocol_version !== PROTOCOL_VERSION_V2 || !isRecord(decoded.error)) {
      return { kind: 'invalid', reason: 'Malformed API v2 error frame.', eventType: 'error' }
    }
    return {
      kind: 'error',
      frame: {
        protocol_version: PROTOCOL_VERSION_V2,
        type: 'error',
        error: parseApiError(decoded, 0),
      },
    }
  }
  try {
    return { kind: 'event', event: parseWsV2Event(decoded) }
  } catch (error) {
    const reason = error instanceof Error ? error.message : 'Invalid API v2 event frame.'
    return {
      kind: 'invalid',
      reason,
      ...(eventType === undefined ? {} : { eventType }),
    }
  }
}

/**
 * Discards the listed resumable part artifacts of a paused or stopped job (`POST /api/v2/jobs/{id}/discard`).
 * Only the listed parts are removed; the caller must refresh the batch afterwards.
 */
export async function discardJobParts(
  connection: CoreConnection,
  jobId: string,
  artifactIds: string[],
  fetchImpl: typeof fetch = fetch,
): Promise<void> {
  const ids = artifactIds.filter((id) => id.trim().length > 0)
  if (ids.length === 0) throw new Error('Select at least one part to discard.')
  if (!connection.connected || connection.port === null || !connection.sessionToken) {
    throw new Error(connection.statusMessage || 'Core runtime is not connected.')
  }
  const response = await fetchImpl(`http://127.0.0.1:${connection.port}/api/v2/jobs/${encodeURIComponent(jobId)}/discard`, {
    method: 'POST',
    headers: {
      Accept: 'application/json',
      'Content-Type': 'application/json; charset=utf-8',
      Authorization: `Bearer ${connection.sessionToken}`,
    },
    body: JSON.stringify({ artifact_ids: ids }),
  })
  if (response.ok) return
  const payload: unknown = await response.json().catch(() => undefined)
  throw new Error(parseApiError(payload, response.status).message)
}

export function createUpscaleApiV2Client(config: UpscaleApiV2Config): UpscaleApiV2Client {
  const baseUrl = normalizeLoopbackBaseUrl(config.baseUrl)
  const token = typeof config.token === 'string' && config.token.length > 0 ? config.token : null
  const fetchImpl = config.fetchImpl ?? fetch
  const webSocketImpl = config.webSocketImpl ?? (typeof globalThis.WebSocket === 'function'
    ? (globalThis.WebSocket as unknown as WsV2SocketConstructor)
    : undefined)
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
    capabilities: () => request('GET', '/api/v2/capabilities', undefined, parseCapabilitiesV2Response),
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
    subscribeEvents: (options) => {
      let status: WsV2SubscriptionStatus = 'closed'
      const batchCursors = new Map<string, number>()

      const emitStatus = (next: WsV2SubscriptionStatus, message: string) => {
        status = next
        const safeMessage = token === null ? message : redactText(message, token)
        options.onStatus?.(next, safeMessage)
      }
      const emitError = (error: ApiV2Error) => {
        options.onError?.(token === null ? error : redactError(error, token))
      }
      const emitInvalid = (reason: string, eventType?: string) => {
        const safeReason = token === null ? reason : redactText(reason, token)
        const safeType = eventType !== undefined && (token === null || !eventType.includes(token))
          ? eventType
          : undefined
        options.onInvalidEvent?.({
          reason: safeReason,
          ...(safeType === undefined ? {} : { eventType: safeType }),
        })
      }
      const getCursors = (): Record<string, number> => Object.fromEntries(batchCursors.entries())

      const failImmediately = (error: ApiV2Error): WsV2Subscription => {
        emitStatus('failed', error.message)
        emitError(error)
        return {
          close: () => {
            if (status !== 'closed') emitStatus('closed', 'Subscription closed.')
          },
          getStatus: () => status,
          getCursors,
        }
      }

      if (baseUrl === null || token === null) {
        return failImmediately(unavailableError())
      }
      const targetError = validateWsV2SubscribeTarget(options)
      if (targetError !== null) {
        return failImmediately(targetError)
      }
      if (webSocketImpl === undefined) {
        return failImmediately({
          code: 'engine_not_available',
          message: 'WebSocket client is not available in this runtime.',
          retryable: false,
        })
      }

      const wsUrl = `${baseUrl.replace(/^http:/, 'ws:')}/api/v2/events`
      const mode: 'batch' | 'job' = options.batchIds !== undefined ? 'batch' : 'job'
      const targetIds = Array.from(new Set(mode === 'batch' ? options.batchIds! : options.jobIds!))
      const targetIdSet = new Set(targetIds)
      const initialAfterSeq = options.afterSeq ?? 0
      const includeBatchEventsForJobs = options.includeBatchEventsForJobs === true
      const initialReconnectDelayMs = Math.max(
        10,
        Number.isFinite(options.initialReconnectDelayMs) ? options.initialReconnectDelayMs! : DEFAULT_WS_RECONNECT_INITIAL_MS,
      )
      const maxReconnectDelayMs = Math.max(
        initialReconnectDelayMs,
        Number.isFinite(options.maxReconnectDelayMs) ? options.maxReconnectDelayMs! : DEFAULT_WS_RECONNECT_MAX_MS,
      )
      const maxReconnectAttempts = options.maxReconnectAttempts === undefined
        || options.maxReconnectAttempts === Number.POSITIVE_INFINITY
        ? Number.POSITIVE_INFINITY
        : Number.isFinite(options.maxReconnectAttempts)
          ? Math.max(0, Math.floor(options.maxReconnectAttempts))
          : 0

      if (options.afterSeqByBatch !== undefined) {
        for (const [batchId, cursor] of Object.entries(options.afterSeqByBatch)) {
          batchCursors.set(batchId, cursor)
        }
      }
      if (mode === 'batch') {
        for (const batchId of targetIds) {
          if (!batchCursors.has(batchId)) {
            batchCursors.set(batchId, initialAfterSeq)
          }
        }
      }

      const jobToBatch = new Map<string, string>()
      let socket: WsV2SocketLike | null = null
      let detachListeners: (() => void) | null = null
      let reconnectTimer: ReturnType<typeof globalThis.setTimeout> | null = null
      let retryDelayMs = initialReconnectDelayMs
      let reconnectAttempts = 0
      let authenticated = false
      let disposed = false
      let terminal = false

      const clearReconnectTimer = () => {
        if (reconnectTimer !== null) {
          globalThis.clearTimeout(reconnectTimer)
          reconnectTimer = null
        }
      }

      const cleanupSocket = (closeCode?: number, closeReason?: string) => {
        const currentDetach = detachListeners
        const currentSocket = socket
        detachListeners = null
        socket = null
        currentDetach?.()
        if (currentSocket !== null && closeCode !== undefined) {
          try {
            currentSocket.close(closeCode, closeReason)
          } catch {
            // Closing an already closed or failed socket is a safe no-op.
          }
        }
      }

      const buildSubscribeFrames = (): WsV2SubscribeFrame[] => {
        if (mode === 'batch') {
          return groupIdsByCursor(targetIds, (batchId) => batchCursors.get(batchId) ?? initialAfterSeq)
            .map(({ ids, afterSeq }) => ({ type: 'subscribe', batch_ids: ids, after_seq: afterSeq }))
        }
        const frames: WsV2SubscribeFrame[] = []
        const knownBatches = new Set<string>()
        const unknownJobIds: string[] = []
        for (const jobId of targetIds) {
          const batchId = jobToBatch.get(jobId)
          if (batchId !== undefined) {
            knownBatches.add(batchId)
          } else {
            unknownJobIds.push(jobId)
          }
        }
        if (knownBatches.size > 0) {
          for (const group of groupIdsByCursor(Array.from(knownBatches), (batchId) => batchCursors.get(batchId) ?? initialAfterSeq)) {
            frames.push({ type: 'subscribe', batch_ids: group.ids, after_seq: group.afterSeq })
          }
        }
        if (unknownJobIds.length > 0) {
          let unknownAfterSeq = initialAfterSeq
          for (const cursor of batchCursors.values()) {
            if (cursor < unknownAfterSeq) unknownAfterSeq = cursor
          }
          frames.push({ type: 'subscribe', job_ids: unknownJobIds, after_seq: unknownAfterSeq })
        }
        return frames
      }

      const scheduleReconnect = (message: string) => {
        if (disposed || terminal) return
        if (reconnectAttempts >= maxReconnectAttempts) {
          terminal = true
          const err: ApiV2Error = {
            code: 'engine_not_available',
            message: 'API v2 event stream exceeded maximum reconnect attempts.',
            retryable: true,
          }
          emitStatus('failed', err.message)
          emitError(err)
          return
        }
        const delay = retryDelayMs
        reconnectAttempts += 1
        retryDelayMs = Math.min(retryDelayMs * 2, maxReconnectDelayMs)
        emitStatus('reconnecting', message)
        if (disposed || terminal) return
        clearReconnectTimer()
        reconnectTimer = globalThis.setTimeout(() => {
          reconnectTimer = null
          connect()
        }, delay)
      }

      const connect = () => {
        if (disposed || terminal) return
        authenticated = false
        emitStatus(reconnectAttempts > 0 ? 'reconnecting' : 'connecting', 'Connecting to API v2 event stream…')
        if (disposed || terminal) return
        let currentSocket: WsV2SocketLike
        try {
          currentSocket = new webSocketImpl(wsUrl)
        } catch (error) {
          const detail = error instanceof Error ? error.message : 'Could not open WebSocket.'
          scheduleReconnect(`API v2 event stream connection failed: ${detail}`)
          return
        }
        socket = currentSocket

        const handleOpen = () => {
          if (disposed || terminal || socket !== currentSocket) return
          emitStatus('authenticating', 'Authenticating API v2 event stream…')
          if (disposed || terminal || socket !== currentSocket) return
          const authFrame: WsV2AuthFrame = { type: 'auth', protocol_version: PROTOCOL_VERSION_V2, token }
          try {
            currentSocket.send(JSON.stringify(authFrame))
          } catch {
            cleanupSocket(1011, 'Failed to send auth frame')
            scheduleReconnect('API v2 event stream auth frame could not be sent; reconnecting…')
          }
        }

        const handleMessage = (messageEvent: WsV2MessageEventLike) => {
          if (disposed || terminal || socket !== currentSocket) return
          if (typeof messageEvent.data !== 'string') {
            emitInvalid('WebSocket frame payload must be a JSON string.')
            return
          }
          const parsed = parseWsV2ServerFrame(messageEvent.data)
          if (parsed.kind === 'invalid') {
            emitInvalid(parsed.reason, parsed.eventType)
            return
          }
          if (parsed.kind === 'auth.ok') {
            if (authenticated) {
              emitInvalid('Unexpected duplicate auth.ok frame.', 'auth.ok')
              return
            }
            authenticated = true
            retryDelayMs = initialReconnectDelayMs
            reconnectAttempts = 0
            try {
              for (const frame of buildSubscribeFrames()) {
                currentSocket.send(JSON.stringify(frame))
              }
            } catch {
              cleanupSocket(1011, 'Failed to send subscribe frame')
              scheduleReconnect('API v2 event subscription frame could not be sent; reconnecting…')
              return
            }
            emitStatus('connected', 'Connected to API v2 event stream.')
            if (disposed || terminal) return
            options.onAuthenticated?.(parsed.frame.session_id)
            return
          }
          if (parsed.kind === 'error') {
            emitError(parsed.frame.error)
            return
          }
          if (!authenticated) {
            emitInvalid('Received event frame before auth.ok.', parsed.event.type)
            return
          }
          const event = parsed.event
          if (mode === 'batch' && !targetIdSet.has(event.batch_id)) {
            return
          }
          if (mode === 'job' && event.job_id !== null && targetIdSet.has(event.job_id)) {
            jobToBatch.set(event.job_id, event.batch_id)
          }
          const previousCursor = batchCursors.get(event.batch_id) ?? initialAfterSeq
          if (event.batch_seq <= previousCursor) {
            return
          }
          batchCursors.set(event.batch_id, event.batch_seq)
          if (mode === 'job') {
            const isSubscribedJob = event.job_id !== null && targetIdSet.has(event.job_id)
            if (!isSubscribedJob && !(includeBatchEventsForJobs && event.job_id === null)) {
              return
            }
          }
          options.onEvent(event)
        }

        const handleError = () => {
          if (disposed || terminal || socket !== currentSocket) return
          if (authenticated) {
            emitStatus('reconnecting', 'API v2 event stream interrupted; waiting for reconnect…')
          }
        }

        const handleClose = (closeEvent: WsV2CloseEventLike) => {
          if (socket !== currentSocket) return
          cleanupSocket()
          if (disposed || terminal) return
          if (closeEvent.code === 1008) {
            terminal = true
            const err: ApiV2Error = {
              code: 'request_failed',
              message: authenticated
                ? 'Core rejected the API v2 event subscription.'
                : 'Core rejected API v2 WebSocket authentication.',
              retryable: false,
            }
            emitStatus('failed', err.message)
            emitError(err)
            return
          }
          scheduleReconnect('API v2 event stream disconnected; reconnecting…')
        }

        detachListeners = () => {
          currentSocket.removeEventListener('open', handleOpen)
          currentSocket.removeEventListener('message', handleMessage)
          currentSocket.removeEventListener('error', handleError)
          currentSocket.removeEventListener('close', handleClose)
        }

        currentSocket.addEventListener('open', handleOpen)
        currentSocket.addEventListener('message', handleMessage)
        currentSocket.addEventListener('error', handleError)
        currentSocket.addEventListener('close', handleClose)
      }

      connect()

      return {
        close: () => {
          if (disposed) return
          disposed = true
          terminal = true
          clearReconnectTimer()
          cleanupSocket(1000, 'Studio unsubscribed')
          emitStatus('closed', 'API v2 event subscription closed.')
        },
        getStatus: () => status,
        getCursors: getCursors,
      }
    },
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

function validateSubtitleSettings(settings: SubtitleSettings | null, required: boolean): ApiV2Error[] {
  if (settings === null) {
    return required ? [validationError('subtitle', 'subtitle settings are required for this mode.')] : []
  }
  if (!isRecord(settings)) return [validationError('subtitle', 'subtitle must be an object or null.')]
  const errors: ApiV2Error[] = []
  const allowedKeys = new Set(['checkpoint', 'device', 'vad_filter', 'source_language', 'task', 'sidecar_srt'])
  for (const key of Object.keys(settings)) {
    if (!allowedKeys.has(key)) {
      errors.push(validationError(`subtitle.${key}`, 'field is not accepted by NIR-014 SubtitleSettings.'))
    }
  }
  if (!VALID_SUBTITLE_CHECKPOINTS.includes(settings.checkpoint)) {
    errors.push(validationError('subtitle.checkpoint', `checkpoint must be one of ${VALID_SUBTITLE_CHECKPOINTS.join(', ')} (unknown checkpoints are rejected as unknown_checkpoint).`))
  }
  if (!VALID_SUBTITLE_DEVICES.includes(settings.device)) {
    errors.push(validationError('subtitle.device', 'device must be auto, cuda, or cpu.'))
  }
  if (settings.vad_filter !== undefined && typeof settings.vad_filter !== 'boolean') {
    errors.push(validationError('subtitle.vad_filter', 'vad_filter must be a boolean when provided.'))
  }
  if (settings.source_language !== undefined
    && (typeof settings.source_language !== 'string' || settings.source_language.trim().length === 0)) {
    errors.push(validationError('subtitle.source_language', 'source_language must be a non-empty string when provided.'))
  }
  if (settings.task !== undefined && settings.task !== 'transcribe' && settings.task !== 'translate') {
    errors.push(validationError('subtitle.task', 'task must be transcribe or translate when provided.'))
  }
  if (settings.sidecar_srt !== undefined && typeof settings.sidecar_srt !== 'boolean') {
    errors.push(validationError('subtitle.sidecar_srt', 'sidecar_srt must be a boolean when provided.'))
  }
  return errors
}

/** True for `[x, y, width, height]` in normalized frame units with a non-empty box inside the frame. */
export function isNormalizedRoiBox(value: unknown): value is [number, number, number, number] {
  if (!Array.isArray(value) || value.length !== 4) return false
  if (!value.every((entry) => typeof entry === 'number' && Number.isFinite(entry) && entry >= 0 && entry <= 1)) return false
  const [x, y, width, height] = value as [number, number, number, number]
  return width > 0 && height > 0 && x + width <= 1 + 1e-9 && y + height <= 1 + 1e-9
}

function validateRestorationSettings(settings: RestorationSettingsSubset): ApiV2Error[] {
  if (!isRecord(settings)) return [validationError('restoration_settings', 'restoration_settings must be an object.')]
  const errors = validateDevicePolicy(settings.device_policy, settings.device_ids, 'restoration_settings')
  const allowedKeys = new Set([
    'detector_id', 'model_id', 'sensitivity', 'prior_demosaic_sensitivity', 'minimum_area_percent',
    'gap_bridge_frames', 'context_padding_frames', 'respect_hard_cuts', 'protect_faces',
    'restore_even_if_uncensored', 'rescue_mode', 'ltx_strength', 'ltx_window_frames',
    'ltx_overlap_frames', 'tail_reflect_pad_frames', 'full_frame', 'lora_paths', 'quantization',
    'tea_cache', 'verification', 'device_policy', 'device_ids', 'gpu_memory_cap_percent',
    'ram_cap_bytes', 'gpu_time_cap_seconds', 'non_commercial_accepted', 'restore_general_enabled',
    'face_enhancement_enabled', 'face_backend', 'face_identity_lock_enabled',
    'allow_non_commercial_identity_models', 'reference_face_path',
    'selected_artifact_types', 'blur_backend', 'coverage_mode', 'manual_strokes', 'face_fidelity',
    'reference_frame_index', 'lora_modules', 'strict_auto_revert', 'roi_box',
    'trim_range_frames', 'excluded_frame_ranges',
  ])
  for (const key of Object.keys(settings)) {
    if (!allowedKeys.has(key)) errors.push(validationError(`restoration_settings.${key}`, 'field is not accepted by API v2 RestorationSettings.'))
  }
  if (settings.trim_range_frames != null && !isFrameRangePair(settings.trim_range_frames)) {
    errors.push(validationError('restoration_settings.trim_range_frames', 'trim_range_frames must be [inFrame, outFrame] with 0 <= inFrame <= outFrame.'))
  }
  if (settings.excluded_frame_ranges != null) {
    const ranges: unknown = settings.excluded_frame_ranges
    if (!Array.isArray(ranges) || ranges.some((range) => !isFrameRangePair(range))) {
      errors.push(validationError('restoration_settings.excluded_frame_ranges', 'excluded_frame_ranges must be an array of [startFrame, endFrame] pairs with 0 <= startFrame <= endFrame.'))
    }
  }
  if (settings.detector_id !== 'rfdetr-seg-medium') {
    errors.push(validationError('restoration_settings.detector_id', 'detector_id must be rfdetr-seg-medium.'))
  }
  if (typeof settings.model_id !== 'string' || !MODEL_ID_RE.test(settings.model_id)) {
    errors.push(validationError('restoration_settings.model_id', 'restoration_settings.model_id must be a registered-style lowercase identifier.'))
  }
  if (!['normal', 'high'].includes(settings.sensitivity)) errors.push(validationError('restoration_settings.sensitivity', 'sensitivity must be normal or high.'))
  if (!['normal', 'high'].includes(settings.prior_demosaic_sensitivity)) {
    errors.push(validationError('restoration_settings.prior_demosaic_sensitivity', 'prior_demosaic_sensitivity must be normal or high.'))
  }
  const finiteNumber = (value: unknown, minimum: number, maximum: number | null): boolean => (
    typeof value === 'number' && Number.isFinite(value) && value >= minimum && (maximum === null || value <= maximum)
  )
  const integer = (value: unknown, minimum: number, maximum: number | null): boolean => (
    Number.isInteger(value) && typeof value === 'number' && value >= minimum && (maximum === null || value <= maximum)
  )
  if (!finiteNumber(settings.minimum_area_percent, 0, 100)) {
    errors.push(validationError('restoration_settings.minimum_area_percent', 'minimum_area_percent must be a finite number from 0 to 100.'))
  }
  for (const field of ['gap_bridge_frames', 'context_padding_frames'] as const) {
    if (!integer(settings[field], 0, null)) errors.push(validationError(`restoration_settings.${field}`, `${field} must be a non-negative integer.`))
  }
  for (const field of ['respect_hard_cuts', 'protect_faces', 'restore_even_if_uncensored', 'full_frame'] as const) {
    if (typeof settings[field] !== 'boolean') errors.push(validationError(`restoration_settings.${field}`, `${field} must be a boolean.`))
  }
  if (!['auto_guided', 'direct_diffusion', 'two_stage'].includes(settings.rescue_mode)) {
    errors.push(validationError('restoration_settings.rescue_mode', 'rescue_mode is not supported.'))
  }
  if (settings.ltx_strength !== null && settings.ltx_strength !== undefined && !finiteNumber(settings.ltx_strength, 0.5, 1.4)) {
    errors.push(validationError('restoration_settings.ltx_strength', 'ltx_strength must be null or a finite number from 0.5 to 1.4.'))
  }
  for (const field of ['ltx_window_frames', 'ltx_overlap_frames'] as const) {
    if (settings[field] !== null && settings[field] !== undefined && !integer(settings[field], 1, null)) {
      errors.push(validationError(`restoration_settings.${field}`, `${field} must be null or a positive integer.`))
    }
  }
  if (settings.tail_reflect_pad_frames !== null && settings.tail_reflect_pad_frames !== undefined && !integer(settings.tail_reflect_pad_frames, 0, null)) {
    errors.push(validationError('restoration_settings.tail_reflect_pad_frames', 'tail_reflect_pad_frames must be null or a non-negative integer.'))
  }
  if (settings.non_commercial_accepted !== undefined && typeof settings.non_commercial_accepted !== 'boolean') {
    errors.push(validationError('restoration_settings.non_commercial_accepted', 'non_commercial_accepted must be a boolean when provided.'))
  }
  for (const field of [
    'restore_general_enabled',
    'face_enhancement_enabled',
    'face_identity_lock_enabled',
    'allow_non_commercial_identity_models',
  ] as const) {
    if (settings[field] !== undefined && typeof settings[field] !== 'boolean') {
      errors.push(validationError(`restoration_settings.${field}`, `${field} must be a boolean when provided.`))
    }
  }
  if (settings.face_backend !== undefined && !['auto', 'codeformer', 'gfpgan'].includes(settings.face_backend)) {
    errors.push(validationError('restoration_settings.face_backend', 'face_backend must be auto, codeformer, or gfpgan.'))
  }
  if (settings.reference_face_path !== undefined && settings.reference_face_path !== null
    && !isSafeReferenceFacePath(settings.reference_face_path)) {
    errors.push(validationError(
      'restoration_settings.reference_face_path',
      'reference_face_path must be a local absolute path without UNC, URL, or parent-directory segments.',
    ))
  }
  if (settings.selected_artifact_types !== undefined && settings.selected_artifact_types !== null) {
    if (!Array.isArray(settings.selected_artifact_types)
      || settings.selected_artifact_types.some((entry) => typeof entry !== 'string' || entry.trim().length === 0)) {
      errors.push(validationError(
        'restoration_settings.selected_artifact_types',
        'selected_artifact_types must be null or an array of non-empty artifact type IDs.',
      ))
    }
  }
  if (settings.blur_backend !== undefined && settings.blur_backend !== null
    && !(BLUR_BACKENDS as readonly string[]).includes(settings.blur_backend)) {
    errors.push(validationError(
      'restoration_settings.blur_backend',
      'blur_backend must be auto, restormer_defocus, restormer_motion, or off.',
    ))
  }
  if (settings.roi_box !== undefined && settings.roi_box !== null && !isNormalizedRoiBox(settings.roi_box)) {
    errors.push(validationError(
      'restoration_settings.roi_box',
      'roi_box must be [x, y, width, height] with finite values in 0..1 that stay inside the frame.',
    ))
  }
  const restoreGeneralEnabled = settings.restore_general_enabled ?? true
  const faceEnhancementEnabled = settings.face_enhancement_enabled ?? false
  const faceIdentityLockEnabled = settings.face_identity_lock_enabled ?? false
  if (restoreGeneralEnabled === false && faceEnhancementEnabled === false && faceIdentityLockEnabled === false) {
    errors.push(validationError('restoration_settings', 'At least one restoration specialist must be enabled.'))
  }
  if (faceIdentityLockEnabled === true && settings.allow_non_commercial_identity_models !== true) {
    errors.push(validationError(
      'restoration_settings.allow_non_commercial_identity_models',
      'Face identity lock requires explicit non-commercial identity-model opt-in.',
    ))
  }
  if (!Array.isArray(settings.lora_paths) || settings.lora_paths.some((path) => typeof path !== 'string')) {
    errors.push(validationError('restoration_settings.lora_paths', 'lora_paths must be an array of strings.'))
  }
  if (!['auto', 'fp8', 'int8', 'nf4', 'none'].includes(settings.quantization)) {
    errors.push(validationError('restoration_settings.quantization', 'quantization is not supported.'))
  }
  if (!isRecord(settings.tea_cache)) {
    errors.push(validationError('restoration_settings.tea_cache', 'tea_cache must be an object.'))
  } else {
    for (const key of Object.keys(settings.tea_cache)) {
      if (key !== 'mode' && key !== 'threshold') errors.push(validationError(`restoration_settings.tea_cache.${key}`, 'field is not accepted by TeaCache.'))
    }
    if (!['auto', 'enabled', 'disabled'].includes(settings.tea_cache.mode)) {
      errors.push(validationError('restoration_settings.tea_cache.mode', 'tea_cache.mode is not supported.'))
    }
    if (settings.tea_cache.threshold !== null && !finiteNumber(settings.tea_cache.threshold, 0, 1)) {
      errors.push(validationError('restoration_settings.tea_cache.threshold', 'tea_cache.threshold must be null or a finite number from 0 to 1.'))
    }
  }
  if (!isRecord(settings.verification)) {
    errors.push(validationError('restoration_settings.verification', 'verification must be an object.'))
  } else {
    for (const key of Object.keys(settings.verification)) {
      if (!['residual_block_threshold', 'minimum_sharpness_gain', 'max_retries'].includes(key)) {
        errors.push(validationError(`restoration_settings.verification.${key}`, 'field is not accepted by VerificationSettings.'))
      }
    }
    if (!finiteNumber(settings.verification.residual_block_threshold, 0, 1)) {
      errors.push(validationError('restoration_settings.verification.residual_block_threshold', 'residual_block_threshold must be a finite number from 0 to 1.'))
    }
    if (!finiteNumber(settings.verification.minimum_sharpness_gain, 0, null)) {
      errors.push(validationError('restoration_settings.verification.minimum_sharpness_gain', 'minimum_sharpness_gain must be a finite non-negative number.'))
    }
    if (!integer(settings.verification.max_retries, 0, 2)) {
      errors.push(validationError('restoration_settings.verification.max_retries', 'max_retries must be an integer from 0 to 2.'))
    }
  }
  if (!integer(settings.gpu_memory_cap_percent, 1, 90)) {
    errors.push(validationError('restoration_settings.gpu_memory_cap_percent', 'gpu_memory_cap_percent must be an integer from 1 to 90.'))
  }
  for (const field of ['ram_cap_bytes', 'gpu_time_cap_seconds'] as const) {
    if (settings[field] !== null && !integer(settings[field], 1, null)) {
      errors.push(validationError(`restoration_settings.${field}`, `${field} must be null or a positive integer.`))
    }
  }
  errors.push(...validateRevampRestorationFields(settings))
  return errors
}

/** Mirrors the models_v2.RestorationSettings validators for the additive revamp fields. */
function validateRevampRestorationFields(settings: RestorationSettingsSubset): ApiV2Error[] {
  const errors: ApiV2Error[] = []
  const reject = (field: string, message: string) => errors.push(validationError(`restoration_settings.${field}`, message))
  const unit = (value: unknown): boolean => isFiniteNumber(value) && (value as number) >= 0 && (value as number) <= 1
  if (settings.coverage_mode !== undefined
    && !['auto_spans', 'manual_brush', 'full_frame'].includes(settings.coverage_mode)) {
    reject('coverage_mode', 'coverage_mode must be auto_spans, manual_brush, or full_frame.')
  }
  if (settings.face_fidelity !== undefined && !unit(settings.face_fidelity)) {
    reject('face_fidelity', 'face_fidelity must be a finite number from 0 to 1.')
  }
  if (settings.reference_frame_index !== undefined && settings.reference_frame_index !== null
    && !isNonNegativeInteger(settings.reference_frame_index)) {
    reject('reference_frame_index', 'reference_frame_index must be null or a non-negative integer.')
  }
  if (settings.strict_auto_revert !== undefined && typeof settings.strict_auto_revert !== 'boolean') {
    reject('strict_auto_revert', 'strict_auto_revert must be a boolean when provided.')
  }
  if (settings.manual_strokes !== undefined) {
    if (!Array.isArray(settings.manual_strokes)) reject('manual_strokes', 'manual_strokes must be an array.')
    else settings.manual_strokes.forEach((stroke, index) => {
      const field = `manual_strokes[${index}]`
      const interval = [stroke.start_frame, stroke.end_frame]
      if (!isRecord(stroke) || !isNonEmptyString(stroke.stroke_id) || !isNonNegativeInteger(stroke.frame_index)
        || typeof stroke.erase !== 'boolean' || !isFiniteNumber(stroke.radius_px) || stroke.radius_px <= 0) {
        reject(field, 'stroke needs an id, a frame index, an erase flag, and a positive radius.')
      } else if (!Array.isArray(stroke.points) || stroke.points.length === 0
        || stroke.points.some((point) => !Array.isArray(point) || point.length !== 2 || !point.every(unit))) {
        reject(`${field}.points`, 'points must be normalized x/y pairs from 0 to 1.')
      } else if (interval.some((frame) => frame !== undefined && frame !== null && !isNonNegativeInteger(frame))
        || (stroke.start_frame != null && stroke.end_frame != null && stroke.start_frame > stroke.end_frame)) {
        reject(field, 'stroke frame interval must be ordered non-negative integers.')
      } else if (!['none', 'bbox_track', 'optical_flow'].includes(stroke.propagate_mode ?? 'none')) {
        reject(`${field}.propagate_mode`, 'propagate_mode is not supported.')
      }
    })
  }
  if (settings.lora_modules !== undefined) {
    if (!Array.isArray(settings.lora_modules)) reject('lora_modules', 'lora_modules must be an array.')
    else settings.lora_modules.forEach((module, index) => {
      const field = `lora_modules[${index}]`
      if (!isRecord(module) || !isSafeReferenceFacePath(module.path)) {
        reject(`${field}.path`, 'path must be a local absolute path.')
      } else if (typeof module.enabled !== 'boolean') {
        reject(`${field}.enabled`, 'enabled must be a boolean.')
      } else if (!isFiniteNumber(module.strength) || module.strength < 0 || module.strength > 2) {
        reject(`${field}.strength`, 'strength must be from 0 to 2.')
      }
    })
  }
  return errors
}

function isSafeReferenceFacePath(value: unknown): value is string {
  if (typeof value !== 'string' || value.length === 0 || value !== value.trim()) return false
  if (/^(?:\\\\|\/\/)/.test(value)) return false
  if (/^[a-z][a-z0-9+.-]*:/i.test(value) && !/^[a-z]:[\\/]/i.test(value)) return false
  if (value.split(/[\\/]+/).includes('..')) return false
  return /^[a-z]:[\\/]/i.test(value) || /^\/(?!\/)/.test(value)
}

function validateModeSettings(
  mode: UpscaleMode,
  profileId: string | null,
  restorationSettings: RestorationSettingsSubset | null,
  upscale: UpscaleSettings | null,
  subtitle: SubtitleSettings | null,
  convert: ConvertSettings | null,
  allowProfileId: boolean,
): ApiV2Error[] {
  const errors: ApiV2Error[] = []
  if (!VALID_MODES.includes(mode)) errors.push(validationError('mode', 'mode is not supported.'))
  if (allowProfileId && profileId !== null && (typeof profileId !== 'string' || profileId.trim().length === 0)) {
    errors.push(validationError('profile_id', 'profile_id must be a non-empty string or null.'))
  }

  const modeRequiresRestoration = mode === 'restore_only'
    || mode === 'restore_then_upscale'
    || mode === 'restore_only_and_subtitle'
    || mode === 'restore_then_upscale_and_subtitle'
  const modeRequiresUpscale = mode === 'upscale_only'
    || mode === 'restore_then_upscale'
    || mode === 'upscale_only_and_subtitle'
    || mode === 'restore_then_upscale_and_subtitle'
  const modeRequiresSubtitle = mode === 'subtitle_only'
    || mode === 'restore_only_and_subtitle'
    || mode === 'upscale_only_and_subtitle'
    || mode === 'restore_then_upscale_and_subtitle'
    || mode === 'convert_and_subtitle'
  const modeRequiresConvert = mode === 'convert_only' || mode === 'convert_and_subtitle'

  if (allowProfileId && modeRequiresSubtitle && profileId !== null) {
    errors.push(validationError('profile_id', `${mode} requires profile_id to be null.`))
  }
  if (modeRequiresRestoration) {
    if (restorationSettings === null) errors.push(validationError('restoration_settings', `${mode} requires restoration_settings.`))
    else errors.push(...validateRestorationSettings(restorationSettings))
  } else if (restorationSettings !== null) {
    errors.push(validationError('restoration_settings', `${mode} requires restoration_settings to be null.`))
  }
  if (modeRequiresUpscale) {
    if (upscale === null) errors.push(validationError('upscale', `${mode} requires upscale settings.`))
    else errors.push(...validateUpscaleSettings(upscale))
  } else if (upscale !== null) {
    errors.push(validationError('upscale', `${mode} requires upscale to be null.`))
  }
  if (modeRequiresConvert) {
    if (convert === null) errors.push(validationError('convert', `${mode} requires convert settings.`))
    else errors.push(...validateConvertSettings(convert))
  } else if (mode === 'subtitle_only' && convert !== null) {
    errors.push(validationError('convert', 'subtitle_only requires convert to be null.'))
  } else if (convert !== null) {
    errors.push(...validateConvertSettings(convert))
  }
  errors.push(...validateSubtitleSettings(subtitle, modeRequiresSubtitle))
  if (!modeRequiresSubtitle && subtitle !== null) {
    errors.push(validationError('subtitle', 'subtitle settings are only valid for subtitle modes.'))
  }
  return errors
}

function parseBatchSnapshotEventData(data: Record<string, unknown>): BatchSnapshotEventData {
  if (!isCanonicalUuidV4(data.batch_id)) throw new Error('batch.snapshot.batch_id must be a canonical lowercase UUIDv4.')
  if (!Array.isArray(data.manifest)) throw new Error('batch.snapshot.manifest must be an array.')
  if (!isRecord(data.counts)) throw new Error('batch.snapshot.counts must be an object.')
  const counts: Record<string, number> = {}
  for (const [key, value] of Object.entries(data.counts)) {
    if (!isNonNegativeInteger(value)) throw new Error('batch.snapshot.counts values must be non-negative integers.')
    counts[key] = value
  }
  const manifest = data.manifest.map((item, index) => parseBatchManifestItem(item, `batch.snapshot.manifest[${index}]`))
  if (data.settings_revision !== undefined && data.settings_revision !== null && !isNonNegativeInteger(data.settings_revision)) {
    throw new Error('batch.snapshot.settings_revision must be a non-negative integer or null.')
  }
  if (data.action !== undefined && typeof data.action !== 'string') {
    throw new Error('batch.snapshot.action must be a string when present.')
  }
  if (data.skipped_count !== undefined && !isNonNegativeInteger(data.skipped_count)) {
    throw new Error('batch.snapshot.skipped_count must be a non-negative integer when present.')
  }
  return {
    batch_id: data.batch_id,
    ...(data.settings_revision !== undefined ? { settings_revision: data.settings_revision as number | null } : {}),
    ...(data.action !== undefined ? { action: data.action } : {}),
    ...(data.skipped_count === undefined ? {} : { skipped_count: data.skipped_count as number }),
    manifest,
    counts,
  }
}

function parseBatchManifestItem(payload: unknown, field: string): BatchManifestItem {
  const base = parseBatchItem(payload, field)
  const raw = payload as Record<string, unknown>
  if (raw.size_bytes !== undefined && raw.size_bytes !== null && !isNonNegativeInteger(raw.size_bytes)) {
    throw new Error(`${field}.size_bytes must be a non-negative integer or null.`)
  }
  if (raw.mtime_ns !== undefined && raw.mtime_ns !== null && !isFiniteNumber(raw.mtime_ns)) {
    throw new Error(`${field}.mtime_ns must be a finite number or null.`)
  }
  return {
    ...base,
    ...(raw.size_bytes !== undefined ? { size_bytes: raw.size_bytes as number | null } : {}),
    ...(raw.mtime_ns !== undefined ? { mtime_ns: raw.mtime_ns as number | null } : {}),
  }
}

function parseBatchItemEventData(data: Record<string, unknown>): BatchItemEventData {
  if (!isCanonicalUuidV4(data.batch_id)) throw new Error('batch.item.batch_id must be a canonical lowercase UUIDv4.')
  return {
    batch_id: data.batch_id,
    ...parseBatchItem(data, 'batch.item'),
  }
}

function parseJobStateEventData(data: Record<string, unknown>): JobStateEventData {
  if (!isNonEmptyString(data.job_id)) throw new Error('job.state.job_id must be a non-empty string.')
  if (!isValidBatchItemState(data.state)) throw new Error('job.state.state is not a recognized v2 job state.')
  if (data.action !== undefined && typeof data.action !== 'string') {
    throw new Error('job.state.action must be a string when present.')
  }
  return {
    job_id: data.job_id,
    state: data.state,
    ...(data.action !== undefined ? { action: data.action } : {}),
  }
}

function parseJobStoppingEventData(data: Record<string, unknown>): JobStoppingEventData {
  if (!isNonEmptyString(data.job_id)) throw new Error('job.stopping.job_id must be a non-empty string.')
  if (data.state !== 'stopping') throw new Error('job.stopping.state must be "stopping".')
  if (typeof data.draining !== 'boolean') throw new Error('job.stopping.draining must be a boolean.')
  if (!isNullableFiniteNumber(data.last_committed_frame)) {
    throw new Error('job.stopping.last_committed_frame must be a finite number or null.')
  }
  if (!isNullableFiniteNumber(data.last_committed_pts)) {
    throw new Error('job.stopping.last_committed_pts must be a finite number or null.')
  }
  return {
    job_id: data.job_id,
    state: 'stopping',
    draining: data.draining,
    last_committed_frame: data.last_committed_frame,
    last_committed_pts: data.last_committed_pts,
  }
}

function parseJobStoppedEventData(data: Record<string, unknown>): JobStoppedEventData {
  if (!isNonEmptyString(data.job_id)) throw new Error('job.stopped.job_id must be a non-empty string.')
  if (data.state !== 'stopped') throw new Error('job.stopped.state must be "stopped".')
  if (!isFiniteNumber(data.completed_percent)) throw new Error('job.stopped.completed_percent must be a finite number.')
  if (!isStringArray(data.ready_part_ids)) throw new Error('job.stopped.ready_part_ids must be an array of strings.')
  if (!isStringArray(data.partial_ready_part_ids)) {
    throw new Error('job.stopped.partial_ready_part_ids must be an array of strings.')
  }
  if (data.partial_output_path !== null && typeof data.partial_output_path !== 'string') {
    throw new Error('job.stopped.partial_output_path must be a string or null.')
  }
  if (typeof data.resume_eligible !== 'boolean') throw new Error('job.stopped.resume_eligible must be a boolean.')
  const assemblyError = data.assembly_error === null ? null : parseRequiredApiError(data.assembly_error, 'job.stopped.assembly_error')
  if (data.committed_part_ids !== undefined && !isStringArray(data.committed_part_ids)) {
    throw new Error('job.stopped.committed_part_ids must be an array of strings when present.')
  }
  return {
    job_id: data.job_id,
    state: 'stopped',
    completed_percent: data.completed_percent,
    ready_part_ids: [...data.ready_part_ids],
    partial_ready_part_ids: [...data.partial_ready_part_ids],
    partial_output_path: data.partial_output_path,
    resume_eligible: data.resume_eligible,
    assembly_error: assemblyError,
    ...(data.committed_part_ids !== undefined ? { committed_part_ids: [...data.committed_part_ids] } : {}),
  }
}

function parsePartReadyEventData(data: Record<string, unknown>): PartReadyEventData {
  if (!isNonEmptyString(data.part_id)) throw new Error('part.ready.part_id must be a non-empty string.')
  if (!isNonEmptyString(data.job_id)) throw new Error('part.ready.job_id must be a non-empty string.')
  if (!isNonNegativeInteger(data.part_index)) throw new Error('part.ready.part_index must be a non-negative integer.')
  if (!isNonNegativeInteger(data.start_frame)) throw new Error('part.ready.start_frame must be a non-negative integer.')
  if (!isNonNegativeInteger(data.end_frame) || data.end_frame < data.start_frame) {
    throw new Error('part.ready.end_frame must be an integer >= start_frame.')
  }
  if (!isFiniteNumber(data.first_pts) || !isFiniteNumber(data.last_pts)) {
    throw new Error('part.ready PTS bounds must be finite numbers.')
  }
  if (!isPositiveInteger(data.time_base_num) || !isPositiveInteger(data.time_base_den)) {
    throw new Error('part.ready time_base_num and time_base_den must be positive integers.')
  }
  if (!isNonNegativeInteger(data.engine_context_start) || !isNonNegativeInteger(data.engine_context_end)) {
    throw new Error('part.ready engine context bounds must be non-negative integers.')
  }
  if (data.state !== 'ready' && data.state !== 'partial_ready') {
    throw new Error('part.ready.state must be "ready" or "partial_ready".')
  }
  if (!isNonEmptyString(data.output_relpath)) throw new Error('part.ready.output_relpath must be a non-empty string.')
  if (!isNonEmptyString(data.sha256)) throw new Error('part.ready.sha256 must be a non-empty string.')
  if (!isNonNegativeInteger(data.frame_count)) throw new Error('part.ready.frame_count must be a non-negative integer.')
  if (!isRecord(data.verification_result)) throw new Error('part.ready.verification_result must be an object.')
  const vr = data.verification_result
  if (!isVerdict(vr.verdict)) throw new Error('part.ready.verification_result.verdict is invalid.')
  if (typeof vr.playable !== 'boolean') throw new Error('part.ready.verification_result.playable must be a boolean.')
  if (!isNonNegativeInteger(vr.frame_count)) throw new Error('part.ready.verification_result.frame_count must be a non-negative integer.')
  if (!isFiniteNumber(vr.first_pts) || !isFiniteNumber(vr.last_pts)) {
    throw new Error('part.ready.verification_result PTS bounds must be finite numbers.')
  }
  if (!isPositiveInteger(vr.time_base_num) || !isPositiveInteger(vr.time_base_den)) {
    throw new Error('part.ready.verification_result time base must be positive integers.')
  }
  if (data.failure_details !== null && !isRecord(data.failure_details)) {
    throw new Error('part.ready.failure_details must be an object or null.')
  }
  if (!isNonEmptyString(data.created_at) || !isNonEmptyString(data.updated_at)) {
    throw new Error('part.ready timestamps must be non-empty strings.')
  }
  return {
    part_id: data.part_id,
    job_id: data.job_id,
    part_index: data.part_index,
    start_frame: data.start_frame,
    end_frame: data.end_frame,
    first_pts: data.first_pts,
    last_pts: data.last_pts,
    time_base_num: data.time_base_num,
    time_base_den: data.time_base_den,
    engine_context_start: data.engine_context_start,
    engine_context_end: data.engine_context_end,
    state: data.state,
    output_relpath: data.output_relpath,
    sha256: data.sha256,
    frame_count: data.frame_count,
    verification_result: {
      verdict: vr.verdict,
      playable: vr.playable,
      frame_count: vr.frame_count,
      first_pts: vr.first_pts,
      last_pts: vr.last_pts,
      time_base_num: vr.time_base_num,
      time_base_den: vr.time_base_den,
    },
    failure_details: data.failure_details,
    created_at: data.created_at,
    updated_at: data.updated_at,
  }
}

function parseOutputPartialReadyEventData(data: Record<string, unknown>): OutputPartialReadyEventData {
  if (!isNonEmptyString(data.job_id)) throw new Error('output.partial_ready.job_id must be a non-empty string.')
  if (!isNonEmptyString(data.output_path)) throw new Error('output.partial_ready.output_path must be a non-empty string.')
  if (!isStringArray(data.included_part_ids)) {
    throw new Error('output.partial_ready.included_part_ids must be an array of strings.')
  }
  if (!isNonNegativeInteger(data.start_frame) || !isNonNegativeInteger(data.end_frame) || data.end_frame < data.start_frame) {
    throw new Error('output.partial_ready frame bounds are invalid.')
  }
  if (!isFiniteNumber(data.first_pts) || !isFiniteNumber(data.last_pts)) {
    throw new Error('output.partial_ready PTS bounds must be finite numbers.')
  }
  if (!isPositiveInteger(data.time_base_num) || !isPositiveInteger(data.time_base_den)) {
    throw new Error('output.partial_ready time base must be positive integers.')
  }
  if (!isNonNegativeInteger(data.frame_count)) throw new Error('output.partial_ready.frame_count must be a non-negative integer.')
  if (!isRecord(data.verification)) throw new Error('output.partial_ready.verification must be an object.')
  if (!isVerdict(data.verification.verdict)) throw new Error('output.partial_ready.verification.verdict is invalid.')
  if (typeof data.verification.playable !== 'boolean') {
    throw new Error('output.partial_ready.verification.playable must be a boolean.')
  }
  return {
    job_id: data.job_id,
    output_path: data.output_path,
    included_part_ids: [...data.included_part_ids],
    start_frame: data.start_frame,
    end_frame: data.end_frame,
    first_pts: data.first_pts,
    last_pts: data.last_pts,
    time_base_num: data.time_base_num,
    time_base_den: data.time_base_den,
    frame_count: data.frame_count,
    verification: {
      verdict: data.verification.verdict,
      playable: data.verification.playable,
    },
  }
}

function parseUpscaleProgressEventData(data: Record<string, unknown>): UpscaleProgressEventData {
  if (data.job_id !== undefined && typeof data.job_id !== 'string') {
    throw new Error('upscale.progress.job_id must be a string when present.')
  }
  if (!isNonEmptyString(data.model_id)) throw new Error('upscale.progress.model_id must be a non-empty string.')
  if (!isNullableFiniteNumber(data.current_frame)) throw new Error('upscale.progress.current_frame must be a finite number or null.')
  if (data.current_window !== undefined && !isNullableFiniteNumber(data.current_window)) {
    throw new Error('upscale.progress.current_window must be a finite number or null.')
  }
  if (!isNullableFiniteNumber(data.completed_windows)) {
    throw new Error('upscale.progress.completed_windows must be a finite number or null.')
  }
  if (!isNullableFiniteNumber(data.total_windows)) {
    throw new Error('upscale.progress.total_windows must be a finite number or null.')
  }
  const effectiveResolution = requireNullableString(data.effective_resolution, 'upscale.progress.effective_resolution')
  const effectiveDevice = requireNullableString(data.effective_device, 'upscale.progress.effective_device')
  return {
    ...(data.job_id !== undefined ? { job_id: data.job_id } : {}),
    model_id: data.model_id,
    current_frame: data.current_frame,
    ...(data.current_window !== undefined ? { current_window: data.current_window as number | null } : {}),
    completed_windows: data.completed_windows,
    total_windows: data.total_windows,
    effective_resolution: effectiveResolution,
    effective_device: effectiveDevice,
  }
}

function parseUpscaleProfileEventData(data: Record<string, unknown>): UpscaleProfileEventData {
  if (data.job_id !== undefined && typeof data.job_id !== 'string') {
    throw new Error('upscale.profile.job_id must be a string when present.')
  }
  if (!isNonEmptyString(data.model_id)) throw new Error('upscale.profile.model_id must be a non-empty string.')
  if (!isNullableFiniteNumber(data.vram_bytes)) throw new Error('upscale.profile.vram_bytes must be a finite number or null.')
  if (!isNullableFiniteNumber(data.ram_bytes)) throw new Error('upscale.profile.ram_bytes must be a finite number or null.')
  if (!isNullableFiniteNumber(data.elapsed_seconds)) {
    throw new Error('upscale.profile.elapsed_seconds must be a finite number or null.')
  }
  const selectedDevice = requireNullableString(data.selected_device, 'upscale.profile.selected_device')
  const deviceRationale = requireNullableString(data.device_rationale, 'upscale.profile.device_rationale')
  return {
    ...(data.job_id !== undefined ? { job_id: data.job_id } : {}),
    model_id: data.model_id,
    vram_bytes: data.vram_bytes,
    ram_bytes: data.ram_bytes,
    elapsed_seconds: data.elapsed_seconds,
    selected_device: selectedDevice,
    device_rationale: deviceRationale,
  }
}

function parseOutputVerificationEventData(data: Record<string, unknown>): OutputVerificationEventData {
  if (data.job_id !== undefined && typeof data.job_id !== 'string') {
    throw new Error('output_verification.result.job_id must be a string when present.')
  }
  if (!isVerdict(data.verdict)) throw new Error('output_verification.result.verdict is invalid.')
  if (!Array.isArray(data.checks)) throw new Error('output_verification.result.checks must be an array.')
  const checks = data.checks.map((entry, index) => {
    const field = `output_verification.result.checks[${index}]`
    if (!isRecord(entry)) throw new Error(`${field} must be an object.`)
    if (!isNonEmptyString(entry.name)) throw new Error(`${field}.name must be a non-empty string.`)
    if (!isVerdict(entry.verdict)) throw new Error(`${field}.verdict is invalid.`)
    if (!isVerificationScalar(entry.measured)) throw new Error(`${field}.measured must be a scalar or null.`)
    if (entry.expected !== undefined && !isVerificationScalar(entry.expected)) {
      throw new Error(`${field}.expected must be a scalar or null.`)
    }
    if (entry.detail !== undefined && entry.detail !== null && typeof entry.detail !== 'string') {
      throw new Error(`${field}.detail must be a string or null.`)
    }
    return {
      name: entry.name,
      verdict: entry.verdict,
      measured: entry.measured,
      ...(entry.expected !== undefined ? { expected: entry.expected as number | string | boolean | null } : {}),
      ...(entry.detail !== undefined ? { detail: entry.detail as string | null } : {}),
    }
  })
  return {
    ...(data.job_id !== undefined ? { job_id: data.job_id } : {}),
    verdict: data.verdict,
    checks,
  }
}

function parseRequiredApiError(value: unknown, field: string): ApiV2Error {
  if (!isRecord(value)) throw new Error(`${field} must be an object or null.`)
  return {
    code: typeof value.code === 'string' ? value.code : 'request_failed',
    message: typeof value.message === 'string' ? value.message : 'Operation failed.',
    ...(typeof value.retryable === 'boolean' ? { retryable: value.retryable } : {}),
    ...(isRecord(value.details) ? { details: value.details } : {}),
  }
}

function groupIdsByCursor(
  ids: readonly string[],
  cursorFor: (id: string) => number,
): Array<{ afterSeq: number; ids: string[] }> {
  const groups = new Map<number, string[]>()
  for (const id of ids) {
    const afterSeq = cursorFor(id)
    const bucket = groups.get(afterSeq)
    if (bucket !== undefined) {
      bucket.push(id)
    } else {
      groups.set(afterSeq, [id])
    }
  }
  return Array.from(groups.entries()).map(([afterSeq, groupedIds]) => ({ afterSeq, ids: groupedIds }))
}

function safeEventTypeLabel(value: unknown): string | undefined {
  return typeof value === 'string' && KNOWN_EVENT_TYPE_LABEL_SET.has(value) ? value : undefined
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value)
}

function isNullableFiniteNumber(value: unknown): value is number | null {
  return value === null || isFiniteNumber(value)
}

function isStringArray(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((entry) => typeof entry === 'string')
}

function isVerdict(value: unknown): value is 'pass' | 'borderline' | 'fail' {
  return typeof value === 'string' && VALID_VERDICTS.includes(value as 'pass' | 'borderline' | 'fail')
}

function isVerificationScalar(value: unknown): value is number | string | boolean | null {
  return value === null
    || typeof value === 'string'
    || typeof value === 'boolean'
    || (typeof value === 'number' && Number.isFinite(value))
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
  if (payload.reason !== undefined && payload.reason !== null && typeof payload.reason !== 'string') {
    throw new Error(`${field}.reason must be a string or null when present.`)
  }
  return {
    input: payload.input,
    job_id: payload.job_id,
    state: payload.state,
    error,
    ...(payload.reason === undefined ? {} : { reason: payload.reason as string | null }),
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
  return Object.fromEntries(
    Object.entries(record).map(([key, value]) => [redactText(key, token), redactValue(value, token)]),
  )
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

export interface ArtifactSampleFrame {
  frame_index: number
  timestamp_sec: number
  confidence: number
  box: [number, number, number, number]
  crop_data_url: string
}

export interface ArtifactCatalogType {
  id: string
  label: string
  description: string
  category: string
  target_span_kind: string
  default_selected: boolean
}

export interface ArtifactDetectedType extends ArtifactCatalogType {
  count: number
  max_confidence: number
  avg_confidence: number
  sample_frames: ArtifactSampleFrame[]
}

export interface ArtifactSampleReport {
  source_path: string
  duration_sec: number
  fps: number
  width: number
  height: number
  sampled_frame_count: number
  sampled_indices: number[]
  detected_types: ArtifactDetectedType[]
  all_catalog_types: ArtifactCatalogType[]
  summary_message: string
}

export type SampleArtifactsConnection =
  | { baseUrl: string; token: string }
  | { connected: boolean; port: number | null; sessionToken: string | null; baseUrl?: string }

export interface SampleVideoArtifactsOptions {
  numSamples?: number
  seed?: number
  signal?: AbortSignal
  fetchImpl?: typeof fetch
  timeoutMs?: number
}

function resolveArtifactSampleTarget(
  connection: SampleArtifactsConnection,
): { baseUrl: string; token: string } {
  if ('baseUrl' in connection && typeof connection.baseUrl === 'string' && 'token' in connection && typeof connection.token === 'string') {
    const normalized = normalizeLoopbackBaseUrl(connection.baseUrl)
    if (!normalized) {
      throw new Error('Core connection baseUrl must be a local loopback http URL.')
    }
    if (!isNonEmptyString(connection.token)) {
      throw new Error('Core session token is missing.')
    }
    return { baseUrl: normalized, token: connection.token }
  }
  if ('connected' in connection) {
    if (!connection.connected) {
      throw new Error('The desktop core is not connected.')
    }
    const token = connection.sessionToken
    if (!isNonEmptyString(token)) {
      throw new Error('Core session token is missing.')
    }
    if (typeof connection.baseUrl === 'string' && connection.baseUrl.length > 0) {
      const normalized = normalizeLoopbackBaseUrl(connection.baseUrl)
      if (!normalized) {
        throw new Error('Core connection baseUrl must be a local loopback http URL.')
      }
      return { baseUrl: normalized, token }
    }
    const port = connection.port
    if (typeof port !== 'number' || !Number.isInteger(port) || port < 1 || port > 65535) {
      throw new Error('Core connection port is invalid.')
    }
    return { baseUrl: `http://127.0.0.1:${port}`, token }
  }
  throw new Error('Core connection is not configured.')
}

function parseArtifactCatalogType(raw: unknown, field: string): ArtifactCatalogType {
  if (!isRecord(raw)) throw new Error(`${field} must be an object.`)
  if (!isNonEmptyString(raw.id)) throw new Error(`${field}.id must be a non-empty string.`)
  if (!isNonEmptyString(raw.label)) throw new Error(`${field}.label must be a non-empty string.`)
  if (typeof raw.description !== 'string') throw new Error(`${field}.description must be a string.`)
  if (typeof raw.category !== 'string') throw new Error(`${field}.category must be a string.`)
  if (typeof raw.target_span_kind !== 'string') throw new Error(`${field}.target_span_kind must be a string.`)
  if (typeof raw.default_selected !== 'boolean') throw new Error(`${field}.default_selected must be a boolean.`)
  return {
    id: raw.id,
    label: raw.label,
    description: raw.description,
    category: raw.category,
    target_span_kind: raw.target_span_kind,
    default_selected: raw.default_selected,
  }
}

function parseArtifactSampleFrame(raw: unknown, field: string): ArtifactSampleFrame {
  if (!isRecord(raw)) throw new Error(`${field} must be an object.`)
  if (!isNonNegativeInteger(raw.frame_index)) throw new Error(`${field}.frame_index must be a non-negative integer.`)
  if (!isFiniteNumber(raw.timestamp_sec) || raw.timestamp_sec < 0) {
    throw new Error(`${field}.timestamp_sec must be a non-negative finite number.`)
  }
  if (!isFiniteNumber(raw.confidence) || raw.confidence < 0 || raw.confidence > 1) {
    throw new Error(`${field}.confidence must be between 0 and 1.`)
  }
  if (!Array.isArray(raw.box) || raw.box.length !== 4 || !raw.box.every((v) => isFiniteNumber(v))) {
    throw new Error(`${field}.box must be a 4-number tuple.`)
  }
  if (typeof raw.crop_data_url !== 'string' || !raw.crop_data_url.startsWith('data:image/')) {
    throw new Error(`${field}.crop_data_url must be a valid image data URL.`)
  }
  return {
    frame_index: raw.frame_index,
    timestamp_sec: raw.timestamp_sec,
    confidence: raw.confidence,
    box: [raw.box[0] as number, raw.box[1] as number, raw.box[2] as number, raw.box[3] as number],
    crop_data_url: raw.crop_data_url,
  }
}

export function parseArtifactSampleReport(payload: unknown): ArtifactSampleReport {
  if (!isRecord(payload)) throw new Error('Expected JSON object from /api/v1/preview/sample-artifacts.')
  if (typeof payload.source_path !== 'string') throw new Error('sample_report.source_path must be a string.')
  if (!isFiniteNumber(payload.duration_sec) || payload.duration_sec < 0) {
    throw new Error('sample_report.duration_sec must be a non-negative finite number.')
  }
  if (!isFiniteNumber(payload.fps) || payload.fps <= 0) {
    throw new Error('sample_report.fps must be a positive finite number.')
  }
  if (!isPositiveInteger(payload.width) || !isPositiveInteger(payload.height)) {
    throw new Error('sample_report width and height must be positive integers.')
  }
  if (!isNonNegativeInteger(payload.sampled_frame_count)) {
    throw new Error('sample_report.sampled_frame_count must be a non-negative integer.')
  }
  if (!Array.isArray(payload.sampled_indices) || !payload.sampled_indices.every((idx) => isNonNegativeInteger(idx))) {
    throw new Error('sample_report.sampled_indices must be an array of non-negative integers.')
  }
  if (!Array.isArray(payload.detected_types)) {
    throw new Error('sample_report.detected_types must be an array.')
  }
  if (!Array.isArray(payload.all_catalog_types)) {
    throw new Error('sample_report.all_catalog_types must be an array.')
  }
  if (typeof payload.summary_message !== 'string') {
    throw new Error('sample_report.summary_message must be a string.')
  }

  const detected_types: ArtifactDetectedType[] = payload.detected_types.map((entry, idx) => {
    const field = `sample_report.detected_types[${idx}]`
    const catalog = parseArtifactCatalogType(entry, field)
    const raw = entry as Record<string, unknown>
    if (!isNonNegativeInteger(raw.count)) throw new Error(`${field}.count must be a non-negative integer.`)
    if (!isFiniteNumber(raw.max_confidence) || raw.max_confidence < 0 || raw.max_confidence > 1) {
      throw new Error(`${field}.max_confidence must be between 0 and 1.`)
    }
    if (!isFiniteNumber(raw.avg_confidence) || raw.avg_confidence < 0 || raw.avg_confidence > 1) {
      throw new Error(`${field}.avg_confidence must be between 0 and 1.`)
    }
    if (!Array.isArray(raw.sample_frames)) throw new Error(`${field}.sample_frames must be an array.`)
    const sample_frames = raw.sample_frames.map((frame, fIdx) =>
      parseArtifactSampleFrame(frame, `${field}.sample_frames[${fIdx}]`),
    )
    return {
      ...catalog,
      count: raw.count,
      max_confidence: raw.max_confidence,
      avg_confidence: raw.avg_confidence,
      sample_frames,
    }
  })

  const all_catalog_types: ArtifactCatalogType[] = payload.all_catalog_types.map((entry, idx) =>
    parseArtifactCatalogType(entry, `sample_report.all_catalog_types[${idx}]`),
  )

  return {
    source_path: payload.source_path,
    duration_sec: payload.duration_sec,
    fps: payload.fps,
    width: payload.width,
    height: payload.height,
    sampled_frame_count: payload.sampled_frame_count,
    sampled_indices: [...(payload.sampled_indices as number[])],
    detected_types,
    all_catalog_types,
    summary_message: payload.summary_message,
  }
}

export async function sampleVideoArtifacts(
  connection: SampleArtifactsConnection,
  sourcePath: string,
  options: SampleVideoArtifactsOptions = {},
): Promise<ArtifactSampleReport> {
  if (!isNonEmptyString(sourcePath)) {
    throw new Error('sourcePath must be a non-empty local file path.')
  }
  const { baseUrl, token } = resolveArtifactSampleTarget(connection)
  const fetchImpl = options.fetchImpl ?? globalThis.fetch
  if (typeof fetchImpl !== 'function') {
    throw new Error('Fetch API is unavailable in this environment.')
  }

  const body: Record<string, unknown> = { path: sourcePath }
  if (options.numSamples !== undefined) {
    if (!isPositiveInteger(options.numSamples)) {
      throw new Error('numSamples must be a positive integer.')
    }
    body.num_samples = options.numSamples
  }
  if (options.seed !== undefined) {
    if (!Number.isSafeInteger(options.seed)) {
      throw new Error('seed must be a safe integer.')
    }
    body.seed = options.seed
  }

  const controller = new AbortController()
  const onExternalAbort = () => controller.abort(options.signal?.reason)
  if (options.signal) {
    if (options.signal.aborted) {
      throw new DOMException('Artifact sampling was cancelled.', 'AbortError')
    }
    options.signal.addEventListener('abort', onExternalAbort, { once: true })
  }
  const timeoutMs = options.timeoutMs ?? 60_000
  const timer = timeoutMs > 0
    ? setTimeout(() => controller.abort(new Error('Artifact sampling timed out.')), timeoutMs)
    : null

  try {
    const response = await fetchImpl(`${baseUrl}/api/v1/preview/sample-artifacts`, {
      method: 'POST',
      headers: {
        Accept: 'application/json',
        'Content-Type': 'application/json',
        Authorization: `Bearer ${token}`,
      },
      body: JSON.stringify(body),
      signal: controller.signal,
    })
    const payload = await response.json().catch(() => null) as unknown
    if (!response.ok) {
      const apiError = redactError(parseApiError(payload, response.status), token)
      throw new Error(apiError.message)
    }
    return parseArtifactSampleReport(payload)
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw err
    }
    const rawMessage = err instanceof Error ? err.message : 'Artifact sampling request failed.'
    throw new Error(redactText(rawMessage, token))
  } finally {
    if (timer !== null) clearTimeout(timer)
    if (options.signal) options.signal.removeEventListener('abort', onExternalAbort)
  }
}

export interface IdentifiedArtifactPointResult {
  matched: boolean
  artifact_type: string | null
  label: string | null
  description: string | null
  target_span_kind: string | null
  confidence: number | null
  box: [number, number, number, number] | null
  frame_width: number
  frame_height: number
  frame_index: number
  crop_data_url: string | null
  message: string
}

export interface IdentifyArtifactAtPointParams {
  path: string
  frameIndex: number
  xNorm: number
  yNorm: number
  signal?: AbortSignal
  fetchImpl?: typeof fetch
  timeoutMs?: number
}

export function parseIdentifiedArtifactPointResult(payload: unknown): IdentifiedArtifactPointResult {
  if (!isRecord(payload)) {
    throw new Error('Expected JSON object from /api/v1/preview/identify-artifact.')
  }
  if (typeof payload.matched !== 'boolean') {
    throw new Error('identify_artifact.matched must be a boolean.')
  }
  const artifact_type = requireNullableString(payload.artifact_type ?? null, 'identify_artifact.artifact_type')
  const label = requireNullableString(payload.label ?? null, 'identify_artifact.label')
  const description = requireNullableString(payload.description ?? null, 'identify_artifact.description')
  const target_span_kind = requireNullableString(payload.target_span_kind ?? null, 'identify_artifact.target_span_kind')

  let confidence: number | null = null
  if (payload.confidence !== null && payload.confidence !== undefined) {
    if (!isFiniteNumber(payload.confidence) || payload.confidence < 0 || payload.confidence > 1) {
      throw new Error('identify_artifact.confidence must be between 0 and 1 or null.')
    }
    confidence = payload.confidence
  }

  let box: [number, number, number, number] | null = null
  if (payload.box !== null && payload.box !== undefined) {
    if (!Array.isArray(payload.box) || payload.box.length !== 4 || !payload.box.every((v) => isFiniteNumber(v))) {
      throw new Error('identify_artifact.box must be a 4-number tuple or null.')
    }
    box = [
      payload.box[0] as number,
      payload.box[1] as number,
      payload.box[2] as number,
      payload.box[3] as number,
    ]
  }

  if (!isNonNegativeInteger(payload.frame_width) || !isNonNegativeInteger(payload.frame_height)) {
    throw new Error('identify_artifact frame_width and frame_height must be non-negative integers.')
  }
  if (!isNonNegativeInteger(payload.frame_index)) {
    throw new Error('identify_artifact.frame_index must be a non-negative integer.')
  }

  let crop_data_url: string | null = null
  if (payload.crop_data_url !== null && payload.crop_data_url !== undefined) {
    if (typeof payload.crop_data_url !== 'string' || !payload.crop_data_url.startsWith('data:image/')) {
      throw new Error('identify_artifact.crop_data_url must be a valid image data URL or null.')
    }
    crop_data_url = payload.crop_data_url
  }

  if (typeof payload.message !== 'string') {
    throw new Error('identify_artifact.message must be a string.')
  }

  return {
    matched: payload.matched,
    artifact_type,
    label,
    description,
    target_span_kind,
    confidence,
    box,
    frame_width: payload.frame_width,
    frame_height: payload.frame_height,
    frame_index: payload.frame_index,
    crop_data_url,
    message: payload.message,
  }
}

export async function identifyArtifactAtPoint(
  connection: SampleArtifactsConnection,
  params: IdentifyArtifactAtPointParams,
): Promise<IdentifiedArtifactPointResult> {
  if (!isNonEmptyString(params.path)) {
    throw new Error('path must be a non-empty local file path.')
  }
  if (!isNonNegativeInteger(params.frameIndex)) {
    throw new Error('frameIndex must be a non-negative integer.')
  }
  if (!isFiniteNumber(params.xNorm) || params.xNorm < 0 || params.xNorm > 1) {
    throw new Error('xNorm must be a finite number between 0 and 1.')
  }
  if (!isFiniteNumber(params.yNorm) || params.yNorm < 0 || params.yNorm > 1) {
    throw new Error('yNorm must be a finite number between 0 and 1.')
  }

  const { baseUrl, token } = resolveArtifactSampleTarget(connection)
  const fetchImpl = params.fetchImpl ?? globalThis.fetch
  if (typeof fetchImpl !== 'function') {
    throw new Error('Fetch API is unavailable in this environment.')
  }

  const controller = new AbortController()
  const onExternalAbort = () => controller.abort(params.signal?.reason)
  if (params.signal) {
    if (params.signal.aborted) {
      throw new DOMException('Artifact identification was cancelled.', 'AbortError')
    }
    params.signal.addEventListener('abort', onExternalAbort, { once: true })
  }
  const timeoutMs = params.timeoutMs ?? 30_000
  const timer = timeoutMs > 0
    ? setTimeout(() => controller.abort(new Error('Artifact identification timed out.')), timeoutMs)
    : null

  try {
    const response = await fetchImpl(`${baseUrl}/api/v1/preview/identify-artifact`, {
      method: 'POST',
      headers: {
        Accept: 'application/json',
        'Content-Type': 'application/json',
        Authorization: `Bearer ${token}`,
      },
      body: JSON.stringify({
        path: params.path,
        frame_index: params.frameIndex,
        x_norm: params.xNorm,
        y_norm: params.yNorm,
      }),
      signal: controller.signal,
    })
    const payload = await response.json().catch(() => null) as unknown
    if (!response.ok) {
      const apiError = redactError(parseApiError(payload, response.status), token)
      throw new Error(apiError.message)
    }
    return parseIdentifiedArtifactPointResult(payload)
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw err
    }
    const rawMessage = err instanceof Error ? err.message : 'Artifact identification request failed.'
    throw new Error(redactText(rawMessage, token))
  } finally {
    if (timer !== null) clearTimeout(timer)
    if (params.signal) params.signal.removeEventListener('abort', onExternalAbort)
  }
}

/** Body of POST /api/v2/restore/image; still images are not accepted by the batch/job routes. */
export interface StillImageRestoreRequestV2 {
  input_path: string
  output_path: string
  performance_mode: PerformanceMode
  restore_general_enabled: boolean
  face_enhancement_enabled: boolean
  face_backend: FaceEnhancementBackend | 'off'
  face_identity_lock_enabled: boolean
  allow_non_commercial_identity_models: boolean
  output_format: 'lossless' | 'match_input'
  // Optional fields mirror Core's StillImageRestoreRequest. Core rejects unknown keys, so send only what is set.
  restoration_model_id?: string | null
  blur_rescue_enabled?: boolean
  blur_backend?: 'auto' | 'restormer_defocus' | 'restormer_motion' | 'off'
  upscale_enabled?: boolean
  upscale_model_id?: string | null
  scale_factor?: number
  roi_box?: [number, number, number, number] | null
  lora_modules?: Array<Record<string, unknown>>
  reference_face_path?: string | null
  face_fidelity?: number
}

export async function restoreStillImageV2(
  config: Pick<UpscaleApiV2Config, 'baseUrl' | 'token' | 'fetchImpl'>,
  body: StillImageRestoreRequestV2,
): Promise<ApiResult<Record<string, unknown>>> {
  const baseUrl = normalizeLoopbackBaseUrl(config.baseUrl)
  const token = config.token
  if (baseUrl === null || !token) return { ok: false, status: null, error: unavailableError() }
  for (const [field, value] of [['input_path', body.input_path], ['output_path', body.output_path]] as const) {
    if (!isValidLocalAbsolutePath(value)) {
      return localValidationFailure([validationError(field, `${field} must be an absolute local path.`)])
    }
  }
  if (body.roi_box != null && !isNormalizedRoiBox(body.roi_box)) {
    return localValidationFailure([validationError('roi_box', 'roi_box must be [x, y, width, height] with finite values in 0..1 that stay inside the frame.')])
  }
  try {
    const response = await (config.fetchImpl ?? fetch)(`${baseUrl}/api/v2/restore/image`, {
      method: 'POST',
      headers: {
        Accept: 'application/json',
        'Content-Type': 'application/json; charset=utf-8',
        Authorization: `Bearer ${token}`,
      },
      body: JSON.stringify(body),
    })
    const payload = await response.json().catch(() => undefined) as unknown
    if (!response.ok) {
      return { ok: false, status: response.status, error: redactError(parseApiError(payload, response.status), token) }
    }
    if (!isRecord(payload)) {
      return { ok: false, status: response.status, error: { code: 'invalid_response', message: 'Image restore returned no JSON object.' } }
    }
    return { ok: true, status: response.status, data: payload }
  } catch (error) {
    const message = error instanceof Error ? error.message : 'Image restore request failed.'
    return { ok: false, status: null, error: redactError({ code: 'request_failed', message, retryable: true }, token) }
  }
}
