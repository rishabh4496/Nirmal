export type GpuAccelerationRung =
  | 'RUNG_1_TENSORRT_RTX'
  | 'RUNG_2_TORCH_COMPILE_OR_ORT_CUDA'
  | 'RUNG_3_PYTORCH_CUDA_FP16'
  | 'RUNG_4_DIAGNOSTIC_CPU'

export type VramTier =
  | 'TIER_6GB_RTX3060'
  | 'TIER_8GB'
  | 'TIER_12GB_RTX4070'
  | 'TIER_12GB'
  | 'TIER_16GB'
  | 'TIER_24GB_PLUS'

export type CoverageMode = 'auto_spans' | 'manual_brush' | 'full_frame'
export type SpliceMode = 'auto' | 'smart_gop' | 'full_reencode'
export type VerificationMode = 'telemetry_only' | 'strict_auto_revert'
export type InstantFrameTier = 1 | 2

export interface GpuPreflightStatus {
  active_rung: GpuAccelerationRung
  preferred_rung: GpuAccelerationRung
  cuda_available: boolean
  diagnostic_cpu_fallback_allowed: boolean
  diagnostic_cpu_active: boolean
  device_name: string | null
  driver_version: string | null
  vram_total_mb: number | null
  vram_free_mb: number | null
  vram_tier: VramTier | null
  wddm_mode: string | null
  trt_rtx_available: boolean
  ort_cuda_available: boolean
  pynv_codec_available: boolean
  degraded_reason: string | null
}

export interface ManualBrushStroke {
  stroke_id: string
  frame_index: number
  start_frame?: number | null
  end_frame?: number | null
  propagate_mode?: 'none' | 'bbox_track' | 'optical_flow'
  points: Array<[number, number]>
  radius_px: number
  erase: boolean
}

export interface FaceIdentityPayload {
  face_enhancement_enabled: boolean
  face_backend: 'auto' | 'codeformer' | 'gfpgan'
  face_identity_lock_enabled: boolean
  allow_non_commercial_identity_models?: boolean
  reference_face_path?: string | null
  reference_frame_index?: number | null
  fidelity: number
}

export interface LoraModulePayload {
  module_id?: string | null
  path: string
  strength: number
  enabled: boolean
}

export interface VerificationPolicy {
  mode: VerificationMode
  strict_auto_revert: boolean
  residual_block_threshold?: number
  minimum_sharpness_gain?: number
}

export interface InstantFrameWsRequest {
  type: 'preview.request'
  request_seq: number
  path: string
  media_kind: 'video' | 'image'
  frame_index?: number | null
  timestamp_seconds?: number | null
  render_mode: string
  coverage_mode: CoverageMode
  tiers?: InstantFrameTier[]
  temporal_window_frames?: number
  roi_box?: [number, number, number, number] | null
  manual_strokes?: ManualBrushStroke[]
  restoration_model_id?: string
  restoration_strength?: number
  blur_backend?: string
  face_identity?: FaceIdentityPayload | null
  lora_modules?: LoraModulePayload[]
  upscale_model_id?: string | null
  scale_factor?: number | null
  non_commercial_accepted?: boolean
  sensitivity?: 'low' | 'normal' | 'balanced' | 'high' | 'aggressive' | null
  restore_general_enabled?: boolean | null
  performance_mode?: string | null
  convert_settings?: Record<string, unknown> | null
  subtitle_preview?: Record<string, unknown> | null
}

export interface InstantFrameWsResponseHeader {
  type: 'preview.frame' | 'preview.cancelled' | 'preview.error'
  request_seq: number
  tier: InstantFrameTier | null
  frame_index: number
  width: number
  height: number
  mime_type: 'image/webp' | 'image/png' | 'application/octet-stream'
  elapsed_ms: number
  gpu_rung: GpuAccelerationRung | null
  temporal_window_used: number
  cancelled: boolean
  asset_url?: string | null
  error?: { code: string; message: string; retryable: boolean; details: Record<string, unknown> } | null
}

/** Frozen normalized telemetry contract; not a claim that a worker emits it. */
export interface TelemetryFrame {
  fps_current: number | null
  fps_avg: number | null
  vram_used_mb: number | null
  vram_total_mb: number | null
  stage_name: string | null
  stage_pct: number | null
  overall_pct: number | null
  eta_sec: number | null
  skipped_frames: number
  reconstructed_frames: number
  bottleneck_stage: string | null
  worker_pid: number | null
  gpu_rung?: GpuAccelerationRung | null
  vram_tier?: VramTier | null
}

export interface ErrorEnvelope {
  /** Worker-level error shape; the HTTP/WebSocket API error has its own contract. */
  code: string
  stage: string | null
  recoverable: boolean
  message: string
  remediation: string | null
  trace_id: string
}

export type CanonicalJobState =
  | 'IDLE'
  | 'QUEUED'
  | 'PROBING'
  | 'DETECTING'
  | 'RECONSTRUCTING'
  | 'UPSCALING'
  | 'MUXING'
  | 'PAUSED'
  | 'STOPPING'
  | 'CANCELLING'
  | 'CANCELLED'
  | 'DONE'
  | 'FAILED'

export type V1PersistedJobState =
  | 'queued' | 'probing' | 'scanning' | 'restoring' | 'verifying' | 'assembling'
  | 'paused' | 'cancelling' | 'completed' | 'failed' | 'cancelled'

export type V2PersistedJobState =
  | 'queued' | 'probing' | 'scanning' | 'restoring' | 'verifying' | 'upscaling'
  | 'output_verifying' | 'assembling' | 'paused' | 'stopping' | 'stopped'
  | 'cancelling' | 'completed' | 'failed' | 'cancelled'

export type V2RunControlState = 'none' | 'stopping' | 'stopped'
export type V2PartState = 'queued' | 'processing' | 'finalizing' | 'ready' | 'partial_ready' | 'failed'

export interface CanonicalJobProjection {
  job_state: CanonicalJobState
  persisted_state: V1PersistedJobState | V2PersistedJobState
  run_control_state: V2RunControlState
}

/** Existing API v1 wire envelope. A fresh job.snapshot may have seq 0; persisted events start at 1. */
export type V1EventType =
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

export interface V1EventEnvelope<TData = Record<string, unknown>> {
  protocol_version: 1
  job_id: string
  seq: number
  at: string
  type: V1EventType
  data: TData
}

export interface V1AuthFrame {
  type: 'auth'
  protocol_version: 1
  token: string
}

export interface V1SubscribeFrame {
  type: 'subscribe'
  job_ids: string[]
  after_seq: number
}

export interface V1AuthOkFrame {
  type: 'auth.ok'
  session_id: string
}

export interface V1ErrorFrame {
  protocol_version: 1
  type: 'error'
  error: { code: string; message: string; retryable: boolean; details: Record<string, unknown> }
}

export interface V2ErrorFrame {
  protocol_version: 2
  type: 'error'
  error: { code: string; message: string; retryable: boolean; details: Record<string, unknown> }
}

export interface V2AuthFrame {
  type: 'auth'
  protocol_version: 2
  token: string
}

export interface V2AuthOkFrame {
  type: 'auth.ok'
  session_id: string
}

export type V2SubscribeFrame =
  | {
      type: 'subscribe'
      after_seq: number
      batch_ids: string[]
      job_ids?: never
    }
  | {
      type: 'subscribe'
      after_seq: number
      job_ids: string[]
      batch_ids?: never
    }

/** Existing persisted API v2 envelope; `seq` is an alias of `batch_seq`. */
export interface V2PersistedEventEnvelope<TData = Record<string, unknown>> {
  protocol_version: 2
  batch_id: string
  job_id: string | null
  seq: number
  batch_seq: number
  job_seq: number | null
  at: string
  type:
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
    | 'job.state'
    | 'job.snapshot'
  data: TData
}
