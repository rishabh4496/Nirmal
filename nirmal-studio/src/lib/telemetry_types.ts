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
