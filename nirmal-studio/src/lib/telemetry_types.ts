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
  code: string
  stage: string | null
  recoverable: boolean
  message: string
  remediation: string | null
  trace_id: string
}

/** Existing API v1 events use this wire envelope and remain unchanged. */
export interface V1EventEnvelope<TData = Record<string, unknown>> {
  protocol_version: 1
  job_id: string
  seq: number
  at: string
  type: string
  data: TData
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
