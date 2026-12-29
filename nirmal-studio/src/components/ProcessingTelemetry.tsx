import { motion, useReducedMotion } from 'framer-motion'

export type ProcessingStage = 'scan' | 'restore' | 'verify' | 'assemble'
export type ProcessingStatus =
  | 'queued'
  | 'running'
  | 'paused'
  | 'stage-complete'
  | 'completed'
  | 'failed'
  | 'cancelled'
export type ProgressUnit = 'frames' | 'samples' | 'windows' | 'clips'
export type ProgressScope = 'phase' | 'stage' | 'job'
export type ThroughputUnit = 'frames/s' | 'samples/s' | 'detector fps' | 'clips/s'

export const STAGE_1_COMPLETE_LABEL = 'Stage 1 complete · later stages unavailable'

/** Normalized view model for processing events. Unknown measurements stay null. */
export interface ProcessingTelemetry {
  jobId: string
  status: ProcessingStatus
  stage: ProcessingStage
  phase: string
  progressScope?: ProgressScope
  processed: number | null
  total: number | null
  progressPercent: number | null
  unit: ProgressUnit
  throughput: { value: number; unit: ThroughputUnit } | null
  elapsedSeconds: number | null
  etaSeconds: number | null
  cleanFrames: number | null
  positiveFrames: number | null
  replacedFrames?: number | null
  lastProcessedFrame: number | null
}

export interface ProcessingTelemetryPanelProps {
  telemetry: ProcessingTelemetry | null
}

/** Event envelope shared by the RFC v1 WebSocket progress events. */
interface ProgressEventEnvelope<TType extends string, TData> {
  protocol_version: 1
  job_id: string
  seq: number
  at: string
  type: TType
  data: TData
}

export type ProcessingProgressEvent =
  | ProgressEventEnvelope<'scan.progress', {
      phase: 'coarse' | 'fine' | 'complete'
      progress_scope?: 'phase' | 'stage'
      processed_samples: number | null
      total_samples: number | null
      progress_percent: number | null
      elapsed_seconds: number
      samples_per_second: number | null
      phase_eta_seconds: number | null
      last_processed_frame: number | null
      decoded_frame?: number | null
      total_frames?: number | null
      detector_fps?: number | null
      positive_count?: number | null
      skipped_frame_count?: number | null
    }>
  | ProgressEventEnvelope<'restore.progress', {
      phase:
        | 'window_completed'
        | 'frame_composited'
        | 'span_completed'
        | 'span_skipped'
        | 'span_failed'
        | 'span_cancelled'
      span_id: string
      window_index: number
      window_count: number
      last_completed_frame: number | null
      status?: string | null
    }>
  | ProgressEventEnvelope<'assembly.progress', {
      total_video_frames: number
      replaced_frame_count: number
    }>

function usableNumber(value: number | null | undefined): number | null {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : null
}

export function createStageCompleteTelemetry(
  jobId: string,
  previous?: ProcessingTelemetry | null,
): ProcessingTelemetry {
  const fromScan = previous?.stage === 'scan'
  return {
    jobId: previous?.jobId ?? jobId,
    status: 'stage-complete',
    stage: 'scan',
    phase: STAGE_1_COMPLETE_LABEL,
    progressScope: 'stage',
    processed: null,
    total: null,
    progressPercent: null,
    unit: 'frames',
    throughput: null,
    elapsedSeconds: fromScan ? usableNumber(previous?.elapsedSeconds) : null,
    etaSeconds: null,
    cleanFrames: fromScan ? usableNumber(previous?.cleanFrames) : null,
    positiveFrames: fromScan ? usableNumber(previous?.positiveFrames) : null,
    replacedFrames: null,
    lastProcessedFrame: fromScan ? usableNumber(previous?.lastProcessedFrame) : null,
  }
}

function formatRestorePhase(phase: string, status?: string | null): string {
  const labels: Record<string, string> = {
    window_completed: 'Window restored',
    frame_composited: 'Frame composited',
    span_completed: 'Span restored',
    span_skipped: 'Span skipped',
    span_failed: 'Span restore failed',
    span_cancelled: 'Span restore cancelled',
  }
  const base = labels[phase] ?? 'Restoring span'
  return status ? `${base} (${status.replaceAll('_', ' ')})` : base
}

/** Convert a typed backend event to the display contract without filling in missing metrics. */
export function telemetryFromProgressEvent(event: ProcessingProgressEvent): ProcessingTelemetry {
  if (event.type === 'scan.progress') {
    const isComplete = event.data.phase === 'complete'
    const rawProcessed = usableNumber(event.data.processed_samples)
    const rawTotal = usableNumber(event.data.total_samples)
    const isEmptyPhase = !isComplete && (rawTotal === null || rawTotal === 0)
    const rawPercent = usableNumber(event.data.progress_percent)
    const rawEta = usableNumber(event.data.phase_eta_seconds)
    const sampleRate = isEmptyPhase || isComplete
      ? null
      : usableNumber(event.data.samples_per_second)
    const detectorRate = isEmptyPhase || isComplete
      ? null
      : usableNumber(event.data.detector_fps)
    const phaseLabel = isComplete
      ? STAGE_1_COMPLETE_LABEL
      : event.data.phase === 'fine' && isEmptyPhase
        ? 'Fine scan skipped'
        : `${event.data.phase === 'coarse' ? 'Coarse' : 'Fine'} scan`
    return {
      jobId: event.job_id,
      status: isComplete ? 'stage-complete' : 'running',
      stage: 'scan',
      phase: phaseLabel,
      progressScope: event.data.progress_scope ?? (isComplete ? 'stage' : 'phase'),
      processed: isEmptyPhase ? null : rawProcessed,
      total: isEmptyPhase || rawTotal === 0 ? null : rawTotal,
      progressPercent: isEmptyPhase || rawTotal === 0 ? null : rawPercent === null ? null : Math.min(100, rawPercent),
      unit: isComplete ? 'frames' : 'samples',
      throughput: sampleRate !== null
        ? { value: sampleRate, unit: 'samples/s' }
        : detectorRate === null
          ? null
          : { value: detectorRate, unit: 'detector fps' },
      elapsedSeconds: usableNumber(event.data.elapsed_seconds),
      etaSeconds: isEmptyPhase || isComplete || rawEta === 0 ? null : rawEta,
      cleanFrames: usableNumber(event.data.skipped_frame_count),
      positiveFrames: usableNumber(event.data.positive_count),
      replacedFrames: null,
      lastProcessedFrame: usableNumber(event.data.last_processed_frame) ?? usableNumber(event.data.decoded_frame),
    }
  }

  if (event.type === 'restore.progress') {
    const windowCount = usableNumber(event.data.window_count)
    const windowIndex = usableNumber(event.data.window_index)
    const hasWindows = windowCount !== null && windowCount > 0 && windowIndex !== null
    const completedWindows = hasWindows
      ? event.data.phase === 'window_completed' || event.data.phase === 'span_completed'
        ? Math.min(windowCount, windowIndex + 1)
        : Math.min(windowCount, windowIndex)
      : null
    const status: ProcessingStatus =
      event.data.phase === 'span_cancelled' || event.data.status === 'cancelled'
        ? 'cancelled'
        : event.data.phase === 'span_failed'
            || event.data.status === 'failed'
            || event.data.status === 'unavailable'
            || event.data.status === 'missing_roi'
          ? 'failed'
          : 'running'
    return {
      jobId: event.job_id,
      status,
      stage: 'restore',
      phase: formatRestorePhase(event.data.phase, event.data.status),
      progressScope: 'phase',
      processed: completedWindows,
      total: hasWindows ? windowCount : null,
      progressPercent: null,
      unit: 'windows',
      throughput: null,
      elapsedSeconds: null,
      etaSeconds: null,
      cleanFrames: null,
      positiveFrames: null,
      replacedFrames: null,
      lastProcessedFrame: usableNumber(event.data.last_completed_frame),
    }
  }

  return {
    jobId: event.job_id,
    status: 'running',
    stage: 'assemble',
    phase: 'Output assembly',
    progressScope: 'stage',
    processed: usableNumber(event.data.total_video_frames),
    total: null,
    progressPercent: null,
    unit: 'frames',
    throughput: null,
    elapsedSeconds: null,
    etaSeconds: null,
    cleanFrames: null,
    positiveFrames: null,
    replacedFrames: usableNumber(event.data.replaced_frame_count),
    lastProcessedFrame: null,
  }
}

const stageOrder: ProcessingStage[] = ['scan', 'restore', 'verify', 'assemble']
const stageInfo: Record<ProcessingStage, { title: string; icon: string }> = {
  scan: { title: 'Scout', icon: '🔎' },
  restore: { title: 'Restore', icon: '✨' },
  verify: { title: 'Verify', icon: '🧪' },
  assemble: { title: 'Assemble', icon: '🎞️' },
}

function formatCount(value: number | null): string {
  return value === null ? '—' : new Intl.NumberFormat(undefined, { maximumFractionDigits: 0 }).format(value)
}

function formatDuration(value: number | null, options: { subSecondLabel?: string } = {}): string {
  if (value === null) return '—'
  if (value > 0 && value < 1 && options.subSecondLabel) return options.subSecondLabel
  const seconds = Math.floor(value)
  const hours = Math.floor(seconds / 3600)
  const minutes = Math.floor((seconds % 3600) / 60)
  const remainder = seconds % 60
  if (hours > 0) return `${hours}h ${minutes}m`
  if (minutes > 0) return `${minutes}m ${remainder}s`
  return `${remainder}s`
}

function formatRate(value: ProcessingTelemetry['throughput']): string {
  if (value === null) return '—'
  const amount = new Intl.NumberFormat(undefined, { maximumFractionDigits: 1 }).format(value.value)
  return `${amount} ${value.unit}`
}

function Metric({ label, value, detail }: { label: string; value: string; detail?: string }) {
  return (
    <div className="processing-metric">
      <span className="processing-metric-label" title={label}>{label}</span>
      <strong className="processing-metric-value" title={value}>{value}</strong>
      {detail ? <span className="processing-metric-detail" title={detail}>{detail}</span> : null}
    </div>
  )
}

export function ProcessingTelemetryPanel({ telemetry }: ProcessingTelemetryPanelProps) {
  const prefersReducedMotion = useReducedMotion()
  const active = telemetry?.status === 'running'
  const isStageComplete = telemetry?.status === 'stage-complete'
  const displayThroughput = isStageComplete ? null : telemetry?.throughput ?? null
  const rawEta = isStageComplete ? null : telemetry?.etaSeconds ?? null
  const displayEta = telemetry?.stage === 'scan' && rawEta === 0 ? null : rawEta
  const stage = telemetry ? stageInfo[telemetry.stage] : null
  const processed = telemetry ? usableNumber(telemetry.processed) : null
  const total = telemetry ? usableNumber(telemetry.total) : null
  const hasZeroTotal = total === 0
  const isSkippedPhase = hasZeroTotal || Boolean(telemetry?.phase.toLowerCase().includes('skipped'))
  const progress = hasZeroTotal
    ? null
    : processed !== null && total !== null && total > 0
      ? Math.max(0, Math.min(1, processed / total))
      : telemetry?.progressPercent === null || telemetry?.progressPercent === undefined
        ? null
        : Math.max(0, Math.min(1, telemetry.progressPercent / 100))
  const progressScope = telemetry?.progressScope ?? 'job'
  const statusLabel = isStageComplete
    ? STAGE_1_COMPLETE_LABEL
    : telemetry?.status ?? 'waiting for events'
  const percentText = progress === null ? null : `${Math.round(progress * 100)}%`
  const progressLabel = progress === null
    ? !telemetry
      ? 'Waiting for first event'
      : isStageComplete
        ? 'Stage 1 complete'
        : isSkippedPhase
          ? 'Skipped (no work)'
          : 'Progress unavailable'
    : progressScope === 'phase'
      ? `Phase ${percentText}`
      : progressScope === 'stage'
        ? `Stage ${percentText}`
        : percentText ?? 'Progress unavailable'
  const progressAriaLabel = !telemetry
    ? undefined
    : progressScope === 'phase'
      ? `${telemetry.phase} progress`
      : progressScope === 'stage'
        ? `${stage?.title ?? telemetry.stage} stage progress`
        : 'Current job progress'
  const hasNumericCountProgress = progress !== null && processed !== null && total !== null && total > 0
  const ariaValueMax = !telemetry
    ? undefined
    : hasNumericCountProgress
      ? total
      : progress !== null
        ? 100
        : undefined
  const ariaValueNow = !telemetry
    ? undefined
    : hasNumericCountProgress
      ? Math.min(processed, total)
      : progress !== null
        ? Math.round(progress * 100)
        : undefined
  const ariaValueText = !telemetry
    ? undefined
    : progress === null
      ? progressLabel
      : hasNumericCountProgress
        ? `${formatCount(processed)} of ${formatCount(total)} ${telemetry.unit} (${percentText})`
        : percentText ?? progressLabel
  const stagesBeforeCurrent = telemetry ? stageOrder.indexOf(telemetry.stage) : -1

  return (
    <motion.section
      className="processing-panel"
      aria-labelledby="processing-title"
      data-processing-state={telemetry?.status ?? 'idle'}
      initial={prefersReducedMotion ? false : { opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.35, ease: 'easeOut' }}
    >
      <div className="processing-panel-head">
        <div>
          <p className="eyebrow">Live job telemetry</p>
          <h2 id="processing-title">Processing overview</h2>
        </div>
        <span className={`processing-state processing-state-${telemetry?.status ?? 'idle'}`} role="status">
          <span className="processing-state-indicator" aria-hidden="true" />
          {statusLabel}
        </span>
      </div>

      <div className="processing-context">
        <div className="processing-current-stage">
          <motion.span
            className="processing-current-icon"
            aria-hidden="true"
            animate={active && !prefersReducedMotion ? { y: [0, -4, 0], rotate: [0, 5, 0] } : { y: 0, rotate: 0 }}
            transition={{ duration: 2.2, repeat: active && !prefersReducedMotion ? Infinity : 0, ease: 'easeInOut' }}
          >
            {stage?.icon ?? '🛰️'}
          </motion.span>
          <div>
            <span className="processing-context-label">{stage ? stage.title : 'No active stage'}</span>
            <span className="processing-phase" title={telemetry?.phase ?? 'Waiting for a processing event from nirmal-core'}>
              {telemetry?.phase ?? 'Waiting for a processing event from nirmal-core'}
            </span>
          </div>
        </div>
        <span className="processing-progress-label">{progressLabel}</span>
      </div>

      <div
        className="processing-track"
        role={telemetry ? 'progressbar' : undefined}
        aria-hidden={telemetry ? undefined : true}
        aria-label={progressAriaLabel}
        aria-valuemin={telemetry && progress !== null ? 0 : undefined}
        aria-valuemax={ariaValueMax}
        aria-valuenow={ariaValueNow}
        aria-valuetext={ariaValueText}
      >
        <motion.span
          className="processing-track-fill"
          initial={false}
          animate={{ scaleX: progress ?? 0 }}
          transition={{ duration: prefersReducedMotion ? 0 : 0.5, ease: 'easeOut' }}
          style={{ transformOrigin: 'left center' }}
        />
        {progress === null && active && !prefersReducedMotion ? (
          <span className="processing-track-sweep" aria-hidden="true" />
        ) : null}
      </div>

      <div className="processing-stage-rail" role="list" aria-label="Processing pipeline">
        {stageOrder.map((stageId, index) => {
          const info = stageInfo[stageId]
          const isCurrent = !isStageComplete && telemetry?.stage === stageId
          const isPast = (isStageComplete && stageId === 'scan') || stagesBeforeCurrent > index
          const isUnavailable = isStageComplete && stageId !== 'scan'
          return (
            <div
              className={`processing-stage${isCurrent ? ' processing-stage-current' : ''}${isPast ? ' processing-stage-past' : ''}${isUnavailable ? ' processing-stage-unavailable' : ''}`}
              key={stageId}
              role="listitem"
              aria-current={isCurrent ? 'step' : undefined}
            >
              <span className="processing-stage-icon" aria-hidden="true">{info.icon}</span>
              <span>{info.title}</span>
              <span className="visually-hidden">{isCurrent ? 'Current stage' : isPast ? 'Complete' : isUnavailable ? 'Unavailable' : 'Waiting'}</span>
            </div>
          )
        })}
      </div>

      <div className="processing-metrics">
        <Metric
          label="Processed / total"
          value={telemetry && (processed !== null || total !== null) ? `${formatCount(processed)} / ${formatCount(total)}` : '—'}
          detail={telemetry
            ? isSkippedPhase
              ? 'No work in phase'
              : `${telemetry.unit}${telemetry.lastProcessedFrame === null ? '' : ` · last frame ${formatCount(telemetry.lastProcessedFrame)}`}`
            : 'Waiting for data'}
        />
        <Metric
          label="Throughput"
          value={formatRate(displayThroughput)}
          detail={displayThroughput
            ? 'Measured rate'
            : isStageComplete || telemetry?.phase === 'Scan complete' || isSkippedPhase
              ? 'No active measurement'
              : telemetry?.stage === 'restore' || telemetry?.stage === 'assemble'
                ? 'Unavailable for this event'
                : 'Waiting for data'}
        />
        <Metric
          label="Phase ETA"
          value={formatDuration(displayEta, { subSecondLabel: '<1s' })}
          detail={isStageComplete
            ? 'Unavailable while later stages are gated'
            : displayEta === null || !telemetry
              ? 'Current phase estimate unavailable'
              : 'Current phase estimate'}
        />
        <Metric
          label="Elapsed"
          value={formatDuration(telemetry?.elapsedSeconds ?? null)}
          detail={telemetry?.elapsedSeconds === null || !telemetry
            ? 'Awaiting clock data'
            : telemetry.stage === 'scan'
              ? 'Stage time'
              : 'Reported elapsed time'}
        />
        <Metric
          label="Clean / passthrough"
          value={formatCount(telemetry?.cleanFrames ?? null)}
          detail={telemetry?.cleanFrames === null || !telemetry ? 'Awaiting data' : 'Frames reported'}
        />
        {telemetry?.stage === 'assemble' ? (
          <Metric
            label="Replaced frames"
            value={formatCount(telemetry.replacedFrames ?? null)}
            detail={telemetry.replacedFrames === null || telemetry.replacedFrames === undefined
              ? 'Awaiting data'
              : 'Frames replaced during assembly'}
          />
        ) : (
          <Metric
            label="Detector-positive frames"
            value={formatCount(telemetry?.positiveFrames ?? null)}
            detail={telemetry?.positiveFrames === null || !telemetry ? 'Awaiting data' : 'Frames with a positive model hit'}
          />
        )}
      </div>

      {!telemetry ? (
        <p className="processing-empty-note">
          The processing worker and event stream are not connected yet. This panel stays idle until real job telemetry arrives.
        </p>
      ) : isStageComplete ? (
        <p className="processing-empty-note processing-stage-complete-note" role="note">
          {STAGE_1_COMPLETE_LABEL}. The overall restoration pipeline has not completed.
        </p>
      ) : null}
    </motion.section>
  )
}
