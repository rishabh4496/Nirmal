/** Canonical pipeline steps with non-destructive Pause and Stop badges. */
import { useRef } from 'react'
import type { CanonicalJobState } from '../lib/telemetry_types'
import { useTelemetryStore } from '../stores'
import { ensureStageStyles } from '../stage/baseStyles'

const STEPS: Array<[CanonicalJobState, string]> = [
  ['PROBING', 'Probing'],
  ['DETECTING', 'Detecting'],
  ['RECONSTRUCTING', 'Reconstructing'],
  ['UPSCALING', 'Upscaling'],
  ['MUXING', 'Muxing'],
  ['DONE', 'Done'],
]

const BADGES: Partial<Record<CanonicalJobState, { label: string; tone: string; hint: string }>> = {
  QUEUED: { label: 'Queued', tone: 'op-muted', hint: 'Waiting for the worker.' },
  PAUSED: { label: 'Paused', tone: 'op-warn', hint: 'Progress is kept and can be resumed.' },
  STOPPING: { label: 'Stopping', tone: 'op-warn', hint: 'Finishing safely. Completed output is kept.' },
  CANCELLING: { label: 'Cancelling', tone: 'op-warn', hint: 'Cancellation is in progress.' },
  CANCELLED: { label: 'Cancelled', tone: 'op-muted', hint: 'The job was cancelled.' },
  FAILED: { label: 'Failed', tone: 'op-error', hint: 'Open Problems for details.' },
}

const STAGE_HINTS: Array<[RegExp, CanonicalJobState]> = [
  [/prob/i, 'PROBING'],
  [/scan|detect/i, 'DETECTING'],
  [/restor|reconstruct/i, 'RECONSTRUCTING'],
  [/upscal/i, 'UPSCALING'],
  [/mux|assembl/i, 'MUXING'],
]

const indexOf = (state: CanonicalJobState | null | undefined) => STEPS.findIndex(([id]) => id === state)

export function StageSteps({ jobState }: { jobState?: CanonicalJobState }) {
  ensureStageStyles()
  const storeState = useTelemetryStore((s) => s.jobState)
  const stageName = useTelemetryStore((s) => s.telemetryFrame?.stage_name ?? null)
  const percent = useTelemetryStore((s) => Math.round(s.telemetryFrame?.stage_pct ?? 0))
  const lastStep = useRef(-1)
  const state = jobState ?? storeState

  // Paused, stopping and failed states keep the step the job had reached.
  const direct = indexOf(state)
  if (direct >= 0) lastStep.current = direct
  else if (state === 'IDLE' || state === 'QUEUED') lastStep.current = -1
  const hinted = indexOf(STAGE_HINTS.find(([pattern]) => stageName && pattern.test(stageName))?.[1])
  const current = direct >= 0 ? direct : state === 'IDLE' || state === 'QUEUED' ? -1 : Math.max(lastStep.current, hinted)
  const badge = BADGES[state]

  return (
    <ol className="op-stage-steps" data-testid="stage-steps" data-state={state} aria-label="Pipeline progress">
      {STEPS.map(([id, label], index) => {
        const status = index < current || (state === 'DONE' && index === current)
          ? 'done'
          : index === current ? 'active' : 'pending'
        return (
          <li key={id} className="op-step" data-status={status} aria-current={status === 'active' ? 'step' : undefined}>
            {label}
            {status === 'active' && (
              <span className="op-step-fill" style={{ transform: `scaleX(${Math.min(100, Math.max(0, percent)) / 100})` }} />
            )}
          </li>
        )
      })}
      {badge && <li className={`op-step ${badge.tone}`} data-status="active" title={badge.hint}>{badge.label}</li>}
    </ol>
  )
}

export default StageSteps
