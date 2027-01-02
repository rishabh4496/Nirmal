/** Plain-English diagnostics with one-click remedies. */
import { useMemo, useSyncExternalStore } from 'react'
import type { ProblemFinderDrawerProps } from '../contracts/opticalStudioContract'
import { shallowEqual } from '../stores/stageStore.ts'
import { telemetryStore, useQueueStore, useTelemetryStore, useTimelineStore, timelineStore } from '../stores'
import { ensureStageStyles } from '../stage/baseStyles'
import { collectDiagnostics, stageNoticeStore } from '../stage/diagnostics'
import { requestInstantFrame, seekToFrame } from '../stage/transport'

const SEVERITY_ORDER = { error: 0, warning: 1, info: 2 } as const
const TONES = { error: 'op-error', warning: 'op-warn', info: 'op-muted' } as const

/**
 * Only the fields the diagnostics depend on. Heartbeat fields such as FPS, ETA and progress are left out,
 * so the list does not re-render on every tick while it is open.
 */
function useDiagnosticTelemetry() {
  return useTelemetryStore((s) => ({
    problems: s.problems,
    gpuPreflight: s.gpuPreflight,
    activeRung: s.activeRung,
    allowDiagnosticCpuFallback: s.allowDiagnosticCpuFallback,
    vramUsedMb: s.telemetryFrame?.vram_used_mb ?? null,
    vramTotalMb: s.telemetryFrame?.vram_total_mb ?? null,
    stageName: s.telemetryFrame?.stage_name ?? null,
  }), shallowEqual)
}

function ProblemList({ onClose, onJumpToFrame }: Omit<ProblemFinderDrawerProps, 'open'>) {
  const signal = useDiagnosticTelemetry()
  const spans = useTimelineStore((s) => s.spans)
  const batches = useQueueStore((s) => s.batches)
  const notices = useSyncExternalStore(stageNoticeStore.subscribe, stageNoticeStore.getState)
  // `signal` is the trigger; the list reads the current telemetry state when it rebuilds.
  const items = useMemo(
    () => collectDiagnostics(telemetryStore.getState(), spans, notices, batches)
      .sort((a, b) => SEVERITY_ORDER[a.severity] - SEVERITY_ORDER[b.severity]),
    [signal, spans, notices, batches],
  )

  const jump = (frame: number) => {
    timelineStore.setState({ isPlaying: false })
    seekToFrame(frame)
    onJumpToFrame?.(frame)
    requestInstantFrame()
  }

  return (
    <section className="op-drawer op-problem-finder op-glass" data-testid="problem-finder-drawer" aria-label="Problem finder">
      <header className="op-row">
        <strong>Problems</strong>
        <span className="op-muted">{items.length}</span>
        <span className="op-grow" />
        <button type="button" className="op-btn" aria-label="Close problem finder" onClick={onClose}>✕</button>
      </header>
      {items.length === 0 ? (
        <p className="op-muted">No problems have been reported.</p>
      ) : (
        <ul className="op-drawer-body">
          {items.map((item) => (
            <li key={item.id} className="op-problem" data-severity={item.severity}>
              <div className="op-grow">
                <div className={TONES[item.severity]}><strong>{item.title}</strong> · {item.stage}</div>
                <div>{item.detail}</div>
                <div className="op-muted">{item.remedy}</div>
              </div>
              {item.run && item.actionLabel && (
                <button type="button" className="op-btn" onClick={item.run}>{item.actionLabel}</button>
              )}
              {item.frameIndex != null && (
                <button type="button" className="op-btn" onClick={() => jump(item.frameIndex as number)}>Jump to Frame</button>
              )}
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}

export function ProblemFinderDrawer({ open, ...props }: ProblemFinderDrawerProps) {
  ensureStageStyles()
  return open ? <ProblemList {...props} /> : null
}

export default ProblemFinderDrawer
