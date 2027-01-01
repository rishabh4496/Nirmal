/** Bottom dock: transport and span heatmap for video, compact status for still images. */
import { useCallback, useEffect, useMemo, useRef, useSyncExternalStore, type KeyboardEvent } from 'react'
import type { BottomDrawerId, SpanHeatmapEntry, TimelineStripProps } from '../contracts/opticalStudioContract'
import { queueStore, telemetryStore, timelineStore, useStageStore, useTimelineStore } from '../stores'
import { StageSteps } from '../jobs/StageSteps'
import { ensureStageStyles } from '../stage/baseStyles'
import { collectDiagnostics, stageNoticeStore } from '../stage/diagnostics'
import { SpanTrack } from '../stage/SpanTrack'
import { formatTimecode, seekToFrame, stepFrame, togglePlay } from '../stage/transport'
import { useSpanManifest } from '../stage/useSpanManifest'

const DRAWERS: Array<[Exclude<BottomDrawerId, 'none'>, string]> = [
  ['queue', 'Queue'],
  ['problems', 'Problems'],
  ['terminal', 'Terminal'],
]

const countProblems = () => collectDiagnostics(
  telemetryStore.getState(), timelineStore.getState().spans, stageNoticeStore.getState(), queueStore.getState().batches,
).filter((item) => item.severity !== 'info').length

/** Returns only the count, so telemetry ticks do not re-render the strip. */
function useProblemCount(): number {
  const subscribe = useCallback((notify: () => void) => {
    const offs = [telemetryStore, timelineStore, stageNoticeStore, queueStore]
      .map((store) => store.subscribe(notify))
    return () => offs.forEach((off) => off())
  }, [])
  return useSyncExternalStore(subscribe, countProblems)
}

export function TimelineStrip({ connection, isStillImage, activeDrawer, onSelectDrawer, className }: TimelineStripProps) {
  ensureStageStyles()
  const media = useStageStore((s) => s.activeMedia)
  const strokes = useStageStore((s) => s.manualStrokes)
  const spans = useTimelineStore((s) => s.spans)
  const totalFrames = useTimelineStore((s) => s.totalFrames)
  const selectedId = useTimelineStore((s) => s.selectedSpanId)
  const playing = useTimelineStore((s) => s.isPlaying)
  const { toggle, notice } = useSpanManifest(connection, media?.path ?? null)
  const problemCount = useProblemCount()
  const readout = useRef<HTMLSpanElement>(null)
  const selected = spans.find((s) => s.spanId === selectedId) ?? null

  const shownSpans = useMemo<SpanHeatmapEntry[]>(() => [
    ...spans,
    ...strokes.filter((s) => !s.erase).map((s) => ({
      spanId: s.stroke_id,
      startFrame: s.start_frame ?? s.frame_index,
      endFrame: s.end_frame ?? s.frame_index,
      kind: 'manual' as const,
      confidence: 1,
      included: true,
    })),
  ], [spans, strokes])

  useEffect(() => {
    const draw = () => {
      const { currentFrame, fps, totalFrames: total } = timelineStore.getState()
      if (readout.current) {
        readout.current.textContent =
          `${formatTimecode(currentFrame, fps)} · ${currentFrame} / ${Math.max(0, total - 1)}`
      }
    }
    draw()
    return timelineStore.subscribe(draw)
  }, [isStillImage])

  const setTrim = (edge: 'in' | 'out') => {
    const { currentFrame, trimInFrame, trimOutFrame } = timelineStore.getState()
    timelineStore.setState(edge === 'in'
      ? { trimInFrame: Math.min(currentFrame, trimOutFrame) }
      : { trimOutFrame: Math.max(currentFrame, trimInFrame) })
  }

  const onKeyDown = (event: KeyboardEvent) => {
    if (isStillImage || !(event.target instanceof HTMLElement) || event.target.matches('input,select,textarea')) return
    const step = event.shiftKey ? 10 : 1
    const onButton = event.target.matches('button')
    if (event.key === 'ArrowLeft') stepFrame(-step)
    else if (event.key === 'ArrowRight') stepFrame(step)
    else if (event.key === 'Home') seekToFrame(timelineStore.getState().trimInFrame)
    else if (event.key === 'End') seekToFrame(timelineStore.getState().trimOutFrame)
    else if (event.key === 'i') setTrim('in')
    else if (event.key === 'o') setTrim('out')
    else if (event.key === 'k' || (event.key === ' ' && !onButton)) togglePlay()
    else return
    event.preventDefault()
  }

  const tabs = (
    <nav className="op-row" aria-label="Bottom drawers">
      {DRAWERS.map(([id, label]) => (
        <button
          key={id}
          type="button"
          className="op-btn"
          aria-pressed={activeDrawer === id}
          onClick={() => onSelectDrawer(activeDrawer === id ? 'none' : id)}
        >
          {label}
          {id === 'problems' && problemCount > 0 && <span className="op-warn">{problemCount}</span>}
        </button>
      ))}
    </nav>
  )

  return (
    <footer
      className={`op-timeline-strip${className ? ` ${className}` : ''}`}
      data-testid="timeline-strip"
      data-still={isStillImage || undefined}
      onKeyDown={onKeyDown}
    >
      {!isStillImage && (
        <>
          <div className="op-row">
            <button type="button" className="op-btn op-transport-icon" aria-label="Previous frame" disabled={!media} onClick={() => stepFrame(-1)}>
              <svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <line x1="3.5" y1="3" x2="3.5" y2="13" />
                <polygon points="12.5,3.5 6,8 12.5,12.5" fill="currentColor" />
              </svg>
            </button>
            <button type="button" className="op-btn op-transport-play" disabled={!media} onClick={togglePlay}>{playing ? 'Pause' : 'Play'}</button>
            <button type="button" className="op-btn op-transport-icon" aria-label="Next frame" disabled={!media} onClick={() => stepFrame(1)}>
              <svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <line x1="12.5" y1="3" x2="12.5" y2="13" />
                <polygon points="3.5,3.5 10,8 3.5,12.5" fill="currentColor" />
              </svg>
            </button>
            <span ref={readout} className="op-timecode-pill" style={{ minWidth: '24ch' }} />
            <button type="button" className="op-btn" disabled={!media} onClick={() => setTrim('in')}>Set In</button>
            <button type="button" className="op-btn" disabled={!media} onClick={() => setTrim('out')}>Set Out</button>
            <span className="op-grow" />
            {selected && (
              <button type="button" className="op-btn" aria-pressed={!selected.included} onClick={() => void toggle(selected)}>
                {selected.included ? 'Exclude span' : 'Include span'}
              </button>
            )}
            {selected?.reviewBadge && <span className="op-warn">{selected.reviewBadge}</span>}
            {notice && <span className="op-warn" role="status">{notice}</span>}
          </div>
          <div className="op-row">
            <SpanTrack spans={shownSpans} totalFrames={totalFrames} selectedSpanId={selectedId} onToggle={(span) => void toggle(span)} />
          </div>
        </>
      )}
      <div className="op-row">
        {isStillImage && (
          <span className="op-muted">
            Still image{media && media.width > 0 ? ` · ${media.width}×${media.height}` : ''} · single frame
          </span>
        )}
        <StageSteps />
        <span className="op-grow" />
        {tabs}
      </div>
    </footer>
  )
}

export default TimelineStrip
