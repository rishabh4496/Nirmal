/** Bottom dock: transport and span heatmap for video, compact status for still images. */
import { useCallback, useEffect, useMemo, useRef, useSyncExternalStore } from 'react'
import type { BottomDrawerId, SpanHeatmapEntry, TimelineStripProps } from '../contracts/opticalStudioContract.ts'
import { queueStore, telemetryStore, timelineActions, timelineStore, useStageStore, useTimelineStore } from '../stores/index.ts'
import { StageSteps } from '../jobs/StageSteps'
import { ensureStageStyles } from '../stage/baseStyles'
import { collectDiagnostics, stageNoticeStore } from '../stage/diagnostics.ts'
import { SpanTrack } from '../stage/SpanTrack.tsx'
import {
  applyTransportAction,
  formatTimecode,
  resolveTransportShortcut,
  setTrimAtPlayhead,
  stepFrame,
  togglePlay,
} from '../stage/transport.ts'
import { isViewportSpaceHeld } from '../stage/viewport.ts'
import { useSpanManifest } from '../stage/useSpanManifest.ts'

/** Live Terminal lives in the TopBar workspace now, so the bottom dock keeps only the queue and problems. */
const DRAWERS: Array<[Exclude<BottomDrawerId, 'none' | 'terminal'>, string]> = [
  ['queue', 'Queue'],
  ['problems', 'Problems'],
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

/** Text fields and rich-text regions keep their own keys, so transport shortcuts stay out of them. */
const isEditableTarget = (target: EventTarget | null): boolean =>
  target instanceof HTMLElement
  && (target.isContentEditable || target.matches('input,select,textarea,[contenteditable]'))

const isButtonTarget = (target: EventTarget | null): boolean =>
  target instanceof HTMLElement && target.matches('button')

export function TimelineStrip({ connection, isStillImage, activeDrawer, onSelectDrawer, className }: TimelineStripProps) {
  ensureStageStyles()
  const media = useStageStore((s) => s.activeMedia)
  const strokes = useStageStore((s) => s.manualStrokes)
  const spans = useTimelineStore((s) => s.spans)
  const totalFrames = useTimelineStore((s) => s.totalFrames)
  const selectedId = useTimelineStore((s) => s.selectedSpanId)
  const playing = useTimelineStore((s) => s.isPlaying)
  const volume = useTimelineStore((s) => s.volume)
  const muted = useTimelineStore((s) => s.muted)
  const playbackRate = useTimelineStore((s) => s.playbackRate)
  const { toggle, notice } = useSpanManifest(connection, media?.path ?? null)
  const problemCount = useProblemCount()
  const readout = useRef<HTMLSpanElement>(null)
  const selected = spans.find((s) => s.spanId === selectedId) ?? null
  const hasMedia = media !== null && !isStillImage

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

  // Transport keys listen on the window, so they work wherever focus is, except inside text fields.
  useEffect(() => {
    if (!hasMedia) return
    const onKeyDown = (event: KeyboardEvent) => {
      // A key a focused Splitter or deck tab already handled must not also step or jump the playhead.
      if (event.defaultPrevented) return
      // An open modal (Preferences, Model Hub) owns the keyboard, so K/J/L, Space and arrows must not act behind it.
      if (document.querySelector('[aria-modal="true"]')) return
      const action = resolveTransportShortcut({
        key: event.key,
        shift: event.shiftKey,
        ctrlOrMeta: event.ctrlKey || event.metaKey,
        alt: event.altKey,
        repeat: event.repeat,
        editable: isEditableTarget(event.target),
        onButton: isButtonTarget(event.target),
        spaceHeld: isViewportSpaceHeld(),
      })
      if (!action) return
      event.preventDefault()
      applyTransportAction(action)
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [hasMedia])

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
            <button
              type="button"
              className="op-btn op-transport-icon op-transport-mute"
              aria-label="Mute audio"
              aria-pressed={muted}
              disabled={!media}
              onClick={() => timelineActions.toggleMuted()}
            >
              <svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <polygon points="2.5,6 5.5,6 9,3 9,13 5.5,10 2.5,10" fill="currentColor" />
                {muted
                  ? <path d="M11.5 6 L14.5 10 M14.5 6 L11.5 10" />
                  : <path d="M11.5 5.5 a3.5 3.5 0 0 1 0 5 M13.3 3.8 a6 6 0 0 1 0 8.4" />}
              </svg>
            </button>
            <span className="op-transport-meter op-muted" data-testid="transport-meter">
              {muted ? 'Muted' : `Vol ${Math.round(volume * 100)}%`} · {playbackRate}×
            </span>
            <span ref={readout} className="op-timecode-pill" style={{ minWidth: '24ch' }} />
            <button type="button" className="op-btn" disabled={!media} onClick={() => setTrimAtPlayhead('in')}>Set In</button>
            <button type="button" className="op-btn" disabled={!media} onClick={() => setTrimAtPlayhead('out')}>Set Out</button>
            <span className="op-grow" />
            {selected && (
              // Action button: the visible verb flips with state, so it carries no aria-pressed (that would contradict the name).
              <button type="button" className="op-btn" onClick={() => void toggle(selected)}>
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
