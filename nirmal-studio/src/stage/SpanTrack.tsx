/**
 * Magnetic scrubber with the detected-span heatmap and trim handles. The playhead, shading and
 * handles move by transform writes; React renders only when the spans themselves change.
 */
import { useEffect, useRef, type PointerEvent as ReactPointerEvent } from 'react'
import { timelineStore } from '../stores/index.ts'
import type { SpanHeatmapEntry } from '../contracts/opticalStudioContract.ts'
import { clampTrimIn, clampTrimOut, jumpToSpan, lastFrameOf, seekToFrame } from './transport.ts'

const MAGNET_PX = 6

type Drag = 'playhead' | 'in' | 'out'

export interface SpanTrackProps {
  spans: SpanHeatmapEntry[]
  totalFrames: number
  selectedSpanId: string | null
  onToggle: (span: SpanHeatmapEntry) => void
}

export function SpanTrack({ spans, totalFrames, selectedSpanId, onToggle }: SpanTrackProps) {
  const trackRef = useRef<HTMLDivElement>(null)
  const headRef = useRef<HTMLDivElement>(null)
  const inRef = useRef<HTMLDivElement>(null)
  const outRef = useRef<HTMLDivElement>(null)
  const shadeIn = useRef<HTMLDivElement>(null)
  const shadeOut = useRef<HTMLDivElement>(null)
  const drag = useRef<Drag | null>(null)
  const pending = useRef<{ x: number; magnet: boolean } | null>(null)
  const frameRequest = useRef(0)
  const last = lastFrameOf(totalFrames)
  const ratio = (frame: number) => (last > 0 ? Math.min(1, Math.max(0, frame / last)) : 0)

  // Unmounting mid-scrub (the strip hides, or the media changes) must not leave the timeline "scrubbing".
  useEffect(() => () => {
    cancelAnimationFrame(frameRequest.current)
    frameRequest.current = 0
    drag.current = null
    if (timelineStore.getState().isScrubbing) timelineStore.setState({ isScrubbing: false })
  }, [])

  useEffect(() => {
    let raf = 0
    const draw = () => {
      raf = 0
      const { currentFrame, trimInFrame, trimOutFrame } = timelineStore.getState()
      const start = ratio(trimInFrame)
      const end = ratio(trimOutFrame)
      const slide = (node: HTMLElement | null, value: number) => {
        if (node) node.style.transform = `translate3d(${value * 100}%, 0, 0)`
      }
      slide(headRef.current, ratio(currentFrame))
      slide(inRef.current, start)
      slide(outRef.current, end)
      if (shadeIn.current) shadeIn.current.style.transform = `scaleX(${start})`
      if (shadeOut.current) shadeOut.current.style.transform = `scaleX(${1 - end})`
      trackRef.current?.setAttribute('aria-valuenow', String(currentFrame))
    }
    draw()
    const unsubscribe = timelineStore.subscribe(() => {
      if (!raf) raf = requestAnimationFrame(draw)
    })
    return () => {
      unsubscribe()
      cancelAnimationFrame(raf)
    }
  }, [last])

  const apply = () => {
    frameRequest.current = 0
    const rect = trackRef.current?.getBoundingClientRect()
    const input = pending.current
    if (!rect?.width || !input || !drag.current) return
    let frame = Math.round(Math.min(1, Math.max(0, (input.x - rect.left) / rect.width)) * last)
    const state = timelineStore.getState()
    if (drag.current === 'in') {
      timelineStore.setState({ trimInFrame: clampTrimIn(frame, state.trimOutFrame, totalFrames) })
    } else if (drag.current === 'out') {
      timelineStore.setState({ trimOutFrame: clampTrimOut(frame, state.trimInFrame, totalFrames) })
    } else {
      if (input.magnet) {
        const reach = (MAGNET_PX / rect.width) * last
        const targets = [state.trimInFrame, state.trimOutFrame, ...spans.flatMap((s) => [s.startFrame, s.endFrame])]
        const near = targets.reduce((best, t) => (Math.abs(t - frame) < Math.abs(best - frame) ? t : best), Infinity)
        if (Math.abs(near - frame) <= reach) frame = near
      }
      seekToFrame(frame)
    }
  }
  const move = (event: ReactPointerEvent) => {
    if (!drag.current) return
    // Holding Alt releases the magnet for frame-exact positioning.
    pending.current = { x: event.clientX, magnet: !event.altKey }
    if (!frameRequest.current) frameRequest.current = requestAnimationFrame(apply)
  }
  const begin = (kind: Drag) => (event: ReactPointerEvent) => {
    if (event.button !== 0 || !trackRef.current) return
    event.stopPropagation()
    trackRef.current.setPointerCapture(event.pointerId)
    drag.current = kind
    if (kind === 'playhead') timelineStore.setState({ isPlaying: false, isScrubbing: true })
    move(event)
  }
  const end = () => {
    if (!drag.current) return
    cancelAnimationFrame(frameRequest.current)
    apply()
    const wasScrub = drag.current === 'playhead'
    drag.current = null
    if (wasScrub) timelineStore.setState({ isScrubbing: false })
  }

  return (
    <div
      ref={trackRef}
      className="op-track op-grow"
      role="slider"
      tabIndex={0}
      aria-label="Playhead"
      aria-valuemin={0}
      aria-valuemax={last}
      onPointerDown={begin('playhead')}
      onPointerMove={move}
      onPointerUp={end}
      onLostPointerCapture={end}
    >
      <div ref={shadeIn} className="op-trim-shade" />
      <div ref={shadeOut} className="op-trim-shade" style={{ transformOrigin: '100% 0' }} />
      {spans.map((span) => (
        <button
          key={span.spanId}
          type="button"
          className="op-span"
          data-kind={span.kind}
          data-excluded={span.included ? undefined : ''}
          data-selected={span.spanId === selectedSpanId ? '' : undefined}
          data-badge={span.reviewBadge ? '' : undefined}
          style={{ left: `${ratio(span.startFrame) * 100}%`, width: `${(ratio(span.endFrame) - ratio(span.startFrame)) * 100}%` }}
          title={`${span.kind} · frames ${span.startFrame}–${span.endFrame}${span.included ? '' : ' · excluded'}${span.reviewBadge ? ` · ${span.reviewBadge}` : ''}\nClick to inspect, right-click to include or exclude`}
          aria-label={`${span.kind} span, frames ${span.startFrame} to ${span.endFrame}`}
          onPointerDown={(event) => event.stopPropagation()}
          onClick={() => jumpToSpan(span)}
          onContextMenu={(event) => {
            event.preventDefault()
            if (span.kind !== 'manual') onToggle(span)
          }}
        />
      ))}
      <div ref={inRef} className="op-track-marker">
        <div className="op-trim-handle" style={{ pointerEvents: 'auto' }} title="Trim in" onPointerDown={begin('in')} />
      </div>
      <div ref={outRef} className="op-track-marker">
        <div className="op-trim-handle" style={{ pointerEvents: 'auto' }} title="Trim out" onPointerDown={begin('out')} />
      </div>
      <div ref={headRef} className="op-track-marker">
        <div className="op-playhead" />
      </div>
    </div>
  )
}
