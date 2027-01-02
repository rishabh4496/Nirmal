/**
 * ROI brush and eraser canvas in source-pixel space (mounted inside the stage world layer).
 * Pointer samples are drawn in requestAnimationFrame and committed once on pointerup.
 * The brush radius is in source pixels, matching the core's mask rasteriser.
 * The brush is magnetic: its rim sticks to frame and region-box edges unless Alt is held.
 */
import { useEffect, useRef, type PointerEvent as ReactPointerEvent } from 'react'
import { stageStore, timelineStore, useStageStore } from '../stores/index.ts'
import { commitStroke, nearestMagnet, strokeCoversFrame } from '../stage/paintStrokes.ts'
import { ensureStageStyles } from '../stage/baseStyles'

const MAX_CANVAS_EDGE = 4096
/** Stored samples per stroke. Long strokes keep a live tail once this is reached (see onPointerMove). */
const MAX_POINTS = 20000
/** Minimum travel between samples, as a fraction of the brush radius. */
const SAMPLE_SPACING = 0.15
/** Snap distance as a fraction of the brush radius. */
const MAGNET_REACH = 0.25

type Points = Array<[number, number]>

export interface PaintSurfaceProps {
  mediaWidth?: number
  mediaHeight?: number
}

export function PaintSurface({ mediaWidth = 0, mediaHeight = 0 }: PaintSurfaceProps) {
  ensureStageStyles()
  const active = useStageStore((s) => s.paintActive)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const cursorRef = useRef<HTMLDivElement>(null)
  const drawing = useRef<Points | null>(null)
  /** The pointer that started the active stroke. Other contacts (a second finger or pen) never change it. */
  const strokePointer = useRef<number | null>(null)
  const redraw = useRef(0)
  const pointer = useRef<{ x: number; y: number } | null>(null)

  const factor = Math.min(1, MAX_CANVAS_EDGE / Math.max(1, mediaWidth, mediaHeight))

  const paint = () => {
    redraw.current = 0
    const canvas = canvasRef.current
    const context = canvas?.getContext('2d')
    if (!canvas || !context) return
    const { manualStrokes, brushRadiusPx, brushErase } = stageStore.getState()
    const frame = timelineStore.getState().currentFrame
    context.clearRect(0, 0, canvas.width, canvas.height)
    context.lineCap = context.lineJoin = 'round'
    context.strokeStyle = context.fillStyle = '#22d3ee'
    const trace = (points: Points, radius: number, erase: boolean) => {
      context.globalCompositeOperation = erase ? 'destination-out' : 'source-over'
      context.beginPath()
      if (points.length === 1) {
        context.arc(points[0][0] * canvas.width, points[0][1] * canvas.height, radius * factor, 0, Math.PI * 2)
        context.fill()
        return
      }
      context.lineWidth = radius * 2 * factor
      points.forEach(([x, y], index) => {
        if (index === 0) context.moveTo(x * canvas.width, y * canvas.height)
        else context.lineTo(x * canvas.width, y * canvas.height)
      })
      context.stroke()
    }
    for (const stroke of manualStrokes) {
      if (strokeCoversFrame(stroke, frame)) trace(stroke.points, stroke.radius_px, stroke.erase)
    }
    if (drawing.current) trace(drawing.current, brushRadiusPx, brushErase)

    const cursor = cursorRef.current
    if (cursor) {
      const at = pointer.current
      cursor.style.opacity = at ? '1' : '0'
      cursor.style.width = cursor.style.height = `${brushRadiusPx * 2}px`
      if (at) {
        cursor.style.transform =
          `translate3d(${at.x * mediaWidth - brushRadiusPx}px, ${at.y * mediaHeight - brushRadiusPx}px, 0)`
      }
    }
  }
  const schedule = () => {
    if (!redraw.current) redraw.current = requestAnimationFrame(paint)
  }

  useEffect(() => {
    schedule()
    const unsubscribers = [
      stageStore.subscribe((state, prev) => {
        if (state.manualStrokes !== prev.manualStrokes || state.brushRadiusPx !== prev.brushRadiusPx) schedule()
      }),
      timelineStore.subscribe((state, prev) => {
        if (state.currentFrame !== prev.currentFrame) schedule()
      }),
    ]
    return () => {
      for (const unsubscribe of unsubscribers) unsubscribe()
      cancelAnimationFrame(redraw.current)
      redraw.current = 0
    }
  }, [mediaWidth, mediaHeight])

  const locate = (event: ReactPointerEvent) => {
    const rect = event.currentTarget.getBoundingClientRect()
    let x = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width))
    let y = Math.min(1, Math.max(0, (event.clientY - rect.top) / rect.height))
    const { brushRadiusPx: radius, cropBox } = stageStore.getState()
    if (!event.altKey && mediaWidth && mediaHeight) {
      const [x0, y0, x1, y1] = cropBox ?? [0, 0, 1, 1]
      x = nearestMagnet(x * mediaWidth, [0, x0 * mediaWidth, x1 * mediaWidth, mediaWidth], radius, mediaWidth, MAGNET_REACH) / mediaWidth
      y = nearestMagnet(y * mediaHeight, [0, y0 * mediaHeight, y1 * mediaHeight, mediaHeight], radius, mediaHeight, MAGNET_REACH) / mediaHeight
    }
    return { x, y }
  }
  /**
   * Ends the stroke. The pointer-up location is appended even when it fell between two sampled
   * points, so the stroke finishes where the user let go.
   */
  const finish = (event?: ReactPointerEvent) => {
    const points = drawing.current
    if (!points || (event && event.pointerId !== strokePointer.current)) return
    drawing.current = null
    strokePointer.current = null
    if (event) {
      const end = locate(event)
      const tail = points[points.length - 1]
      if (!tail || tail[0] !== end.x || tail[1] !== end.y) points.push([end.x, end.y])
    }
    commitStroke(points)
    schedule()
  }

  return (
    <>
      <canvas
        ref={canvasRef}
        className="op-layer op-paint-surface"
        data-testid="paint-surface"
        width={Math.max(1, Math.round(mediaWidth * factor))}
        height={Math.max(1, Math.round(mediaHeight * factor))}
        style={{ pointerEvents: active ? 'auto' : 'none', cursor: active ? 'crosshair' : undefined, touchAction: 'none' }}
        onPointerDown={(event) => {
          if (!active || event.button !== 0 || drawing.current) return
          timelineStore.setState({ isPlaying: false })
          event.currentTarget.setPointerCapture(event.pointerId)
          strokePointer.current = event.pointerId
          const { x, y } = (pointer.current = locate(event))
          drawing.current = [[x, y]]
          schedule()
        }}
        onPointerMove={(event) => {
          if (!active) return
          const points = drawing.current
          if (points && event.pointerId !== strokePointer.current) return
          const at = (pointer.current = locate(event))
          if (points && points.length < MAX_POINTS) {
            const [lastX, lastY] = points[points.length - 1]
            const travel = Math.hypot((at.x - lastX) * mediaWidth, (at.y - lastY) * mediaHeight)
            if (travel >= stageStore.getState().brushRadiusPx * SAMPLE_SPACING) points.push([at.x, at.y])
          } else if (points) {
            // Buffer full: the tail tracks the pointer, so release never draws one long chord back to the last stored sample.
            points[points.length - 1] = [at.x, at.y]
          }
          schedule()
        }}
        onPointerUp={(event) => finish(event)}
        onLostPointerCapture={() => finish()}
        onPointerLeave={() => {
          pointer.current = null
          schedule()
        }}
      />
      {active && <div ref={cursorRef} className="op-brush-cursor" style={{ opacity: 0 }} />}
    </>
  )
}

export default PaintSurface
