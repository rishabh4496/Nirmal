/**
 * Region-of-interest box stored as normalized corners [x0, y0, x1, y1] in `stageStore.cropBox`.
 * Dragging writes styles in requestAnimationFrame and commits on release.
 */
import { useEffect, useRef, type KeyboardEvent, type PointerEvent as ReactPointerEvent } from 'react'
import { stageStore, useStageStore } from '../stores/index.ts'
import { sameBox } from '../stage/paintStrokes.ts'
import { ensureStageStyles } from '../stage/baseStyles'

type Box = [number, number, number, number]
type Handle = 'move' | 'n' | 's' | 'e' | 'w' | 'nw' | 'ne' | 'sw' | 'se'

const MIN_SIZE = 0.02
const HANDLES: Handle[] = ['nw', 'n', 'ne', 'e', 'se', 's', 'sw', 'w']

const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value))

function moveBox([x0, y0, x1, y1]: Box, handle: Handle, dx: number, dy: number): Box {
  if (handle === 'move') {
    const mx = clamp(dx, -x0, 1 - x1)
    const my = clamp(dy, -y0, 1 - y1)
    return [x0 + mx, y0 + my, x1 + mx, y1 + my]
  }
  return [
    handle.includes('w') ? clamp(x0 + dx, 0, x1 - MIN_SIZE) : x0,
    handle.includes('n') ? clamp(y0 + dy, 0, y1 - MIN_SIZE) : y0,
    handle.includes('e') ? clamp(x1 + dx, x0 + MIN_SIZE, 1) : x1,
    handle.includes('s') ? clamp(y1 + dy, y0 + MIN_SIZE, 1) : y1,
  ]
}

const boxStyle = ([x0, y0, x1, y1]: Box) => ({
  left: `${x0 * 100}%`,
  top: `${y0 * 100}%`,
  width: `${(x1 - x0) * 100}%`,
  height: `${(y1 - y0) * 100}%`,
})

const handleStyle = (handle: Handle) => ({
  left: handle.includes('w') ? '0%' : handle.includes('e') ? '100%' : '50%',
  top: handle.includes('n') ? '0%' : handle.includes('s') ? '100%' : '50%',
  cursor: `${handle}-resize`,
})

export function CropFrame() {
  ensureStageStyles()
  const crop = useStageStore((s) => s.cropBox)
  const painting = useStageStore((s) => s.paintActive)
  const rootRef = useRef<HTMLDivElement>(null)
  const boxRef = useRef<HTMLDivElement>(null)
  const drag = useRef<{ handle: Handle; x: number; y: number; origin: Box; next: Box } | null>(null)
  const frame = useRef(0)

  useEffect(() => () => cancelAnimationFrame(frame.current), [])

  if (!crop) return null

  const start = (handle: Handle) => (event: ReactPointerEvent<HTMLElement>) => {
    if (event.button !== 0) return
    event.stopPropagation()
    event.currentTarget.setPointerCapture(event.pointerId)
    drag.current = { handle, x: event.clientX, y: event.clientY, origin: crop, next: crop }
  }
  const move = (event: ReactPointerEvent) => {
    const current = drag.current
    const rect = rootRef.current?.getBoundingClientRect()
    if (!current || !rect?.width || !rect.height) return
    current.next = moveBox(current.origin, current.handle,
      (event.clientX - current.x) / rect.width, (event.clientY - current.y) / rect.height)
    if (frame.current) return
    frame.current = requestAnimationFrame(() => {
      frame.current = 0
      if (drag.current && boxRef.current) Object.assign(boxRef.current.style, boxStyle(drag.current.next))
    })
  }
  const end = () => {
    const current = drag.current
    if (!current) return
    drag.current = null
    // A press without movement is not an edit, so the stored box and its listeners stay as they are.
    if (!sameBox(current.next, current.origin)) {
      stageStore.setState({ cropBox: current.next })
    } else if (boxRef.current) {
      // Returning to the exact origin within one frame leaves the store unchanged, so React will not rewrite
      // the style; reset the node here so no intermediate rAF style survives the release.
      Object.assign(boxRef.current.style, boxStyle(current.origin))
    }
  }
  const onKeyDown = (event: KeyboardEvent) => {
    const step = event.shiftKey ? 0.05 : 0.005
    const delta: Record<string, [number, number]> = {
      ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step],
    }
    if (event.key === 'Escape') stageStore.setState({ cropBox: null })
    else if (delta[event.key]) {
      const next = moveBox(crop, 'move', ...delta[event.key])
      if (!sameBox(next, crop)) stageStore.setState({ cropBox: next })
    } else return
    event.preventDefault()
  }

  return (
    <div ref={rootRef} className="op-layer" data-testid="crop-frame" style={{ pointerEvents: 'none', overflow: 'clip', overflowClipMargin: '8px' }}>
      <div
        ref={boxRef}
        className="op-crop-box"
        role="group"
        tabIndex={0}
        aria-label="Region of interest"
        style={{ ...boxStyle(crop), pointerEvents: painting ? 'none' : 'auto', cursor: 'move' }}
        onPointerDown={start('move')}
        onPointerMove={move}
        onPointerUp={end}
        onLostPointerCapture={end}
        onKeyDown={onKeyDown}
      >
        {HANDLES.map((handle) => (
          <span key={handle} className="op-crop-handle" style={handleStyle(handle)} onPointerDown={start(handle)} />
        ))}
      </div>
    </div>
  )
}

export default CropFrame
