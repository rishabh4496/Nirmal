import { useEffect, useRef, type KeyboardEvent, type PointerEvent, type RefObject } from 'react'

export interface SplitterProps {
  /** Element that receives the live CSS custom property. */
  containerRef: RefObject<HTMLElement | null>
  cssVar: '--op-left-bin-w' | '--op-right-deck-w' | '--op-bottom-drawer-h'
  /** `x` resizes a width (vertical bar); `y` resizes a height (horizontal bar). */
  axis: 'x' | 'y'
  /** 1 when dragging toward +x/+y grows the panel, -1 when it shrinks it. */
  direction: 1 | -1
  valuePx: number
  minPx: number
  maxPx: number
  label: string
  onCommit: (px: number) => void
}

export function clampPanelSize(px: number, minPx: number, maxPx: number): number {
  return Math.round(Math.min(Math.max(px, minPx), Math.max(minPx, maxPx)))
}

/**
 * Pointer-captured splitter. While dragging it writes only a CSS variable, once per
 * animation frame, so React never re-renders; the final size is committed on release.
 */
export function Splitter({ containerRef, cssVar, axis, direction, valuePx, minPx, maxPx, label, onCommit }: SplitterProps) {
  const drag = useRef<{ pointerId: number; origin: number; start: number; next: number } | null>(null)
  const frame = useRef<number | null>(null)

  const write = (px: number) => containerRef.current?.style.setProperty(cssVar, `${px}px`)
  const cancelFrame = () => {
    if (frame.current !== null) cancelAnimationFrame(frame.current)
    frame.current = null
  }
  useEffect(() => cancelFrame, [])

  const onPointerDown = (event: PointerEvent<HTMLDivElement>) => {
    if (event.button !== 0) return
    event.preventDefault()
    event.currentTarget.setPointerCapture(event.pointerId)
    event.currentTarget.dataset.dragging = 'true'
    const origin = axis === 'x' ? event.clientX : event.clientY
    drag.current = { pointerId: event.pointerId, origin, start: valuePx, next: valuePx }
  }

  const onPointerMove = (event: PointerEvent<HTMLDivElement>) => {
    const state = drag.current
    if (!state || state.pointerId !== event.pointerId) return
    const position = axis === 'x' ? event.clientX : event.clientY
    state.next = clampPanelSize(state.start + (position - state.origin) * direction, minPx, maxPx)
    if (frame.current !== null) return
    frame.current = requestAnimationFrame(() => {
      frame.current = null
      if (drag.current) write(drag.current.next)
    })
  }

  const finish = (event: PointerEvent<HTMLDivElement>) => {
    const state = drag.current
    if (!state || state.pointerId !== event.pointerId) return
    drag.current = null
    cancelFrame()
    delete event.currentTarget.dataset.dragging
    write(state.next)
    if (state.next !== state.start) onCommit(state.next)
  }

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const grow = axis === 'x' ? 'ArrowRight' : 'ArrowDown'
    const shrink = axis === 'x' ? 'ArrowLeft' : 'ArrowUp'
    if (event.key !== grow && event.key !== shrink) return
    event.preventDefault()
    const step = (event.shiftKey ? 64 : 16) * (event.key === grow ? direction : -direction)
    const next = clampPanelSize(valuePx + step, minPx, maxPx)
    write(next)
    onCommit(next)
  }

  return (
    <div
      className={`op-splitter op-splitter-${axis}`}
      role="separator"
      tabIndex={0}
      aria-label={label}
      aria-orientation={axis === 'x' ? 'vertical' : 'horizontal'}
      aria-valuenow={valuePx}
      aria-valuemin={minPx}
      aria-valuemax={maxPx}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={finish}
      onPointerCancel={finish}
      onLostPointerCapture={finish}
      onKeyDown={onKeyDown}
    />
  )
}

export default Splitter
