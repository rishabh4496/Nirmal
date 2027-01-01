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
  defaultPx?: number
  minPx: number
  maxPx: number
  label: string
  open?: boolean
  onToggleOpen?: (nextOpen: boolean) => void
  foldArrows?: readonly [openArrow: string, closedArrow: string]
  onCommit: (px: number) => void
}

export function clampPanelSize(px: number, minPx: number, maxPx: number): number {
  return Math.round(Math.min(Math.max(px, minPx), Math.max(minPx, maxPx)))
}

/**
 * ReCast-style floating gutter splitter. Writes only a CSS variable per animation frame
 * during pointer drag, supports double-click reset, and provides an optional fold tab.
 */
export function Splitter({
  containerRef,
  cssVar,
  axis,
  direction,
  valuePx,
  defaultPx,
  minPx,
  maxPx,
  label,
  open = true,
  onToggleOpen,
  foldArrows,
  onCommit,
}: SplitterProps) {
  const drag = useRef<{ pointerId: number; origin: number; start: number; next: number } | null>(null)
  const frame = useRef<number | null>(null)
  const folded = open === false

  const write = (px: number) => containerRef.current?.style.setProperty(cssVar, `${px}px`)
  const cancelFrame = () => {
    if (frame.current !== null) cancelAnimationFrame(frame.current)
    frame.current = null
  }
  useEffect(() => cancelFrame, [])

  const onPointerDown = (event: PointerEvent<HTMLDivElement>) => {
    if (event.button !== 0 || folded) return
    event.preventDefault()
    event.currentTarget.setPointerCapture(event.pointerId)
    event.currentTarget.dataset.dragging = 'true'
    document.documentElement.dataset.resizing = axis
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
    delete document.documentElement.dataset.resizing
    write(state.next)
    if (state.next !== state.start) onCommit(state.next)
  }

  const reset = () => {
    if (defaultPx === undefined) return
    const next = clampPanelSize(defaultPx, minPx, maxPx)
    write(next)
    onCommit(next)
  }

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const grow = axis === 'x' ? 'ArrowRight' : 'ArrowDown'
    const shrink = axis === 'x' ? 'ArrowLeft' : 'ArrowUp'
    if (event.key === 'Enter' && defaultPx !== undefined) {
      event.preventDefault()
      reset()
      return
    }
    if (event.key !== grow && event.key !== shrink) return
    event.preventDefault()
    const step = (event.shiftKey ? 64 : 16) * (event.key === grow ? direction : -direction)
    const next = clampPanelSize(valuePx + step, minPx, maxPx)
    write(next)
    onCommit(next)
  }

  return (
    <div className={`op-splitter-wrap op-splitter-wrap-${axis}`} data-folded={folded || undefined}>
      {!folded && (
        <div
          className={`op-splitter op-splitter-${axis}`}
          role="separator"
          tabIndex={0}
          aria-label={label}
          title={`${label}: drag to resize, double-click to reset`}
          aria-orientation={axis === 'x' ? 'vertical' : 'horizontal'}
          aria-valuenow={valuePx}
          aria-valuemin={minPx}
          aria-valuemax={maxPx}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={finish}
          onPointerCancel={finish}
          onLostPointerCapture={finish}
          onDoubleClick={reset}
          onKeyDown={onKeyDown}
        >
          <i className="op-splitter-pill" aria-hidden="true" />
        </div>
      )}
      {onToggleOpen && foldArrows && (
        <button
          type="button"
          className="op-splitter-fold"
          aria-expanded={!folded}
          aria-label={`${folded ? 'Show' : 'Hide'} ${label}`}
          title={`${folded ? 'Show' : 'Hide'} ${label}`}
          onClick={() => onToggleOpen(folded)}
        >
          {foldArrows[folded ? 1 : 0]}
        </button>
      )}
    </div>
  )
}

export default Splitter
