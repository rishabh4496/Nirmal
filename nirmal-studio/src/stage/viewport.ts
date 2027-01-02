/**
 * Transient pan/zoom controller. Gesture updates write CSS variables on the viewport node
 * inside requestAnimationFrame; React never re-renders while the view moves.
 * `zoom` is device pixels per source pixel, so 1 means a true 1:1 inspection view.
 */
import { stageStore } from '../stores/index.ts'
import type { ZoomPreset } from '../contracts/opticalStudioContract.ts'

const MAX_ZOOM = 32
const COMMIT_DELAY_MS = 160
/** A press must travel this far before a drag leaves the Fit preset, so a click never moves the view. */
export const FIT_DRAG_THRESHOLD_PX = 4
/** Lines and pages in wheel events, converted to pixels (the usual browser values). */
const WHEEL_LINE_PX = 16

/**
 * Magnification of the Loupe, in device pixels per source pixel. `viewZoom` is the on-screen scale
 * of the displayed image, so the result is `loupeZoom` times the displayed image at any view zoom.
 */
export function loupeMagnification(viewZoom: number, loupeZoom: number): number {
  return Math.max(1e-6, viewZoom) * loupeZoom
}

/** Converts a wheel delta to pixels, so line-based and page-based mice zoom at the same rate. */
export function normalizeWheelDeltaY(deltaY: number, deltaMode: number, pageHeightPx: number): number {
  if (!Number.isFinite(deltaY)) return 0
  if (deltaMode === 1) return deltaY * WHEEL_LINE_PX
  if (deltaMode === 2) return deltaY * Math.max(1, pageHeightPx)
  return deltaY
}

/** True once a pointer has moved far enough from where it was pressed to count as a drag. */
export function exceedsDragThreshold(dx: number, dy: number): boolean {
  return Math.hypot(dx, dy) > FIT_DRAG_THRESHOLD_PX
}

/** Whether any viewport is holding Space to pan. Read by keyboard shortcuts that also use Space. */
let spaceHeldNow = false
export function isViewportSpaceHeld(): boolean {
  return spaceHeldNow
}

export interface ViewportSnapshot {
  panX: number
  panY: number
  zoom: number
  preset: ZoomPreset
  viewW: number
  viewH: number
  mediaW: number
  mediaH: number
}

export interface ViewportController {
  attach: (element: HTMLElement) => () => void
  element: () => HTMLElement | null
  get: () => ViewportSnapshot
  setMediaSize: (width: number, height: number) => void
  applyPreset: (preset: ZoomPreset) => void
  subscribe: (listener: (snapshot: ViewportSnapshot) => void) => () => void
}

const pixelRatio = () => (typeof window === 'undefined' ? 1 : window.devicePixelRatio || 1)

export function createViewport(): ViewportController {
  const view: ViewportSnapshot = {
    panX: 0, panY: 0, zoom: 1, preset: 'fit', viewW: 0, viewH: 0, mediaW: 0, mediaH: 0,
  }
  const listeners = new Set<(snapshot: ViewportSnapshot) => void>()
  let node: HTMLElement | null = null
  let frame = 0
  let commitTimer = 0

  const apply = () => {
    frame = 0
    if (!node) return
    const scale = view.zoom / pixelRatio()
    node.style.setProperty('--op-pan-x', `${view.panX}px`)
    node.style.setProperty('--op-pan-y', `${view.panY}px`)
    node.style.setProperty('--op-scale', String(scale))
    node.style.setProperty('--op-inv-scale', String(1 / scale))
    node.toggleAttribute('data-pixelated', view.zoom >= 2)
    for (const listener of listeners) listener(view)
  }

  const invalidate = (commit = true) => {
    if (!frame) frame = requestAnimationFrame(apply)
    if (!commit) return
    window.clearTimeout(commitTimer)
    commitTimer = window.setTimeout(() => {
      const { zoom, preset, panX, panY } = view
      stageStore.setState({ zoom, zoomPreset: preset, panX, panY })
    }, COMMIT_DELAY_MS)
  }

  const fitZoom = () => {
    if (!view.mediaW || !view.mediaH || !view.viewW || !view.viewH) return 1
    return Math.min(view.viewW / view.mediaW, view.viewH / view.mediaH) * pixelRatio()
  }

  const center = () => {
    const scale = view.zoom / pixelRatio()
    view.panX = (view.viewW - view.mediaW * scale) / 2
    view.panY = (view.viewH - view.mediaH * scale) / 2
  }

  const zoomAt = (nextZoom: number, x: number, y: number) => {
    const clamped = Math.min(MAX_ZOOM, Math.max(Math.min(0.05, fitZoom() / 2), nextZoom))
    const ratio = clamped / view.zoom
    view.panX = x - (x - view.panX) * ratio
    view.panY = y - (y - view.panY) * ratio
    view.zoom = clamped
    view.preset = clamped < 1.5 ? 1 : clamped < 3 ? 2 : 4
    invalidate()
  }

  const applyPreset = (preset: ZoomPreset) => {
    if (preset === 'fit') {
      view.zoom = fitZoom()
      center()
    } else {
      zoomAt(preset, view.viewW / 2, view.viewH / 2)
    }
    view.preset = preset
    invalidate()
  }

  const attach = (element: HTMLElement) => {
    node = element
    const pointers = new Map<number, { x: number; y: number }>()
    let spaceHeld = false
    let hovering = false
    let panId: number | null = null
    let panStart: { x: number; y: number } | null = null
    const setSpaceHeld = (next: boolean) => {
      spaceHeld = next
      spaceHeldNow = next
    }

    const local = (event: MouseEvent) => {
      const rect = element.getBoundingClientRect()
      return { x: event.clientX - rect.left, y: event.clientY - rect.top }
    }
    const isChrome = (target: EventTarget | null) =>
      target instanceof Element && target.closest('[data-op-chrome]') !== null
    const isControl = (target: EventTarget | null) =>
      target instanceof Element && target.closest('input,textarea,select,button,[contenteditable]') !== null

    const onWheel = (event: WheelEvent) => {
      if (isChrome(event.target)) return
      event.preventDefault()
      const { x, y } = local(event)
      const deltaY = normalizeWheelDeltaY(event.deltaY, event.deltaMode, element.clientHeight)
      zoomAt(view.zoom * Math.exp(-deltaY * (event.ctrlKey ? 0.01 : 0.0015)), x, y)
    }
    const onDown = (event: PointerEvent) => {
      if (isChrome(event.target)) return
      if (event.pointerType === 'touch') pointers.set(event.pointerId, local(event))
      const pan = event.button === 1 || (event.button === 0 && spaceHeld) || pointers.size === 2
      if (!pan) return
      event.preventDefault()
      event.stopPropagation()
      panId = event.pointerId
      const origin = local(event)
      panStart = origin
      pointers.set(event.pointerId, origin)
      element.setPointerCapture(event.pointerId)
      element.setAttribute('data-panning', '')
    }
    const onMove = (event: PointerEvent) => {
      const previous = pointers.get(event.pointerId)
      if (!previous) return
      const next = local(event)
      const other = [...pointers.entries()].find(([id]) => id !== event.pointerId)?.[1]
      pointers.set(event.pointerId, next)
      if (other) {
        const before = Math.hypot(previous.x - other.x, previous.y - other.y)
        const after = Math.hypot(next.x - other.x, next.y - other.y)
        if (before > 0) zoomAt(view.zoom * (after / before), (next.x + other.x) / 2, (next.y + other.y) / 2)
      } else if (panId === event.pointerId) {
        // Fit stays put until the press has travelled past the threshold, so a click is not a pan.
        if (view.preset === 'fit') {
          const travelled = panStart ? exceedsDragThreshold(next.x - panStart.x, next.y - panStart.y) : false
          if (!travelled) return
          view.preset = 1
        }
        view.panX += next.x - previous.x
        view.panY += next.y - previous.y
        invalidate()
      }
    }
    const onUp = (event: PointerEvent) => {
      pointers.delete(event.pointerId)
      if (panId === event.pointerId) {
        panId = null
        panStart = null
        element.removeAttribute('data-panning')
      }
    }
    const onEnter = () => { hovering = true }
    const onLeave = () => { hovering = false }
    const onKey = (event: KeyboardEvent) => {
      if (event.code !== 'Space') return
      if (event.type === 'keyup') {
        setSpaceHeld(false)
      } else if (hovering && !isControl(event.target)) {
        event.preventDefault()
        setSpaceHeld(true)
      }
    }
    const onBlur = () => setSpaceHeld(false)

    const observer = new ResizeObserver(() => {
      const nextW = element.clientWidth
      const nextH = element.clientHeight
      if (nextW === view.viewW && nextH === view.viewH) return
      view.viewW = nextW
      view.viewH = nextH
      if (view.preset === 'fit') {
        view.zoom = fitZoom()
        center()
      }
      apply()
    })
    observer.observe(element)
    const unsubscribeStore = stageStore.subscribe((state, prev) => {
      if (state.zoomPreset !== prev.zoomPreset && state.zoomPreset !== view.preset) applyPreset(state.zoomPreset)
    })
    element.addEventListener('wheel', onWheel, { passive: false })
    element.addEventListener('pointerdown', onDown, true)
    element.addEventListener('pointermove', onMove)
    element.addEventListener('pointerup', onUp)
    element.addEventListener('pointercancel', onUp)
    element.addEventListener('pointerenter', onEnter)
    element.addEventListener('pointerleave', onLeave)
    window.addEventListener('keydown', onKey)
    window.addEventListener('keyup', onKey)
    window.addEventListener('blur', onBlur)

    return () => {
      observer.disconnect()
      unsubscribeStore()
      element.removeEventListener('wheel', onWheel)
      element.removeEventListener('pointerdown', onDown, true)
      element.removeEventListener('pointermove', onMove)
      element.removeEventListener('pointerup', onUp)
      element.removeEventListener('pointercancel', onUp)
      element.removeEventListener('pointerenter', onEnter)
      element.removeEventListener('pointerleave', onLeave)
      window.removeEventListener('keydown', onKey)
      window.removeEventListener('keyup', onKey)
      window.removeEventListener('blur', onBlur)
      cancelAnimationFrame(frame)
      window.clearTimeout(commitTimer)
      setSpaceHeld(false)
      frame = 0
      node = null
    }
  }

  return {
    attach,
    element: () => node,
    get: () => view,
    setMediaSize(width, height) {
      if (width === view.mediaW && height === view.mediaH) return
      view.mediaW = width
      view.mediaH = height
      applyPreset('fit')
    },
    applyPreset,
    subscribe(listener) {
      listeners.add(listener)
      return () => {
        listeners.delete(listener)
      }
    },
  }
}
