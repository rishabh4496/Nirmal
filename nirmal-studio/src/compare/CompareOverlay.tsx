/**
 * A/B split-curtain and optical magnifier loupe. Both track the pointer by writing CSS
 * variables inside requestAnimationFrame; React renders only when the compared images change.
 * Must be mounted directly inside the `.op-viewport` element.
 */
import { useEffect, useRef, type KeyboardEvent, type PointerEvent as ReactPointerEvent } from 'react'
import type { ComparePairProjection } from '../lib/compareRuns'
import { stageStore, useStageStore } from '../stores'
import type { ViewportController } from '../stage/viewport'
import { ensureStageStyles } from '../stage/baseStyles'

const LENS_PX = 170
const LENS_GAP = 22

export interface CompareOverlayProps {
  viewport?: ViewportController
  pair?: ComparePairProjection
  mediaWidth?: number
  mediaHeight?: number
  getSource?: () => HTMLVideoElement | HTMLImageElement | null
}

const clamp01 = (value: number) => Math.min(1, Math.max(0, value))

function useImage(url: string | null) {
  const ref = useRef<HTMLImageElement | null>(null)
  useEffect(() => {
    if (!url) {
      ref.current = null
      return
    }
    const image = new Image()
    image.onload = () => { ref.current = image }
    image.src = url
  }, [url])
  return ref
}

export function CompareOverlay({
  viewport, pair, mediaWidth = 0, mediaHeight = 0, getSource,
}: CompareOverlayProps) {
  ensureStageStyles()
  const split = useStageStore((s) => s.compareEnabled)
  const loupe = useStageStore((s) => s.loupeEnabled)
  const rootRef = useRef<HTMLDivElement>(null)
  const dividerRef = useRef<HTMLDivElement>(null)
  const lensRef = useRef<HTMLDivElement>(null)
  const leftCanvas = useRef<HTMLCanvasElement>(null)
  const rightCanvas = useRef<HTMLCanvasElement>(null)
  const dragging = useRef(false)
  const splitValue = useRef(stageStore.getState().splitCurtainX)
  const splitFrame = useRef(0)
  const leftUrl = pair?.leftUrl ?? null
  const rightUrl = pair?.rightUrl ?? null
  const leftImage = useImage(leftUrl)
  const rightImage = useImage(rightUrl)
  const urls = useRef({ leftUrl, rightUrl })
  urls.current = { leftUrl, rightUrl }

  const paintSplit = (value: number) => {
    splitValue.current = clamp01(value)
    if (splitFrame.current) return
    splitFrame.current = requestAnimationFrame(() => {
      splitFrame.current = 0
      rootRef.current?.style.setProperty('--op-split-x', `${splitValue.current * 100}%`)
      dividerRef.current?.setAttribute('aria-valuenow', String(Math.round(splitValue.current * 100)))
    })
  }
  const commitSplit = () => stageStore.setState({ splitCurtainX: splitValue.current })

  useEffect(() => {
    paintSplit(stageStore.getState().splitCurtainX)
    const unsubscribe = stageStore.subscribe((state, prev) => {
      if (state.splitCurtainX !== prev.splitCurtainX) paintSplit(state.splitCurtainX)
    })
    return () => {
      unsubscribe()
      cancelAnimationFrame(splitFrame.current)
      splitFrame.current = 0
    }
  }, [split])

  useEffect(() => {
    const host = rootRef.current?.parentElement
    const lens = lensRef.current
    if (!loupe || !host || !lens || !viewport) return
    let raf = 0
    let inside = false
    let x = 0
    let y = 0

    const draw = (canvas: HTMLCanvasElement | null, image: CanvasImageSource | null, u: number, v: number) => {
      const context = canvas?.getContext('2d')
      if (!canvas || !context) return
      const dpr = window.devicePixelRatio || 1
      const size = Math.round(LENS_PX * dpr)
      if (canvas.width !== size) canvas.width = canvas.height = size
      context.clearRect(0, 0, size, size)
      if (!image) return
      const element = image as HTMLVideoElement & HTMLImageElement
      const imageW = element.videoWidth || element.naturalWidth
      const imageH = element.videoHeight || element.naturalHeight
      const view = viewport.get()
      if (!imageW || !imageH || !view.mediaW) return
      const magnification = Math.max(1, view.zoom) * stageStore.getState().loupeZoom
      const patchW = (size / magnification) * (imageW / view.mediaW)
      const patchH = (size / magnification) * (imageH / view.mediaH)
      context.imageSmoothingEnabled = false
      context.drawImage(image, u * imageW - patchW / 2, v * imageH - patchH / 2, patchW, patchH, 0, 0, size, size)
    }

    const render = () => {
      if (!inside) {
        raf = 0
        return
      }
      const view = viewport.get()
      const scale = view.zoom / (window.devicePixelRatio || 1)
      const width = lens.offsetWidth
      const height = lens.offsetHeight
      const left = x + LENS_GAP + width > host.clientWidth ? x - LENS_GAP - width : x + LENS_GAP
      const top = y + LENS_GAP + height > host.clientHeight ? y - LENS_GAP - height : y + LENS_GAP
      lens.style.setProperty('--op-loupe-x', `${left}px`)
      lens.style.setProperty('--op-loupe-y', `${top}px`)
      lens.style.opacity = '1'
      const u = (x - view.panX) / (scale * view.mediaW)
      const v = (y - view.panY) / (scale * view.mediaH)
      const source = getSource?.() ?? null
      draw(leftCanvas.current, urls.current.leftUrl ? leftImage.current : source, u, v)
      draw(rightCanvas.current, urls.current.rightUrl ? rightImage.current : source, u, v)
      raf = requestAnimationFrame(render)
    }
    const onMove = (event: PointerEvent) => {
      const rect = host.getBoundingClientRect()
      x = event.clientX - rect.left
      y = event.clientY - rect.top
      inside = true
      if (!raf) raf = requestAnimationFrame(render)
    }
    const onLeave = () => {
      inside = false
      lens.style.opacity = '0'
      if (host.clientWidth && host.clientHeight) {
        stageStore.setState({ loupeX: clamp01(x / host.clientWidth), loupeY: clamp01(y / host.clientHeight) })
      }
    }
    host.addEventListener('pointermove', onMove)
    host.addEventListener('pointerleave', onLeave)
    return () => {
      inside = false
      cancelAnimationFrame(raf)
      host.removeEventListener('pointermove', onMove)
      host.removeEventListener('pointerleave', onLeave)
    }
  }, [loupe, viewport, getSource])

  const fromPointer = (event: ReactPointerEvent) => {
    const rect = rootRef.current?.getBoundingClientRect()
    if (rect?.width) paintSplit((event.clientX - rect.left) / rect.width)
  }
  const onKeyDown = (event: KeyboardEvent) => {
    const step = event.shiftKey ? 0.1 : 0.02
    if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return
    event.preventDefault()
    paintSplit(splitValue.current + (event.key === 'ArrowLeft' ? -step : step))
    commitSplit()
  }
  const release = () => {
    if (!dragging.current) return
    dragging.current = false
    commitSplit()
  }

  const layer = (url: string | null) => url && (
    <div className="op-world" style={{ width: mediaWidth, height: mediaHeight }}>
      <img className="op-layer" src={url} alt="" draggable={false} />
    </div>
  )

  return (
    <div ref={rootRef} className="op-compare-overlay" data-testid="compare-overlay">
      {split && pair && (
        <>
          {leftUrl && <div className="op-compare-side" data-side="left">{layer(leftUrl)}</div>}
          <div className="op-compare-side" data-side="right">{layer(rightUrl)}</div>
          <span className="op-glass op-side-label" style={{ left: 8 }}>
            {pair.leftLabel}
          </span>
          <span className="op-glass op-side-label" style={{ right: 8 }}>
            {rightUrl ? pair.rightLabel : `${pair.rightLabel} (pending)`}
          </span>
          <div className="op-divider-track">
            <div
              ref={dividerRef}
              className="op-divider"
              data-op-chrome
              role="slider"
              tabIndex={0}
              aria-label="Comparison split position"
              aria-valuemin={0}
              aria-valuemax={100}
              onPointerDown={(event) => {
                if (event.button !== 0) return
                dragging.current = true
                event.currentTarget.setPointerCapture(event.pointerId)
                fromPointer(event)
              }}
              onPointerMove={(event) => { if (dragging.current) fromPointer(event) }}
              onPointerUp={release}
              onLostPointerCapture={release}
              onKeyDown={onKeyDown}
            />
          </div>
        </>
      )}
      {loupe && (
        <div
          ref={lensRef}
          className="op-loupe op-glass"
          style={{ opacity: 0, transform: 'translate3d(var(--op-loupe-x, 0px), var(--op-loupe-y, 0px), 0)' }}
        >
          <figure>
            <canvas ref={leftCanvas} style={{ width: LENS_PX, height: LENS_PX }} />
            <figcaption>{leftUrl ? 'A' : 'Source'}</figcaption>
          </figure>
          <figure>
            <canvas ref={rightCanvas} style={{ width: LENS_PX, height: LENS_PX }} />
            <figcaption>{rightUrl ? (pair?.effectiveMode === 'snapshot_a_vs_b' ? 'B' : 'Restored') : 'Source'}</figcaption>
          </figure>
        </div>
      )}
    </div>
  )
}

export default CompareOverlay
