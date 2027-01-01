import { useEffect, useRef, useState, type CSSProperties } from 'react'
import {
  DEFAULT_OPTICAL_THEME,
  getOpticalTheme,
  getWorkflowModeAccent,
  shouldPauseOpticalScene,
  type OpticalScenePauseInput,
  type OpticalThemeId,
  type WorkflowMode,
  type WorkflowModeAccent,
} from './themes.ts'

export { shouldPauseOpticalScene, type OpticalScenePauseInput }

export interface SceneProps {
  theme?: OpticalThemeId
  workflowMode?: WorkflowMode
  isInferring?: boolean
  paused?: boolean
  className?: string
  style?: CSSProperties
}

const SPECTRAL_RGB: readonly (readonly [number, number, number])[] = [
  [34, 211, 238],
  [167, 139, 250],
  [245, 158, 11],
  [16, 185, 129],
]

const fract = (v: number) => v - Math.floor(v)
const rgba = (rgb: readonly [number, number, number], a: number) =>
  `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${a.toFixed(4)})`

const BOKEH_SEEDS = Array.from({ length: 14 }, (_, i) => {
  const n = i + 1
  return {
    x: fract(Math.sin(n * 127.1 + 311.7) * 43758.5453),
    y: fract(Math.sin(n * 269.5 + 183.3) * 43758.5453),
    ry: 0.045 + fract(Math.sin(n * 419.2) * 19531.3) * 0.11,
    aspect: 1.85 + fract(Math.sin(n * 113.7) * 9187.7) * 0.65,
    sx: 0.008 + fract(Math.sin(n * 73.1) * 4123.9) * 0.012,
    sy: 0.005 + fract(Math.sin(n * 91.3) * 6217.1) * 0.009,
    phase: fract(Math.sin(n * 57.9) * 2819.3) * Math.PI * 2,
    ci: i % SPECTRAL_RGB.length,
    alpha: 0.032 + fract(Math.sin(n * 31.7) * 7331.1) * 0.042,
  }
})

function drawVignette(ctx: CanvasRenderingContext2D, w: number, h: number, s: number, light = false) {
  const r = Math.hypot(w, h) * 0.64
  const g = ctx.createRadialGradient(w * 0.5, h * 0.46, r * 0.18, w * 0.5, h * 0.5, r)
  g.addColorStop(0, light ? 'rgba(255,255,255,0.22)' : 'rgba(0,0,0,0)')
  g.addColorStop(1, light ? `rgba(182,196,214,${s.toFixed(3)})` : `rgba(0,0,0,${s.toFixed(3)})`)
  ctx.fillStyle = g
  ctx.fillRect(0, 0, w, h)
}

function drawPrismCaustics(ctx: CanvasRenderingContext2D, w: number, h: number, t: number, accent: WorkflowModeAccent) {
  ctx.fillStyle = '#090A0D'
  ctx.fillRect(0, 0, w, h)
  ctx.save()
  ctx.globalCompositeOperation = 'screen'
  const baseAngle = -0.34 + Math.sin(t * 0.18) * 0.05
  SPECTRAL_RGB.forEach((rgb, i) => {
    const p = t * (0.22 + i * 0.04) + i * 1.55
    const cx = w * (0.22 + i * 0.2 + Math.sin(p) * 0.06)
    const cy = h * (0.34 + (i % 2) * 0.28 + Math.cos(p * 0.8) * 0.07)
    const rx = Math.max(w, h) * (0.36 + (i % 2) * 0.09)
    const ry = Math.max(w, h) * 0.12
    const peak = rgb[0] === accent.rgb[0] && rgb[1] === accent.rgb[1] ? 0.16 : 0.085
    ctx.save()
    ctx.translate(cx, cy)
    ctx.rotate(baseAngle + (i - 1.5) * 0.08 + Math.sin(p * 0.6) * 0.04)
    ctx.scale(1, ry / rx)
    const g = ctx.createRadialGradient(0, 0, 0, 0, 0, rx)
    g.addColorStop(0, rgba(rgb, peak))
    g.addColorStop(0.45, rgba(rgb, peak * 0.42))
    g.addColorStop(1, rgba(rgb, 0))
    ctx.fillStyle = g
    ctx.beginPath()
    ctx.arc(0, 0, rx, 0, Math.PI * 2)
    ctx.fill()
    ctx.restore()
  })
  const sheet = ctx.createLinearGradient(0, h * 0.15, w, h * 0.72)
  sheet.addColorStop(0, 'rgba(255,255,255,0)')
  sheet.addColorStop(0.48, rgba(accent.rgb, 0.045))
  sheet.addColorStop(0.52, 'rgba(255,255,255,0.032)')
  sheet.addColorStop(1, 'rgba(255,255,255,0)')
  ctx.fillStyle = sheet
  ctx.fillRect(0, 0, w, h)
  ctx.restore()
  drawVignette(ctx, w, h, 0.42)
}

function drawAnamorphicBokeh(ctx: CanvasRenderingContext2D, w: number, h: number, t: number, accent: WorkflowModeAccent) {
  const bg = ctx.createLinearGradient(0, 0, 0, h)
  bg.addColorStop(0, '#090A0D')
  bg.addColorStop(1, '#0D1119')
  ctx.fillStyle = bg
  ctx.fillRect(0, 0, w, h)
  ctx.save()
  ctx.globalCompositeOperation = 'screen'
  const minDim = Math.min(w, h)
  for (let i = 0; i < BOKEH_SEEDS.length; i += 1) {
    const s = BOKEH_SEEDS[i]
    const cx = w * ((s.x + Math.sin(t * s.sx * 12 + s.phase) * 0.07 + 1) % 1)
    const cy = h * ((s.y + Math.cos(t * s.sy * 12 + s.phase) * 0.05 + 1) % 1)
    const ry = s.ry * minDim * 0.65
    const rgb = i % 3 === 0 ? accent.rgb : SPECTRAL_RGB[s.ci]
    ctx.save()
    ctx.translate(cx, cy)
    ctx.scale(s.aspect, 1)
    const g = ctx.createRadialGradient(0, 0, ry * 0.1, 0, 0, ry)
    g.addColorStop(0, rgba(rgb, s.alpha * 0.35))
    g.addColorStop(0.76, rgba(rgb, s.alpha))
    g.addColorStop(0.92, rgba(rgb, s.alpha * 1.15))
    g.addColorStop(1, rgba(rgb, 0))
    ctx.fillStyle = g
    ctx.beginPath()
    ctx.arc(0, 0, ry, 0, Math.PI * 2)
    ctx.fill()
    ctx.restore()
  }
  ;[0.3, 0.72].forEach((fy, idx) => {
    const y = h * (fy + Math.sin(t * 0.24 + idx * 2.4) * 0.05)
    const rgb = idx === 0 ? accent.rgb : SPECTRAL_RGB[1]
    const f = ctx.createLinearGradient(0, y, w, y)
    f.addColorStop(0, rgba(rgb, 0))
    f.addColorStop(0.38, rgba(rgb, 0.055))
    f.addColorStop(0.5, 'rgba(240,248,255,0.07)')
    f.addColorStop(0.62, rgba(rgb, 0.055))
    f.addColorStop(1, rgba(rgb, 0))
    ctx.fillStyle = f
    ctx.fillRect(0, y - 14, w, 28)
  })
  ctx.restore()
  drawVignette(ctx, w, h, 0.46)
}

function drawPixelDissolveLattice(ctx: CanvasRenderingContext2D, w: number, h: number, t: number, accent: WorkflowModeAccent) {
  ctx.fillStyle = '#090A0D'
  ctx.fillRect(0, 0, w, h)
  const cell = Math.max(24, Math.round(Math.min(w, h) / 26))
  const fx = w * (0.5 + Math.sin(t * 0.21) * 0.16)
  const fy = h * (0.48 + Math.cos(t * 0.17) * 0.13)
  const maxDist = Math.hypot(w, h) * 0.56
  for (let row = 0, rows = Math.ceil(h / cell) + 1; row < rows; row += 1) {
    for (let col = 0, cols = Math.ceil(w / cell) + 1; col < cols; col += 1) {
      const x = col * cell
      const y = row * cell
      const dist = Math.hypot(x + cell * 0.5 - fx, y + cell * 0.5 - fy) / maxDist
      const wave = 0.5 + 0.5 * Math.sin(col * 0.42 + row * 0.31 - t * 0.9)
      const seed = Math.abs((Math.sin(col * 12.9898 + row * 78.233) * 43758.5453) % 1)
      const d = Math.max(0, Math.min(1, dist * 1.15 - wave * 0.22))
      if (d > 0.34 && seed > 0.32) {
        const a = (d - 0.34) * 0.085
        ctx.fillStyle = seed > 0.84 ? rgba(accent.rgb, a * 1.15) : `rgba(148,163,184,${a.toFixed(4)})`
        ctx.fillRect(x + 1.5, y + 1.5, cell - 3, cell - 3)
      }
      if (d < 0.72) {
        const na = (1 - d) * 0.22
        ctx.fillStyle = d < 0.32 ? rgba(accent.rgb, na * 0.9) : `rgba(203,213,225,${(na * 0.45).toFixed(4)})`
        ctx.fillRect(x - 0.75, y - 0.75, 1.5, 1.5)
      }
    }
  }
  ctx.strokeStyle = rgba(accent.rgb, 0.045)
  ctx.lineWidth = 1
  ctx.beginPath()
  for (let x = 0; x <= w; x += cell * 2) { ctx.moveTo(x + 0.5, 0); ctx.lineTo(x + 0.5, h) }
  for (let y = 0; y <= h; y += cell * 2) { ctx.moveTo(0, y + 0.5); ctx.lineTo(w, y + 0.5) }
  ctx.stroke()
  drawVignette(ctx, w, h, 0.38)
}

function drawFrostedSilica(ctx: CanvasRenderingContext2D, w: number, h: number, t: number, accent: WorkflowModeAccent) {
  const base = ctx.createLinearGradient(0, 0, w, h)
  base.addColorStop(0, '#F3F5F8')
  base.addColorStop(0.55, '#EDF1F6')
  base.addColorStop(1, '#E7ECF2')
  ctx.fillStyle = base
  ctx.fillRect(0, 0, w, h)
  SPECTRAL_RGB.forEach((rgb, i) => {
    const p = t * (0.18 + i * 0.03) + i * 1.4
    const cx = w * (0.18 + i * 0.22 + Math.sin(p) * 0.06)
    const cy = h * (0.28 + (i % 2) * 0.4 + Math.cos(p * 0.75) * 0.08)
    const r = Math.max(w, h) * 0.42
    const g = ctx.createRadialGradient(cx, cy, 0, cx, cy, r)
    g.addColorStop(0, rgba(rgb, rgb[0] === accent.rgb[0] && rgb[1] === accent.rgb[1] ? 0.11 : 0.06))
    g.addColorStop(1, rgba(rgb, 0))
    ctx.fillStyle = g
    ctx.fillRect(0, 0, w, h)
  })
  drawVignette(ctx, w, h, 0.08, true)
}

function paintOpticalFrame(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  themeId: OpticalThemeId,
  accent: WorkflowModeAccent,
  t: number,
) {
  if (themeId === 'prism-caustics') return drawPrismCaustics(ctx, w, h, t, accent)
  if (themeId === 'anamorphic-bokeh') return drawAnamorphicBokeh(ctx, w, h, t, accent)
  if (themeId === 'pixel-dissolve-lattice') return drawPixelDissolveLattice(ctx, w, h, t, accent)
  if (themeId === 'frosted-silica') return drawFrostedSilica(ctx, w, h, t, accent)
  ctx.fillStyle = '#090A0D'
  ctx.fillRect(0, 0, w, h)
  drawVignette(ctx, w, h, 0.28)
}

export function Scene({
  theme = DEFAULT_OPTICAL_THEME,
  workflowMode = 'demosaic',
  isInferring = false,
  paused = false,
  className,
  style,
}: SceneProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const resolvedTheme = getOpticalTheme(theme)
  const accent = getWorkflowModeAccent(workflowMode)
  const [documentHidden, setDocumentHidden] = useState(() =>
    typeof document !== 'undefined' ? document.hidden : false,
  )
  const [prefersReducedMotion, setPrefersReducedMotion] = useState(() =>
    typeof window !== 'undefined' && typeof window.matchMedia === 'function'
      ? window.matchMedia('(prefers-reduced-motion: reduce)').matches
      : false,
  )
  const shouldPause = shouldPauseOpticalScene({
    isInferring,
    paused,
    documentHidden,
    prefersReducedMotion,
    theme: resolvedTheme.id,
  })

  useEffect(() => {
    if (typeof document === 'undefined') return
    const onVisibility = () => setDocumentHidden(document.hidden)
    document.addEventListener('visibilitychange', onVisibility)
    return () => document.removeEventListener('visibilitychange', onVisibility)
  }, [])

  useEffect(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return
    const mql = window.matchMedia('(prefers-reduced-motion: reduce)')
    const onChange = (e: MediaQueryListEvent | MediaQueryList) => setPrefersReducedMotion(Boolean(e.matches))
    onChange(mql)
    if (typeof mql.addEventListener === 'function') {
      mql.addEventListener('change', onChange)
      return () => mql.removeEventListener('change', onChange)
    }
    mql.addListener(onChange)
    return () => mql.removeListener(onChange)
  }, [])

  useEffect(() => {
    const canvas = canvasRef.current
    const ctx = canvas?.getContext('2d', { alpha: false })
    if (!canvas || !ctx) return
    let rafId: number | null = null
    let disposed = false
    let width = 1
    let height = 1
    const startMs = typeof performance !== 'undefined' ? performance.now() : Date.now()
    const stopLoop = () => {
      if (rafId !== null) { cancelAnimationFrame(rafId); rafId = null }
    }
    const syncAndPaint = (elapsedSec: number) => {
      const rect = canvas.getBoundingClientRect()
      width = Math.max(1, Math.round(rect.width || window.innerWidth || 1))
      height = Math.max(1, Math.round(rect.height || window.innerHeight || 1))
      const dpr = Math.min(2, window.devicePixelRatio || 1)
      const pxW = Math.max(1, Math.round(width * dpr))
      const pxH = Math.max(1, Math.round(height * dpr))
      if (canvas.width !== pxW || canvas.height !== pxH) { canvas.width = pxW; canvas.height = pxH }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      paintOpticalFrame(ctx, width, height, resolvedTheme.id, accent, elapsedSec)
    }
    syncAndPaint(0)
    const onResize = () => {
      const now = typeof performance !== 'undefined' ? performance.now() : Date.now()
      syncAndPaint(shouldPause ? 0 : (now - startMs) * 0.001)
    }
    const ro = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(onResize) : null
    ro?.observe(canvas)
    window.addEventListener('resize', onResize)
    if (!shouldPause) {
      const tick = (nowMs: number) => {
        if (disposed) return
        paintOpticalFrame(ctx, width, height, resolvedTheme.id, accent, (nowMs - startMs) * 0.001)
        rafId = requestAnimationFrame(tick)
      }
      rafId = requestAnimationFrame(tick)
    }
    return () => { disposed = true; stopLoop(); ro?.disconnect(); window.removeEventListener('resize', onResize) }
  }, [accent, resolvedTheme.id, shouldPause])

  return (
    <div
      aria-hidden="true"
      className={className}
      data-optical-theme={resolvedTheme.id}
      data-optical-mode={accent.mode}
      data-optical-paused={shouldPause ? 'true' : 'false'}
      style={{ position: 'fixed', inset: 0, zIndex: 0, pointerEvents: 'none', overflow: 'hidden', backgroundColor: resolvedTheme.surfaceBg, ...style }}
    >
      <canvas ref={canvasRef} style={{ display: 'block', width: '100%', height: '100%' }} />
    </div>
  )
}

export default Scene
