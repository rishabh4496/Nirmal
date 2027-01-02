import { useEffect, useRef, useState, type CSSProperties } from 'react'
import * as THREE from 'three'
import { useStageStore } from '../stores/stageStore.ts'
import { scenePrefsActions, useScenePrefs, type SceneEffectId } from './scenePrefsStore.ts'
import {
  DEFAULT_OPTICAL_THEME,
  getOpticalTheme,
  getWorkflowModeAccent,
  shouldPauseOpticalScene,
  type OpticalScenePauseInput,
  type OpticalThemeId,
  type WorkflowMode,
} from './themes.ts'
import { createThreeSceneEffect, type ThreeEffectHandle } from './threeEffects.ts'

export { shouldPauseOpticalScene, type OpticalScenePauseInput }

export interface SceneProps {
  theme?: OpticalThemeId
  workflowMode?: WorkflowMode
  effectOverride?: SceneEffectId
  isInferring?: boolean
  paused?: boolean
  className?: string
  style?: CSSProperties
}

const MODE_SECONDARY_HEX: Readonly<Record<WorkflowMode, string>> = {
  demosaic: '#a78bfa',
  deblur: '#22d3ee',
  upscale: '#22d3ee',
  convert_subtitles: '#22d3ee',
}

/** Three.js objects for one backdrop effect. They live as long as the effect and Lite mode stay unchanged. */
interface SceneGraphics {
  renderer: THREE.WebGLRenderer | null
  scene: THREE.Scene | null
  camera: THREE.PerspectiveCamera | null
  effect: ThreeEffectHandle | null
}

/** Values the frame loop reads each tick; changing them updates uniforms without rebuilding the renderer. */
interface ScenePaintParams {
  speed: number
  hasMedia: boolean
  accentHex: string
  hotHex: string
  bgHex: string
  isLight: boolean
  quietStrength: number
}

function draw2dFallback(
  canvas: HTMLCanvasElement,
  bgHex: string,
  accentHex: string,
  hotHex: string,
  isLight: boolean,
  t: number,
): void {
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  const w = canvas.width || 1, h = canvas.height || 1
  ctx.fillStyle = bgHex
  ctx.fillRect(0, 0, w, h)
  const cx = w * (0.5 + Math.sin(t * 0.25) * 0.14)
  const cy = h * (0.45 + Math.cos(t * 0.2) * 0.12)
  const r = Math.max(w, h) * 0.52
  const g1 = ctx.createRadialGradient(cx, cy, 0, cx, cy, r)
  g1.addColorStop(0, `${accentHex}${isLight ? '22' : '2c'}`)
  g1.addColorStop(0.55, `${hotHex}${isLight ? '12' : '18'}`)
  g1.addColorStop(1, 'rgba(0,0,0,0)')
  ctx.fillStyle = g1
  ctx.fillRect(0, 0, w, h)
}

export function Scene({
  theme = DEFAULT_OPTICAL_THEME,
  workflowMode = 'demosaic',
  effectOverride,
  isInferring = false,
  paused = false,
  className,
  style,
}: SceneProps) {
  const hostRef = useRef<HTMLDivElement | null>(null)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const pointerRef = useRef({ x: 0, y: 0, sx: 0, sy: 0 })
  const graphicsRef = useRef<SceneGraphics | null>(null)
  const paramsRef = useRef<ScenePaintParams | null>(null)
  const repaintRef = useRef<(() => void) | null>(null)
  const resolvedTheme = getOpticalTheme(theme)
  const accent = getWorkflowModeAccent(workflowMode)
  const hotHex = MODE_SECONDARY_HEX[accent.mode]
  const prefsEffect = useScenePrefs((s) => s.effect)
  const speed = useScenePrefs((s) => s.speed)
  const strength = useScenePrefs((s) => s.strength)
  const liteMode = useScenePrefs((s) => s.liteMode)
  const hasMedia = useStageStore((s) => s.activeMedia !== null)
  const activeEffect = effectOverride ?? prefsEffect
  const isLight = resolvedTheme.colorScheme === 'light'
  const quietStrength = resolvedTheme.id === 'reference-obsidian' ? strength * 0.42 : strength

  const [documentHidden, setDocumentHidden] = useState(() =>
    typeof document !== 'undefined' ? document.hidden : false,
  )
  const [prefersReducedMotion, setPrefersReducedMotion] = useState(() =>
    typeof window !== 'undefined' && typeof window.matchMedia === 'function'
      ? window.matchMedia('(prefers-reduced-motion: reduce)').matches
      : false,
  )

  useEffect(() => {
    scenePrefsActions.syncThemeDefaultEffect(resolvedTheme.id)
  }, [resolvedTheme.id])

  const shouldPause = shouldPauseOpticalScene({
    isInferring,
    paused: paused || liteMode,
    documentHidden,
    prefersReducedMotion,
    theme: resolvedTheme.id,
  })

  // Runs on every render, before the effects below, so the frame loop always sees the latest sliders and theme.
  useEffect(() => {
    paramsRef.current = {
      speed, hasMedia, isLight, quietStrength,
      accentHex: accent.hex, hotHex, bgHex: resolvedTheme.surfaceBg,
    }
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
    if (typeof window === 'undefined' || shouldPause) return
    const onMove = (event: PointerEvent) => {
      const w = Math.max(1, window.innerWidth)
      const h = Math.max(1, window.innerHeight)
      pointerRef.current.x = (event.clientX / w) * 2 - 1
      pointerRef.current.y = (event.clientY / h) * 2 - 1
    }
    window.addEventListener('pointermove', onMove, { passive: true })
    return () => window.removeEventListener('pointermove', onMove)
  }, [shouldPause])

  // The WebGL context is built once per backdrop effect and Lite mode. Speed, strength, theme and media
  // only change uniforms through paramsRef, so dragging a slider never recreates the renderer.
  useEffect(() => {
    const host = hostRef.current
    if (!host || liteMode || typeof document === 'undefined') {
      canvasRef.current = null
      graphicsRef.current = null
      return undefined
    }
    const canvas = document.createElement('canvas')
    canvas.style.cssText = 'display:block;width:100%;height:100%'
    host.appendChild(canvas)
    canvasRef.current = canvas
    const graphics: SceneGraphics = { renderer: null, scene: null, camera: null, effect: null }
    let renderer: THREE.WebGLRenderer | null = null
    try {
      renderer = new THREE.WebGLRenderer({
        canvas,
        antialias: false,
        alpha: true,
        powerPreference: 'low-power',
      })
      renderer.setPixelRatio(Math.min(1.5, window.devicePixelRatio || 1))
      const scene = new THREE.Scene()
      const camera = new THREE.PerspectiveCamera(40, 16 / 9, 0.5, 140)
      camera.position.set(0, 0, 30)
      const effect = createThreeSceneEffect(activeEffect)
      scene.add(effect.group)
      Object.assign(graphics, { renderer, scene, camera, effect })
    } catch {
      renderer?.forceContextLoss()
      renderer?.dispose()
      canvas.remove()
      const fallback = document.createElement('canvas')
      fallback.style.cssText = 'display:block;width:100%;height:100%'
      host.appendChild(fallback)
      canvasRef.current = fallback
      graphics.renderer = null
    }
    graphicsRef.current = graphics
    let appliedDpr = window.devicePixelRatio || 1 // W6-UI-11: follow DPR changes, same 1.5 cap as setup
    const onDprChange = () => {
      if ((window.devicePixelRatio || 1) === appliedDpr) return
      appliedDpr = window.devicePixelRatio || 1
      renderer?.setPixelRatio(Math.min(1.5, appliedDpr))
    }
    window.addEventListener('resize', onDprChange)
    return () => {
      window.removeEventListener('resize', onDprChange)
      const activeCanvas = canvasRef.current
      canvasRef.current = null
      graphicsRef.current = null
      graphics.effect?.dispose()
      graphics.renderer?.forceContextLoss()
      graphics.renderer?.dispose()
      activeCanvas?.remove()
    }
  }, [activeEffect, liteMode])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return undefined
    let rafId: number | null = null
    let disposed = false
    let lastPaintMs = 0
    // Size last applied to the renderer. Starts at 0 so a freshly built renderer always gets its first setSize.
    let lastW = 0
    let lastH = 0
    const startMs = typeof performance !== 'undefined' ? performance.now() : Date.now()

    const paint = (elapsedSec: number) => {
      const params = paramsRef.current
      if (!params) return
      const rect = canvas.getBoundingClientRect()
      const w = Math.max(1, Math.round(rect.width || window.innerWidth || 1))
      const h = Math.max(1, Math.round(rect.height || window.innerHeight || 1))
      const gfx = graphicsRef.current
      if (gfx?.renderer && gfx.scene && gfx.camera && gfx.effect) {
        // Resize only on a real change: the loop runs at up to 30 fps and setSize reallocates the drawing buffer.
        if (w !== lastW || h !== lastH) {
          lastW = w
          lastH = h
          gfx.renderer.setSize(w, h, false)
          gfx.camera.aspect = w / h
          gfx.camera.updateProjectionMatrix()
        }
        gfx.renderer.setClearColor(params.bgHex, 0)
        const p = pointerRef.current
        p.sx += (p.x - p.sx) * 0.08
        p.sy += (p.y - p.sy) * 0.08
        gfx.effect.update({
          time: elapsedSec * params.speed,
          pointerX: shouldPause ? 0.16 : p.sx,
          pointerY: shouldPause ? -0.1 : p.sy,
          accentHex: params.accentHex,
          hotHex: params.hotHex,
          bgHex: params.bgHex,
          isLight: params.isLight,
          strength: params.quietStrength,
          isQuiet: params.hasMedia,
        })
        gfx.renderer.render(gfx.scene, gfx.camera)
      } else if (!liteMode) {
        const dpr = Math.min(2, window.devicePixelRatio || 1)
        const bufferW = Math.max(1, Math.round(w * dpr)), bufferH = Math.max(1, Math.round(h * dpr))
        if (canvas.width !== bufferW) canvas.width = bufferW
        if (canvas.height !== bufferH) canvas.height = bufferH
        draw2dFallback(canvas, params.bgHex, params.accentHex, params.hotHex, params.isLight, elapsedSec)
      }
    }
    repaintRef.current = () => paint(2.4)

    // Paint an immediate sculpted frame (t=2.4s gives rich crystal/ribbon silhouette even when paused).
    paint(shouldPause ? 2.4 : 0)

    const onResize = () => {
      const now = typeof performance !== 'undefined' ? performance.now() : Date.now()
      paint(shouldPause ? 2.4 : (now - startMs) * 0.001)
    }
    const ro = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(onResize) : null
    ro?.observe(canvas)
    window.addEventListener('resize', onResize)

    if (!shouldPause) {
      // Cap background redraws at ~30 fps idle / 22 fps with media open (matching ReCast SlowFrames).
      const tick = (nowMs: number) => {
        if (disposed) return
        const minIntervalMs = paramsRef.current?.hasMedia ? 45 : 33
        if (nowMs - lastPaintMs >= minIntervalMs) {
          lastPaintMs = nowMs
          paint((nowMs - startMs) * 0.001)
        }
        rafId = requestAnimationFrame(tick)
      }
      rafId = requestAnimationFrame(tick)
    }

    return () => {
      disposed = true
      repaintRef.current = null
      if (rafId !== null) {
        cancelAnimationFrame(rafId)
        rafId = null
      }
      ro?.disconnect()
      window.removeEventListener('resize', onResize)
    }
  }, [activeEffect, liteMode, shouldPause])

  // A paused scene does not loop, so a slider or theme change repaints once to show the new value.
  useEffect(() => {
    if (shouldPause) repaintRef.current?.()
  }, [shouldPause, speed, strength, accent.hex, hotHex, resolvedTheme.id, hasMedia])

  const bgGradient = resolvedTheme.colorScheme === 'light'
    ? `radial-gradient(110% 90% at 75% 0%, rgba(34,211,238,0.12) 0%, ${resolvedTheme.surfaceBg} 55%, ${resolvedTheme.surfaceAlt} 100%)`
    : `radial-gradient(115% 92% at 72% 0%, ${accent.softRgba} 0%, ${resolvedTheme.surfaceAlt} 46%, ${resolvedTheme.surfaceBg} 100%)`

  return (
    <div
      key={`${activeEffect}-${liteMode ? 'lite' : 'gl'}`}
      ref={hostRef}
      aria-hidden="true"
      className={className}
      data-optical-theme={resolvedTheme.id}
      data-optical-mode={accent.mode}
      data-optical-effect={activeEffect}
      data-optical-paused={shouldPause ? 'true' : 'false'}
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 0,
        pointerEvents: 'none',
        overflow: 'hidden',
        backgroundColor: resolvedTheme.surfaceBg,
        backgroundImage: bgGradient,
        ...style,
      }}
    />
  )
}

export default Scene
