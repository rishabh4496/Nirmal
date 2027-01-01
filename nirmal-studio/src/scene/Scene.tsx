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
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const pointerRef = useRef({ x: 0, y: 0, sx: 0, sy: 0 })
  const resolvedTheme = getOpticalTheme(theme)
  const accent = getWorkflowModeAccent(workflowMode)
  const hotHex = MODE_SECONDARY_HEX[accent.mode]
  const prefsEffect = useScenePrefs((s) => s.effect)
  const speed = useScenePrefs((s) => s.speed)
  const strength = useScenePrefs((s) => s.strength)
  const liteMode = useScenePrefs((s) => s.liteMode)
  const hasMedia = useStageStore((s) => s.activeMedia !== null)
  const activeEffect = effectOverride ?? prefsEffect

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

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    let rafId: number | null = null
    let disposed = false
    const isLight = resolvedTheme.colorScheme === 'light'
    const quietStrength = resolvedTheme.id === 'reference-obsidian' ? strength * 0.42 : strength

    const stopLoop = () => {
      if (rafId !== null) {
        cancelAnimationFrame(rafId)
        rafId = null
      }
    }

    let renderer: THREE.WebGLRenderer | null = null
    let scene: THREE.Scene | null = null
    let camera: THREE.PerspectiveCamera | null = null
    let effectHandle: ThreeEffectHandle | null = null

    try {
      if (!liteMode) {
        renderer = new THREE.WebGLRenderer({
          canvas,
          antialias: false,
          alpha: true,
          powerPreference: 'low-power',
        })
        renderer.setPixelRatio(Math.min(1.5, window.devicePixelRatio || 1))
        scene = new THREE.Scene()
        camera = new THREE.PerspectiveCamera(40, 16 / 9, 0.5, 140)
        camera.position.set(0, 0, 30)
        effectHandle = createThreeSceneEffect(activeEffect)
        scene.add(effectHandle.group)
      }
    } catch {
      renderer = null
    }

    const startMs = typeof performance !== 'undefined' ? performance.now() : Date.now()
    let lastPaintMs = 0

    const syncSizeAndPaint = (elapsedSec: number) => {
      const rect = canvas.getBoundingClientRect()
      const w = Math.max(1, Math.round(rect.width || window.innerWidth || 1))
      const h = Math.max(1, Math.round(rect.height || window.innerHeight || 1))
      if (renderer && scene && camera && effectHandle) {
        renderer.setSize(w, h, false)
        camera.aspect = w / h
        camera.updateProjectionMatrix()
        renderer.setClearColor(resolvedTheme.surfaceBg, 0)
        const p = pointerRef.current
        p.sx += (p.x - p.sx) * 0.08
        p.sy += (p.y - p.sy) * 0.08
        effectHandle.update({
          time: elapsedSec * speed,
          pointerX: shouldPause ? 0.16 : p.sx,
          pointerY: shouldPause ? -0.1 : p.sy,
          accentHex: accent.hex,
          hotHex,
          bgHex: resolvedTheme.surfaceBg,
          isLight,
          strength: quietStrength,
          isQuiet: hasMedia,
        })
        renderer.render(scene, camera)
      } else {
        const dpr = Math.min(2, window.devicePixelRatio || 1)
        canvas.width = Math.max(1, Math.round(w * dpr))
        canvas.height = Math.max(1, Math.round(h * dpr))
        if (!liteMode) {
          draw2dFallback(canvas, resolvedTheme.surfaceBg, accent.hex, hotHex, isLight, elapsedSec)
        }
      }
    }

    // Paint an immediate sculpted frame (t=2.4s gives rich crystal/ribbon silhouette even when paused).
    syncSizeAndPaint(shouldPause ? 2.4 : 0)

    const onResize = () => {
      const now = typeof performance !== 'undefined' ? performance.now() : Date.now()
      syncSizeAndPaint(shouldPause ? 2.4 : (now - startMs) * 0.001)
    }
    const ro = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(onResize) : null
    ro?.observe(canvas)
    window.addEventListener('resize', onResize)

    if (!shouldPause) {
      // Cap background redraws at ~30 fps idle / 22 fps with media open (matching ReCast SlowFrames).
      const minIntervalMs = hasMedia ? 45 : 33
      const tick = (nowMs: number) => {
        if (disposed) return
        if (nowMs - lastPaintMs >= minIntervalMs) {
          lastPaintMs = nowMs
          syncSizeAndPaint((nowMs - startMs) * 0.001)
        }
        rafId = requestAnimationFrame(tick)
      }
      rafId = requestAnimationFrame(tick)
    }

    return () => {
      disposed = true
      stopLoop()
      ro?.disconnect()
      window.removeEventListener('resize', onResize)
      effectHandle?.dispose()
      renderer?.dispose()
    }
  }, [accent.hex, activeEffect, hasMedia, hotHex, liteMode, resolvedTheme.colorScheme, resolvedTheme.id, resolvedTheme.surfaceBg, shouldPause, speed, strength])

  const bgGradient = resolvedTheme.colorScheme === 'light'
    ? `radial-gradient(110% 90% at 75% 0%, rgba(34,211,238,0.12) 0%, ${resolvedTheme.surfaceBg} 55%, ${resolvedTheme.surfaceAlt} 100%)`
    : `radial-gradient(115% 92% at 72% 0%, ${accent.softRgba} 0%, ${resolvedTheme.surfaceAlt} 46%, ${resolvedTheme.surfaceBg} 100%)`

  return (
    <div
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
    >
      {!liteMode && <canvas ref={canvasRef} style={{ display: 'block', width: '100%', height: '100%' }} />}
    </div>
  )
}

export default Scene
