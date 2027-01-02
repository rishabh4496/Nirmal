import { useEffect, useRef, useState } from 'react'
import {
  IcosahedronGeometry,
  Mesh,
  MeshBasicMaterial,
  OctahedronGeometry,
  PerspectiveCamera,
  Scene,
  TorusGeometry,
  WebGLRenderer,
} from 'three'
import type { BufferGeometry, Material } from 'three'
import { useThemeStore } from '../stores/themeStore.ts'

interface StudioEmblemProps {
  /** Stop drawing while an inference workload is active to release the render loop. */
  paused?: boolean
  /** Fully unmount/dispose WebGL when Lite Mode or GPU Saver is active. */
  suspendWebgl?: boolean
}

interface EmblemStroke {
  color: number
  opacity: number
}

const DARK_STROKES: Record<'outer' | 'inner' | 'orbit' | 'orbitWide', EmblemStroke> = {
  outer: { color: 0x79bfff, opacity: 0.72 },
  inner: { color: 0xa8b0b8, opacity: 0.62 },
  orbit: { color: 0x79bfff, opacity: 0.45 },
  orbitWide: { color: 0x56c596, opacity: 0.34 },
}

// Dark cyan and slate at full opacity: each is at least 3:1 against #f3f5f8 (W6-UI-09).
const LIGHT_STROKES: Record<'outer' | 'inner' | 'orbit' | 'orbitWide', EmblemStroke> = {
  outer: { color: 0x0e7490, opacity: 1 },
  inner: { color: 0x334155, opacity: 1 },
  orbit: { color: 0x0e7490, opacity: 1 },
  orbitWide: { color: 0x0f766e, opacity: 1 },
}

// Rotation in radians per second (the former per-frame steps at 60 Hz). Stepped by elapsed time (W6-UI-12).
const SPIN = { outerY: 0.15, outerX: 0.048, innerY: -0.18, orbitZ: 0.108, orbitWideY: -0.072 }
// Draw at most ~30 fps, matching Scene.tsx, so 120/144 Hz monitors do not spin faster or burn idle GPU.
const FRAME_INTERVAL_MS = 32

function isMotionBlockedByRoot(): boolean {
  if (typeof document === 'undefined') return false
  const root = document.documentElement
  const motion = root.getAttribute('data-nirmal-motion')
  return (
    motion === 'reduced' ||
    motion === 'off' ||
    root.getAttribute('data-nirmal-lite') === 'on' ||
    root.getAttribute('data-nirmal-gpu-saver') === 'active'
  )
}

export default function StudioEmblem({ paused = false, suspendWebgl = false }: StudioEmblemProps) {
  // Light theme (frosted-silica) switches to the high-contrast strokes (W6-UI-09).
  const lightTheme = useThemeStore((state) => state.theme) === 'frosted-silica'
  const hostRef = useRef<HTMLDivElement>(null)
  const pausedRef = useRef(paused || suspendWebgl)
  const lightRef = useRef(lightTheme)
  const loopRef = useRef<{ start: () => void; stop: () => void; draw: () => void; applyStrokes: (light: boolean) => void } | null>(null)
  const [unavailable, setUnavailable] = useState(false)
  pausedRef.current = paused || suspendWebgl
  lightRef.current = lightTheme

  useEffect(() => {
    if (suspendWebgl || typeof document === 'undefined') return
    const host = hostRef.current
    if (!host) return
    const canvas = document.createElement('canvas')
    canvas.style.cssText = 'display:block;width:100%;height:100%'
    host.appendChild(canvas)

    let renderer: WebGLRenderer | null = null
    let resizeObserver: ResizeObserver | null = null
    let mutationObserver: MutationObserver | null = null
    let animationFrameId = 0
    let disposed = false
    const geometries: BufferGeometry[] = []
    const materials: Material[] = []

    try {
      renderer = new WebGLRenderer({ canvas, alpha: true, antialias: true })
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
      renderer.setClearColor(0x000000, 0)

      const scene = new Scene()
      const camera = new PerspectiveCamera(34, 1, 0.1, 10)
      camera.position.z = 4

      const outerGeometry = new IcosahedronGeometry(0.76, 1)
      const outerMaterial = new MeshBasicMaterial({
        color: 0x79bfff,
        wireframe: true,
        transparent: true,
        opacity: 0.72,
      })
      const innerGeometry = new OctahedronGeometry(0.38, 1)
      const innerMaterial = new MeshBasicMaterial({
        color: 0xa8b0b8,
        wireframe: true,
        transparent: true,
        opacity: 0.62,
      })
      const orbitGeometry = new TorusGeometry(1.05, 0.011, 10, 112)
      const orbitMaterial = new MeshBasicMaterial({ color: 0x79bfff, transparent: true, opacity: 0.45 })
      const orbitWideGeometry = new TorusGeometry(1.22, 0.007, 10, 128)
      const orbitWideMaterial = new MeshBasicMaterial({ color: 0x56c596, transparent: true, opacity: 0.34 })
      geometries.push(outerGeometry, innerGeometry, orbitGeometry, orbitWideGeometry)
      materials.push(outerMaterial, innerMaterial, orbitMaterial, orbitWideMaterial)

      const outer = new Mesh(outerGeometry, outerMaterial)
      const inner = new Mesh(innerGeometry, innerMaterial)
      const orbit = new Mesh(orbitGeometry, orbitMaterial)
      const orbitWide = new Mesh(orbitWideGeometry, orbitWideMaterial)
      inner.rotation.set(0.34, 0.2, 0.1)
      orbit.rotation.set(0.92, 0.24, -0.4)
      orbitWide.rotation.set(-0.58, 0.7, 0.12)
      scene.add(outer, inner, orbit, orbitWide)

      const reducedMotionQuery =
        typeof window !== 'undefined' && typeof window.matchMedia === 'function'
          ? window.matchMedia('(prefers-reduced-motion: reduce)')
          : null

      const isFrozen = () =>
        disposed ||
        pausedRef.current ||
        document.hidden ||
        Boolean(reducedMotionQuery?.matches) ||
        isMotionBlockedByRoot()

      const draw = () => {
        if (!disposed) renderer?.render(scene, camera)
      }

      const tint = (material: MeshBasicMaterial, stroke: EmblemStroke) => {
        material.color.setHex(stroke.color)
        material.opacity = stroke.opacity
      }
      const applyStrokes = (light: boolean) => {
        const strokes = light ? LIGHT_STROKES : DARK_STROKES
        tint(outerMaterial, strokes.outer)
        tint(innerMaterial, strokes.inner)
        tint(orbitMaterial, strokes.orbit)
        tint(orbitWideMaterial, strokes.orbitWide)
        draw()
      }

      const resize = () => {
        const bounds = canvas.getBoundingClientRect()
        const width = Math.max(1, Math.round(bounds.width))
        const height = Math.max(1, Math.round(bounds.height))
        renderer?.setSize(width, height, false)
        camera.aspect = width / height
        camera.updateProjectionMatrix()
        if (isFrozen()) draw()
      }

      if (typeof ResizeObserver !== 'undefined') {
        resizeObserver = new ResizeObserver(resize)
        resizeObserver.observe(canvas)
      }
      resize()

      let lastStepMs: number | null = null
      const animate = (nowMs: number) => {
        animationFrameId = 0
        if (isFrozen()) return
        animationFrameId = window.requestAnimationFrame(animate)
        if (lastStepMs !== null && nowMs - lastStepMs < FRAME_INTERVAL_MS) return
        // Step by elapsed seconds (capped after a long stall) so the spin rate is refresh-rate independent.
        const dt = lastStepMs === null ? 1 / 30 : Math.min((nowMs - lastStepMs) / 1000, 0.1)
        lastStepMs = nowMs
        outer.rotation.y += SPIN.outerY * dt
        outer.rotation.x += SPIN.outerX * dt
        inner.rotation.y += SPIN.innerY * dt
        orbit.rotation.z += SPIN.orbitZ * dt
        orbitWide.rotation.y += SPIN.orbitWideY * dt
        renderer?.render(scene, camera)
      }
      const start = () => {
        if (isFrozen() || animationFrameId !== 0) return
        lastStepMs = null
        animationFrameId = window.requestAnimationFrame(animate)
      }
      const stop = () => {
        if (animationFrameId !== 0) window.cancelAnimationFrame(animationFrameId)
        animationFrameId = 0
      }
      const syncMotionState = () => {
        if (isFrozen()) {
          stop()
          draw()
        } else {
          start()
        }
      }
      loopRef.current = { start, stop, draw, applyStrokes }
      const onVisibilityChange = () => {
        if (document.hidden || pausedRef.current || Boolean(reducedMotionQuery?.matches) || isMotionBlockedByRoot()) {
          stop()
        } else {
          start()
        }
      }
      const onMotionPreferenceChange = () => {
        syncMotionState()
      }
      if (typeof MutationObserver !== 'undefined') {
        mutationObserver = new MutationObserver(() => {
          syncMotionState()
        })
        mutationObserver.observe(document.documentElement, {
          attributes: true,
          attributeFilter: ['data-nirmal-motion', 'data-nirmal-lite', 'data-nirmal-gpu-saver'],
        })
      }
      document.addEventListener('visibilitychange', onVisibilityChange)
      reducedMotionQuery?.addEventListener('change', onMotionPreferenceChange)
      applyStrokes(lightRef.current)
      start()

      return () => {
        disposed = true
        stop()
        document.removeEventListener('visibilitychange', onVisibilityChange)
        reducedMotionQuery?.removeEventListener('change', onMotionPreferenceChange)
        mutationObserver?.disconnect()
        resizeObserver?.disconnect()
        for (const geometry of geometries) geometry.dispose()
        for (const material of materials) material.dispose()
        // Release the context explicitly before dispose, so the browser frees it without waiting for GC.
        renderer?.forceContextLoss()
        renderer?.dispose()
        canvas.remove()
        loopRef.current = null
      }
    } catch {
      setUnavailable(true)
    }

    return () => {
      disposed = true
      window.cancelAnimationFrame(animationFrameId)
      mutationObserver?.disconnect()
      resizeObserver?.disconnect()
      for (const geometry of geometries) geometry.dispose()
      for (const material of materials) material.dispose()
      renderer?.forceContextLoss()
      renderer?.dispose()
      canvas.remove()
      loopRef.current = null
    }
  }, [suspendWebgl])

  useEffect(() => {
    const loop = loopRef.current
    if (!loop) return
    if (paused || suspendWebgl) {
      loop.stop()
      loop.draw()
    } else {
      loop.start()
    }
  }, [paused, suspendWebgl])

  useEffect(() => {
    loopRef.current?.applyStrokes(lightTheme)
  }, [lightTheme])

  if (unavailable || suspendWebgl) {
    return <div className="emblem-fallback" aria-hidden="true" />
  }

  return <div className="studio-emblem" ref={hostRef} aria-hidden="true" />
}
