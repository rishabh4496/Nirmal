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

interface StudioEmblemProps {
  /** Stop drawing while an inference workload is active to release the render loop. */
  paused?: boolean
  /** Fully unmount/dispose WebGL when Lite Mode or GPU Saver is active. */
  suspendWebgl?: boolean
}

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
  const hostRef = useRef<HTMLDivElement>(null)
  const pausedRef = useRef(paused || suspendWebgl)
  const loopRef = useRef<{ start: () => void; stop: () => void; draw: () => void } | null>(null)
  const [unavailable, setUnavailable] = useState(false)
  pausedRef.current = paused || suspendWebgl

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

      const animate = () => {
        animationFrameId = 0
        if (isFrozen()) return
        outer.rotation.y += 0.0025
        outer.rotation.x += 0.0008
        inner.rotation.y -= 0.003
        orbit.rotation.z += 0.0018
        orbitWide.rotation.y -= 0.0012
        renderer?.render(scene, camera)
        animationFrameId = window.requestAnimationFrame(animate)
      }
      const start = () => {
        if (isFrozen() || animationFrameId !== 0) return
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
      loopRef.current = { start, stop, draw }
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
      draw()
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

  if (unavailable || suspendWebgl) {
    return <div className="emblem-fallback" aria-hidden="true" />
  }

  return <div className="studio-emblem" ref={hostRef} aria-hidden="true" />
}
