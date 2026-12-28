import { useEffect, useRef, useState } from 'react'
import {
  IcosahedronGeometry,
  Mesh,
  MeshBasicMaterial,
  OctahedronGeometry,
  PerspectiveCamera,
  Scene,
  WebGLRenderer,
} from 'three'
import type { BufferGeometry, Material } from 'three'

export default function StudioEmblem() {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const [unavailable, setUnavailable] = useState(false)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return

    let renderer: WebGLRenderer | null = null
    let resizeObserver: ResizeObserver | null = null
    let animationFrameId = 0
    const geometries: BufferGeometry[] = []
    const materials: Material[] = []

    try {
      renderer = new WebGLRenderer({ canvas, alpha: true, antialias: true })
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
      renderer.setClearColor(0x000000, 0)

      const scene = new Scene()
      const camera = new PerspectiveCamera(34, 1, 0.1, 10)
      camera.position.z = 3.4

      const outerGeometry = new IcosahedronGeometry(0.86, 0)
      const outerMaterial = new MeshBasicMaterial({
        color: 0xb9c8bd,
        wireframe: true,
        transparent: true,
        opacity: 0.8,
      })
      const innerGeometry = new OctahedronGeometry(0.48, 0)
      const innerMaterial = new MeshBasicMaterial({
        color: 0xa9c2b2,
        wireframe: true,
        transparent: true,
        opacity: 0.5,
      })
      geometries.push(outerGeometry, innerGeometry)
      materials.push(outerMaterial, innerMaterial)

      const outer = new Mesh(outerGeometry, outerMaterial)
      const inner = new Mesh(innerGeometry, innerMaterial)
      inner.rotation.set(0.34, 0.2, 0.1)
      scene.add(outer, inner)

      const resize = () => {
        const bounds = canvas.getBoundingClientRect()
        const width = Math.max(1, Math.round(bounds.width))
        const height = Math.max(1, Math.round(bounds.height))
        renderer?.setSize(width, height, false)
        camera.aspect = width / height
        camera.updateProjectionMatrix()
      }

      if (typeof ResizeObserver !== 'undefined') {
        resizeObserver = new ResizeObserver(resize)
        resizeObserver.observe(canvas)
      }
      resize()

      const animate = () => {
        outer.rotation.y += 0.0025
        outer.rotation.x += 0.0008
        inner.rotation.y -= 0.003
        renderer?.render(scene, camera)
        animationFrameId = window.requestAnimationFrame(animate)
      }
      if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
        renderer.render(scene, camera)
      } else {
        animate()
      }
    } catch {
      setUnavailable(true)
    }

    return () => {
      window.cancelAnimationFrame(animationFrameId)
      resizeObserver?.disconnect()
      for (const geometry of geometries) geometry.dispose()
      for (const material of materials) material.dispose()
      renderer?.dispose()
    }
  }, [])

  if (unavailable) {
    return <div className="emblem-fallback" aria-hidden="true" />
  }

  return <canvas className="studio-emblem" ref={canvasRef} aria-hidden="true" />
}
