/**
 * Self-contained 1280×720 optical restoration showcase for browser preview & instant A/B inspection.
 * Generates a synthetic native-resolution frame pair:
 *  - Source: sharp optical scene with a 16×16 pixelated mosaic region + directional motion-blur patch.
 *  - Restored (Tier 2): crisp reconstructed geometry, radial Siemens star, and colour chart, with
 *    100% identical non-ROI background pixels.
 */
import type { MediaBinItem, SpanHeatmapEntry } from '../contracts/opticalStudioContract.ts'
import { stageStore, timelineStore } from '../stores/index.ts'
import { themeStore } from '../stores/themeStore.ts'
import { initializeMediaState } from './transport.ts'
import { previewMetaStore, type PinnableResult } from './useInstantFrameBridge.ts'

export const DEMO_MEDIA_ID = 'optical-prism-interactive-demo'
const DEMO_W = 1280
const DEMO_H = 720

interface DemoAssets {
  sourceUrl: string
  restoredUrl: string
  restoredBlob: Blob
}

let cachedAssets: DemoAssets | null = null

function drawBaseScene(ctx: CanvasRenderingContext2D, w: number, h: number): void {
  const bg = ctx.createLinearGradient(0, 0, w, h)
  bg.addColorStop(0, '#0b101b')
  bg.addColorStop(0.52, '#111a2b')
  bg.addColorStop(1, '#090d16')
  ctx.fillStyle = bg
  ctx.fillRect(0, 0, w, h)

  // Subtle optical darkroom reference grid outside & inside ROI
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.11)'
  ctx.lineWidth = 1
  for (let x = 64; x < w; x += 64) {
    ctx.beginPath()
    ctx.moveTo(x + 0.5, 0)
    ctx.lineTo(x + 0.5, h)
    ctx.stroke()
  }
  for (let y = 64; y < h; y += 64) {
    ctx.beginPath()
    ctx.moveTo(0, y + 0.5)
    ctx.lineTo(w, y + 0.5)
    ctx.stroke()
  }

  // Dispersed spectral prism beams
  const beams: ReadonlyArray<[string, number, number]> = [
    ['rgba(34, 211, 238, 0.34)', 180, 520],
    ['rgba(167, 139, 250, 0.30)', 230, 585],
    ['rgba(245, 158, 11, 0.28)', 280, 645],
    ['rgba(16, 185, 129, 0.28)', 135, 455],
  ]
  for (const [color, y0, y1] of beams) {
    ctx.strokeStyle = color
    ctx.lineWidth = 18
    ctx.beginPath()
    ctx.moveTo(90, y0)
    ctx.bezierCurveTo(w * 0.36, y0 - 40, w * 0.62, y1 - 90, w - 90, y1 - 120)
    ctx.stroke()
  }

  // Left optical Siemens resolution star (lives inside the mosaic ROI so A/B curtain splits right across it)
  const cx = 470
  const cy = 350
  const r = 175
  ctx.save()
  ctx.beginPath()
  ctx.arc(cx, cy, r, 0, Math.PI * 2)
  ctx.fillStyle = '#0e1624'
  ctx.fill()
  ctx.lineWidth = 2
  ctx.strokeStyle = '#38bdf8'
  ctx.stroke()
  const spokes = 36
  for (let i = 0; i < spokes; i += 1) {
    const a0 = (i / spokes) * Math.PI * 2
    const a1 = ((i + 0.5) / spokes) * Math.PI * 2
    ctx.beginPath()
    ctx.moveTo(cx, cy)
    ctx.arc(cx, cy, r - 6, a0, a1)
    ctx.closePath()
    ctx.fillStyle = i % 2 === 0 ? '#e2e8f0' : '#0f172a'
    ctx.fill()
  }
  ctx.restore()

  // Right high-frequency typography & colour calibration swatches (lives across deblur ROI)
  ctx.fillStyle = 'rgba(15, 23, 42, 0.86)'
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.34)'
  ctx.lineWidth = 1.5
  ctx.beginPath()
  ctx.roundRect(720, 175, 430, 355, 18)
  ctx.fill()
  ctx.stroke()

  ctx.fillStyle = '#f8fafc'
  ctx.font = '700 26px "Segoe UI", system-ui, sans-serif'
  ctx.fillText('Optical Prism Resolution Target', 748, 224)
  ctx.fillStyle = '#94a3b8'
  ctx.font = '500 15px "Cascadia Code", Consolas, monospace'
  ctx.fillText('1280×720 · 1:1 Native ROI · 9-Frame Window', 748, 254)

  const swatches = ['#22d3ee', '#38bdf8', '#a78bfa', '#f472b6', '#f59e0b', '#10b981']
  swatches.forEach((hex, idx) => {
    const sx = 748 + idx * 64
    ctx.fillStyle = hex
    ctx.beginPath()
    ctx.roundRect(sx, 282, 52, 52, 10)
    ctx.fill()
  })

  // Fine line-pair bars for 2x / 4x magnifier loupe inspection
  for (let group = 0; group < 4; group += 1) {
    const pitch = group + 2
    const gx = 748 + group * 98
    ctx.fillStyle = '#e2e8f0'
    for (let bar = 0; bar < 14; bar += 1) {
      ctx.fillRect(gx + bar * pitch * 2, 366, pitch, 78)
    }
    ctx.fillStyle = '#94a3b8'
    ctx.font = '600 12px "Cascadia Code", Consolas, monospace'
    ctx.fillText(`${pitch}px LP`, gx, 466)
  }

  // Outer untouched reference border stamp (proves non-ROI pixel preservation)
  ctx.fillStyle = '#94a3b8'
  ctx.font = '600 13px "Cascadia Code", Consolas, monospace'
  ctx.fillText('UNTOUCHED NON-ROI PIXELS · EXACT PASSTHROUGH', 44, 42)
  ctx.fillText('DRAG SPLIT CURTAIN OR ENABLE LOUPE (2X / 4X) TO INSPECT', 44, h - 28)
}

function pixelateRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, pitch: number): void {
  const img = ctx.getImageData(x, y, w, h)
  const { data } = img
  for (let by = 0; by < h; by += pitch) {
    for (let bx = 0; bx < w; bx += pitch) {
      let r = 0
      let g = 0
      let b = 0
      let count = 0
      const maxY = Math.min(h, by + pitch)
      const maxX = Math.min(w, bx + pitch)
      for (let py = by; py < maxY; py += 1) {
        for (let px = bx; px < maxX; px += 1) {
          const idx = (py * w + px) * 4
          r += data[idx]!
          g += data[idx + 1]!
          b += data[idx + 2]!
          count += 1
        }
      }
      r = Math.round(r / count)
      g = Math.round(g / count)
      b = Math.round(b / count)
      for (let py = by; py < maxY; py += 1) {
        for (let px = bx; px < maxX; px += 1) {
          const idx = (py * w + px) * 4
          data[idx] = r
          data[idx + 1] = g
          data[idx + 2] = b
        }
      }
    }
  }
  ctx.putImageData(img, x, y)
  ctx.strokeStyle = 'rgba(34, 211, 238, 0.55)'
  ctx.setLineDash([6, 5])
  ctx.lineWidth = 1.5
  ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1)
  ctx.setLineDash([])
}

function motionBlurRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number): void {
  const src = ctx.getImageData(x, y, w, h)
  const out = ctx.createImageData(w, h)
  const radius = 9
  for (let py = 0; py < h; py += 1) {
    for (let px = 0; px < w; px += 1) {
      let r = 0
      let g = 0
      let b = 0
      let taps = 0
      for (let k = -radius; k <= radius; k += 1) {
        const sx = Math.min(w - 1, Math.max(0, px + k))
        const sy = Math.min(h - 1, Math.max(0, py + Math.round(k * 0.35)))
        const idx = (sy * w + sx) * 4
        r += src.data[idx]!
        g += src.data[idx + 1]!
        b += src.data[idx + 2]!
        taps += 1
      }
      const o = (py * w + px) * 4
      out.data[o] = Math.round(r / taps)
      out.data[o + 1] = Math.round(g / taps)
      out.data[o + 2] = Math.round(b / taps)
      out.data[o + 3] = 255
    }
  }
  ctx.putImageData(out, x, y)
}

function dataUrlToBlob(dataUrl: string): Blob {
  const [head, b64] = dataUrl.split(',')
  const mime = /data:([^;]+)/.exec(head ?? '')?.[1] ?? 'image/png'
  const bin = atob(b64 ?? '')
  const bytes = new Uint8Array(bin.length)
  for (let i = 0; i < bin.length; i += 1) bytes[i] = bin.charCodeAt(i)
  return new Blob([bytes], { type: mime })
}

function ensureDemoAssets(): DemoAssets | null {
  if (cachedAssets) return cachedAssets
  if (typeof document === 'undefined') return null
  const canvas = document.createElement('canvas')
  canvas.width = DEMO_W
  canvas.height = DEMO_H
  const ctx = canvas.getContext('2d', { willReadFrequently: true })
  if (!ctx) return null

  drawBaseScene(ctx, DEMO_W, DEMO_H)
  const restoredUrl = canvas.toDataURL('image/png')

  // Degrade the two target regions on the Source frame only; surrounding pixels remain 1:1 untouched.
  pixelateRect(ctx, 275, 160, 390, 380, 16)
  motionBlurRect(ctx, 730, 185, 410, 330)
  const sourceUrl = canvas.toDataURL('image/png')

  cachedAssets = {
    sourceUrl,
    restoredUrl,
    restoredBlob: dataUrlToBlob(restoredUrl),
  }
  return cachedAssets
}

export function getSyntheticPinnable(mediaId: string | null, frameIndex: number): PinnableResult | null {
  if (mediaId !== DEMO_MEDIA_ID) return null
  const assets = ensureDemoAssets()
  if (!assets) return null
  return {
    mediaPath: assets.sourceUrl,
    frameIndex,
    modelId: 'kiyo-v4',
    strength: 1.05,
    delivered: {
      requestSeq: 1,
      tier: 2,
      frameIndex,
      width: DEMO_W,
      height: DEMO_H,
      mimeType: 'image/png',
      elapsedMs: 38,
      gpuRung: 'RUNG_1_TENSORRT_RTX',
      temporalWindowUsed: 9,
      blob: assets.restoredBlob,
      objectUrl: assets.restoredUrl,
      transport: 'ws',
      header: {
        type: 'preview.frame',
        request_seq: 1,
        cancelled: false,
        tier: 2,
        frame_index: frameIndex,
        width: DEMO_W,
        height: DEMO_H,
        mime_type: 'image/png',
        elapsed_ms: 38,
        gpu_rung: 'RUNG_1_TENSORRT_RTX',
        temporal_window_used: 9,
      },
    },
  }
}

const DEMO_SPANS: SpanHeatmapEntry[] = [
  { spanId: 'demo-span-1', startFrame: 8, endFrame: 46, kind: 'mosaic', confidence: 0.96, included: true },
  { spanId: 'demo-span-2', startFrame: 56, endFrame: 82, kind: 'blur', confidence: 0.89, included: true },
  { spanId: 'demo-span-3', startFrame: 92, endFrame: 118, kind: 'face_mosaic', confidence: 0.93, included: true },
  { spanId: 'demo-span-4', startFrame: 124, endFrame: 138, kind: 'mosaic', confidence: 0.78, included: false },
]

export function loadInteractiveStageDemo(): void {
  const assets = ensureDemoAssets()
  if (!assets) return
  const item: MediaBinItem = {
    id: DEMO_MEDIA_ID,
    path: assets.sourceUrl,
    name: 'Optical_Prism_Calibration_720p.demo.png',
    mediaKind: 'image',
    width: DEMO_W,
    height: DEMO_H,
    fps: 24,
    frameCount: 144,
    durationSeconds: 6,
    codec: 'RAW16',
    thumbnailUrl: assets.sourceUrl,
    sizeBytes: assets.restoredBlob.size,
  }

  if (themeStore.getState().theme === 'reference-obsidian') {
    themeStore.setState({ theme: 'prism-caustics' })
  }

  const existing = stageStore.getState().mediaBin.filter((entry) => entry.id !== DEMO_MEDIA_ID)
  initializeMediaState(item)
  stageStore.setState({
    mediaBin: [item, ...existing],
    activeMedia: item,
    compareEnabled: true,
    splitCurtainX: 0.48,
    livePreviewUrl: assets.restoredUrl,
    livePreviewTier: 2,
    livePreviewElapsedMs: 38,
    instantPhase: 'tier2_temporal',
  })
  timelineStore.setState({
    totalFrames: 144,
    fps: 24,
    durationSeconds: 6,
    currentFrame: 24,
    currentTimeSeconds: 1,
    trimInFrame: 0,
    trimOutFrame: 143,
    spans: DEMO_SPANS,
    selectedSpanId: 'demo-span-1',
  })
  previewMetaStore.setState({
    mediaId: DEMO_MEDIA_ID,
    frameIndex: 24,
    gpuRung: 'RUNG_1_TENSORRT_RTX',
    temporalWindow: 9,
    excluded: false,
    httpFallback: false,
    tier1Url: assets.restoredUrl,
    tier2Url: assets.restoredUrl,
  })
}
