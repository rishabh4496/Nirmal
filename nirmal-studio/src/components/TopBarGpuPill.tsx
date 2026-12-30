import { useEffect, useRef, useState } from 'react'
import type { CoreConnection } from '../lib/coreClient'
import { unloadPreviewModels } from '../lib/previewClient'
import { IconGpu, IconRefresh, IconX } from './StudioIcons'

export interface TopBarGpuPillProps {
  connection: CoreConnection
  health?: Record<string, unknown> | null
  capabilities?: Record<string, unknown> | null
  activeFps?: number | null
  isProcessing?: boolean
  onOpenSystem?: () => void
  onVramUnloaded?: () => void
  fetchImpl?: typeof fetch
}

export interface GpuDeviceSnapshot {
  name: string
  totalBytes: number | null
  freeBytes: number | null
  usedBytes: number | null
}

const GPU_PILL_STYLES = `
.nrm-gpu-widget { position: relative; display: inline-flex; align-items: center; }
.nrm-gpu-trigger { display: inline-flex; align-items: center; gap: 7px; min-height: 30px; max-width: 270px; padding: 0 10px; border: 1px solid var(--pro-border, var(--nrm-border, #3b4249)); border-radius: 6px; color: var(--pro-text, var(--nrm-text-primary, #f2f4f6)); background: var(--pro-surface, var(--nrm-bg-panel, #202428)); font: inherit; font-size: 12px; cursor: pointer; }
.nrm-gpu-trigger:hover { background: var(--pro-hover, var(--nrm-bg-raised, #292e33)); }
.nrm-gpu-trigger:focus-visible, .nrm-gpu-panel button:focus-visible, .nrm-gpu-panel input:focus-visible { outline: 2px solid var(--pro-accent, var(--nrm-accent, #79bfff)); outline-offset: 2px; }
.nrm-gpu-label { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.nrm-gpu-dot { width: 7px; height: 7px; flex: 0 0 7px; border-radius: 50%; background: var(--nrm-text-muted, #a8b0b8); }
.nrm-gpu-dot-ready { background: var(--nrm-success, #56c596); }
.nrm-gpu-dot-setup { background: var(--nrm-warning, #e6b45e); }
.nrm-gpu-dot-offline { background: var(--nrm-danger, #f47d7d); }
.nrm-popover-panel.nrm-gpu-panel { position: absolute; z-index: 1000; top: calc(100% + 8px); right: 0; width: min(360px, calc(100vw - 24px)); padding: 14px; border: 1px solid var(--pro-border-strong, var(--nrm-border-strong, #515b64)); border-radius: 8px; color: var(--pro-text, var(--nrm-text-primary, #f2f4f6)); background: var(--pro-popover-bg, var(--nrm-bg-panel, #202428)); box-shadow: var(--pro-shadow-popover, var(--nrm-shadow-popover, 0 10px 28px rgba(0,0,0,.32))); }
.nrm-gpu-panel-head { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 12px; }
.nrm-gpu-panel-head h2 { margin: 0; font-size: 14px; font-weight: 650; }
.nrm-gpu-close { display: inline-grid; place-items: center; width: 28px; height: 28px; border: 1px solid transparent; border-radius: 5px; color: inherit; background: transparent; cursor: pointer; }
.nrm-gpu-close:hover { background: var(--pro-hover, var(--nrm-bg-raised, #292e33)); }
.nrm-gpu-readiness { display: grid; grid-template-columns: 1fr auto; gap: 8px 12px; padding: 10px; border: 1px solid var(--pro-border, var(--nrm-border, #3b4249)); border-radius: 6px; font-size: 12px; }
.nrm-gpu-readiness span:nth-child(even) { color: var(--pro-text-muted, var(--nrm-text-muted, #a8b0b8)); text-align: right; }
.nrm-gpu-device { margin: 12px 0 0; padding: 10px; border: 1px solid var(--pro-border, var(--nrm-border, #3b4249)); border-radius: 6px; }
.nrm-gpu-device h3 { margin: 0 0 8px; font-size: 12px; font-weight: 650; }
.nrm-gpu-vram-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
.nrm-gpu-vram-grid div { display: grid; gap: 3px; }
.nrm-gpu-vram-grid span { color: var(--pro-text-muted, var(--nrm-text-muted, #a8b0b8)); font-size: 11px; }
.nrm-gpu-vram-grid strong { font-size: 12px; font-variant-numeric: tabular-nums; }
.nrm-gpu-feedback { min-height: 18px; margin: 8px 0 0; color: var(--pro-text-muted, var(--nrm-text-muted, #a8b0b8)); font-size: 12px; }
.nrm-gpu-actions { display: flex; gap: 8px; margin-top: 12px; }
.nrm-gpu-actions button { display: inline-flex; align-items: center; justify-content: center; gap: 6px; min-height: 30px; padding: 0 9px; border: 1px solid var(--pro-border, var(--nrm-border, #3b4249)); border-radius: 5px; color: inherit; background: var(--pro-surface, var(--nrm-bg-panel, #202428)); font: inherit; font-size: 12px; cursor: pointer; }
.nrm-gpu-actions button:hover:not(:disabled) { background: var(--pro-hover, var(--nrm-bg-raised, #292e33)); }
.nrm-gpu-actions button:disabled { opacity: .55; cursor: not-allowed; }
@media (max-width: 520px) { .nrm-popover-panel.nrm-gpu-panel { right: -44px; } }
@media (prefers-reduced-motion: reduce) { .nrm-gpu-widget *, .nrm-gpu-widget *::before, .nrm-gpu-widget *::after { transition: none !important; } }
html[data-nirmal-lite="on"] .nrm-popover-panel.nrm-gpu-panel, html[data-nirmal-gpu-saver="active"] .nrm-popover-panel.nrm-gpu-panel { box-shadow: none; backdrop-filter: none; }
`

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function requireApiBase(connection: CoreConnection): string {
  if (!connection.connected || connection.port === null || !connection.sessionToken) {
    throw new Error('Core runtime is not connected.')
  }
  return `http://127.0.0.1:${connection.port}`
}

async function fetchRecord(
  connection: CoreConnection,
  path: string,
  fetchImpl: typeof fetch,
  signal: AbortSignal,
): Promise<Record<string, unknown>> {
  const response = await fetchImpl(`${requireApiBase(connection)}${path}`, {
    headers: { Accept: 'application/json', Authorization: `Bearer ${connection.sessionToken}` },
    signal,
  })
  if (!response.ok) throw new Error(`Core status request failed (${response.status}).`)
  const payload: unknown = await response.json()
  if (!isRecord(payload)) throw new Error('Core returned an invalid status response.')
  return payload
}

export function getGpuDeviceSnapshot(capabilities: Record<string, unknown> | null | undefined): GpuDeviceSnapshot | null {
  if (!capabilities || !Array.isArray(capabilities.gpus)) return null
  const device = capabilities.gpus.find((item) => isRecord(item) && typeof item.name === 'string' && item.name.trim())
  if (!isRecord(device) || typeof device.name !== 'string') return null

  const totalBytes = typeof device.vram_total_bytes === 'number' && Number.isFinite(device.vram_total_bytes) && device.vram_total_bytes >= 0
    ? device.vram_total_bytes
    : null
  const freeBytes = typeof device.vram_free_bytes === 'number' && Number.isFinite(device.vram_free_bytes) && device.vram_free_bytes >= 0
    ? device.vram_free_bytes
    : null
  const usedBytes = totalBytes !== null && freeBytes !== null && freeBytes <= totalBytes ? totalBytes - freeBytes : null
  return { name: device.name.trim(), totalBytes, freeBytes, usedBytes }
}

export function formatGpuName(name: string): string {
  return name.trim()
    .replace(/^NVIDIA\s+/i, '')
    .replace(/^GeForce\s+/i, '')
    .replace(/^AMD\s+/i, '')
    .replace(/^Radeon\s+/i, '')
}

export function formatGpuGigabytes(bytes: number | null): string {
  if (bytes === null || !Number.isFinite(bytes) || bytes < 0) return 'Unavailable'
  return `${(bytes / (1024 ** 3)).toFixed(1)} GB`
}

export function getRuntimeReadinessBadge(capabilities: Record<string, unknown> | null | undefined): string | null {
  if (!capabilities) return null
  if (Array.isArray(capabilities.performance_modes) && capabilities.performance_modes.includes('turbo_trt')) {
    return 'TRT Ready'
  }
  const onnxCudaEp = capabilities.onnx_cuda_ep
  if (onnxCudaEp === true || (isRecord(onnxCudaEp) && (
    onnxCudaEp.available === true
    || onnxCudaEp.ready === true
    || onnxCudaEp.provider === 'CUDAExecutionProvider'
    || (Array.isArray(onnxCudaEp.providers) && onnxCudaEp.providers.includes('CUDAExecutionProvider'))
  ))) return 'CUDA EP'
  if (isRecord(capabilities.gpu_probe)) {
    if (capabilities.gpu_probe.available === true) return 'CUDA'
    if (capabilities.gpu_probe.available === false) return 'CPU'
  }
  return null
}

export function getTopBarGpuLabel(input: {
  connection: CoreConnection
  health?: Record<string, unknown> | null
  capabilities?: Record<string, unknown> | null
  gpu?: GpuDeviceSnapshot | null
  activeFps?: number | null
  isProcessing?: boolean
}): string {
  const { connection, health, capabilities, gpu, activeFps, isProcessing } = input
  let label: string
  if (!connection.connected) {
    label = 'Core offline'
  } else if (!health || health.http_ready !== true) {
    label = health?.http_ready === false ? 'Core offline' : 'Core checking…'
  } else if (health.processing_workers_ready === false) {
    label = 'Core ready · Setup needed'
  } else if (health.processing_workers_ready === true && gpu && gpu.usedBytes !== null && gpu.freeBytes !== null) {
    label = `${formatGpuName(gpu.name)} · ${(gpu.usedBytes / (1024 ** 3)).toFixed(1)} / ${(gpu.freeBytes / (1024 ** 3)).toFixed(1)} GB`
  } else {
    label = 'Core ready'
  }

  if (connection.connected && health?.http_ready === true && health.processing_workers_ready === true) {
    const runtimeBadge = getRuntimeReadinessBadge(capabilities)
    if (runtimeBadge) label += ` · ${runtimeBadge}`
  }

  if (isProcessing === true && typeof activeFps === 'number' && Number.isFinite(activeFps)) {
    const fps = Number.isInteger(activeFps) ? String(activeFps) : activeFps.toFixed(1)
    label += ` · ${fps} fps`
  }
  return label
}

export async function requestPreviewVramUnload(
  connection: CoreConnection,
  fetchImpl: typeof fetch = fetch,
): Promise<{ ok: boolean; released: boolean; message: string }> {
  const result = await unloadPreviewModels(connection, { fetchImpl })
  if (!result.ok) return { ok: false, released: false, message: result.message }
  if (result.value.released) return { ok: true, released: true, message: 'VRAM cache cleared.' }
  return { ok: true, released: false, message: 'Unload request completed; VRAM release was not confirmed.' }
}

function readinessText(value: unknown, readyLabel: string, unavailableLabel: string): string {
  if (value === true) return readyLabel
  if (value === false) return unavailableLabel
  return 'Unknown'
}

export function TopBarGpuPill({
  connection,
  health,
  capabilities,
  activeFps,
  isProcessing = false,
  onOpenSystem,
  onVramUnloaded,
  fetchImpl = fetch,
}: TopBarGpuPillProps) {
  const [open, setOpen] = useState(false)
  const [healthSnapshot, setHealthSnapshot] = useState<Record<string, unknown> | null>(health ?? null)
  const [capabilitiesSnapshot, setCapabilitiesSnapshot] = useState<Record<string, unknown> | null>(capabilities ?? null)
  const [feedback, setFeedback] = useState('')
  const [unloading, setUnloading] = useState(false)
  const wrapperRef = useRef<HTMLDivElement>(null)
  const gpu = getGpuDeviceSnapshot(capabilitiesSnapshot)

  useEffect(() => setHealthSnapshot(health ?? null), [health])
  useEffect(() => setCapabilitiesSnapshot(capabilities ?? null), [capabilities])

  useEffect(() => {
    if (!connection.connected || connection.port === null || !connection.sessionToken) {
      setHealthSnapshot(null)
      setCapabilitiesSnapshot(null)
      return
    }

    let stopped = false
    let inFlight = false
    const controller = new AbortController()
    const poll = async () => {
      if (stopped || inFlight) return
      inFlight = true
      const [healthResult, capabilitiesResult] = await Promise.allSettled([
        fetchRecord(connection, '/api/v2/health', fetchImpl, controller.signal),
        fetchRecord(connection, '/api/v2/capabilities', fetchImpl, controller.signal),
      ])
      if (!stopped) {
        setHealthSnapshot(healthResult.status === 'fulfilled' ? healthResult.value : null)
        setCapabilitiesSnapshot(capabilitiesResult.status === 'fulfilled' ? capabilitiesResult.value : null)
      }
      inFlight = false
    }
    void poll()
    const timer = window.setInterval(() => { void poll() }, 5000)
    return () => {
      stopped = true
      controller.abort()
      window.clearInterval(timer)
    }
  }, [connection.connected, connection.port, connection.sessionToken, fetchImpl])

  useEffect(() => {
    if (!open) return
    const onPointerDown = (event: PointerEvent) => {
      if (event.target instanceof Node && !wrapperRef.current?.contains(event.target)) setOpen(false)
    }
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setOpen(false)
    }
    document.addEventListener('pointerdown', onPointerDown)
    document.addEventListener('keydown', onKeyDown)
    return () => {
      document.removeEventListener('pointerdown', onPointerDown)
      document.removeEventListener('keydown', onKeyDown)
    }
  }, [open])

  const label = getTopBarGpuLabel({
    connection,
    health: healthSnapshot,
    capabilities: capabilitiesSnapshot,
    gpu,
    activeFps,
    isProcessing,
  })
  const dotTone = !connection.connected || healthSnapshot?.http_ready === false
    ? 'nrm-gpu-dot-offline'
    : healthSnapshot?.processing_workers_ready === false
      ? 'nrm-gpu-dot-setup'
      : healthSnapshot?.http_ready === true
        ? 'nrm-gpu-dot-ready'
        : ''

  const handleUnload = async () => {
    setUnloading(true)
    setFeedback('Releasing preview model cache…')
    try {
      const result = await requestPreviewVramUnload(connection, fetchImpl)
      setFeedback(result.message)
      if (result.released) onVramUnloaded?.()
    } catch (error) {
      setFeedback(error instanceof Error ? error.message : 'Could not release the preview model cache.')
    } finally {
      setUnloading(false)
    }
  }

  return (
    <div className="nrm-gpu-widget" ref={wrapperRef}>
      <style>{GPU_PILL_STYLES}</style>
      <button
        type="button"
        className="nrm-gpu-trigger"
        aria-expanded={open}
        aria-haspopup="dialog"
        aria-label={`GPU and core status: ${label}`}
        onClick={() => setOpen((value) => !value)}
      >
        <span className={`nrm-gpu-dot ${dotTone}`} aria-hidden="true" />
        <IconGpu size={14} />
        <span className="nrm-gpu-label">{label}</span>
      </button>
      {open ? (
        <section className="nrm-popover-panel nrm-gpu-panel" role="dialog" aria-label="GPU and core status">
          <div className="nrm-gpu-panel-head">
            <h2>Core and GPU status</h2>
            <button type="button" className="nrm-gpu-close" aria-label="Close GPU status" onClick={() => setOpen(false)}>
              <IconX size={16} />
            </button>
          </div>
          <div className="nrm-gpu-readiness">
            <span>Core HTTP service</span>
            <span>{readinessText(healthSnapshot?.http_ready, 'Ready', 'Not ready')}</span>
            <span>Processing workers</span>
            <span>{readinessText(healthSnapshot?.processing_workers_ready, 'Ready', 'Setup needed')}</span>
          </div>
          {gpu ? (
            <div className="nrm-gpu-device">
              <h3>{gpu.name}</h3>
              <div className="nrm-gpu-vram-grid">
                <div><span>Total VRAM</span><strong>{formatGpuGigabytes(gpu.totalBytes)}</strong></div>
                <div><span>Free VRAM</span><strong>{formatGpuGigabytes(gpu.freeBytes)}</strong></div>
                <div><span>Used VRAM</span><strong>{formatGpuGigabytes(gpu.usedBytes)}</strong></div>
              </div>
            </div>
          ) : (
            <p className="nrm-gpu-feedback">GPU device and VRAM details are not available.</p>
          )}
          <p className="nrm-gpu-feedback" role="status" aria-live="polite">{feedback}</p>
          <div className="nrm-gpu-actions">
            <button type="button" disabled={!connection.connected || unloading} onClick={() => void handleUnload()}>
              <IconRefresh size={14} />{unloading ? 'Releasing…' : 'Release GPU VRAM'}
            </button>
            <button type="button" onClick={onOpenSystem}>Open System / Setup</button>
          </div>
        </section>
      ) : null}
    </div>
  )
}
