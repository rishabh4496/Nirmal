import { useEffect, useId, useRef, useState } from 'react'
import type { CoreConnection } from '../lib/coreClient'
import { unloadPreviewModels } from '../lib/previewClient'
import type { GpuAccelerationRung, GpuPreflightStatus } from '../lib/telemetry_types'
import { IconGpu, IconRefresh, IconX } from './StudioIcons'

export interface TopBarGpuPillProps {
  connection: CoreConnection
  health?: Record<string, unknown> | null
  capabilities?: Record<string, unknown> | null
  /** Live ladder report; falls back to `gpu_preflight` inside health/capabilities. */
  preflight?: GpuPreflightStatus | null
  /** Set false when the parent already polls health and capabilities. */
  selfPoll?: boolean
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

export interface GpuRungBadge {
  label: string
  tone: 'gpu' | 'warning'
  detail: string | null
}

export const GPU_RUNG_LABELS: Record<GpuAccelerationRung, string> = {
  RUNG_1_TENSORRT_RTX: 'TRT-RTX',
  RUNG_2_TORCH_COMPILE_OR_ORT_CUDA: 'CUDA COMPILE',
  RUNG_3_PYTORCH_CUDA_FP16: 'CUDA FP16',
  RUNG_4_DIAGNOSTIC_CPU: 'DIAGNOSTIC CPU',
}

const GPU_PILL_STYLES = `
.nrm-gpu-widget { position: relative; display: inline-flex; align-items: center; }
.nrm-gpu-trigger, .nrm-gpu-actions button { display: inline-flex; align-items: center; justify-content: center; gap: 7px; min-height: 30px; padding: 0 10px; border: 1px solid var(--nrm-border, #3b4249); border-radius: 6px; color: var(--nrm-text-primary, #f2f4f6); background: var(--nrm-bg-panel, #202428); font: inherit; font-size: 12px; cursor: pointer; }
.nrm-gpu-trigger { max-width: 340px; font-variant-numeric: tabular-nums; }
.nrm-gpu-trigger:hover, .nrm-gpu-actions button:hover:not(:disabled) { background: var(--nrm-bg-raised, #292e33); }
.nrm-gpu-actions button:disabled { opacity: .55; cursor: not-allowed; }
.nrm-gpu-label { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.nrm-gpu-dot { width: 7px; height: 7px; flex: 0 0 7px; border-radius: 50%; background: var(--nrm-text-muted, #a8b0b8); }
.nrm-gpu-dot-ready { background: var(--nrm-success, #56c596); } .nrm-gpu-dot-setup { background: var(--nrm-warning, #e6b45e); } .nrm-gpu-dot-offline { background: var(--nrm-danger, #f47d7d); }
.nrm-gpu-rung { flex: none; padding: 1px 6px; border: 1px solid var(--nrm-border, #3b4249); border-radius: 4px; font-size: 10px; font-weight: 700; letter-spacing: .04em; }
.nrm-gpu-rung-warning { border-color: #f59e0b; background: #f59e0b; color: #1a1203; }
.nrm-gpu-panel { position: absolute; z-index: 1000; top: calc(100% + 8px); right: 0; width: min(360px, calc(100vw - 24px)); padding: 14px; border: 1px solid var(--nrm-border-strong, #515b64); border-radius: 8px; color: var(--nrm-text-primary, #f2f4f6); background: var(--nrm-bg-panel, #202428); font-size: 12px; }
.nrm-gpu-panel-head { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 12px; }
.nrm-gpu-panel h2, .nrm-gpu-panel h3 { margin: 0; font-size: 13px; font-weight: 650; }
.nrm-gpu-close { display: inline-grid; place-items: center; width: 28px; height: 28px; border: 0; color: inherit; background: transparent; cursor: pointer; }
.nrm-gpu-readiness { display: grid; grid-template-columns: 1fr auto; gap: 8px 12px; padding: 10px; border: 1px solid var(--nrm-border, #3b4249); border-radius: 6px; }
.nrm-gpu-readiness span:nth-child(even) { text-align: right; color: var(--nrm-text-muted, #a8b0b8); }
.nrm-gpu-vram-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 8px; font-variant-numeric: tabular-nums; }
.nrm-gpu-vram-grid div { display: grid; gap: 3px; } .nrm-gpu-device { margin-top: 12px; }
.nrm-gpu-feedback { min-height: 18px; margin: 8px 0 0; color: var(--nrm-text-muted, #a8b0b8); }
.nrm-gpu-actions { display: flex; gap: 8px; margin-top: 12px; }
`

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

const byteCount = (value: unknown): number | null => (typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : null)

async function fetchRecord(connection: CoreConnection, path: string, fetchImpl: typeof fetch, signal: AbortSignal) {
  const response = await fetchImpl(`http://127.0.0.1:${connection.port}${path}`, {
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
  // A zero total is an unusable probe value, not a real capacity (W6-UI-06): report it as unknown.
  const reportedTotal = byteCount(device.vram_total_bytes)
  const totalBytes = reportedTotal !== null && reportedTotal > 0 ? reportedTotal : null
  const freeBytes = byteCount(device.vram_free_bytes)
  const usedBytes = totalBytes !== null && freeBytes !== null && freeBytes <= totalBytes ? totalBytes - freeBytes : null
  return { name: device.name.trim(), totalBytes, freeBytes, usedBytes }
}

function preflightDevice(preflight: GpuPreflightStatus | null | undefined): GpuDeviceSnapshot | null {
  if (!preflight?.device_name || preflight.vram_total_mb === null || preflight.vram_free_mb === null) return null
  const totalBytes = preflight.vram_total_mb * 1024 ** 2
  const freeBytes = preflight.vram_free_mb * 1024 ** 2
  // W6-UI-06: a zero total is unknown, so it never renders as "0.0 / 0.0 GB".
  if (!(totalBytes > 0)) return { name: preflight.device_name, totalBytes: null, freeBytes, usedBytes: null }
  return { name: preflight.device_name, totalBytes, freeBytes, usedBytes: Math.max(0, totalBytes - freeBytes) }
}

/** Core reports Rung 3 when CPU fallback is blocked and CUDA is missing, so that case is not "CUDA FP16". */
export function getGpuRungBadge(preflight: GpuPreflightStatus | null | undefined): GpuRungBadge | null {
  if (!preflight || !(preflight.active_rung in GPU_RUNG_LABELS)) return null
  const detail = preflight.degraded_reason
  if (preflight.active_rung === 'RUNG_4_DIAGNOSTIC_CPU') return { label: GPU_RUNG_LABELS[preflight.active_rung], tone: 'warning', detail }
  if (!preflight.cuda_available) return { label: 'CUDA UNAVAILABLE', tone: 'warning', detail }
  return { label: GPU_RUNG_LABELS[preflight.active_rung], tone: 'gpu', detail }
}

export function formatGpuName(name: string): string {
  return name.trim().replace(/^NVIDIA\s+/i, '').replace(/^GeForce\s+/i, '').replace(/^AMD\s+/i, '').replace(/^Radeon\s+/i, '')
}

export function formatGpuGigabytes(bytes: number | null): string {
  if (bytes === null || !Number.isFinite(bytes) || bytes < 0) return 'Unavailable'
  return `${(bytes / 1024 ** 3).toFixed(1)} GB`
}

export function getRuntimeReadinessBadge(capabilities: Record<string, unknown> | null | undefined): string | null {
  if (!capabilities) return null
  const modes = capabilities.performance_modes
  if (Array.isArray(modes) && modes.includes('turbo_trt')) return 'TRT Ready'
  if (isRecord(modes) && isRecord(modes.turbo_trt) && modes.turbo_trt.ready === true) return 'TRT Ready'
  if (isRecord(capabilities.onnx_cuda_ep) && capabilities.onnx_cuda_ep.available === true) return 'CUDA EP'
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
  preflight?: GpuPreflightStatus | null
  activeFps?: number | null
  isProcessing?: boolean
}): string {
  const { connection, health, capabilities, preflight, activeFps, isProcessing } = input
  const live = preflightDevice(preflight)
  const gpu = live ?? input.gpu
  const workersReady = health?.processing_workers_ready
  let label: string
  if (!connection.connected || health?.http_ready === false) label = 'Core offline'
  else if (!health || health.http_ready !== true) label = 'Core checking…'
  else if (workersReady === false) label = 'Core ready · Setup needed'
  else label = 'Core ready'

  const vram = (bytes: number) => (bytes / 1024 ** 3).toFixed(1)
  if (label !== 'Core offline' && live && live.usedBytes !== null && live.totalBytes !== null) {
    const prefix = workersReady === false ? 'Setup needed · ' : ''
    label = `${prefix}${formatGpuName(live.name)} · ${vram(live.usedBytes)} / ${vram(live.totalBytes)} GB`
  } else if (label === 'Core ready' && workersReady === true && gpu && gpu.usedBytes !== null && gpu.totalBytes !== null) {
    label = `${formatGpuName(gpu.name)} · ${vram(gpu.usedBytes)} / ${vram(gpu.totalBytes)} GB`
  }

  const rung = getGpuRungBadge(preflight)
  if (rung && label !== 'Core offline') label += ` · ${rung.label}`
  else if (health?.http_ready === true && workersReady === true && connection.connected) {
    const runtime = getRuntimeReadinessBadge(capabilities)
    if (runtime) label += ` · ${runtime}`
  }
  if (isProcessing === true && typeof activeFps === 'number' && Number.isFinite(activeFps)) {
    label += ` · ${Number.isInteger(activeFps) ? activeFps : activeFps.toFixed(1)} fps`
  }
  return label
}

export async function requestPreviewVramUnload(connection: CoreConnection, fetchImpl: typeof fetch = fetch) {
  const result = await unloadPreviewModels(connection, { fetchImpl })
  if (!result.ok) return { ok: false, released: false, message: result.message }
  if (result.value.released) return { ok: true, released: true, message: 'VRAM cache cleared.' }
  return { ok: true, released: false, message: 'Unload request completed; VRAM release was not confirmed.' }
}

const readinessText = (value: unknown, ready: string, notReady: string) => (value === true ? ready : value === false ? notReady : 'Unknown')

export function TopBarGpuPill({
  connection, health, capabilities, preflight, selfPoll = true, activeFps, isProcessing = false,
  onOpenSystem, onVramUnloaded, fetchImpl = fetch,
}: TopBarGpuPillProps) {
  const [open, setOpen] = useState(false)
  const [polled, setPolled] = useState<{ health: Record<string, unknown> | null; capabilities: Record<string, unknown> | null } | null>(null)
  const [feedback, setFeedback] = useState('')
  const [unloading, setUnloading] = useState(false)
  const panelId = useId()
  const wrapperRef = useRef<HTMLDivElement>(null)
  const triggerRef = useRef<HTMLButtonElement>(null)
  const closeButtonRef = useRef<HTMLButtonElement>(null)
  const wasOpenRef = useRef(false)
  const restoreFocusRef = useRef(false)
  const healthSnapshot = connection.connected ? (selfPoll && polled ? polled.health : health ?? null) : null
  const capabilitiesSnapshot = connection.connected ? (selfPoll && polled ? polled.capabilities : capabilities ?? null) : null
  const ladder = preflight ?? ((healthSnapshot?.gpu_preflight ?? capabilitiesSnapshot?.gpu_preflight ?? null) as GpuPreflightStatus | null)
  const gpu = preflightDevice(ladder) ?? getGpuDeviceSnapshot(capabilitiesSnapshot)

  useEffect(() => {
    setPolled(null)
    if (!selfPoll || !connection.connected || connection.port === null || !connection.sessionToken) return
    let inFlight = false
    const controller = new AbortController()
    const poll = async () => {
      if (inFlight) return
      inFlight = true
      const [h, c] = await Promise.allSettled([
        fetchRecord(connection, '/api/v2/health', fetchImpl, controller.signal),
        fetchRecord(connection, '/api/v2/capabilities', fetchImpl, controller.signal),
      ])
      if (!controller.signal.aborted) {
        setPolled({ health: h.status === 'fulfilled' ? h.value : null, capabilities: c.status === 'fulfilled' ? c.value : null })
      }
      inFlight = false
    }
    void poll()
    const timer = window.setInterval(() => { void poll() }, 5000)
    return () => { controller.abort(); window.clearInterval(timer) }
  }, [connection.connected, connection.port, connection.sessionToken, fetchImpl, selfPoll])

  useEffect(() => {
    if (open && !wasOpenRef.current) {
      closeButtonRef.current?.focus()
    } else if (!open && wasOpenRef.current && restoreFocusRef.current) {
      triggerRef.current?.focus()
      restoreFocusRef.current = false
    }
    wasOpenRef.current = open
  }, [open])

  useEffect(() => {
    if (!open) return
    const onPointerDown = (event: PointerEvent) => {
      if (event.target instanceof Node && !wrapperRef.current?.contains(event.target)) {
        restoreFocusRef.current = false
        setOpen(false)
      }
    }
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        restoreFocusRef.current = true
        setOpen(false)
      }
    }
    document.addEventListener('pointerdown', onPointerDown)
    document.addEventListener('keydown', onKeyDown)
    return () => {
      document.removeEventListener('pointerdown', onPointerDown)
      document.removeEventListener('keydown', onKeyDown)
    }
  }, [open])

  const label = getTopBarGpuLabel({ connection, health: healthSnapshot, capabilities: capabilitiesSnapshot, gpu, preflight: ladder, activeFps, isProcessing })
  // W6-UI-07: same gate as the label, so the chip never shows while the label says "Core offline".
  const rung = connection.connected && healthSnapshot?.http_ready !== false ? getGpuRungBadge(ladder) : null
  const dotTone = !connection.connected || healthSnapshot?.http_ready === false
    ? 'nrm-gpu-dot-offline'
    : healthSnapshot?.processing_workers_ready === false || rung?.tone === 'warning'
      ? 'nrm-gpu-dot-setup'
      : healthSnapshot?.http_ready === true ? 'nrm-gpu-dot-ready' : ''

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

  // The rung is shown as its own chip, so it is cut from the visible text (the accessible name keeps it).
  const visibleLabel = rung ? label.replace(` · ${rung.label}`, '') : label
  return (
    <div className="nrm-gpu-widget" ref={wrapperRef}>
      <style>{GPU_PILL_STYLES}</style>
      <button ref={triggerRef} type="button" className="nrm-gpu-trigger" aria-expanded={open} aria-controls={panelId} aria-haspopup="dialog" aria-label={`GPU and core status: ${label}`} title={rung?.detail ?? undefined} onClick={() => { restoreFocusRef.current = false; setOpen((value) => !value) }}>
        <span className={`nrm-gpu-dot ${dotTone}`} aria-hidden="true" />
        <IconGpu size={14} />
        <span className="nrm-gpu-label">{visibleLabel}</span>
        {rung ? <span className={`nrm-gpu-rung${rung.tone === 'warning' ? ' nrm-gpu-rung-warning' : ''}`} data-rung={ladder?.active_rung}>{rung.label}</span> : null}
      </button>
      {open ? (
        <section id={panelId} className="nrm-gpu-panel" role="dialog" aria-label="GPU and core status">
          <div className="nrm-gpu-panel-head">
            <h2>Core and GPU status</h2>
            <button ref={closeButtonRef} type="button" className="nrm-gpu-close" aria-label="Close GPU status" onClick={() => { restoreFocusRef.current = true; setOpen(false) }}><IconX size={16} /></button>
          </div>
          <div className="nrm-gpu-readiness">
            <span>Core HTTP service</span><span>{readinessText(healthSnapshot?.http_ready, 'Ready', 'Not ready')}</span>
            <span>Processing workers</span><span>{readinessText(healthSnapshot?.processing_workers_ready, 'Ready', 'Setup needed')}</span>
            <span>Acceleration rung</span><span>{rung?.label ?? 'Not reported'}</span>
          </div>
          {rung?.detail ? <p className="nrm-gpu-feedback">{rung.detail}</p> : null}
          {gpu ? (
            <div className="nrm-gpu-device">
              <h3>{gpu.name}</h3>
              <div className="nrm-gpu-vram-grid">
                <div><span>Total VRAM</span><strong>{formatGpuGigabytes(gpu.totalBytes)}</strong></div>
                <div><span>Free VRAM</span><strong>{formatGpuGigabytes(gpu.freeBytes)}</strong></div>
                <div><span>Used VRAM</span><strong>{formatGpuGigabytes(gpu.usedBytes)}</strong></div>
              </div>
            </div>
          ) : <p className="nrm-gpu-feedback">GPU device and VRAM details are not available.</p>}
          <p className="nrm-gpu-feedback" role="status" aria-live="polite">{feedback}</p>
          <div className="nrm-gpu-actions">
            <button type="button" disabled={!connection.connected || unloading} onClick={() => void handleUnload()}>
              <IconRefresh size={14} />{unloading ? 'Releasing…' : 'Release GPU VRAM'}
            </button>
            <button type="button" onClick={onOpenSystem}>Open Preferences</button>
          </div>
        </section>
      ) : null}
    </div>
  )
}
