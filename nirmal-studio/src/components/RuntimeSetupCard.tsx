import { useEffect, useState } from 'react'
import { invoke, isTauri } from '@tauri-apps/api/core'
import { pickOutputDirectory } from '../lib/upscalePicker'
import type { CapabilitiesProbe } from './upscale/subtitleWorkflow'

export interface RuntimeConfig {
  python_executable: string | null
  weights_roots: string[]
  ltx_worker_python: string | null
}

export interface RuntimeConfigSnapshot extends RuntimeConfig {
  active_python?: string | null
  active_weights_roots?: string[]
}

export interface SaveRuntimeConfigResponse {
  config: RuntimeConfigSnapshot
}

export type RuntimeReadiness = {
  kind: 'desktop-required' | 'base-mode' | 'connected'
  label: string
}

export const RUNTIME_COMPONENT_NAMES = [
  'scanner',
  'restore',
  'upscale',
  'verifier',
  'ltx_worker',
  'executor',
  'subtitles',
  'muxer',
  'scheduler',
] as const

export const EMPTY_RUNTIME_CONFIG: RuntimeConfig = {
  python_executable: null,
  weights_roots: [],
  ltx_worker_python: null,
}

const BASE_MODE_LABEL = 'Base Mode — Connect CUDA Python & Models to enable GPU processing'

function normalizeRuntimeSnapshot(raw: unknown): RuntimeConfigSnapshot {
  if (!raw || typeof raw !== 'object') return EMPTY_RUNTIME_CONFIG
  const obj = raw as Record<string, unknown>
  const nested = obj.config && typeof obj.config === 'object' ? (obj.config as Record<string, unknown>) : obj
  const roots = Array.isArray(nested.weights_roots)
    ? nested.weights_roots.filter((r): r is string => typeof r === 'string')
    : []
  const activeRoots = Array.isArray(obj.active_weights_roots)
    ? obj.active_weights_roots.filter((r): r is string => typeof r === 'string')
    : undefined
  return {
    python_executable: typeof nested.python_executable === 'string' ? nested.python_executable : null,
    weights_roots: roots,
    ltx_worker_python: typeof nested.ltx_worker_python === 'string' ? nested.ltx_worker_python : null,
    active_python: typeof obj.active_python_executable === 'string'
      ? obj.active_python_executable
      : typeof obj.active_python === 'string'
        ? obj.active_python
        : null,
    active_weights_roots: activeRoots,
  }
}

export async function getRuntimeConfig(): Promise<RuntimeConfigSnapshot> {
  if (!isTauri()) throw new Error('Runtime setup is available in the Nirmal Studio desktop app.')
  const raw = await invoke<unknown>('get_runtime_config')
  return normalizeRuntimeSnapshot(raw)
}

export async function saveRuntimeConfig(config: RuntimeConfig): Promise<SaveRuntimeConfigResponse> {
  if (!isTauri()) throw new Error('Runtime setup is available in the Nirmal Studio desktop app.')
  await invoke<unknown>('save_runtime_config', { config })
  const refreshed = await getRuntimeConfig()
  return { config: refreshed }
}

export async function resetRuntimeConfig(): Promise<void> {
  if (!isTauri()) throw new Error('Runtime setup is available in the Nirmal Studio desktop app.')
  await invoke<void>('reset_runtime_config')
}

export function getRuntimeReadiness(
  desktopApp: boolean,
  config: RuntimeConfigSnapshot | null,
  capabilities?: CapabilitiesProbe,
): RuntimeReadiness {
  if (!desktopApp) return { kind: 'desktop-required', label: 'Desktop App Required' }

  const configured = Boolean(config?.python_executable?.trim())
    && (config?.weights_roots.some((root) => root.trim()) ?? false)
  const componentsReady = capabilities?.state === 'loaded'
    && RUNTIME_COMPONENT_NAMES.every((name) => capabilities.value.pipeline.components[name]?.ready === true)
  const gpuReady = capabilities?.state === 'loaded'
    && capabilities.value.gpu_probe.available
    && capabilities.value.pipeline.available

  if (configured && componentsReady && gpuReady) {
    return { kind: 'connected', label: 'GPU Engine Connected' }
  }
  return { kind: 'base-mode', label: BASE_MODE_LABEL }
}

function errorDetail(error: unknown): string {
  if (error instanceof Error) return error.stack || error.message
  try {
    return JSON.stringify(error) ?? String(error)
  } catch {
    return String(error)
  }
}

function safePath(value: string | null | undefined): string {
  return value?.trim() || 'Not configured'
}

function componentState(capabilities: CapabilitiesProbe | undefined, name: string): {
  label: string
  detail: string
  ready: boolean | null
} {
  if (!capabilities || capabilities.state === 'pending') {
    return { label: 'Waiting for probe', detail: 'No live component result has been reported.', ready: null }
  }
  if (capabilities.state === 'failed') {
    return { label: 'Probe unavailable', detail: capabilities.message, ready: null }
  }
  const component = capabilities.value.pipeline.components[name]
  if (!component) {
    return { label: 'Not reported', detail: 'This component was not included in the capabilities response.', ready: null }
  }
  const detail = [component.reason_code, component.reason].filter(Boolean).join(' — ')
  return {
    label: component.ready ? 'Ready' : 'Not ready',
    detail: detail || `Implemented: ${component.implemented ? 'yes' : 'no'}; API v2 bound: ${component.v2_bound ? 'yes' : 'no'}.`,
    ready: component.ready,
  }
}

const styles = `
.runtime-setup-card{--runtime-line:rgba(143,165,190,.2);--runtime-muted:#9ba9bb;display:grid;gap:1rem;padding:clamp(1.15rem,2vw,1.7rem);border:1px solid var(--runtime-line);border-radius:1.25rem;background:linear-gradient(145deg,rgba(28,40,58,.88),rgba(17,25,38,.92));color:#eef4fc;box-shadow:0 18px 48px rgba(0,0,0,.16)}
.runtime-setup-card *{box-sizing:border-box}.runtime-setup-card__head{display:flex;align-items:flex-start;justify-content:space-between;gap:1rem}.runtime-setup-card__eyebrow{margin:0 0 .25rem;color:#9bb9de;font-size:.72rem;font-weight:750;letter-spacing:.12em;text-transform:uppercase}.runtime-setup-card h2{margin:0;font-size:1.25rem;letter-spacing:-.025em}.runtime-setup-card__intro{margin:.45rem 0 0;color:var(--runtime-muted);font-size:.9rem;line-height:1.5}
.runtime-setup-card__banner{display:flex;align-items:center;gap:.7rem;padding:.85rem 1rem;border:1px solid rgba(144,166,192,.22);border-radius:.85rem;background:rgba(10,18,29,.48);font-weight:700;line-height:1.4}.runtime-setup-card__banner::before{width:.65rem;height:.65rem;flex:none;border-radius:50%;background:#e4ae63;box-shadow:0 0 0 .25rem rgba(228,174,99,.12);content:""}.runtime-setup-card__banner[data-state="connected"]::before{background:#62d69a;box-shadow:0 0 0 .25rem rgba(98,214,154,.12)}.runtime-setup-card__banner[data-state="desktop-required"]::before{background:#95a6bb;box-shadow:0 0 0 .25rem rgba(149,166,187,.12)}
.runtime-setup-card__form{display:grid;gap:.9rem}.runtime-setup-card__field{display:grid;gap:.4rem;min-width:0}.runtime-setup-card__field label,.runtime-setup-card__field-label{font-size:.83rem;font-weight:650}.runtime-setup-card__field small{color:var(--runtime-muted);font-size:.76rem;line-height:1.4}.runtime-setup-card__input-row{display:flex;gap:.5rem}.runtime-setup-card input{width:100%;min-width:0;padding:.72rem .8rem;border:1px solid rgba(160,181,205,.27);border-radius:.65rem;background:rgba(6,13,22,.52);color:#f1f6fc;font:inherit;font-size:.86rem}.runtime-setup-card input::placeholder{color:#7f8da0}.runtime-setup-card input:focus-visible,.runtime-setup-card button:focus-visible,.runtime-setup-card summary:focus-visible{outline:2px solid #89b9f5;outline-offset:2px}.runtime-setup-card button{border:1px solid rgba(150,180,216,.24);border-radius:.65rem;padding:.68rem .9rem;background:rgba(123,162,209,.13);color:#edf5ff;font:inherit;font-size:.83rem;font-weight:700;cursor:pointer}.runtime-setup-card button:hover:not(:disabled){background:rgba(123,162,209,.24)}.runtime-setup-card button:disabled{cursor:not-allowed;opacity:.55}.runtime-setup-card__browse{white-space:nowrap}.runtime-setup-card__root-list{display:grid;gap:.55rem}.runtime-setup-card__add-root{justify-self:start}.runtime-setup-card__actions{display:flex;flex-wrap:wrap;gap:.6rem;padding-top:.2rem}.runtime-setup-card__actions .runtime-setup-card__primary{border-color:rgba(109,173,255,.43);background:linear-gradient(135deg,#346eb3,#285a97)}.runtime-setup-card__message{margin:0;padding:.75rem .9rem;border-radius:.7rem;background:rgba(113,150,194,.12);color:#d9e8fa;font-size:.86rem;line-height:1.45}.runtime-setup-card__message[data-kind="error"]{background:rgba(201,104,94,.13);color:#ffd8d1}.runtime-setup-card__details{border-top:1px solid var(--runtime-line);padding-top:.75rem}.runtime-setup-card__details summary{color:#b8c8da;font-size:.82rem;font-weight:700;cursor:pointer}.runtime-setup-card__detail-content{display:grid;gap:.8rem;padding-top:.9rem}.runtime-setup-card__engine-summary{display:grid;gap:.3rem;color:var(--runtime-muted);font-size:.78rem}.runtime-setup-card__engine-summary strong{color:#dbe8f6}.runtime-setup-card__component-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,12.5rem),1fr));gap:.55rem}.runtime-setup-card__component{display:grid;gap:.25rem;padding:.7rem .75rem;border:1px solid var(--runtime-line);border-radius:.7rem;background:rgba(9,16,25,.48)}.runtime-setup-card__component-head{display:flex;justify-content:space-between;gap:.5rem;font-size:.78rem}.runtime-setup-card__component-state{color:var(--runtime-muted)}.runtime-setup-card__component-state[data-ready="true"]{color:#81d9a5}.runtime-setup-card__component-state[data-ready="false"]{color:#f3be87}.runtime-setup-card__component small{overflow-wrap:anywhere;color:var(--runtime-muted);font-size:.72rem;line-height:1.4}.runtime-setup-card__tool-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,15rem),1fr));gap:.55rem}.runtime-setup-card__tool{display:grid;gap:.22rem;padding:.7rem .75rem;border:1px solid var(--runtime-line);border-radius:.7rem;background:rgba(9,16,25,.48);font-size:.76rem}.runtime-setup-card__tool strong{color:#dbe8f6}.runtime-setup-card__tool span,.runtime-setup-card__tool code{overflow-wrap:anywhere;color:var(--runtime-muted)}.runtime-setup-card__technical{margin:0;padding:.7rem;overflow:auto;border-radius:.6rem;background:rgba(4,8,13,.56);color:#b9c6d5;font:12px/1.5 ui-monospace,SFMono-Regular,Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere}
@media(max-width:620px){.runtime-setup-card__head{display:grid}.runtime-setup-card__input-row{align-items:stretch}.runtime-setup-card__browse{padding-inline:.65rem!important}}
`

export interface RuntimeSetupCardProps {
  capabilities?: CapabilitiesProbe
  onRuntimeChanged?: () => void
}

export function RuntimeSetupCard({ capabilities, onRuntimeChanged }: RuntimeSetupCardProps) {
  const desktopApp = isTauri()
  const [config, setConfig] = useState<RuntimeConfigSnapshot | null>(null)
  const [loading, setLoading] = useState(desktopApp)
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState<string | null>(null)
  const [messageKind, setMessageKind] = useState<'info' | 'error'>('info')
  const [technicalError, setTechnicalError] = useState<string | null>(null)
  const readiness = getRuntimeReadiness(desktopApp, config, capabilities)

  useEffect(() => {
    if (!desktopApp) return
    let current = true
    void getRuntimeConfig()
      .then((nextConfig) => {
        if (current) setConfig(nextConfig)
      })
      .catch((error: unknown) => {
        if (!current) return
        setMessage('Local setup could not be loaded. You can still enter the paths below.')
        setMessageKind('error')
        setTechnicalError(errorDetail(error))
      })
      .finally(() => {
        if (current) setLoading(false)
      })
    return () => {
      current = false
    }
  }, [desktopApp])

  const draft = config ?? EMPTY_RUNTIME_CONFIG
  const updateConfig = (patch: Partial<RuntimeConfig>) => {
    setConfig((current) => ({ ...(current ?? EMPTY_RUNTIME_CONFIG), ...patch }))
    setTechnicalError(null)
  }

  const browseWeights = async (index: number) => {
    const result = await pickOutputDirectory('Choose a local models folder')
    if (result.status === 'selected' && result.paths[0]) {
      const roots = [...draft.weights_roots]
      roots[index] = result.paths[0]
      updateConfig({ weights_roots: roots })
      return
    }
    if (result.status === 'cancelled') return
    setMessage('The folder picker could not be opened. You can paste the folder path instead.')
    setMessageKind('error')
    setTechnicalError(result.message || `Folder picker status: ${result.status}`)
  }

  const save = async () => {
    setBusy(true)
    setMessage(null)
    setTechnicalError(null)
    try {
      const nextConfig: RuntimeConfig = {
        python_executable: draft.python_executable?.trim() || null,
        weights_roots: draft.weights_roots.map((root) => root.trim()).filter(Boolean),
        ltx_worker_python: draft.ltx_worker_python?.trim() || null,
      }
      const response = await saveRuntimeConfig(nextConfig)
      setConfig(response.config)
      onRuntimeChanged?.()
      setMessage('Setup saved. Core restarted with your local GPU environment.')
      setMessageKind('info')
    } catch (error) {
      setMessage('Setup could not be saved. Check the paths and try again.')
      setMessageKind('error')
      setTechnicalError(errorDetail(error))
    } finally {
      setBusy(false)
    }
  }

  const reset = async () => {
    setBusy(true)
    setMessage(null)
    setTechnicalError(null)
    try {
      await resetRuntimeConfig()
      setConfig(EMPTY_RUNTIME_CONFIG)
      onRuntimeChanged?.()
      setMessage('Setup has been reset to the default configuration.')
      setMessageKind('info')
    } catch (error) {
      setMessage('Setup could not be reset. Please try again.')
      setMessageKind('error')
      setTechnicalError(errorDetail(error))
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="runtime-setup-card" aria-labelledby="runtime-setup-title">
      <style>{styles}</style>
      <header className="runtime-setup-card__head">
        <div>
          <p className="runtime-setup-card__eyebrow">Local setup</p>
          <h2 id="runtime-setup-title">GPU &amp; Models</h2>
          <p className="runtime-setup-card__intro">Connect Nirmal Studio to the Python environment and model folders already on this PC.</p>
        </div>
      </header>

      <div className="runtime-setup-card__banner" data-state={readiness.kind} role="status" aria-live="polite">
        {readiness.label}
      </div>

      {loading && <p className="runtime-setup-card__intro" aria-live="polite">Checking saved local setup…</p>}

      <div className="runtime-setup-card__form">
        <div className="runtime-setup-card__field">
          <label htmlFor="runtime-python">CUDA Python executable</label>
          <input
            id="runtime-python"
            type="text"
            autoComplete="off"
            spellCheck={false}
            placeholder={String.raw`F:\Nirmal\.venv\Scripts\python.exe`}
            value={draft.python_executable ?? ''}
            onChange={(event) => updateConfig({ python_executable: event.currentTarget.value || null })}
            disabled={!desktopApp || loading || busy}
          />
          <small>Choose the local Python environment that has your CUDA packages installed.</small>
        </div>

        <div className="runtime-setup-card__field">
          <span className="runtime-setup-card__field-label">Model folders</span>
          <small>Common locations: F:\Nirmal\nirmal-core\models and F:\kukkiri\models. Add more folders if needed.</small>
          <div className="runtime-setup-card__root-list">
            {(draft.weights_roots.length > 0 ? draft.weights_roots : ['']).map((root, index) => (
              <div className="runtime-setup-card__input-row" key={`weights-root-${index}`}>
                <input
                  aria-label={`Model folder ${index + 1}`}
                  type="text"
                  autoComplete="off"
                  spellCheck={false}
                  placeholder={index === 0 ? 'F:\\Nirmal\\nirmal-core\\models' : 'F:\\kukkiri\\models'}
                  value={root}
                  onChange={(event) => {
                    const roots = [...draft.weights_roots]
                    roots[index] = event.currentTarget.value
                    updateConfig({ weights_roots: roots })
                  }}
                  disabled={!desktopApp || loading || busy}
                />
                <button className="runtime-setup-card__browse" type="button" onClick={() => void browseWeights(index)} disabled={!desktopApp || loading || busy}>
                  Browse
                </button>
              </div>
            ))}
          </div>
          <button
            className="runtime-setup-card__add-root"
            type="button"
            onClick={() => updateConfig({ weights_roots: [...draft.weights_roots, ''] })}
            disabled={!desktopApp || loading || busy}
          >
            Add another folder
          </button>
        </div>

        <div className="runtime-setup-card__field">
          <label htmlFor="runtime-ltx-python">Optional LTX Python executable</label>
          <input
            id="runtime-ltx-python"
            type="text"
            autoComplete="off"
            spellCheck={false}
            placeholder={String.raw`F:\kukkiri\python.exe`}
            value={draft.ltx_worker_python ?? ''}
            onChange={(event) => updateConfig({ ltx_worker_python: event.currentTarget.value || null })}
            disabled={!desktopApp || loading || busy}
          />
        </div>

        <div className="runtime-setup-card__actions">
          <button className="runtime-setup-card__primary" type="button" onClick={() => void save()} disabled={!desktopApp || loading || busy}>
            {busy ? 'Working…' : 'Save & Restart Core'}
          </button>
          <button type="button" onClick={() => void reset()} disabled={!desktopApp || loading || busy}>
            {busy ? 'Please wait…' : 'Reset to Default'}
          </button>
        </div>
      </div>

      {message && <p className="runtime-setup-card__message" data-kind={messageKind} role={messageKind === 'error' ? 'alert' : 'status'}>{message}</p>}

      <details className="pro-diagnostics-disclosure runtime-setup-card__details">
        <summary>Developer Diagnostics (Engine Components &amp; FFmpeg)</summary>
        <div className="runtime-setup-card__detail-content">
          <div className="runtime-setup-card__engine-summary">
            {capabilities?.state === 'loaded' ? (
              <>
                <strong>Pipeline: {capabilities.value.pipeline.available ? 'available' : 'unavailable'}</strong>
                <span>GPU probe: {capabilities.value.gpu_probe.available ? 'available' : 'unavailable'}</span>
              </>
            ) : (
              <strong>{capabilities?.state === 'failed' ? 'Capabilities probe failed' : 'Capabilities probe not available'}</strong>
            )}
            {capabilities?.state === 'failed' && <span>{capabilities.message}</span>}
          </div>

          <div className="runtime-setup-card__component-grid" aria-label="Engine components">
            {RUNTIME_COMPONENT_NAMES.map((name) => {
              const state = componentState(capabilities, name)
              return (
                <div className="runtime-setup-card__component" key={name}>
                  <div className="runtime-setup-card__component-head">
                    <strong>{name}</strong>
                    <span className="runtime-setup-card__component-state" data-ready={state.ready === null ? 'unknown' : String(state.ready)}>{state.label}</span>
                  </div>
                  <small>{state.detail}</small>
                </div>
              )
            })}
          </div>

          <div className="runtime-setup-card__tool-grid">
            {(['ffmpeg', 'ffprobe'] as const).map((toolName) => {
              const tool = capabilities?.state === 'loaded' ? capabilities.value.media_tools[toolName] : null
              return (
                <div className="runtime-setup-card__tool" key={toolName}>
                  <strong>{toolName}</strong>
                  <span>{tool ? (tool.available ? 'Available' : 'Unavailable') : 'Not reported'}</span>
                  <span>Version: {tool?.version ?? 'Not reported'}</span>
                  <code>{tool?.path ?? 'Path not reported'}</code>
                  {tool?.reason && <span>{tool.reason}</span>}
                </div>
              )
            })}
            {capabilities?.state === 'loaded' && (
              <div className="runtime-setup-card__tool">
                <strong>FFmpeg GPU features</strong>
                <span>Verified: {capabilities.value.media_tools.ffmpeg_features.verified ? 'yes' : 'no'}</span>
                <span>NVENC: {capabilities.value.media_tools.ffmpeg_features.nvenc_encoders.join(', ') || 'None reported'}</span>
                <span>Hardware acceleration: {capabilities.value.media_tools.ffmpeg_features.hwaccels.join(', ') || 'None reported'}</span>
              </div>
            )}
          </div>

          <div className="runtime-setup-card__engine-summary">
            <strong>Saved runtime paths</strong>
            <span>CUDA Python: {safePath(config?.python_executable)}</span>
            <span>Active Python: {safePath(config?.active_python)}</span>
            <span>Model folders: {config?.weights_roots.filter(Boolean).join(' · ') || 'Not configured'}</span>
            <span>Active model folders: {config?.active_weights_roots?.filter(Boolean).join(' · ') || 'Not reported'}</span>
          </div>

          {technicalError && <pre className="runtime-setup-card__technical">{technicalError}</pre>}
        </div>
      </details>
    </section>
  )
}

export default RuntimeSetupCard
