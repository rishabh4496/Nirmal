import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { CoreConnection } from '../lib/coreClient'
import {
  normalizeHubItem,
  type BackendDownloadState,
  type HubModelEntry,
  type RawHubModelItem,
} from './ModelHubPanel'
import { IconCheck, IconDownload, IconLayers, IconRefresh, IconX } from './StudioIcons'

export interface TopBarModelPopoverProps {
  connection: CoreConnection
  onOpenModelsTab?: () => void
  onModelsChanged?: () => void
  fetchImpl?: typeof fetch
}

export const MODEL_HUB_PATH = '/api/v1/models/hub'
export const KUKKIRI_IMPORT_PATH = '/api/v1/models/import-kukkiri'
export const HUGGINGFACE_TOKEN_PATH = '/api/v1/credentials/huggingface'

const MODEL_POPOVER_STYLES = `
.nrm-model-widget { position: relative; display: inline-flex; align-items: center; }
.nrm-model-trigger { display: inline-flex; align-items: center; gap: 7px; min-height: 30px; max-width: 240px; padding: 0 10px; border: 1px solid var(--pro-border, var(--nrm-border, #3b4249)); border-radius: 6px; color: var(--pro-text, var(--nrm-text-primary, #f2f4f6)); background: var(--pro-surface, var(--nrm-bg-panel, #202428)); font: inherit; font-size: 12px; cursor: pointer; }
.nrm-model-trigger:hover { background: var(--pro-hover, var(--nrm-bg-raised, #292e33)); }
.nrm-model-trigger:focus-visible, .nrm-model-panel button:focus-visible, .nrm-model-panel input:focus-visible, .nrm-model-panel summary:focus-visible { outline: 2px solid var(--pro-accent, var(--nrm-accent, #79bfff)); outline-offset: 2px; }
.nrm-model-trigger-label { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.nrm-popover-panel.nrm-model-panel { position: absolute; z-index: 1000; top: calc(100% + 8px); right: 0; display: flex; flex-direction: column; width: min(520px, calc(100vw - 24px)); max-height: min(78vh, 700px); padding: 14px; border: 1px solid var(--pro-border-strong, var(--nrm-border-strong, #515b64)); border-radius: 8px; color: var(--pro-text, var(--nrm-text-primary, #f2f4f6)); background: var(--pro-popover-bg, var(--nrm-bg-panel, #202428)); box-shadow: var(--pro-shadow-popover, var(--nrm-shadow-popover, 0 10px 28px rgba(0,0,0,.32))); }
.nrm-model-panel-head { display: flex; align-items: center; justify-content: space-between; gap: 10px; }
.nrm-model-panel-head h2 { margin: 0; font-size: 14px; font-weight: 650; }
.nrm-model-close { display: inline-grid; place-items: center; width: 28px; height: 28px; border: 1px solid transparent; border-radius: 5px; color: inherit; background: transparent; cursor: pointer; }
.nrm-model-close:hover { background: var(--pro-hover, var(--nrm-bg-raised, #292e33)); }
.nrm-model-summary { display: grid; grid-template-columns: repeat(3, 1fr) auto; align-items: center; gap: 7px; margin-top: 10px; }
.nrm-model-count { display: grid; gap: 2px; padding: 7px; border: 1px solid var(--pro-border, var(--nrm-border, #3b4249)); border-radius: 5px; }
.nrm-model-count span { color: var(--pro-text-muted, var(--nrm-text-muted, #a8b0b8)); font-size: 11px; }
.nrm-model-count strong { font-size: 13px; font-variant-numeric: tabular-nums; }
.nrm-model-small-btn, .nrm-model-action-btn, .nrm-model-full-btn { display: inline-flex; align-items: center; justify-content: center; gap: 6px; min-height: 30px; padding: 0 9px; border: 1px solid var(--pro-border, var(--nrm-border, #3b4249)); border-radius: 5px; color: inherit; background: var(--pro-surface, var(--nrm-bg-panel, #202428)); font: inherit; font-size: 12px; cursor: pointer; }
.nrm-model-small-btn:hover:not(:disabled), .nrm-model-action-btn:hover:not(:disabled), .nrm-model-full-btn:hover:not(:disabled) { background: var(--pro-hover, var(--nrm-bg-raised, #292e33)); }
.nrm-model-small-btn:disabled, .nrm-model-action-btn:disabled { opacity: .55; cursor: not-allowed; }
.nrm-model-status { min-height: 18px; margin: 8px 0; color: var(--pro-text-muted, var(--nrm-text-muted, #a8b0b8)); font-size: 12px; }
.nrm-model-list { display: grid; gap: 7px; min-height: 70px; max-height: 270px; overflow: auto; padding: 1px 2px 1px 1px; }
.nrm-model-row { display: grid; grid-template-columns: minmax(0, 1fr) auto; align-items: center; gap: 8px; padding: 9px; border: 1px solid var(--pro-border, var(--nrm-border, #3b4249)); border-radius: 6px; }
.nrm-model-name { margin: 0; overflow: hidden; font-size: 12px; font-weight: 650; text-overflow: ellipsis; white-space: nowrap; }
.nrm-model-meta { display: flex; flex-wrap: wrap; gap: 4px 9px; margin-top: 4px; color: var(--pro-text-muted, var(--nrm-text-muted, #a8b0b8)); font-size: 11px; }
.nrm-model-verified { display: inline-flex; align-items: center; gap: 3px; color: var(--nrm-success, #56c596); }
.nrm-model-unverified { color: var(--nrm-warning, #e6b45e); }
.nrm-model-progress { display: flex; align-items: center; gap: 6px; margin-top: 6px; font-size: 11px; font-variant-numeric: tabular-nums; }
.nrm-model-progress progress { width: 88px; height: 5px; accent-color: var(--nrm-accent, #79bfff); }
.nrm-model-details { margin-top: 10px; border-top: 1px solid var(--pro-border, var(--nrm-border, #3b4249)); }
.nrm-model-details summary { padding: 9px 0 5px; font-size: 12px; font-weight: 600; cursor: pointer; }
.nrm-model-form { display: grid; gap: 7px; padding: 3px 0 9px; }
.nrm-model-form label { font-size: 11px; color: var(--pro-text-muted, var(--nrm-text-muted, #a8b0b8)); }
.nrm-model-form input { width: 100%; min-height: 30px; box-sizing: border-box; padding: 5px 8px; border: 1px solid var(--pro-border, var(--nrm-border, #3b4249)); border-radius: 5px; color: var(--pro-text, var(--nrm-text-primary, #f2f4f6)); background: var(--pro-surface, var(--nrm-bg-panel, #202428)); font: inherit; font-size: 12px; }
.nrm-model-form button { justify-self: start; }
.nrm-model-full-btn { margin-top: 9px; }
@media (max-width: 560px) { .nrm-popover-panel.nrm-model-panel { right: -50px; } .nrm-model-summary { grid-template-columns: repeat(3, 1fr); } .nrm-model-summary > button { grid-column: 1 / -1; justify-self: start; } }
@media (prefers-reduced-motion: reduce) { .nrm-model-widget *, .nrm-model-widget *::before, .nrm-model-widget *::after { transition: none !important; } }
html[data-nirmal-lite="on"] .nrm-popover-panel.nrm-model-panel, html[data-nirmal-gpu-saver="active"] .nrm-popover-panel.nrm-model-panel { box-shadow: none; backdrop-filter: none; }
`

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function apiBase(connection: CoreConnection): string {
  if (!connection.connected || connection.port === null || !connection.sessionToken) {
    throw new Error('Core runtime is not connected.')
  }
  return `http://127.0.0.1:${connection.port}`
}

function authHeaders(connection: CoreConnection): Record<string, string> {
  apiBase(connection)
  return {
    Accept: 'application/json',
    Authorization: `Bearer ${connection.sessionToken}`,
    'Content-Type': 'application/json',
  }
}

async function responseError(response: Response): Promise<Error> {
  const payload: unknown = await response.json().catch(() => null)
  if (isRecord(payload)) {
    const nested = isRecord(payload.error) ? payload.error : payload
    if (typeof nested.message === 'string' && nested.message.trim()) return new Error(nested.message)
  }
  return new Error(`Core request failed (${response.status}).`)
}

export function parseModelHubItems(
  payload: unknown,
  existing: readonly HubModelEntry[] = [],
): HubModelEntry[] {
  if (!isRecord(payload)) return []
  const rawItems = Array.isArray(payload.items) ? payload.items : Array.isArray(payload.models) ? payload.models : []
  const byId = new Map(existing.map((model) => [model.model_id, model]))
  const normalized: HubModelEntry[] = []
  for (const item of rawItems) {
    if (!isRecord(item) || typeof item.model_id !== 'string' || !item.model_id.trim()) continue
    normalized.push(normalizeHubItem(item as unknown as RawHubModelItem, byId.get(item.model_id)))
  }
  return normalized
}

export async function fetchModelHub(
  connection: CoreConnection,
  fetchImpl: typeof fetch = fetch,
  signal?: AbortSignal,
): Promise<HubModelEntry[]> {
  const response = await fetchImpl(`${apiBase(connection)}${MODEL_HUB_PATH}`, {
    headers: authHeaders(connection),
    ...(signal ? { signal } : {}),
  })
  if (!response.ok) throw await responseError(response)
  return parseModelHubItems(await response.json())
}

export async function startModelDownload(
  connection: CoreConnection,
  modelId: string,
  fetchImpl: typeof fetch = fetch,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetchImpl(`${apiBase(connection)}/api/v1/models/${encodeURIComponent(modelId)}/download`, {
    method: 'POST',
    headers: authHeaders(connection),
    body: JSON.stringify({}),
    ...(signal ? { signal } : {}),
  })
  if (!response.ok) throw await responseError(response)
}

export async function getModelDownloadSnapshot(
  connection: CoreConnection,
  modelId: string,
  fetchImpl: typeof fetch = fetch,
  signal?: AbortSignal,
): Promise<BackendDownloadState | string | null> {
  const response = await fetchImpl(`${apiBase(connection)}/api/v1/models/${encodeURIComponent(modelId)}/download`, {
    headers: authHeaders(connection),
    ...(signal ? { signal } : {}),
  })
  if (!response.ok) throw await responseError(response)
  const payload: unknown = await response.json()
  if (!isRecord(payload)) return null
  const snapshot = payload.download ?? payload.download_state
  return typeof snapshot === 'string' || isRecord(snapshot) ? snapshot as BackendDownloadState | string : null
}

export async function cancelModelDownload(
  connection: CoreConnection,
  modelId: string,
  fetchImpl: typeof fetch = fetch,
): Promise<void> {
  const response = await fetchImpl(`${apiBase(connection)}/api/v1/models/${encodeURIComponent(modelId)}/download/cancel`, {
    method: 'POST',
    headers: authHeaders(connection),
  })
  if (!response.ok) throw await responseError(response)
}

export async function importKukkiriFolder(
  connection: CoreConnection,
  rootPath: string,
  fetchImpl: typeof fetch = fetch,
): Promise<{ matchedPins: number; restorationReady: boolean | null }> {
  const root = rootPath.trim()
  if (!root) throw new Error('Enter a Kukkiri folder path.')
  const response = await fetchImpl(`${apiBase(connection)}${KUKKIRI_IMPORT_PATH}`, {
    method: 'POST',
    headers: authHeaders(connection),
    body: JSON.stringify({ root_path: root }),
  })
  if (!response.ok) throw await responseError(response)
  const payload: unknown = await response.json()
  const summary = isRecord(payload) && isRecord(payload.summary) ? payload.summary : null
  const matchedValue = summary?.sha256_matched_registry_pins ?? (isRecord(payload) ? payload.matched_count : null)
  const matchedPins = typeof matchedValue === 'number' && Number.isFinite(matchedValue) ? matchedValue : 0
  const restorationReady = typeof summary?.restoration_ready === 'boolean' ? summary.restoration_ready : null
  return { matchedPins, restorationReady }
}

export async function saveHuggingFaceToken(
  connection: CoreConnection,
  token: string,
  fetchImpl: typeof fetch = fetch,
): Promise<string> {
  const trimmedToken = token.trim()
  if (!trimmedToken) throw new Error('Enter a Hugging Face token.')
  const response = await fetchImpl(`${apiBase(connection)}${HUGGINGFACE_TOKEN_PATH}`, {
    method: 'PUT',
    headers: authHeaders(connection),
    body: JSON.stringify({ token: trimmedToken }),
  })
  if (!response.ok) {
    // Do not display a server payload for credential requests; it could repeat a submitted value.
    throw new Error(`Could not store the Hugging Face token (HTTP ${response.status}).`)
  }
  return 'Hugging Face token stored for this core session.'
}

function isDownloading(model: HubModelEntry): boolean {
  return model.download_state === 'downloading' || model.download_state === 'verifying'
}

export function getModelHubSummary(models: readonly HubModelEntry[]) {
  const ready = models.filter((model) => model.ready).length
  const downloading = models.filter(isDownloading).length
  return { ready, downloading, missing: Math.max(0, models.length - ready - downloading), total: models.length }
}

function downloadLabel(state: string): string {
  if (state === 'verifying') return 'Verifying'
  if (state === 'completed') return 'Downloaded'
  if (state === 'failed') return 'Download failed'
  if (state === 'cancelled') return 'Cancelled'
  if (state === 'downloading') return 'Downloading'
  return state && state !== 'idle' ? state : ''
}

export function TopBarModelPopover({
  connection,
  onOpenModelsTab,
  onModelsChanged,
  fetchImpl = fetch,
}: TopBarModelPopoverProps) {
  const [open, setOpen] = useState(false)
  const [models, setModels] = useState<HubModelEntry[]>([])
  const [hubLoaded, setHubLoaded] = useState(false)
  const [refreshing, setRefreshing] = useState(false)
  const [busyModelId, setBusyModelId] = useState<string | null>(null)
  const [kukkiriRoot, setKukkiriRoot] = useState('')
  const [hfToken, setHfToken] = useState('')
  const [statusMessage, setStatusMessage] = useState('')
  const wrapperRef = useRef<HTMLDivElement>(null)
  const connected = connection.connected && connection.port !== null && Boolean(connection.sessionToken)
  const activeIds = useMemo(() => models.filter(isDownloading).map((model) => model.model_id), [models])
  const activeKey = activeIds.join('|')
  const summary = getModelHubSummary(models)
  const pillLabel = !connected || !hubLoaded ? 'Models' : `Models · ${summary.ready}/${summary.total} ready`

  const refreshHub = useCallback(async (announce = true) => {
    if (!connection.connected || connection.port === null || !connection.sessionToken) {
      setModels([])
      setHubLoaded(false)
      if (announce) setStatusMessage('Core runtime is not connected. Model status is unavailable.')
      return
    }
    setRefreshing(true)
    try {
      const incoming = await fetchModelHub(connection, fetchImpl)
      setModels(incoming)
      setHubLoaded(true)
      if (announce) setStatusMessage(`Model Hub refreshed: ${incoming.filter((model) => model.ready).length} ready.`)
    } catch (error) {
      setModels([])
      setHubLoaded(false)
      setStatusMessage(error instanceof Error ? error.message : 'Could not load the Model Hub.')
    } finally {
      setRefreshing(false)
    }
  }, [connection.connected, connection.port, connection.sessionToken, fetchImpl])

  useEffect(() => {
    if (open) void refreshHub(false)
  }, [open, refreshHub])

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

  useEffect(() => {
    if (!connected || !activeIds.length) return
    let stopped = false
    let inFlight = false
    const controller = new AbortController()
    const poll = async () => {
      if (stopped || inFlight) return
      inFlight = true
      const results = await Promise.allSettled(activeIds.map(async (modelId) => ({
        modelId,
        state: await getModelDownloadSnapshot(connection, modelId, fetchImpl, controller.signal),
      })))
      if (!stopped) {
        const terminalObserved = results.some((result) => {
          if (result.status !== 'fulfilled' || !result.value.state) return false
          const state = result.value.state
          const name = typeof state === 'string' ? state : typeof state.state === 'string' ? state.state : null
          return name !== null && name !== 'downloading' && name !== 'verifying'
        })
        setModels((current) => current.map((model) => {
          const result = results.find((entry) => entry.status === 'fulfilled' && entry.value.modelId === model.model_id)
          if (!result || result.status !== 'fulfilled' || !result.value.state) return model
          const next = normalizeHubItem({
            model_id: model.model_id,
            download: typeof result.value.state === 'object' ? result.value.state : undefined,
            download_state: result.value.state,
          }, model)
          return next
        }))
        if (terminalObserved) {
          setStatusMessage('A model download finished. Refreshing model readiness…')
          void refreshHub(false)
          onModelsChanged?.()
        }
      }
      inFlight = false
    }
    const timer = window.setInterval(() => { void poll() }, 1200)
    return () => {
      stopped = true
      controller.abort()
      window.clearInterval(timer)
    }
  }, [activeKey, connected, connection, fetchImpl, onModelsChanged, refreshHub])

  const handleDownload = async (modelId: string) => {
    setBusyModelId(modelId)
    setStatusMessage(`Starting download for ${modelId}…`)
    try {
      await startModelDownload(connection, modelId, fetchImpl)
      setModels((current) => current.map((model) => model.model_id === modelId
        ? { ...model, download_state: 'downloading', download_percent: Math.max(0, model.download_percent) }
        : model))
      setStatusMessage(`Download started for ${modelId}.`)
      onModelsChanged?.()
    } catch (error) {
      setStatusMessage(error instanceof Error ? error.message : `Could not start download for ${modelId}.`)
    } finally {
      setBusyModelId(null)
    }
  }

  const handleCancel = async (modelId: string) => {
    setBusyModelId(modelId)
    try {
      await cancelModelDownload(connection, modelId, fetchImpl)
      setModels((current) => current.map((model) => model.model_id === modelId
        ? { ...model, download_state: 'cancelled', download_percent: 0 }
        : model))
      setStatusMessage(`Cancelled download for ${modelId}.`)
      onModelsChanged?.()
    } catch (error) {
      setStatusMessage(error instanceof Error ? error.message : `Could not cancel download for ${modelId}.`)
    } finally {
      setBusyModelId(null)
    }
  }

  const handleKukkiriImport = async () => {
    setBusyModelId('kukkiri')
    setStatusMessage('Checking the Kukkiri folder and verifying registered SHA-256 pins…')
    try {
      const result = await importKukkiriFolder(connection, kukkiriRoot, fetchImpl)
      setStatusMessage(`Kukkiri folder checked: ${result.matchedPins} registered SHA-256 pin(s) matched.${result.restorationReady === true ? ' Restoration runtime ready.' : ''}`)
      await refreshHub(false)
      onModelsChanged?.()
    } catch (error) {
      setStatusMessage(error instanceof Error ? error.message : 'Kukkiri folder import failed.')
    } finally {
      setBusyModelId(null)
    }
  }

  const handleSaveToken = async () => {
    const submittedToken = hfToken
    setHfToken('')
    setBusyModelId('token')
    try {
      setStatusMessage(await saveHuggingFaceToken(connection, submittedToken, fetchImpl))
    } catch (error) {
      setStatusMessage(error instanceof Error ? error.message : 'Could not store the Hugging Face token.')
    } finally {
      setBusyModelId(null)
    }
  }

  return (
    <div className="nrm-model-widget" ref={wrapperRef}>
      <style>{MODEL_POPOVER_STYLES}</style>
      <button
        type="button"
        className="nrm-model-trigger"
        aria-expanded={open}
        aria-haspopup="dialog"
        aria-label={`Model Hub status: ${pillLabel}`}
        onClick={() => setOpen((value) => !value)}
      >
        <IconLayers size={14} />
        <span className="nrm-model-trigger-label">{pillLabel}</span>
      </button>
      {open ? (
        <section className="nrm-popover-panel nrm-model-panel" role="dialog" aria-label="Quick Model Hub controls">
          <div className="nrm-model-panel-head">
            <h2>Model status</h2>
            <button type="button" className="nrm-model-close" aria-label="Close Model Hub status" onClick={() => setOpen(false)}>
              <IconX size={16} />
            </button>
          </div>
          {!connected ? <p className="nrm-model-status">Core runtime is offline. Connect Nirmal Core to view model status or run actions.</p> : null}
          <div className="nrm-model-summary" aria-label="Model summary counts">
            <div className="nrm-model-count"><span>Ready</span><strong>{connected && hubLoaded ? summary.ready : '—'}</strong></div>
            <div className="nrm-model-count"><span>Missing</span><strong>{connected && hubLoaded ? summary.missing : '—'}</strong></div>
            <div className="nrm-model-count"><span>Downloading</span><strong>{connected && hubLoaded ? summary.downloading : '—'}</strong></div>
            <button type="button" className="nrm-model-small-btn" disabled={!connected || refreshing} onClick={() => void refreshHub(true)}>
              <IconRefresh size={14} />{refreshing ? 'Refreshing…' : 'Refresh'}
            </button>
          </div>
          <p className="nrm-model-status" role="status" aria-live="polite">{statusMessage}</p>
          <div className="nrm-model-list" aria-label="Models">
            {connected && hubLoaded && models.length === 0 ? <p className="nrm-model-status">No models were returned by the connected Model Hub.</p> : null}
            {connected && hubLoaded ? models.map((model) => {
              const active = isDownloading(model)
              const status = active ? downloadLabel(model.download_state) : model.ready ? 'Ready' : downloadLabel(model.download_state) || 'Missing'
              return (
                <article className="nrm-model-row" key={model.model_id}>
                  <div>
                    <h3 className="nrm-model-name" title={model.display_name}>{model.display_name}</h3>
                    <div className="nrm-model-meta">
                      <span>{model.size_label}</span>
                      <span className={model.verified ? 'nrm-model-verified' : 'nrm-model-unverified'}>
                        {model.verified ? <><IconCheck size={12} /> Verified</> : 'Not verified'}
                      </span>
                      <span>{status}</span>
                    </div>
                    {active ? (
                      <div className="nrm-model-progress">
                        <progress max={100} value={Math.max(0, Math.min(100, model.download_percent))} aria-label={`${model.display_name} download progress`} />
                        <span>{Math.max(0, Math.min(100, Math.round(model.download_percent)))}%</span>
                      </div>
                    ) : null}
                  </div>
                  {active ? (
                    <button type="button" className="nrm-model-action-btn" disabled={busyModelId === model.model_id} onClick={() => void handleCancel(model.model_id)}>
                      <IconX size={13} />Cancel
                    </button>
                  ) : model.ready ? (
                    <button type="button" className="nrm-model-action-btn" disabled aria-label={`${model.display_name} is ready`}>Ready</button>
                  ) : model.download_supported ? (
                    <button type="button" className="nrm-model-action-btn" disabled={busyModelId === model.model_id || !connected} onClick={() => void handleDownload(model.model_id)}>
                      <IconDownload size={13} />{busyModelId === model.model_id ? 'Starting…' : 'Download'}
                    </button>
                  ) : (
                    <button type="button" className="nrm-model-action-btn" disabled>Unavailable</button>
                  )}
                </article>
              )
            }) : null}
          </div>
          <details className="nrm-model-details">
            <summary>Import from Kukkiri folder</summary>
            <div className="nrm-model-form">
              <label htmlFor="nrm-kukkiri-root">Local folder path</label>
              <input id="nrm-kukkiri-root" type="text" value={kukkiriRoot} onChange={(event) => setKukkiriRoot(event.target.value)} placeholder="Enter the Kukkiri models folder" />
              <button type="button" className="nrm-model-action-btn" disabled={!connected || busyModelId === 'kukkiri' || !kukkiriRoot.trim()} onClick={() => void handleKukkiriImport()}>
                {busyModelId === 'kukkiri' ? 'Checking…' : 'Check and import folder'}
              </button>
            </div>
          </details>
          <details className="nrm-model-details">
            <summary>Hugging Face token</summary>
            <div className="nrm-model-form">
              <label htmlFor="nrm-hf-token">Token for gated model downloads</label>
              <input id="nrm-hf-token" type="password" autoComplete="new-password" value={hfToken} onChange={(event) => setHfToken(event.target.value)} placeholder="Paste token" />
              <button type="button" className="nrm-model-action-btn" disabled={!connected || busyModelId === 'token' || !hfToken.trim()} onClick={() => void handleSaveToken()}>
                {busyModelId === 'token' ? 'Saving…' : 'Store token for this session'}
              </button>
            </div>
          </details>
          <button type="button" className="nrm-model-full-btn" onClick={onOpenModelsTab}>Open full Model Hub</button>
        </section>
      ) : null}
    </div>
  )
}
