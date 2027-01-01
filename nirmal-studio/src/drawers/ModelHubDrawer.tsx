import { useCallback, useEffect, useRef, useState, type FormEvent } from 'react'
import type { CoreConnection } from '../lib/coreClient'
import { licenseAccepted, pushLicenseChoice, storeLicenseChoice } from '../lib/licenseAcceptance'
import {
  cancelModelDownload, fetchModelHub, getModelDownloadSnapshot, getModelHubSummary, getWeightRoots, importKukkiriFolder,
  isModelDownloading, normalizeHubItem, saveHuggingFaceToken, saveWeightRoots, startModelDownload,
  type HubModelEntry, type ModelCategory,
} from '../lib/modelHubClient'
import { pickUpscaleFolder } from '../lib/upscalePicker'
import { ModelHubCardList, isNonCommercial } from './ModelHubCardList'

export interface ModelHubDrawerProps {
  connection: CoreConnection
  open: boolean
  onClose: () => void
  /** Called after a change that restarts Nirmal Core, so the connection can be reloaded. */
  onCoreRestart: () => void
}

const CATEGORIES: ReadonlyArray<[ModelCategory, string]> = [
  ['all', 'All'], ['restoration', 'Restoration'], ['detector', 'Detectors'], ['upscale', 'Upscale'], ['subtitle', 'Subtitles'], ['lora', 'LoRA'],
]

const HUB_STYLES = `
.op-hub-backdrop { position: fixed; z-index: 900; inset: 0; display: flex; justify-content: flex-end; background: rgba(0, 0, 0, .45); }
.op-hub-drawer { display: flex; flex-direction: column; gap: 10px; width: min(520px, 100vw); height: 100%; overflow: auto; padding: 14px; border-left: 1px solid var(--nrm-border-strong, #515b64); color: var(--nrm-text-primary, #f2f4f6); background: var(--nrm-bg-panel, #202428); font-size: 12px; }
.op-hub-drawer h2, .op-hub-drawer h3 { margin: 0; font-size: 14px; }
.op-hub-row { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }
.op-hub-row input[type="text"], .op-hub-row input[type="password"] { flex: 1; min-width: 160px; }
.op-hub-drawer button, .op-hub-drawer input:not([type="checkbox"]) { min-height: 28px; padding: 0 9px; border: 1px solid var(--nrm-border, #3b4249); border-radius: 5px; color: inherit; background: var(--nrm-bg-raised, #292e33); font: inherit; }
.op-hub-drawer button { cursor: pointer; }
.op-hub-drawer button:disabled { opacity: .55; cursor: not-allowed; }
.op-hub-drawer button[aria-pressed="true"] { border-color: var(--nrm-accent, #79bfff); }
.op-hub-list { display: grid; gap: 8px; margin: 0; padding: 0; list-style: none; }
.op-hub-card { display: grid; gap: 6px; padding: 10px; border: 1px solid var(--nrm-border, #3b4249); border-radius: 7px; }
.op-hub-card-head { display: flex; justify-content: space-between; gap: 8px; }
.op-hub-status[data-ready="true"] { color: var(--nrm-success, #56c596); }
.op-hub-badges { display: flex; flex-wrap: wrap; gap: 5px; }
.op-hub-badges span { padding: 1px 6px; border: 1px solid var(--nrm-border, #3b4249); border-radius: 4px; font-size: 10px; }
.op-hub-badges span[data-warning="true"] { border-color: var(--nrm-warning, #e6b45e); color: var(--nrm-warning, #e6b45e); }
.op-hub-note { margin: 0; color: var(--nrm-text-muted, #a8b0b8); overflow-wrap: anywhere; }
.op-hub-note[data-error="true"] { color: var(--nrm-danger, #f47d7d); }
.op-hub-card progress { width: 100%; }
.op-hub-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.op-hub-actions a { color: var(--nrm-accent, #79bfff); }
.op-hub-license { display: grid; gap: 8px; padding: 10px; border: 1px solid var(--nrm-warning, #e6b45e); border-radius: 7px; }
`

const messageOf = (error: unknown) => (error instanceof Error ? error.message : String(error))

export function ModelHubDrawer({ connection, open, onClose, onCoreRestart }: ModelHubDrawerProps) {
  const [models, setModels] = useState<HubModelEntry[]>([])
  const [category, setCategory] = useState<ModelCategory>('all')
  const [status, setStatus] = useState('')
  const [busyId, setBusyId] = useState<string | null>(null)
  const [token, setToken] = useState('')
  const [accepted, setAccepted] = useState(() => licenseAccepted())
  const [pending, setPending] = useState<HubModelEntry | null>(null)
  const [roots, setRoots] = useState<string[] | null>(null)
  const [rootInput, setRootInput] = useState('')
  const modelsRef = useRef(models)
  modelsRef.current = models

  const refresh = useCallback(async () => {
    if (!connection.connected) {
      setStatus('Core runtime is not connected.')
      return
    }
    try {
      setModels(await fetchModelHub(connection))
      setStatus('')
    } catch (error) {
      setStatus(messageOf(error))
    }
  }, [connection])

  useEffect(() => {
    if (!open) return
    void refresh()
    setAccepted(licenseAccepted())
    getWeightRoots().then(setRoots).catch(() => setRoots(null))
  }, [open, refresh])

  useEffect(() => {
    if (!open) return
    const onKeyDown = (event: KeyboardEvent) => { if (event.key === 'Escape') onClose() }
    document.addEventListener('keydown', onKeyDown)
    return () => document.removeEventListener('keydown', onKeyDown)
  }, [open, onClose])

  const hasActiveDownload = models.some(isModelDownloading)
  useEffect(() => {
    if (!open || !hasActiveDownload || !connection.connected) return
    const controller = new AbortController()
    let inFlight = false
    const poll = async () => {
      if (inFlight) return
      inFlight = true
      let finished = false
      for (const model of modelsRef.current.filter(isModelDownloading)) {
        try {
          const snapshot = await getModelDownloadSnapshot(connection, model.model_id, fetch, controller.signal)
          if (controller.signal.aborted) return
          if (snapshot === null) continue
          setModels((current) => current.map((entry) => (
            entry.model_id === model.model_id ? normalizeHubItem({ model_id: entry.model_id, download_state: snapshot }, entry) : entry
          )))
          const state = typeof snapshot === 'string' ? snapshot : snapshot.state
          if (state && state !== 'downloading' && state !== 'verifying') finished = true
        } catch (error) {
          if (!controller.signal.aborted) setStatus(messageOf(error))
        }
      }
      inFlight = false
      if (finished && !controller.signal.aborted) void refresh()
    }
    const timer = window.setInterval(() => { void poll() }, 1200)
    return () => { controller.abort(); window.clearInterval(timer) }
  }, [open, hasActiveDownload, connection, refresh])

  /** Runs one hub action with a single busy flag and error line. */
  const run = async (id: string, action: () => Promise<string | void>) => {
    setBusyId(id)
    setStatus('')
    try {
      const message = await action()
      await refresh()
      if (message) setStatus(message)
    } catch (error) {
      setStatus(messageOf(error))
    } finally {
      setBusyId(null)
    }
  }

  const recordChoice = async (next: boolean) => {
    storeLicenseChoice(next)
    setAccepted(next)
    if (connection.connected && connection.port !== null) {
      const recorded = await pushLicenseChoice(`http://127.0.0.1:${connection.port}`, { Authorization: `Bearer ${connection.sessionToken}` })
      if (!recorded) setStatus('Nirmal Core did not record the license choice; it is saved on this device.')
    }
  }

  const download = (model: HubModelEntry) => run(model.model_id, () => startModelDownload(connection, model.model_id))

  const requestDownload = (model: HubModelEntry) => {
    if (isNonCommercial(model) && !licenseAccepted()) setPending(model)
    else void download(model)
  }

  const adopt = (model: HubModelEntry) => run(model.model_id, async () => {
    const result = await importKukkiriFolder(connection, model.local_path ?? '')
    return `Verified ${result.matchedPins} pinned file(s) from that folder.`
  })

  const persistRoots = (next: string[]) => run('roots', async () => {
    await saveWeightRoots(next)
    setRoots(await getWeightRoots())
    setRootInput('')
    onCoreRestart()
    return 'Weight folders saved. Nirmal Core is restarting.'
  })

  const submitToken = (event: FormEvent) => {
    event.preventDefault()
    void run('token', async () => {
      const message = await saveHuggingFaceToken(connection, token)
      setToken('')
      return message
    })
  }

  if (!open) return null
  const summary = getModelHubSummary(models)
  const visible = category === 'all' ? models : models.filter((model) => model.category === category)

  return (
    <div className="op-hub-backdrop" onPointerDown={(event) => { if (event.target === event.currentTarget) onClose() }}>
      <style>{HUB_STYLES}</style>
      <section className="op-hub-drawer" role="dialog" aria-modal="true" aria-label="Model Hub">
        <div className="op-hub-row" style={{ justifyContent: 'space-between' }}>
          <h2>Model Hub</h2>
          <div className="op-hub-row">
            <button type="button" onClick={() => { void refresh() }}>Refresh</button>
            <button type="button" autoFocus onClick={onClose}>Close</button>
          </div>
        </div>
        <p className="op-hub-note">{summary.ready} ready · {summary.downloading} downloading · {summary.missing} missing of {summary.total}</p>
        <p className="op-hub-note" role="status" aria-live="polite">{status}</p>

        <label className="op-hub-row">
          <input type="checkbox" checked={accepted} onChange={(event) => { void recordChoice(event.target.checked) }} />
          <span>I accept the third-party Non-Commercial §2.2 model licenses (accepted at install)</span>
        </label>
        <form className="op-hub-row" onSubmit={submitToken}>
          <input type="password" aria-label="Hugging Face token" placeholder="Hugging Face token (gated models)" autoComplete="off" value={token} onChange={(event) => setToken(event.target.value)} />
          <button type="submit" disabled={!token.trim() || busyId !== null || !connection.connected}>Save token</button>
        </form>

        {pending ? (
          <div className="op-hub-license" role="alertdialog" aria-label="Non-commercial license">
            <strong>{pending.display_name}: non-commercial license</strong>
            <p className="op-hub-note">
              This third-party model is licensed for non-commercial use only ({pending.license_id ?? pending.license_label}).
              Review the publisher's license at the source link before downloading.
            </p>
            <div className="op-hub-row">
              <button type="button" onClick={() => { const model = pending; setPending(null); void recordChoice(true).then(() => download(model)) }}>Accept and download</button>
              <button type="button" onClick={() => setPending(null)}>Not now</button>
            </div>
          </div>
        ) : null}

        <div className="op-hub-row" role="group" aria-label="Model category">
          {CATEGORIES.map(([id, label]) => (
            <button key={id} type="button" aria-pressed={category === id} onClick={() => setCategory(id)}>{label}</button>
          ))}
        </div>
        <ModelHubCardList
          models={visible}
          busyId={busyId}
          onDownload={requestDownload}
          onAdopt={(model) => { void adopt(model) }}
          onCancel={(model) => { void run(model.model_id, () => cancelModelDownload(connection, model.model_id)) }}
        />

        <h3>Weight folders</h3>
        {roots === null ? <p className="op-hub-note">Weight folders are configured in the Nirmal Studio desktop app.</p> : (
          <>
            {roots.map((root) => (
              <div className="op-hub-row" key={root}>
                <span className="op-hub-note" style={{ flex: 1 }}>{root}</span>
                <button type="button" disabled={busyId !== null} onClick={() => { void persistRoots(roots.filter((entry) => entry !== root)) }}>Remove</button>
              </div>
            ))}
            <div className="op-hub-row">
              <input type="text" aria-label="New weights folder path" placeholder="F:\Models\weights" value={rootInput} onChange={(event) => setRootInput(event.target.value)} />
              <button type="button" onClick={() => { void pickUpscaleFolder('Choose a weights folder').then((result) => { if (result.status === 'selected') setRootInput(result.paths[0] ?? '') }) }}>Browse…</button>
              <button type="button" disabled={!rootInput.trim() || busyId !== null} onClick={() => { void persistRoots([...roots, rootInput]) }}>Add folder</button>
            </div>
            <p className="op-hub-note">Saving weight folders restarts Nirmal Core.</p>
          </>
        )}
      </section>
    </div>
  )
}

export default ModelHubDrawer
