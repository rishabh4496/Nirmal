import { useCallback, useEffect, useId, useRef, useState, type FormEvent } from 'react'
import { isTauri } from '@tauri-apps/api/core'
import type { CoreConnection } from '../lib/coreClient'
import { licenseAccepted, pushLicenseChoice, storeLicenseChoice } from '../lib/licenseAcceptance'
import {
  cancelModelDownload, fetchModelHub, getModelDownloadSnapshot, getModelHubSummary, getWeightRoots, importKukkiriFolder,
  isModelDownloading, normalizeHubItem, saveHuggingFaceToken, saveWeightRoots, startModelDownload,
  type HubModelEntry, type ModelCategory,
} from '../lib/modelHubClient'
import { pickUpscaleFolder } from '../lib/upscalePicker'
import { InfoTip } from '../components/InfoTip'
import { ModelHubCardList, isNonCommercial } from './ModelHubCardList'
import { trapTabKey, useRestoreFocus } from './PreferencesModal'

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
.op-hub-backdrop { position: fixed; z-index: 900; inset: 0; display: flex; justify-content: flex-end; padding: 12px; background: var(--op-scrim); -webkit-backdrop-filter: blur(8px); backdrop-filter: blur(8px); animation: op-fade-in var(--op-dur-med) var(--op-ease-spring); }
.op-hub-drawer { display: flex; flex-direction: column; gap: 12px; width: min(540px, 100%); height: 100%; overflow: auto; padding: 18px; border: 1px solid var(--op-border-strong); border-radius: 22px; color: var(--op-ink); background: var(--op-glass-3); -webkit-backdrop-filter: blur(28px) saturate(1.4); backdrop-filter: blur(28px) saturate(1.4); box-shadow: var(--op-shadow-pop), inset 0 1px 0 var(--op-rim-specular); font-size: 0.8rem; animation: op-hub-slide 0.32s var(--op-ease-spring) both; }
.op-hub-drawer h2, .op-hub-drawer h3 { margin: 0; font-size: 0.96rem; font-weight: 700; letter-spacing: -0.015em; }
.op-hub-row { display: flex; flex-wrap: wrap; align-items: center; gap: 7px; }
.op-hub-row input[type="text"], .op-hub-row input[type="password"] { flex: 1; min-width: 160px; }
.op-hub-drawer button, .op-hub-drawer input:not([type="checkbox"]) { min-height: 32px; padding: 0 12px; border: 1px solid var(--op-border-control); border-radius: 10px; color: inherit; background: var(--op-well); font: inherit; font-weight: 600; transition: transform var(--op-dur-fast) var(--op-ease-spring), border-color var(--op-dur-fast) var(--op-ease-spring); }
.op-hub-drawer button:hover:not(:disabled) { border-color: var(--op-border-strong); transform: translate3d(0, -1px, 0); }
.op-hub-drawer button:disabled { opacity: .48; cursor: not-allowed; }
.op-hub-drawer button[aria-pressed="true"] { border-color: var(--op-accent); background: color-mix(in srgb, var(--op-accent) 18%, var(--op-glass-2)); color: var(--op-ink); }
.op-hub-list { display: grid; gap: 9px; margin: 0; padding: 0; list-style: none; }
.op-hub-card { display: grid; gap: 7px; padding: 12px; border: 1px solid var(--op-border-subtle); border-radius: 14px; background: var(--op-well); }
.op-hub-card-head { display: flex; justify-content: space-between; gap: 8px; }
.op-hub-status[data-ready="true"] { color: var(--op-success); font-weight: 600; }
.op-hub-badges { display: flex; flex-wrap: wrap; gap: 5px; }
.op-hub-badges span { padding: 2px 7px; border: 1px solid var(--op-border-subtle); border-radius: 6px; font-family: var(--op-font-mono); font-size: 0.66rem; color: var(--op-ink-muted); }
.op-hub-badges span[data-warning="true"] { border-color: var(--op-warning); color: var(--op-warning); }
.op-hub-note { margin: 0; color: var(--op-ink-muted); overflow-wrap: anywhere; line-height: 1.42; }
.op-hub-note[data-error="true"] { color: var(--op-danger); }
.op-hub-card progress { width: 100%; accent-color: var(--op-accent); }
.op-hub-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.op-hub-actions a { color: var(--op-accent-ink); text-underline-offset: 3px; }
.op-hub-license { display: grid; gap: 8px; padding: 12px; border: 1px solid var(--op-warning); border-radius: 14px; background: color-mix(in srgb, var(--op-warning) 10%, var(--op-well)); }
@keyframes op-hub-slide { from { opacity: 0; transform: translate3d(28px, 0, 0) scale(0.985); } }
`

const messageOf = (error: unknown) => (error instanceof Error ? error.message : String(error))

/** Weight-folder note while the list is not loaded. Inside the desktop app the real load error is shown, never the browser note. */
const rootsMessage = (error: string | null): string => {
  if (!isTauri()) return 'Weight folders are configured in the Nirmal Studio desktop app.'
  return error ? `Could not load weight folders: ${error}` : 'Loading weight folders…'
}

export function ModelHubDrawer({ connection, open, onClose, onCoreRestart }: ModelHubDrawerProps) {
  const [models, setModels] = useState<HubModelEntry[]>([])
  const [category, setCategory] = useState<ModelCategory>('all')
  const [status, setStatus] = useState('')
  const [busyId, setBusyId] = useState<string | null>(null)
  const [token, setToken] = useState('')
  const [accepted, setAccepted] = useState(() => licenseAccepted())
  const [pending, setPending] = useState<HubModelEntry | null>(null)
  const [roots, setRoots] = useState<string[] | null>(null)
  const [rootsError, setRootsError] = useState<string | null>(null)
  const [rootInput, setRootInput] = useState('')
  const modelsRef = useRef(models)
  modelsRef.current = models
  const pendingRef = useRef(pending)
  pendingRef.current = pending
  const dialogRef = useRef<HTMLElement>(null)
  const notNowRef = useRef<HTMLButtonElement>(null)
  const returnFocusRef = useRef<HTMLElement | null>(null)
  const licenseBodyId = useId()
  /** Monotonic: bumped by every refresh and action so an older in-flight poll or refresh never overwrites newer state (W6-UI-05). */
  const generationRef = useRef(0)
  useRestoreFocus(open)

  const refresh = useCallback(async () => {
    if (!connection.connected) {
      setStatus('Core runtime is not connected.')
      return
    }
    const generation = ++generationRef.current
    try {
      const next = await fetchModelHub(connection)
      if (generation !== generationRef.current) return
      setModels(next)
      setStatus('')
    } catch (error) {
      if (generation === generationRef.current) setStatus(messageOf(error))
    }
  }, [connection])

  useEffect(() => {
    if (!open) return
    void refresh()
    setAccepted(licenseAccepted())
    getWeightRoots()
      .then((next) => { setRoots(next); setRootsError(null) })
      .catch((error: unknown) => { setRoots(null); setRootsError(messageOf(error)) })
  }, [open, refresh])

  // Closing the drawer discards a typed token and any open license prompt, so neither survives a reopen.
  useEffect(() => {
    if (!open) {
      setToken('')
      setPending(null)
    }
  }, [open])

  useEffect(() => {
    if (!open) return
    const onKeyDown = (event: KeyboardEvent) => {
      // Escape closes the license prompt first; the drawer stays open.
      if (event.key === 'Escape') {
        if (pendingRef.current) setPending(null)
        else onClose()
        // Consumed here, so LiveTerminalDrawer underneath does not also close.
        event.preventDefault()
      } else trapTabKey(event, dialogRef.current)
    }
    document.addEventListener('keydown', onKeyDown)
    return () => document.removeEventListener('keydown', onKeyDown)
  }, [open, onClose])

  // Focus the license prompt's "Not now" when it opens; return focus to the Download trigger when it closes.
  useEffect(() => {
    if (pending) {
      notNowRef.current?.focus()
      return
    }
    const target = returnFocusRef.current
    returnFocusRef.current = null
    if (target?.isConnected) target.focus()
  }, [pending])

  const hasActiveDownload = models.some(isModelDownloading)
  useEffect(() => {
    if (!open || !hasActiveDownload || !connection.connected) return
    const controller = new AbortController()
    let inFlight = false
    const poll = async () => {
      if (inFlight) return
      inFlight = true
      const generation = generationRef.current
      let finished = false
      for (const model of modelsRef.current.filter(isModelDownloading)) {
        try {
          const snapshot = await getModelDownloadSnapshot(connection, model.model_id, fetch, controller.signal)
          if (controller.signal.aborted) return
          if (generation !== generationRef.current) break
          if (snapshot === null) continue
          setModels((current) => current.map((entry) => (
            entry.model_id === model.model_id ? normalizeHubItem({ model_id: entry.model_id, download_state: snapshot }, entry) : entry
          )))
          const state = typeof snapshot === 'string' ? snapshot : snapshot.state
          if (state && state !== 'downloading' && state !== 'verifying') finished = true
        } catch (error) {
          if (!controller.signal.aborted && generation === generationRef.current) setStatus(messageOf(error))
        }
      }
      inFlight = false
      if (finished && !controller.signal.aborted && generation === generationRef.current) void refresh()
    }
    const timer = window.setInterval(() => { void poll() }, 1200)
    return () => { controller.abort(); window.clearInterval(timer) }
  }, [open, hasActiveDownload, connection, refresh])

  /** Runs one hub action with a single busy flag and error line. */
  const run = async (id: string, action: () => Promise<string | void>) => {
    generationRef.current += 1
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

  /** Resolves true only when Core has the choice, so a download is never started on a choice Core does not hold. */
  const recordChoice = async (next: boolean): Promise<boolean> => {
    storeLicenseChoice(next)
    setAccepted(next)
    if (!connection.connected || connection.port === null) {
      setStatus('Nirmal Core is not connected, so the license choice is saved on this device only.')
      return false
    }
    const recorded = await pushLicenseChoice(`http://127.0.0.1:${connection.port}`, { Authorization: `Bearer ${connection.sessionToken}` })
    if (!recorded) setStatus('Nirmal Core did not record the license choice; it is saved on this device.')
    return recorded
  }

  const download = (model: HubModelEntry) => run(model.model_id, () => startModelDownload(connection, model.model_id))

  const acceptAndDownload = async (model: HubModelEntry) => {
    if (!(await recordChoice(true))) return
    setPending(null)
    await download(model)
  }

  const requestDownload = (model: HubModelEntry) => {
    if (isNonCommercial(model) && !licenseAccepted()) {
      // The focused card button is the trigger; focus returns to it when the prompt closes.
      if (!returnFocusRef.current && document.activeElement instanceof HTMLElement) returnFocusRef.current = document.activeElement
      setPending(model)
    } else void download(model)
  }

  const adopt = (model: HubModelEntry) => run(model.model_id, async () => {
    const result = await importKukkiriFolder(connection, model.local_path ?? '')
    return `Verified ${result.matchedPins} pinned file(s) from that folder.`
  })

  const persistRoots = (next: string[]) => run('roots', async () => {
    await saveWeightRoots(next)
    // The save succeeded, so Core is restarting even if the readback below fails.
    onCoreRestart()
    setRootInput('')
    try {
      setRoots(await getWeightRoots())
    } catch {
      // Core is restarting; the folder list reloads the next time the drawer opens.
    }
    return 'Weight folders saved. Nirmal Core is restarting.'
  })

  const addRoot = () => {
    if (!roots || !rootInput.trim()) return
    const isWindows = typeof navigator !== 'undefined' && /Windows/i.test(navigator.userAgent)
    const key = (path: string) => (isWindows ? path.trim().toLowerCase() : path.trim())
    if (roots.some((root) => key(root) === key(rootInput))) {
      setStatus('That folder is already a weights folder. Nothing was changed.')
      return
    }
    void persistRoots([...roots, rootInput.trim()])
  }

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
      <section ref={dialogRef} className="op-hub-drawer" role="dialog" aria-modal="true" aria-label="Model Hub">
        <div className="op-hub-row" style={{ justifyContent: 'space-between' }}>
          <div className="op-info-host"><h2>Model Hub</h2><InfoTip info="hub.section" /></div>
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
          <div className="op-hub-license" role="alertdialog" aria-label="Non-commercial license" aria-describedby={licenseBodyId}>
            <strong>{pending.display_name}: non-commercial license</strong>
            <InfoTip info="hub.license" />
            <p className="op-hub-note" id={licenseBodyId}>
              This third-party model is licensed for non-commercial use only ({pending.license_id ?? pending.license_label}).
              Review the publisher's license at the source link before downloading.
            </p>
            <div className="op-hub-row">
              <button type="button" onClick={() => { if (pending) void acceptAndDownload(pending) }}>Accept and download</button>
              <button type="button" ref={notNowRef} onClick={() => setPending(null)}>Not now</button>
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

        <div className="op-info-host"><h3>Weight folders</h3><InfoTip info="hub.weightRoots" /></div>
        {roots === null ? <p className="op-hub-note" role={rootsError ? 'alert' : undefined}>{rootsMessage(rootsError)}</p> : (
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
              <button type="button" disabled={!rootInput.trim() || busyId !== null} onClick={addRoot}>Add folder</button>
            </div>
            <p className="op-hub-note">Saving weight folders restarts Nirmal Core.</p>
          </>
        )}
      </section>
    </div>
  )
}

export default ModelHubDrawer
