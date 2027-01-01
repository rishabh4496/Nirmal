import { useEffect, useState, type FormEvent } from 'react'
import { PERFORMANCE_MODES, type PerformanceMode } from '../components/upscale/types'
import { validateManifestUrl } from '../lib/updaterClient'
import { OPTICAL_THEMES, isOpticalThemeId } from '../scene/themes'
import { queueStore, useQueueStore } from '../stores/queueStore'
import { themeStore, useThemeStore } from '../stores/themeStore'

export interface PreferencesModalProps {
  open: boolean
  onClose: () => void
  manifestUrl: string
  /** Persist the override and propagate it; an empty string restores the default feed. */
  onSaveManifestUrl: (url: string) => void
  autoCheckEnabled: boolean
  onAutoCheckChange: (enabled: boolean) => void
  onCheckForUpdates: () => void
  updateMessage: string | null
  allowCpuFallback: boolean
  onAllowCpuFallbackChange: (allow: boolean) => void
}

const PERFORMANCE_LABELS: Record<PerformanceMode, string> = {
  turbo_trt: 'Turbo (TensorRT)',
  balanced: 'Balanced',
  cinema: 'Cinema (quality first)',
}

const PREFS_STYLES = `
.op-prefs-backdrop { position: fixed; z-index: 950; inset: 0; display: grid; place-items: center; padding: 16px; background: rgba(0, 0, 0, .5); }
.op-prefs { display: grid; gap: 12px; width: min(480px, 100%); max-height: 90vh; overflow: auto; padding: 16px; border: 1px solid var(--nrm-border-strong, #515b64); border-radius: 10px; color: var(--nrm-text-primary, #f2f4f6); background: var(--nrm-bg-panel, #202428); font-size: 12px; }
.op-prefs h2 { margin: 0; font-size: 15px; }
.op-prefs label.op-prefs-field { display: grid; gap: 4px; }
.op-prefs button, .op-prefs select, .op-prefs input[type="text"] { min-height: 30px; padding: 0 9px; border: 1px solid var(--nrm-border, #3b4249); border-radius: 5px; color: inherit; background: var(--nrm-bg-raised, #292e33); font: inherit; }
.op-prefs-row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.op-prefs-warning { margin: 0; padding: 8px 10px; border: 1px solid #f59e0b; border-radius: 6px; color: var(--nrm-warning, #e6b45e); }
.op-prefs-note { margin: 0; color: var(--nrm-text-muted, #a8b0b8); }
`

export function PreferencesModal({
  open, onClose, manifestUrl, onSaveManifestUrl, autoCheckEnabled, onAutoCheckChange, onCheckForUpdates, updateMessage,
  allowCpuFallback, onAllowCpuFallbackChange,
}: PreferencesModalProps) {
  const theme = useThemeStore((state) => state.theme)
  const performanceMode = useQueueStore((state) => state.performanceMode)
  const [draft, setDraft] = useState(manifestUrl)
  const [urlError, setUrlError] = useState<string | null>(null)

  useEffect(() => {
    setDraft(manifestUrl)
    setUrlError(null)
  }, [manifestUrl, open])

  useEffect(() => {
    if (!open) return
    const onKeyDown = (event: KeyboardEvent) => { if (event.key === 'Escape') onClose() }
    document.addEventListener('keydown', onKeyDown)
    return () => document.removeEventListener('keydown', onKeyDown)
  }, [open, onClose])

  if (!open) return null

  const saveUrl = (event: FormEvent) => {
    event.preventDefault()
    const result = validateManifestUrl(draft)
    setUrlError(result.valid ? null : result.error)
    if (result.valid) onSaveManifestUrl(result.normalized)
  }

  return (
    <div className="op-prefs-backdrop" onPointerDown={(event) => { if (event.target === event.currentTarget) onClose() }}>
      <style>{PREFS_STYLES}</style>
      <section className="op-prefs" role="dialog" aria-modal="true" aria-label="Preferences">
        <div className="op-prefs-row" style={{ justifyContent: 'space-between' }}>
          <h2>Preferences</h2>
          <button type="button" autoFocus onClick={onClose}>Close</button>
        </div>

        <label className="op-prefs-field">
          <span>Optical Prism theme</span>
          <select value={theme} onChange={(event) => { if (isOpticalThemeId(event.target.value)) themeStore.setState({ theme: event.target.value }) }}>
            {OPTICAL_THEMES.map((item) => <option key={item.id} value={item.id}>{item.label}</option>)}
          </select>
          <span className="op-prefs-note">{OPTICAL_THEMES.find((item) => item.id === theme)?.description}</span>
        </label>

        <label className="op-prefs-field">
          <span>Default performance mode</span>
          <select value={performanceMode} onChange={(event) => queueStore.setState({ performanceMode: event.target.value as PerformanceMode })}>
            {PERFORMANCE_MODES.map((mode) => <option key={mode} value={mode}>{PERFORMANCE_LABELS[mode]}</option>)}
          </select>
        </label>

        <label className="op-prefs-row">
          <input type="checkbox" checked={allowCpuFallback} onChange={(event) => onAllowCpuFallbackChange(event.target.checked)} />
          <span>Allow Diagnostic CPU Fallback (Rung 4)</span>
        </label>
        <p className="op-prefs-warning">
          Diagnostic only. Without a usable NVIDIA GPU, processing on the CPU can be many times slower than on CUDA and is
          not suitable for full-length video. Leave this off unless you are troubleshooting.
        </p>

        <form className="op-prefs-field" onSubmit={saveUrl}>
          <label className="op-prefs-field">
            <span>Custom update manifest URL</span>
            <input type="text" value={draft} placeholder="Leave empty for the default feed" onChange={(event) => setDraft(event.target.value)} />
          </label>
          {urlError ? <p className="op-prefs-warning" role="alert">{urlError}</p> : null}
          <div className="op-prefs-row">
            <button type="submit">Save URL</button>
            <button type="button" onClick={onCheckForUpdates}>Check for updates</button>
          </div>
        </form>

        <label className="op-prefs-row">
          <input type="checkbox" checked={autoCheckEnabled} onChange={(event) => onAutoCheckChange(event.target.checked)} />
          <span>Check for updates automatically</span>
        </label>
        {updateMessage ? <p className="op-prefs-note" role="status">{updateMessage}</p> : null}
      </section>
    </div>
  )
}

export default PreferencesModal
