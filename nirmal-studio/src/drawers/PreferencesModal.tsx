import { useEffect, useRef, useState, type FormEvent } from 'react'
import { InfoTip } from '../components/InfoTip'
import { UpdateNotificationBanner, type UpdateNotificationBannerProps } from '../components/UpdateNotificationBanner'
import { VersionHistoryPanel } from '../components/VersionHistoryPanel'
import { PERFORMANCE_MODES, type PerformanceMode } from '../components/upscale/types'
import { CURRENT_APP_VERSION, shouldShowUpdateNotification, validateManifestUrl } from '../lib/updaterClient'
import { SCENE_EFFECTS, scenePrefsActions, scenePrefsStore, useScenePrefs, type SceneEffectId } from '../scene/scenePrefsStore'
import { OPTICAL_THEMES, isOpticalThemeId } from '../scene/themes'
import { queueActions, useQueueStore } from '../stores/queueStore'
import { themeStore, useThemeStore } from '../stores/themeStore'

const FOCUSABLE_SELECTOR = [
  'a[href]', 'button:not([disabled])', 'input:not([disabled]):not([type="hidden"])',
  'select:not([disabled])', 'textarea:not([disabled])', '[tabindex]:not([tabindex="-1"])',
].join(', ')

/** Controls inside `root` that can take focus, in document order. */
export function focusableWithin(root: HTMLElement | null): HTMLElement[] {
  return root ? Array.from(root.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR)) : []
}

/** Keeps Tab and Shift+Tab inside `root`, wrapping at either end, for modal dialogs and menus. */
export function trapTabKey(event: KeyboardEvent, root: HTMLElement | null): void {
  if (event.key !== 'Tab' || !root) return
  const items = focusableWithin(root)
  const first = items[0]
  const last = items[items.length - 1]
  if (!first || !last) {
    event.preventDefault()
    return
  }
  const active = document.activeElement
  const inside = active instanceof HTMLElement && root.contains(active)
  if (event.shiftKey) {
    if (!inside || active === first) {
      event.preventDefault()
      last.focus()
    }
  } else if (!inside || active === last) {
    event.preventDefault()
    first.focus()
  }
}

/**
 * Returns focus to the element that opened a dialog once it closes. The opener is read while rendering,
 * never in an effect: the dialog's autoFocus has already moved focus onto Close by the time effects run.
 */
export function useRestoreFocus(open: boolean): void {
  const opener = useRef<Element | null>(null)
  const wasOpen = useRef(false)
  // Read only while the dialog is not mounted: on closed renders, and on the render that opens it, before autoFocus commits.
  // The render that closes it still has the dialog in the DOM, so focus there is inside the dialog and must not be read.
  if (typeof document !== 'undefined' && !wasOpen.current) opener.current = document.activeElement
  wasOpen.current = open
  useEffect(() => {
    if (!open) return undefined
    return () => {
      const target = opener.current
      if (target instanceof HTMLElement && target.isConnected) target.focus()
    }
  }, [open])
}

/** Applies a 3D backdrop choice. A backdrop only shows when the scene is on, so Lite mode turns off with it. */
export function chooseSceneBackdrop(effect: SceneEffectId): void {
  scenePrefsActions.setEffect(effect)
  if (scenePrefsStore.getState().liteMode) scenePrefsActions.setLiteMode(false)
}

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
  updateBanner?: UpdateNotificationBannerProps
  allowCpuFallback: boolean
  onAllowCpuFallbackChange: (allow: boolean) => void
}

const PERFORMANCE_LABELS: Record<PerformanceMode, string> = {
  turbo_trt: 'Turbo (TensorRT)',
  balanced: 'Balanced',
  cinema: 'Cinema (quality first)',
}

const PREFS_STYLES = `
.op-prefs-backdrop { position: fixed; z-index: 950; inset: 0; display: grid; place-items: center; padding: 16px; background: var(--op-scrim); -webkit-backdrop-filter: blur(8px); backdrop-filter: blur(8px); animation: op-fade-in var(--op-dur-med) var(--op-ease-spring); }
.op-prefs { display: grid; gap: 14px; width: min(520px, 100%); max-height: 90vh; overflow: auto; padding: 20px; border: 1px solid var(--op-border-strong); border-radius: 22px; color: var(--op-ink); background: var(--op-glass-3); -webkit-backdrop-filter: blur(28px) saturate(1.4); backdrop-filter: blur(28px) saturate(1.4); box-shadow: var(--op-shadow-pop), inset 0 1px 0 var(--op-rim-specular); font-size: 0.8125rem; animation: op-prefs-pop 0.3s var(--op-ease-spring) both; }
.op-prefs h2 { margin: 0; font-size: 1.02rem; font-weight: 700; letter-spacing: -0.015em; }
.op-prefs label.op-prefs-field { display: grid; gap: 5px; font-weight: 600; }
.op-prefs button, .op-prefs select, .op-prefs input[type="text"] { min-height: 34px; padding: 0 12px; border: 1px solid var(--op-border-control); border-radius: 10px; color: inherit; background: var(--op-well); font: inherit; font-weight: 600; transition: transform var(--op-dur-fast) var(--op-ease-spring), border-color var(--op-dur-fast) var(--op-ease-spring); }
.op-prefs button:hover { border-color: var(--op-border-strong); transform: translate3d(0, -1px, 0); }
.op-prefs-row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.op-prefs-grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
.op-prefs-warning { margin: 0; padding: 10px 12px; border: 1px solid color-mix(in srgb, var(--op-warning) 55%, var(--op-border-subtle)); border-radius: 12px; background: color-mix(in srgb, var(--op-warning) 10%, var(--op-well)); color: var(--op-warning); font-size: 0.76rem; line-height: 1.45; }
.op-prefs-note { margin: 0; color: var(--op-ink-muted); font-size: 0.75rem; font-weight: 400; line-height: 1.4; }
@keyframes op-prefs-pop { from { opacity: 0; transform: translate3d(0, 14px, 0) scale(0.97); } }
`

export function PreferencesModal({
  open, onClose, manifestUrl, onSaveManifestUrl, autoCheckEnabled, onAutoCheckChange, onCheckForUpdates, updateMessage,
  updateBanner, allowCpuFallback, onAllowCpuFallbackChange,
}: PreferencesModalProps) {
  const theme = useThemeStore((state) => state.theme)
  const performanceMode = useQueueStore((state) => state.performanceMode)
  const sceneEffect = useScenePrefs((state) => state.effect)
  const liteMode = useScenePrefs((state) => state.liteMode)
  const [draft, setDraft] = useState(manifestUrl)
  const [urlError, setUrlError] = useState<string | null>(null)
  const dialogRef = useRef<HTMLElement>(null)
  // Snoozing or dismissing the banner hides it; the version history below must then stay visible. Keyed by version.
  const [bannerHiddenFor, setBannerHiddenFor] = useState<string | null>(null)
  const bannerVersion = updateBanner?.checkResult?.target_version ?? null
  const bannerShown = Boolean(updateBanner) && bannerHiddenFor !== bannerVersion
    && shouldShowUpdateNotification(updateBanner?.checkResult ?? null, updateBanner?.updateState)
  const banner: UpdateNotificationBannerProps | null = updateBanner ? {
    ...updateBanner,
    onSnoozed: (state, version) => {
      setBannerHiddenFor(version)
      updateBanner.onSnoozed?.(state, version)
    },
    onDismissed: () => {
      setBannerHiddenFor(bannerVersion)
      updateBanner.onDismissed?.()
    },
  } : null

  useEffect(() => {
    setDraft(manifestUrl)
    setUrlError(null)
  }, [manifestUrl, open])

  // A reopened dialog mounts the banner afresh, so its hidden state starts over too.
  useEffect(() => {
    if (!open) setBannerHiddenFor(null)
  }, [open])

  useEffect(() => {
    if (!open) return
    const onKeyDown = (event: KeyboardEvent) => {
      // Claimed on document, so LiveTerminalDrawer (which skips defaultPrevented Escapes) stays open underneath.
      if (event.key === 'Escape') {
        event.preventDefault()
        onClose()
      } else trapTabKey(event, dialogRef.current)
    }
    document.addEventListener('keydown', onKeyDown)
    return () => document.removeEventListener('keydown', onKeyDown)
  }, [open, onClose])
  useRestoreFocus(open)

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
      <section ref={dialogRef} className="op-prefs" role="dialog" aria-modal="true" aria-label="Preferences">
        <div className="op-prefs-row" style={{ justifyContent: 'space-between' }}>
          <h2>Preferences</h2>
          <button type="button" autoFocus onClick={onClose}>Close</button>
        </div>

        <div className="op-prefs-grid-2">
          <div className="op-info-host">
            <label className="op-prefs-field">
              <span>Optical Prism theme</span>
              <select value={theme} onChange={(event) => { if (isOpticalThemeId(event.target.value)) themeStore.setState({ theme: event.target.value }) }}>
                {OPTICAL_THEMES.map((item) => <option key={item.id} value={item.id}>{item.label}</option>)}
              </select>
            </label>
            <InfoTip info="theme.menu" />
          </div>

          <div className="op-info-host">
            <label className="op-prefs-field">
              <span>3D WebGL backdrop</span>
              <select
                value={sceneEffect}
                onChange={(event) => {
                  chooseSceneBackdrop(event.target.value as SceneEffectId)
                  if (theme === 'reference-obsidian') themeStore.setState({ theme: 'prism-caustics' })
                }}
              >
                {SCENE_EFFECTS.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
              </select>
            </label>
            <InfoTip info="scene.effects" />
          </div>
        </div>
        <p className="op-prefs-note">{OPTICAL_THEMES.find((item) => item.id === theme)?.description}</p>

        <div className="op-info-host">
          <label className="op-switch-row">
            <span>Lite mode (turn 3D scene motion &amp; glass blur off)</span>
            <input
              type="checkbox"
              className="op-switch"
              checked={liteMode}
              onChange={(event) => scenePrefsActions.setLiteMode(event.target.checked)}
            />
          </label>
          <InfoTip info="scene.lite" />
        </div>

        <div className="op-info-host">
          <label className="op-prefs-field">
            <span>Default performance mode</span>
            <select value={performanceMode} onChange={(event) => queueActions.setDefaultPerformanceMode(event.target.value as PerformanceMode)}>
              {PERFORMANCE_MODES.map((mode) => <option key={mode} value={mode}>{PERFORMANCE_LABELS[mode]}</option>)}
            </select>
          </label>
          <InfoTip info="deck.performance" />
        </div>

        <div className="op-info-host">
          <label className="op-switch-row">
            <span>Allow Diagnostic CPU Fallback (Rung 4)</span>
            <input
              type="checkbox"
              className="op-switch"
              checked={allowCpuFallback}
              onChange={(event) => onAllowCpuFallbackChange(event.target.checked)}
            />
          </label>
          <InfoTip info="pref.cpuFallback" />
        </div>
        <p className="op-prefs-warning">
          When on, the diagnostic readiness check allows CPU fallback (Rung 4); normal runs are unchanged. Diagnostic only.
          Without a usable NVIDIA GPU, processing on the CPU can be many times slower than on CUDA and is not suitable for
          full-length video. Leave this off unless you are troubleshooting.
        </p>

        <form className="op-prefs-field" onSubmit={saveUrl}>
          <div className="op-info-host">
            <label className="op-prefs-field">
              <span>Custom update manifest URL</span>
              <input type="text" value={draft} placeholder="Leave empty for the default feed" onChange={(event) => setDraft(event.target.value)} />
            </label>
            <InfoTip info="pref.updateManifest" />
          </div>
          {urlError ? <p className="op-prefs-warning" role="alert">{urlError}</p> : null}
          <div className="op-prefs-row">
            <button type="submit">Save URL</button>
            <button type="button" onClick={onCheckForUpdates}>Check for updates</button>
          </div>
        </form>

        <div className="op-info-host">
          <label className="op-switch-row">
            <span>Check for updates automatically</span>
            <input
              type="checkbox"
              className="op-switch"
              checked={autoCheckEnabled}
              onChange={(event) => onAutoCheckChange(event.target.checked)}
            />
          </label>
          <InfoTip info="pref.autoUpdate" />
        </div>
        {updateMessage ? <p className="op-prefs-note" role="status">{updateMessage}</p> : null}
        {banner ? <UpdateNotificationBanner {...banner} defaultExpanded /> : null}
        {!bannerShown ? (
          <details className="op-prefs-field">
            <summary style={{ cursor: 'pointer', fontWeight: 600 }}>
              What&apos;s new &amp; full version history (v{updateBanner?.checkResult?.current_version ?? CURRENT_APP_VERSION})
            </summary>
            <VersionHistoryPanel
              currentVersion={updateBanner?.checkResult?.current_version ?? CURRENT_APP_VERSION}
              targetVersion={updateBanner?.checkResult?.target_version ?? null}
              remoteNotes={updateBanner?.checkResult?.release_notes ?? null}
              remotePublishedAt={updateBanner?.checkResult?.published_at ?? null}
              showAllByDefault
            />
          </details>
        ) : null}
      </section>
    </div>
  )
}

export default PreferencesModal
