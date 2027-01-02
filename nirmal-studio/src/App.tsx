import { useCallback, useEffect, useState } from 'react'
import { invoke, isTauri } from '@tauri-apps/api/core'
import { PERFORMANCE_MODES } from './components/upscale/types'
import { ModelHubDrawer } from './drawers/ModelHubDrawer'
import { PreferencesModal } from './drawers/PreferencesModal'
import { clampPanelSize } from './layout/Splitter'
import { PANEL_LIMITS, Studio, type StudioNotice } from './layout/Studio'
import { disconnectedCore, loadCoreConnection, type CoreConnection } from './lib/coreClient'
import { pushLicenseChoice } from './lib/licenseAcceptance'
import { unloadPreviewModels } from './lib/previewClient'
import { retryPendingBrowserUploads } from './stage/browserStaging'
import { INITIAL_UPDATE_BANNER_FLOW, type UpdateBannerFlow } from './components/UpdateNotificationBanner'
import type { GpuPreflightStatus } from './lib/telemetry_types'
import {
  checkForUpdates, getUpdateState, listenUpdateProgress, loadCustomManifestUrl, saveCustomManifestUrl, setAutoUpdateCheck,
  type UpdateCheckResult, type UpdateProgressEvent, type UpdateState,
} from './lib/updaterClient'
import { isOpticalThemeId } from './scene/themes'
import { queueStore } from './stores/queueStore'
import { telemetryActions, telemetryStore, useTelemetryStore } from './stores/telemetryStore'
import { themeStore, useThemeStore } from './stores/themeStore'

export const THEME_STORAGE_KEY = 'nirmal.theme-workspace.v1'
export const SHELL_PREFS_KEY = 'nirmal.shell-prefs.v1'

export interface AppProps {
  onOpenOutputFile?: (validatedPath: string) => void | { ok: boolean; message: string } | Promise<void | { ok: boolean; message: string }>
}

interface CoreRuntime {
  health: Record<string, unknown> | null
  capabilities: Record<string, unknown> | null
}

const NO_RUNTIME: CoreRuntime = { health: null, capabilities: null }
/** How often a disconnected UI asks for nirmal-core again (desktop startup or a browser-bridged core). */
const CORE_RECONNECT_MS = 3000
const messageOf = (error: unknown) => (error instanceof Error ? error.message : String(error))
const sameConnection = (a: CoreConnection, b: CoreConnection) =>
  a.connected === b.connected && a.port === b.port && a.sessionToken === b.sessionToken && a.statusMessage === b.statusMessage
/** Tauri, or a browser served from an http(s) origin (the Vite dev bridge can report a live core). */
const canReachCore = () => isTauri()
  || (typeof window !== 'undefined' && typeof window.location?.origin === 'string' && window.location.origin.startsWith('http'))

function readStored(key: string): Record<string, unknown> {
  try {
    const value: unknown = JSON.parse(localStorage.getItem(key) ?? '{}')
    return typeof value === 'object' && value !== null ? (value as Record<string, unknown>) : {}
  } catch {
    return {}
  }
}

function writeStored(key: string, value: Record<string, unknown>) {
  try {
    localStorage.setItem(key, JSON.stringify(value))
  } catch {
    // Preferences still apply for this session when storage is full or blocked.
  }
}

/** Applies persisted layout and performance preferences to the transient stores. */
export function restoreShellPreferences() {
  const saved = readStored(THEME_STORAGE_KEY)
  const size = (value: unknown, limit: { min: number; max: number }, fallback: number) =>
    typeof value === 'number' && Number.isFinite(value) ? clampPanelSize(value, limit.min, limit.max) : fallback
  themeStore.setState((current) => ({
    theme: isOpticalThemeId(saved.theme as string) ? (saved.theme as typeof current.theme) : current.theme,
    leftBinOpen: typeof saved.leftBinOpen === 'boolean' ? saved.leftBinOpen : current.leftBinOpen,
    leftBinWidthPx: size(saved.leftBinWidthPx, PANEL_LIMITS.left, current.leftBinWidthPx),
    rightDeckWidthPx: size(saved.rightDeckWidthPx, PANEL_LIMITS.right, current.rightDeckWidthPx),
    bottomDrawerHeightPx: size(saved.bottomDrawerHeightPx, PANEL_LIMITS.bottom, current.bottomDrawerHeightPx),
  }))
  const performanceMode = PERFORMANCE_MODES.find((mode) => mode === readStored(SHELL_PREFS_KEY).performanceMode)
  if (performanceMode) queueStore.setState({ performanceMode })
  // The diagnostic CPU flag lives only in telemetryStore; the shell prefs file just remembers it.
  telemetryStore.setState({ allowDiagnosticCpuFallback: readStored(SHELL_PREFS_KEY).allowCpuFallback === true })
}

function usePersistedPreferences() {
  useEffect(() => {
    restoreShellPreferences()
    const saveLayout = themeStore.subscribe(({ theme, leftBinOpen, leftBinWidthPx, rightDeckWidthPx, bottomDrawerHeightPx }) => {
      writeStored(THEME_STORAGE_KEY, { theme, leftBinOpen, leftBinWidthPx, rightDeckWidthPx, bottomDrawerHeightPx })
    })
    const saveMode = queueStore.subscribe((next, previous) => {
      if (next.performanceMode !== previous.performanceMode) {
        writeStored(SHELL_PREFS_KEY, { ...readStored(SHELL_PREFS_KEY), performanceMode: next.performanceMode })
      }
    })
    // Every writer (Preferences, ProblemFinder remedies) goes through telemetryStore, so persisting here keeps them in step.
    const saveCpuFallback = telemetryStore.subscribe((next, previous) => {
      if (next.allowDiagnosticCpuFallback !== previous.allowDiagnosticCpuFallback) {
        writeStored(SHELL_PREFS_KEY, { ...readStored(SHELL_PREFS_KEY), allowCpuFallback: next.allowDiagnosticCpuFallback })
      }
    })
    return () => { saveLayout(); saveMode(); saveCpuFallback() }
  }, [])
}

function useCoreConnection() {
  const [connection, setConnection] = useState<CoreConnection>(disconnectedCore)
  const [reloadKey, setReloadKey] = useState(0)
  const adopt = useCallback((next: CoreConnection) => setConnection((previous) => (sameConnection(previous, next) ? previous : next)), [])
  const connected = connection.connected

  // The core starts asynchronously and can restart on a new port, so keep asking while disconnected.
  // Re-running on `connected` starts polling as soon as a live core drops, and stops it once one answers.
  useEffect(() => {
    let active = true
    let timer: number | undefined
    const pollable = canReachCore()
    const connect = async () => {
      const next = await loadCoreConnection()
      if (!active) return
      adopt(next)
      if (next.connected) {
        if (isTauri()) void invoke('complete_splash_transition').catch(() => undefined)
        return
      }
      if (pollable) timer = window.setTimeout(() => { void connect() }, CORE_RECONNECT_MS)
    }
    void connect()
    return () => { active = false; window.clearTimeout(timer) }
  }, [reloadKey, connected, adopt])

  useEffect(() => {
    if (!connection.connected || connection.port === null) return
    void pushLicenseChoice(`http://127.0.0.1:${connection.port}`, { Authorization: `Bearer ${connection.sessionToken}` })
  }, [connection])

  // Browser-picked clips staged while Core was offline copy over as soon as it connects.
  useEffect(() => {
    if (connection.connected) void retryPendingBrowserUploads(connection)
  }, [connection])

  const reload = useCallback(() => setReloadKey((key) => key + 1), [])
  return { connection, adopt, reload }
}

function useCoreRuntime(connection: CoreConnection, allowCpu: boolean, adopt: (next: CoreConnection) => void) {
  const [runtime, setRuntime] = useState<CoreRuntime>(NO_RUNTIME)

  useEffect(() => {
    setRuntime(NO_RUNTIME)
    if (!connection.connected || connection.port === null) return
    const controller = new AbortController()
    let inFlight = false
    const read = async (path: string) => {
      const response = await fetch(`http://127.0.0.1:${connection.port}${path}?allow_diagnostic_cpu_fallback=${allowCpu}`, {
        headers: { Accept: 'application/json', Authorization: `Bearer ${connection.sessionToken}` },
        signal: controller.signal,
      })
      const payload: unknown = response.ok ? await response.json() : null
      return typeof payload === 'object' && payload !== null ? (payload as Record<string, unknown>) : null
    }
    const poll = async () => {
      if (inFlight) return
      inFlight = true
      try {
        const [health, capabilities] = await Promise.all([read('/api/v2/health'), read('/api/v2/capabilities')])
        if (controller.signal.aborted) return
        const next = { health, capabilities }
        setRuntime((previous) => (JSON.stringify(previous) === JSON.stringify(next) ? previous : next))
        const preflight = (health?.gpu_preflight ?? capabilities?.gpu_preflight ?? null) as GpuPreflightStatus | null
        // Read-only with respect to the CPU flag: the store owns it, so a poll never writes a stale copy back.
        const current = telemetryStore.getState()
        if (JSON.stringify(current.gpuPreflight) !== JSON.stringify(preflight)) {
          telemetryStore.setState({
            gpuPreflight: preflight,
            activeRung: preflight?.active_rung ?? null,
            vramTier: preflight?.vram_tier ?? null,
          })
        }
      } catch {
        // An unreachable core may have restarted on a new port.
        if (!controller.signal.aborted) {
          setRuntime(NO_RUNTIME)
          adopt(await loadCoreConnection())
        }
      } finally {
        inFlight = false
      }
    }
    void poll()
    const timer = window.setInterval(() => { void poll() }, 5000)
    return () => { controller.abort(); window.clearInterval(timer) }
  }, [connection, allowCpu, adopt])

  return runtime
}

function describeUpdate(result: UpdateCheckResult): string {
  if (result.status === 'update_available') return `Version ${result.target_version} is available.`
  if (result.status === 'up_to_date') return 'Nirmal Studio is up to date.'
  return result.message ?? 'Update checks are available in the desktop app.'
}

function useUpdater() {
  const [checkResult, setCheckResult] = useState<UpdateCheckResult | null>(null)
  const [updateState, setUpdateState] = useState<UpdateState | null>(null)
  const [progress, setProgress] = useState<UpdateProgressEvent | null>(null)
  const [manifestUrl, setManifestUrl] = useState(() => loadCustomManifestUrl())
  const [message, setMessage] = useState<string | null>(null)

  useEffect(() => {
    if (!isTauri()) return
    let active = true
    let pollTimer: number | undefined
    let unlisten: (() => void) | null = null
    void listenUpdateProgress((event) => { if (active) setProgress(event) })
      .then((stop) => { if (active) unlisten = stop; else stop() })
      .catch(() => undefined)
    void (async () => {
      const state = await getUpdateState()
      if (!active) return
      setUpdateState(state)
      const stored = loadCustomManifestUrl()
      if (!stored && state.feed_url) {
        setManifestUrl(state.feed_url)
        saveCustomManifestUrl(state.feed_url)
      }
      if (!state.auto_check_enabled) return
      const feed = stored || state.feed_url || undefined
      const poll = async () => {
        const result = await checkForUpdates({ manual: false, manifestUrl: feed })
        if (active) setCheckResult(result)
      }
      await poll()
      pollTimer = window.setInterval(() => { void poll() }, 10 * 60 * 1000)
    })().catch(() => undefined)
    return () => { active = false; window.clearInterval(pollTimer); unlisten?.() }
  }, [])

  const check = async (manifestOverride?: string) => {
    // An explicit empty override must reach Rust so it clears its stored custom feed.
    const feedUrl = manifestOverride !== undefined ? manifestOverride : (manifestUrl || undefined)
    setMessage('Checking for updates…')
    try {
      const result = await checkForUpdates({ manual: true, manifestUrl: feedUrl })
      setCheckResult(result)
      setMessage(describeUpdate(result))
      setUpdateState(await getUpdateState())
    } catch (error) {
      setMessage(messageOf(error))
    }
  }

  const saveUrl = (url: string) => {
    saveCustomManifestUrl(url)
    setManifestUrl(url)
    if (url === '') void check('')
    else setMessage('Custom update feed URL saved.')
  }

  const setAutoCheck = (enabled: boolean) => {
    setAutoUpdateCheck(enabled).then(setUpdateState).catch((error: unknown) => setMessage(messageOf(error)))
  }

  return { checkResult, updateState, setUpdateState, progress, manifestUrl, message, check, saveUrl, setAutoCheck }
}

export default function App({ onOpenOutputFile }: AppProps = {}) {
  usePersistedPreferences()
  const allowCpu = useTelemetryStore((state) => state.allowDiagnosticCpuFallback)
  const [notice, setNotice] = useState<StudioNotice | null>(null)
  const { connection, adopt, reload } = useCoreConnection()
  const runtime = useCoreRuntime(connection, allowCpu, adopt)
  const updater = useUpdater()
  const showError = useCallback((message: string) => setNotice({ tone: 'error', message }), [])

  const preflight = useTelemetryStore((state) => state.gpuPreflight)
  const isInferring = useTelemetryStore((state) => state.isInferring)
  const activeFps = useTelemetryStore((state) => state.telemetryFrame?.fps_current ?? null)
  const modelHubOpen = useThemeStore((state) => state.modelHubOpen)
  const preferencesOpen = useThemeStore((state) => state.preferencesOpen)
  const closeModelHub = useCallback(() => themeStore.setState({ modelHubOpen: false }), [])
  const closePreferences = useCallback(() => themeStore.setState({ preferencesOpen: false }), [])

  // The specialist deck submits to API v2 itself and calls back once Core has accepted the work.
  // Submitting again here would queue every job twice, so this is follow-up only.
  const followSubmission = useCallback(() => {
    void unloadPreviewModels(connection)
    queueStore.setState({ activeBottomDrawer: 'queue' })
  }, [connection])

  // Persistence happens in usePersistedPreferences, so this is the only write path.
  const changeAllowCpu = (allow: boolean) => telemetryActions.setDiagnosticCpuFallback(allow)

  const openOutput = async (path: string) => {
    const result = await onOpenOutputFile?.(path)
    if (result && !result.ok) showError(result.message)
  }

  // One install flow for every banner: the TopBar strip and the Preferences copy show the same progress, error and snooze.
  const [bannerFlow, setBannerFlow] = useState<UpdateBannerFlow>(INITIAL_UPDATE_BANNER_FLOW)
  const updateBannerProps = {
    checkResult: updater.checkResult,
    updateState: updater.updateState,
    // An empty custom feed is passed through as "", so Rust clears the stored custom URL rather than reusing it.
    manifestUrl: updater.manifestUrl,
    progress: updater.progress,
    onSnoozed: (state: UpdateState) => updater.setUpdateState(state),
    flow: bannerFlow,
    onFlowChange: setBannerFlow,
  }

  return (
    <>
      <Studio
        connection={connection}
        topBar={{
          gpu: {
            connection, preflight, activeFps, isProcessing: isInferring,
            health: runtime.health, capabilities: runtime.capabilities,
          },
          update: updateBannerProps,
        }}
        notice={notice}
        onError={showError}
        onDismissNotice={() => setNotice(null)}
        onStartRestoreNow={followSubmission}
        onAddToQueue={followSubmission}
        onOpenOutputFile={onOpenOutputFile ? (path) => { void openOutput(path) } : undefined}
      />
      <ModelHubDrawer connection={connection} open={modelHubOpen} onClose={closeModelHub} onCoreRestart={reload} />
      <PreferencesModal
        open={preferencesOpen}
        onClose={closePreferences}
        manifestUrl={updater.manifestUrl}
        onSaveManifestUrl={updater.saveUrl}
        autoCheckEnabled={updater.updateState?.auto_check_enabled ?? true}
        onAutoCheckChange={updater.setAutoCheck}
        onCheckForUpdates={() => { void updater.check() }}
        updateMessage={updater.message}
        updateBanner={updateBannerProps}
        allowCpuFallback={allowCpu}
        onAllowCpuFallbackChange={changeAllowCpu}
      />
    </>
  )
}
