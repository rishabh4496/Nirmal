import { AnimatePresence, MotionConfig, motion } from 'framer-motion'
import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState, type FormEvent, type KeyboardEvent } from 'react'
import { isTauri } from '@tauri-apps/api/core'
import {
  ProcessingTelemetryPanel,
  STAGE_1_COMPLETE_LABEL,
  createStageCompleteTelemetry,
  type ProcessingTelemetry,
  type ProcessingStatus,
} from './components/ProcessingTelemetry'
import {
  applyApiV2EventToBatches,
  batchHasActiveWork,
  createBatchViewFromCreateResponse,
  mergeBatchSnapshot,
  mergeJobSnapshotIntoBatch,
} from './components/upscale/v2QueueState'
import {
  createDefaultConvertSettings,
  createDefaultOutputSettings,
  createDefaultSubtitleWorkflowSettings,
  createDefaultUpscaleSettings,
} from './components/upscale/types'
import {
  buildApiV2Readiness,
  buildModeRequestDraft,
  evaluateDraftSourcesGate,
  isSubtitleMode,
  type CapabilitiesProbe,
  type HealthProbe,
  type ModelsProbe,
} from './components/upscale/subtitleWorkflow'
import type {
  BatchSummaryView,
  ConvertSettings,
  DraftSourceItem,
  OutputSettings,
  PerformanceMode,
  StreamStatusView,
  SubtitleWorkflowSettings,
  UpscaleMode,
  UpscaleSettings,
} from './components/upscale/types'
import type { ApiV2EventsSubscriber } from './components/upscale/v2StreamContract'
import {
  DEFAULT_RESTORATION_SETTINGS_V2,
  createUpscaleApiV2Client,
  type ApiResult,
  type ApiV2Error,
  type HealthV2Response,
  type CapabilitiesV2Response,
  type ModelDescriptorV2,
  type RestorationSettingsSubset,
  type UpscaleApiV2Client,
} from './lib/upscaleApiV2'
import {
  createScanJob,
  disconnectedCore,
  loadCoreConnection,
  subscribeToScanJob,
  type CoreConnection,
  type ScanSubscription,
} from './lib/coreClient'
import { loadShellStatus, type ShellStatus } from './lib/shell'
import {
  inspectUpscaleSourcePath,
  pickOutputDirectory,
  pickUpscaleFiles,
  pickUpscaleFolder,
  type PickerResult,
} from './lib/upscalePicker'
import { ErrorBoundary } from './components/ErrorBoundary'
import { FxSurface3D, StudioVisualFxContext, type StudioVisualFxState } from './components/FxSurface3D'
import { MaterialRippleButton } from './components/MaterialRippleButton'
import { ModelHubPanel, withLicenseAcceptance } from './components/ModelHubPanel'
import { licenseAccepted, pushLicenseChoice } from './lib/licenseAcceptance'
import { MosaicSpanTrack } from './components/MosaicSpanTrack'
import { ProStudioWorkspace } from './components/ProStudioWorkspace'
import {
  getRestorationBlockers,
  type IdentityAnchorMode,
  type RestorationSpecialistsValue,
} from './components/RestorationSpecialistsPanel'
import {
  FirstLaunchSetupBanner,
  REQUIRED_BOOTSTRAP_COMPONENTS,
  RuntimeSetupCard,
  useFirstLaunchBootstrap,
} from './components/RuntimeSetupCard'
import { IconBolt, IconMoon, IconSun, IconUpload } from './components/StudioIcons'
import { IconTerminal, LiveTerminalLog } from './components/LiveTerminalLog'
import { useLiveTerminalLogs, type LogStreamConnection } from './lib/logClient'
import { TopBarGpuPill } from './components/TopBarGpuPill'
import { TopBarModelPopover } from './components/TopBarModelPopover'
import {
  applyProfileToDraft,
  extractReadyModelIds,
  resolveReadyRestorationModel,
  resolveReadyUpscaleModel,
  type StudioProfile,
} from './lib/studioProfiles'
import { unloadPreviewModels } from './lib/previewClient'
import {
  MediaDropzone,
  deriveDefaultOutputFolder,
  deriveDefaultOutputPath,
  extractBaseName,
} from './components/MediaDropzone'
import {
  StudioPreferencesPanel,
  applyStudioPreferencesToRoot,
  loadStudioPreferences,
  readOsPrefersReducedMotion,
  resolveEffectiveMotion,
  saveStudioPreferences,
  type EffectiveMotion,
  type StudioPreferences,
  type StudioTheme,
} from './components/StudioPreferencesPanel'
import {
  applyStudioLayoutToRoot,
  getStudioLayoutDescriptor,
  loadStudioLayout,
  type StudioLayoutId,
} from './lib/studioLayouts'
import { UpdateNotificationBanner } from './components/UpdateNotificationBanner'
import {
  checkForUpdates,
  getUpdateState,
  listenUpdateProgress,
  loadCustomManifestUrl,
  saveCustomManifestUrl,
  setAutoUpdateCheck,
  shouldShowUpdateNotification,
  type UpdateCheckResult,
  type UpdateProgressEvent,
  type UpdateState,
} from './lib/updaterClient'

const PipelineVisualizer3D = lazy(() => import('./components/PipelineVisualizer3D'))
const LoraModulesPanel = lazy(() => import('./components/LoraModulesPanel').then((module) => ({ default: module.LoraModulesPanel })))
const BatchQueuePanel = lazy(() => import('./components/upscale/BatchQueuePanel').then((module) => ({ default: module.BatchQueuePanel })))
const ExecutionPlanPanel = lazy(() => import('./components/upscale/ExecutionPlanPanel').then((module) => ({ default: module.ExecutionPlanPanel })))
const OutputPreflightPanel = lazy(() => import('./components/upscale/OutputPreflightPanel').then((module) => ({ default: module.OutputPreflightPanel })))
const PresetModePanel = lazy(() => import('./components/upscale/PresetModePanel').then((module) => ({ default: module.PresetModePanel })))
const SubtitleWorkflowPanel = lazy(() => import('./components/upscale/SubtitleWorkflowPanel').then((module) => ({ default: module.SubtitleWorkflowPanel })))
const WorkflowTemplatePanel = lazy(() => import('./components/upscale/WorkflowTemplatePanel').then((module) => ({ default: module.WorkflowTemplatePanel })))

export type StudioTabId = 'overview' | 'scan' | 'workflow' | 'queue' | 'adapters' | 'system'

export interface StudioTabDescriptor {
  id: StudioTabId
  label: string
  description: string
}

export const STUDIO_TABS: readonly StudioTabDescriptor[] = [
  { id: 'overview', label: 'Studio', description: 'Reference preview monitor, saved profiles, and pipeline controls' },
  { id: 'scan', label: 'Scan', description: 'Launch Stage 1 detector scan and inspect detected mosaic spans' },
  { id: 'workflow', label: 'Workflow', description: 'Mode, quality, templates, subtitles, and preflight plan' },
  { id: 'queue', label: 'Queue', description: 'Draft sources, batch submissions, and live job controls' },
  { id: 'adapters', label: 'Models', description: 'Verified AI models, Kukkiri import, and LoRA adapters' },
  { id: 'system', label: 'System', description: 'Local GPU setup, Python runtime, and core connection status' },
] as const

export function resolveNextTabId(current: StudioTabId, key: string): StudioTabId | null {
  const index = STUDIO_TABS.findIndex((tab) => tab.id === current)
  if (index < 0) return null
  if (key === 'ArrowRight' || key === 'ArrowDown') return STUDIO_TABS[(index + 1) % STUDIO_TABS.length]!.id
  if (key === 'ArrowLeft' || key === 'ArrowUp') return STUDIO_TABS[(index - 1 + STUDIO_TABS.length) % STUDIO_TABS.length]!.id
  if (key === 'Home') return STUDIO_TABS[0]!.id
  if (key === 'End') return STUDIO_TABS[STUDIO_TABS.length - 1]!.id
  return null
}

const RESTORATION_MODES: ReadonlySet<UpscaleMode> = new Set([
  'restore_only',
  'restore_then_upscale',
  'restore_only_and_subtitle',
  'restore_then_upscale_and_subtitle',
])

export function getRestorationBlockerForMode(
  mode: UpscaleMode,
  value: RestorationSpecialistsValue,
  ltxAcknowledged = false,
): string | null {
  if (!RESTORATION_MODES.has(mode)) return null
  return getRestorationBlockers(value, ltxAcknowledged)[0]?.message ?? null
}

function StudioTabIcon({ id }: { id: StudioTabId }) {
  switch (id) {
    case 'overview':
      return (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M12 3 3.5 7.5 12 12l8.5-4.5L12 3Z" />
          <path d="M3.5 12.2 12 16.7l8.5-4.5" />
          <path d="M3.5 16.8 12 21.3l8.5-4.5" />
        </svg>
      )
    case 'scan':
      return (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M4 8V6a2 2 0 0 1 2-2h2" />
          <path d="M16 4h2a2 2 0 0 1 2 2v2" />
          <path d="M20 16v2a2 2 0 0 1-2 2h-2" />
          <path d="M8 20H6a2 2 0 0 1-2-2v-2" />
          <line x1="6" y1="12" x2="18" y2="12" />
          <circle cx="12" cy="12" r="2.6" />
        </svg>
      )
    case 'workflow':
      return (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <line x1="4" y1="6" x2="20" y2="6" />
          <circle cx="9" cy="6" r="2.2" fill="currentColor" fillOpacity="0.2" />
          <line x1="4" y1="12" x2="20" y2="12" />
          <circle cx="15" cy="12" r="2.2" fill="currentColor" fillOpacity="0.2" />
          <line x1="4" y1="18" x2="20" y2="18" />
          <circle cx="10" cy="18" r="2.2" fill="currentColor" fillOpacity="0.2" />
        </svg>
      )
    case 'queue':
      return (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <rect x="3.5" y="4.5" width="13" height="4.2" rx="1.6" />
          <rect x="3.5" y="10.2" width="10" height="4.2" rx="1.6" />
          <rect x="3.5" y="15.9" width="10" height="4.2" rx="1.6" />
          <path d="m16.5 11.2 4.5 2.8-4.5 2.8v-5.6Z" fill="currentColor" fillOpacity="0.24" />
        </svg>
      )
    case 'adapters':
      return (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <rect x="7" y="7" width="10" height="10" rx="2.5" />
          <path d="M10 3.5V7M14 3.5V7M10 17v3.5M14 17v3.5M3.5 10H7M3.5 14H7M17 10h3.5M17 14h3.5" />
          <circle cx="12" cy="12" r="1.7" fill="currentColor" />
        </svg>
      )
    case 'system':
      return (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M12 3.2 19.5 6v5.4c0 4.6-3.1 8.3-7.5 9.6-4.4-1.3-7.5-5-7.5-9.6V6L12 3.2Z" />
          <path d="M8.5 12.2h2.2l1.2-2.6 1.5 4.8 1.2-2.2h1.9" />
        </svg>
      )
  }
}

const initialStatus: ShellStatus = {
  appName: 'Nirmal Studio',
  appVersion: '1.4.0',
  stage: 'Stage 1',
  protocolVersion: 1,
  coreRuntimePresent: true,
  coreProcessConnected: false,
  processingWorkersReady: false,
  statusMessage: 'Reading desktop shell status…',
}

function StatusValue({ ready, children }: { ready: boolean; children: string }) {
  return (
    <span className="status-value">
      <span className={`status-dot${ready ? ' status-dot-ready' : ''}`} aria-hidden="true" />
      {children}
    </span>
  )
}

function redactTokenText(value: string, token: string): string {
  return token.length === 0 ? value : value.split(token).join('[redacted]')
}

function redactUnknown(value: unknown, token: string): unknown {
  if (typeof value === 'string') return redactTokenText(value, token)
  if (Array.isArray(value)) return value.map((entry) => redactUnknown(entry, token))
  if (value && typeof value === 'object') {
    return Object.fromEntries(
      Object.entries(value as Record<string, unknown>).map(([key, entry]) => [key, redactUnknown(entry, token)]),
    )
  }
  return value
}

function redactApiError(error: ApiV2Error, token: string | null | undefined): ApiV2Error {
  if (!token) return error
  return {
    ...error,
    code: redactTokenText(error.code, token),
    message: redactTokenText(error.message, token),
    ...(error.details === undefined ? {} : { details: redactUnknown(error.details, token) as Record<string, unknown> }),
  }
}

export interface AppProps {
  /** Optional API v2 live events client matching the NIR-003/NIR-004 subscription contract. */
  apiV2EventsSubscriber?: ApiV2EventsSubscriber | null
  /** Optional validated desktop file opener invoked only after pre-open path verification. */
  onOpenOutputFile?: (
    validatedPath: string,
  ) => void | { ok: boolean; message: string } | Promise<void | { ok: boolean; message: string }>
  /** Optional initial active workspace tab. */
  initialTab?: StudioTabId
}

export default function App({
  apiV2EventsSubscriber = null,
  onOpenOutputFile,
  initialTab = 'overview',
}: AppProps = {}) {
  const [activeTab, setActiveTab] = useState<StudioTabId>(initialTab)
  const [studioLayoutId, setStudioLayoutId] = useState<StudioLayoutId>(() => loadStudioLayout())

  useEffect(() => {
    applyStudioLayoutToRoot(studioLayoutId)
    const onLayoutChanged = (event: Event) => {
      const next = (event as CustomEvent<{ layoutId?: StudioLayoutId }>).detail?.layoutId
      if (next) {
        setStudioLayoutId(next)
      }
    }
    window.addEventListener('nirmal:layout-changed', onLayoutChanged)
    return () => window.removeEventListener('nirmal:layout-changed', onLayoutChanged)
  }, [studioLayoutId])
  const tabRefs = useRef<Partial<Record<StudioTabId, HTMLButtonElement | null>>>({})
  const [status, setStatus] = useState(initialStatus)
  const [connection, setConnection] = useState<CoreConnection>(disconnectedCore)
  const [inputPath, setInputPath] = useState('')
  const [outputPath, setOutputPath] = useState('')
  const [weightsRoot, setWeightsRoot] = useState('')
  const [activeJobId, setActiveJobId] = useState<string | null>(null)
  const [eventCursor, setEventCursor] = useState(0)
  const [telemetry, setTelemetry] = useState<ProcessingTelemetry | null>(null)
  const [jobStatus, setJobStatus] = useState<ProcessingStatus>('queued')
  const [message, setMessage] = useState('Core is starting.')
  const [submitting, setSubmitting] = useState(false)
  const subscription = useRef<ScanSubscription | null>(null)
  const [upscaleMode, setUpscaleMode] = useState<UpscaleMode>('upscale_only')
  const [upscaleSettings, setUpscaleSettings] = useState<UpscaleSettings>(createDefaultUpscaleSettings)
  const [restorationSettings, setRestorationSettings] = useState<RestorationSettingsSubset>(() => ({
    ...DEFAULT_RESTORATION_SETTINGS_V2,
    model_id: 'kiyo-v4',
    non_commercial_accepted: licenseAccepted(),
  }))
  const [performanceMode, setPerformanceMode] = useState<PerformanceMode>('balanced')
  const [identityAnchorMode, setIdentityAnchorMode] = useState<IdentityAnchorMode>('auto_closeups')
  const [subtitleWorkflow, setSubtitleWorkflow] = useState<SubtitleWorkflowSettings>(createDefaultSubtitleWorkflowSettings)
  const [outputSettings, setOutputSettings] = useState<OutputSettings>(createDefaultOutputSettings)
  const [convertEnabled, setConvertEnabled] = useState(false)
  const [convertSettings, setConvertSettings] = useState<ConvertSettings>(createDefaultConvertSettings)
  const [draftSources, setDraftSources] = useState<DraftSourceItem[]>([])
  const draftSourcesRef = useRef<DraftSourceItem[]>([])
  useEffect(() => {
    draftSourcesRef.current = draftSources
  }, [draftSources])
  const [recursiveSources, setRecursiveSources] = useState(false)
  const [upscaleIntakeMessage, setUpscaleIntakeMessage] = useState('')
  const nextSourceId = useRef(0)
  const upscaleSubmittingRef = useRef(false)
  const [upscaleSubmitError, setUpscaleSubmitError] = useState<ApiV2Error | null>(null)
  const [upscaleActionError, setUpscaleActionError] = useState<ApiV2Error | null>(null)
  const [apiV2Probe, setApiV2Probe] = useState<ApiV2Probe | null>(null)
  const [batchesById, setBatchesById] = useState<Record<string, BatchSummaryView>>({})
  const [batchOrder, setBatchOrder] = useState<string[]>([])
  const [pendingControlIds, setPendingControlIds] = useState<ReadonlySet<string>>(() => new Set())
  const [streamStatus, setStreamStatus] = useState<StreamStatusView>({
    state: 'idle',
    message: 'Core API v2 is not connected; live event stream is inactive.',
  })
  const [hoverFxEnabled, setHoverFxEnabled] = useState(true)
  const [theme, setTheme] = useState<StudioTheme>(() => loadStudioPreferences().theme)
  const [liteMode, setLiteMode] = useState<boolean>(() => loadStudioPreferences().liteMode)
  const [effectiveMotion, setEffectiveMotion] = useState<EffectiveMotion>(() =>
    resolveEffectiveMotion(loadStudioPreferences().animation, readOsPrefersReducedMotion()),
  )
  const [terminalOpen, setTerminalOpen] = useState(false)
  const [updateState, setUpdateState] = useState<UpdateState | null>(null)
  const [updateCheckResult, setUpdateCheckResult] = useState<UpdateCheckResult | null>(null)
  const [updateProgress, setUpdateProgress] = useState<UpdateProgressEvent | null>(null)
  const [checkingForUpdates, setCheckingForUpdates] = useState(false)
  const [customManifestUrl, setCustomManifestUrl] = useState<string>(() => loadCustomManifestUrl())
  const customManifestUrlRef = useRef(customManifestUrl)
  customManifestUrlRef.current = customManifestUrl
  const lastUiLogSigRef = useRef<string | null>(null)
  const lastAutoOpenedSyntaxIdRef = useRef<string | null>(null)
  const userCollapsedDuringRunRef = useRef(false)
  const prevProcessingActiveRef = useRef(false)

  const logStreamConnection = useMemo<LogStreamConnection | null>(() => (
    connection.connected && connection.port !== null && connection.sessionToken
      ? {
          baseUrl: `http://127.0.0.1:${connection.port}`,
          token: connection.sessionToken,
        }
      : null
  ), [connection.connected, connection.port, connection.sessionToken])

  const liveLogs = useLiveTerminalLogs(logStreamConnection)
  const { pushUiLog } = liveLogs

  const pushDedupedUiLog = useCallback((
    level: 'debug' | 'info' | 'warn' | 'error',
    source: string,
    message: string,
    extra?: { stage?: string | null; jobId?: string | null; code?: string | null },
  ) => {
    const trimmed = message.trim()
    if (!trimmed) return
    const sig = `${level}|${source}|${extra?.stage ?? ''}|${extra?.code ?? ''}|${trimmed}`
    if (lastUiLogSigRef.current === sig) return
    lastUiLogSigRef.current = sig
    pushUiLog({
      level,
      source,
      message: trimmed,
      stage: extra?.stage ?? null,
      jobId: extra?.jobId ?? null,
      code: extra?.code ?? null,
    })
  }, [pushUiLog])

  useEffect(() => {
    if (liveLogs.syntaxErrorCount === 0 || !liveLogs.latestCriticalEntry?.isSyntaxError) return
    const id = liveLogs.latestCriticalEntry.id
    if (lastAutoOpenedSyntaxIdRef.current === id) return
    lastAutoOpenedSyntaxIdRef.current = id
    setTerminalOpen(true)
  }, [liveLogs.latestCriticalEntry, liveLogs.syntaxErrorCount])

  useEffect(() => {
    if (typeof window === 'undefined') return
    const onPrefsChange = (event: Event) => {
      const detail = (event as CustomEvent<{ preferences?: StudioPreferences; effectiveMotion?: EffectiveMotion }>).detail
      if (detail?.preferences) {
        setLiteMode(Boolean(detail.preferences.liteMode))
        setTheme(detail.preferences.theme)
      }
      if (detail?.effectiveMotion) {
        setEffectiveMotion(detail.effectiveMotion)
      }
    }
    window.addEventListener('nirmal:preferences-change', onPrefsChange)
    return () => {
      window.removeEventListener('nirmal:preferences-change', onPrefsChange)
    }
  }, [])

  const toggleTheme = useCallback(() => {
    setTheme((prev) => {
      const next: StudioTheme = prev === 'paper' ? 'mineral' : 'paper'
      const currentPrefs = loadStudioPreferences()
      const updatedPrefs: StudioPreferences = { ...currentPrefs, theme: next }
      saveStudioPreferences(updatedPrefs)
      if (typeof document !== 'undefined') {
        applyStudioPreferencesToRoot(updatedPrefs, document.documentElement, readOsPrefersReducedMotion())
      }
      if (typeof window !== 'undefined' && typeof window.dispatchEvent === 'function') {
        queueMicrotask(() => {
          window.dispatchEvent(new CustomEvent('nirmal:set-theme', { detail: { theme: next } }))
        })
      }
      return next
    })
  }, [])

  const toggleLiteMode = useCallback(() => {
    setLiteMode((prev) => {
      const next = !prev
      if (typeof document !== 'undefined') {
        document.documentElement.setAttribute('data-nirmal-lite', next ? 'on' : 'off')
      }
      if (typeof window !== 'undefined' && typeof window.dispatchEvent === 'function') {
        queueMicrotask(() => {
          window.dispatchEvent(new CustomEvent('nirmal:set-lite-mode', { detail: { liteMode: next } }))
        })
      }
      return next
    })
  }, [])

  const toggleHoverFx = useCallback(() => {
    setHoverFxEnabled((prev) => !prev)
  }, [])

  const apiV2Client = useMemo<UpscaleApiV2Client | null>(() => (
    connection.connected && connection.port !== null && connection.sessionToken
      ? createUpscaleApiV2Client({
        baseUrl: `http://127.0.0.1:${connection.port}`,
        token: connection.sessionToken,
      })
      : null
  ), [connection.connected, connection.port, connection.sessionToken])
  const activeEventsSubscriber = apiV2EventsSubscriber ?? apiV2Client

  const apiV2ClientRef = useRef<UpscaleApiV2Client | null>(null)
  apiV2ClientRef.current = apiV2Client
  const sessionTokenRef = useRef<string | null>(null)
  sessionTokenRef.current = connection.sessionToken
  const batchesByIdRef = useRef<Record<string, BatchSummaryView>>({})
  batchesByIdRef.current = batchesById
  const batchOrderRef = useRef<string[]>([])
  batchOrderRef.current = batchOrder
  const batchRequestSeqRef = useRef<Record<string, number>>({})
  const batchAbortControllersRef = useRef<Record<string, AbortController>>({})

  const batches = useMemo<BatchSummaryView[]>(
    () => batchOrder.map((id) => batchesById[id]).filter((entry): entry is BatchSummaryView => entry !== undefined),
    [batchOrder, batchesById],
  )
  const batchIdsKey = useMemo(() => [...batchOrder].sort().join(','), [batchOrder])
  const hasActiveBatches = useMemo(() => batches.some(batchHasActiveWork), [batches])

  const abortAllBatchRequests = useCallback(() => {
    for (const controller of Object.values(batchAbortControllersRef.current)) {
      controller.abort()
    }
    batchAbortControllersRef.current = {}
    batchRequestSeqRef.current = {}
  }, [])

  const beginBatchRequest = useCallback((batchId: string): { token: number; signal: AbortSignal } => {
    batchAbortControllersRef.current[batchId]?.abort()
    const controller = new AbortController()
    batchAbortControllersRef.current[batchId] = controller
    const token = (batchRequestSeqRef.current[batchId] ?? 0) + 1
    batchRequestSeqRef.current[batchId] = token
    return { token, signal: controller.signal }
  }, [])

  const invalidateBatchRequests = useCallback((batchId: string) => {
    batchAbortControllersRef.current[batchId]?.abort()
    delete batchAbortControllersRef.current[batchId]
    batchRequestSeqRef.current[batchId] = (batchRequestSeqRef.current[batchId] ?? 0) + 1
  }, [])

  const setControlBusy = useCallback((id: string, busy: boolean) => {
    setPendingControlIds((current) => {
      const next = new Set(current)
      if (busy) next.add(id)
      else next.delete(id)
      return next
    })
  }, [])

  const refreshBatchAndJobs = useCallback(async (client: UpscaleApiV2Client, batchId: string) => {
    if (apiV2ClientRef.current !== client) return
    const { token, signal } = beginBatchRequest(batchId)
    const isCurrent = () => (
      !signal.aborted
      && apiV2ClientRef.current === client
      && batchRequestSeqRef.current[batchId] === token
    )
    const batchResult = await client.getBatch(batchId)
    if (!isCurrent()) return
    if (!batchResult.ok) {
      setUpscaleActionError(redactApiError(batchResult.error, sessionTokenRef.current))
      return
    }
    setBatchesById((current) => {
      const existing = current[batchId]
      const merged = mergeBatchSnapshot(existing, batchResult.data)
      return merged === existing ? current : { ...current, [batchId]: merged }
    })
    setBatchOrder((current) => (current.includes(batchId) ? current : [batchId, ...current]))
    const nextBatch = mergeBatchSnapshot(batchesByIdRef.current[batchId], batchResult.data)
    const jobIds = nextBatch.items
      .filter((item) => item.job_id !== null && item.state !== 'rejected')
      .map((item) => item.job_id!)
    if (jobIds.length === 0) return
    const jobResults = await Promise.all(jobIds.map((jobId) => client.getJob(jobId)))
    if (!isCurrent()) return
    setBatchesById((current) => {
      const existing = current[batchId]
      if (!existing) return current
      let updated = existing
      for (const result of jobResults) {
        if (result.ok) {
          updated = mergeJobSnapshotIntoBatch(updated, result.data)
        }
      }
      return updated === existing ? current : { ...current, [batchId]: updated }
    })
  }, [beginBatchRequest])

  // A probe result is only trusted for the client that produced it, so a reconnect never shows stale health.
  const currentProbe = apiV2Client !== null && apiV2Probe?.client === apiV2Client ? apiV2Probe : null
  const healthProbe: HealthProbe = apiV2Client === null
    ? { kind: 'unavailable', message: connection.statusMessage }
    : currentProbe?.health ?? { kind: 'pending' }
  const modelsProbe: ModelsProbe = apiV2Client === null
    ? { kind: 'failed', message: 'API v2 is not connected, so the model registry was not requested.' }
    : currentProbe?.models ?? { kind: 'pending' }
  const capabilitiesProbe: CapabilitiesProbe = apiV2Client === null
    ? { state: 'failed', message: 'API v2 is not connected, so host media capabilities were not requested.' }
    : currentProbe?.capabilities ?? { state: 'pending' }
  const handleBootstrapConnectionRecovered = useCallback((nextStatus: ShellStatus, nextConnection: CoreConnection) => {
    setStatus(nextStatus)
    setConnection(nextConnection)
    setMessage(
      nextConnection.connected
        ? 'Core connected after first-launch setup. Ready to start.'
        : nextConnection.statusMessage,
    )
  }, [])
  const firstLaunchBootstrap = useFirstLaunchBootstrap({
    capabilities: capabilitiesProbe,
    onConnectionRecovered: handleBootstrapConnectionRecovered,
  })
  const bootstrapMissingRequiredCount = useMemo(
    () => firstLaunchBootstrap.status.components.filter(
      (component) => REQUIRED_BOOTSTRAP_COMPONENTS.includes(component.id) && !component.installed,
    ).length,
    [firstLaunchBootstrap.status.components],
  )
  const apiV2Readiness = buildApiV2Readiness(
    healthProbe,
    modelsProbe,
    upscaleSettings,
    upscaleMode,
    subtitleWorkflow,
    capabilitiesProbe,
    restorationSettings,
  )
  const liveProcessingWorkersReady = healthProbe.kind === 'valid'
    ? healthProbe.processingWorkersReady
    : status.processingWorkersReady
  const upscalePreflightChecks = apiV2Readiness.checks

  useEffect(() => {
    if (!isTauri()) return
    let active = true
    let unlistenProgress: (() => void) | null = null

    void listenUpdateProgress((event) => {
      if (active) setUpdateProgress(event)
    }).then((unlisten) => {
      if (!active) {
        unlisten()
      } else {
        unlistenProgress = unlisten
      }
    }).catch(() => {})

    void getUpdateState().then((loadedState) => {
      if (!active) return
      setUpdateState(loadedState)
      if (!customManifestUrlRef.current && loadedState.feed_url) {
        setCustomManifestUrl(loadedState.feed_url)
        saveCustomManifestUrl(loadedState.feed_url)
      }
      if (!loadedState.auto_check_enabled) return
      setCheckingForUpdates(true)
      const feedUrl = customManifestUrlRef.current || loadedState.feed_url || undefined
      void checkForUpdates({ manual: false, manifestUrl: feedUrl })
        .then((result) => {
          if (!active) return
          setUpdateCheckResult(result)
          return getUpdateState().then((refreshed) => {
            if (active) setUpdateState(refreshed)
          })
        })
        .finally(() => {
          if (active) setCheckingForUpdates(false)
        })
    })

    return () => {
      active = false
      unlistenProgress?.()
    }
  }, [])

  useEffect(() => {
    if (typeof window === 'undefined') return
    const onExternalCheck = (event: Event) => {
      const detail = (event as CustomEvent<{ result?: UpdateCheckResult; state?: UpdateState }>).detail
      if (detail?.result) setUpdateCheckResult(detail.result)
      if (detail?.state) setUpdateState(detail.state)
    }
    const onExternalState = (event: Event) => {
      const detail = (event as CustomEvent<{ state?: UpdateState }>).detail
      if (detail?.state) setUpdateState(detail.state)
    }
    const onExternalFeed = (event: Event) => {
      const detail = (event as CustomEvent<{ manifestUrl?: string }>).detail
      if (typeof detail?.manifestUrl === 'string') setCustomManifestUrl(detail.manifestUrl)
    }
    window.addEventListener('nirmal:updater-check-result', onExternalCheck)
    window.addEventListener('nirmal:updater-state-changed', onExternalState)
    window.addEventListener('nirmal:updater-feed-changed', onExternalFeed)
    return () => {
      window.removeEventListener('nirmal:updater-check-result', onExternalCheck)
      window.removeEventListener('nirmal:updater-state-changed', onExternalState)
      window.removeEventListener('nirmal:updater-feed-changed', onExternalFeed)
    }
  }, [])

  useEffect(() => {
    if (typeof window === 'undefined' || typeof window.dispatchEvent !== 'function') return
    window.dispatchEvent(
      new CustomEvent('nirmal:updater-sync', {
        detail: {
          appVersion: status.appVersion,
          updateState,
          updateCheckResult,
          checkingForUpdates,
          customManifestUrl,
        },
      }),
    )
  }, [checkingForUpdates, customManifestUrl, status.appVersion, updateCheckResult, updateState])

  const handleManualUpdateCheck = useCallback(async (manifestOverride?: string) => {
    setCheckingForUpdates(true)
    const feedUrl = manifestOverride !== undefined
      ? manifestOverride
      : (customManifestUrlRef.current || undefined)
    try {
      const result = await checkForUpdates({ manual: true, manifestUrl: feedUrl })
      setUpdateCheckResult(result)
      const nextState = await getUpdateState()
      setUpdateState(nextState)
    } finally {
      setCheckingForUpdates(false)
    }
  }, [])

  const handleToggleAutoUpdateCheck = useCallback(async (enabled: boolean) => {
    const nextState = await setAutoUpdateCheck(enabled)
    setUpdateState(nextState)
  }, [])

  const handleCustomManifestUrlChange = useCallback((url: string) => {
    setCustomManifestUrl(url)
    saveCustomManifestUrl(url)
  }, [])

  const handleUpdateSnoozed = useCallback((nextState: UpdateState) => {
    setUpdateState(nextState)
    setUpdateCheckResult((current) => (
      current
        ? {
            ...current,
            should_notify: false,
            snoozed_until: nextState.snoozed_until,
          }
        : current
    ))
  }, [])

  const hasAvailableUpdate = shouldShowUpdateNotification(updateCheckResult, updateState)

  useEffect(() => {
    let active = true
    void Promise.all([loadShellStatus(), loadCoreConnection()]).then(([loadedStatus, loadedConnection]) => {
      if (!active) return
      setStatus(loadedStatus)
      setConnection(loadedConnection)
      setMessage(loadedConnection.connected ? 'Core connected. Ready to start a scan.' : loadedConnection.statusMessage)
      if (isTauri() && !loadedConnection.connected) {
        pushDedupedUiLog('error', 'system', loadedConnection.statusMessage || 'Core failed to start.', { stage: 'startup' })
        setTerminalOpen(true)
      }
    })
    return () => {
      active = false
      subscription.current?.close()
      subscription.current = null
    }
  }, [])

  useEffect(() => {
    // Clear previous session batches and abort in-flight requests whenever the loopback client/token changes.
    abortAllBatchRequests()
    setBatchesById({})
    setBatchOrder([])
    setUpscaleActionError(null)
    setPendingControlIds(new Set())
    if (!apiV2Client) return
    let active = true
    void probeApiV2(apiV2Client).then((probe) => {
      if (active) setApiV2Probe({ client: apiV2Client, ...probe })
    })
    return () => {
      active = false
      abortAllBatchRequests()
    }
  }, [abortAllBatchRequests, apiV2Client])

  // WebSocket subscription effect: independent of `hasActiveBatches` so active/idle transitions never reconnect.
  useEffect(() => {
    if (!apiV2Client) {
      setStreamStatus({
        state: 'idle',
        message: 'Core API v2 is not connected; live event stream is inactive.',
      })
      return
    }
    if (!activeEventsSubscriber) {
      setStreamStatus({
        state: 'unconfigured',
        message: 'API v2 event stream client is unavailable.',
      })
      return
    }
    if (batchIdsKey.length === 0) {
      setStreamStatus({
        state: 'idle',
        message: 'API v2 event stream ready; waiting for an accepted batch.',
      })
      return
    }

    const activeBatchIds = batchIdsKey.split(',').filter(Boolean)
    const afterSeqByBatch: Record<string, number> = {}
    for (const batchId of activeBatchIds) {
      afterSeqByBatch[batchId] = batchesByIdRef.current[batchId]?.event_cursor ?? 0
    }
    setStreamStatus({
      state: 'connecting',
      message: `Subscribing to live events for ${activeBatchIds.length} batch${activeBatchIds.length === 1 ? '' : 'es'}…`,
    })
    const handle = activeEventsSubscriber.subscribeEvents({
      batchIds: activeBatchIds,
      afterSeqByBatch,
      onEvent: (event) => {
        setBatchesById((current) => applyApiV2EventToBatches(current, event))
      },
      onStatus: (nextState, detail) => {
        const redactedDetail = sessionTokenRef.current ? redactTokenText(detail, sessionTokenRef.current) : detail
        setStreamStatus({
          state: nextState,
          message: redactedDetail || (nextState === 'connected'
            ? 'Receiving live API v2 batch and job events.'
            : nextState === 'authenticating'
              ? 'Authenticating API v2 event stream…'
              : nextState === 'reconnecting'
                ? 'Live API v2 event stream interrupted; reconnecting…'
                : nextState === 'failed'
                  ? 'API v2 event stream failed.'
                  : 'API v2 event stream closed.'),
        })
      },
      onError: (error) => {
        setUpscaleActionError(redactApiError(error, sessionTokenRef.current))
      },
      onInvalidEvent: (info) => {
        const reason = sessionTokenRef.current ? redactTokenText(info.reason, sessionTokenRef.current) : info.reason
        const eventType = info.eventType && sessionTokenRef.current
          ? redactTokenText(info.eventType, sessionTokenRef.current)
          : info.eventType
        setStreamStatus((current) => ({
          state: current.state,
          message: `Ignored invalid event${eventType ? ` (${eventType})` : ''}: ${reason}`,
        }))
      },
    })
    return () => {
      handle.close()
    }
  }, [activeEventsSubscriber, apiV2Client, batchIdsKey])

  // HTTP snapshot polling fallback effect: only runs when no live WS subscriber is configured.
  useEffect(() => {
    if (activeEventsSubscriber || !apiV2Client || batchIdsKey.length === 0) return

    if (!hasActiveBatches) {
      setStreamStatus({
        state: 'idle',
        message: 'API v2 event stream unavailable. No active jobs require snapshot refresh.',
      })
      return
    }

    const activeBatchIds = batchIdsKey.split(',').filter(Boolean)
    setStreamStatus({
      state: 'polling',
      message: 'API v2 event stream unavailable; refreshing HTTP snapshots every 3s while work is active.',
    })
    const timer = window.setInterval(() => {
      if (typeof document !== 'undefined' && document.hidden) return
      for (const batchId of activeBatchIds) {
        const entry = batchesByIdRef.current[batchId]
        if (entry && batchHasActiveWork(entry)) {
          void refreshBatchAndJobs(apiV2Client, batchId)
        }
      }
    }, 3000)
    return () => {
      window.clearInterval(timer)
    }
  }, [activeEventsSubscriber, apiV2Client, batchIdsKey, hasActiveBatches, refreshBatchAndJobs])

  useEffect(() => {
    if (!activeJobId || !connection.connected) return
    subscription.current?.close()
    const current = subscribeToScanJob(
      connection,
      activeJobId,
      eventCursor,
      setTelemetry,
      (nextStatus, nextMessage) => {
        setJobStatus(nextStatus)
        setTelemetry((current) => {
          if (nextStatus === 'stage-complete') {
            return current?.status === 'stage-complete'
              ? {
                  ...current,
                  phase: STAGE_1_COMPLETE_LABEL,
                  throughput: null,
                  etaSeconds: null,
                }
              : createStageCompleteTelemetry(activeJobId, current)
          }
          return current ? { ...current, status: nextStatus } : current
        })
        setMessage(nextMessage)
      },
    )
    subscription.current = current
    return () => {
      current.close()
      if (subscription.current === current) subscription.current = null
    }
  }, [activeJobId, connection, eventCursor])

  async function startScan(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (submitting) return
    const input = inputPath.trim()
    const output = outputPath.trim()
    const root = weightsRoot.trim()
    if (!input || !output || !root) {
      setMessage('Enter the source video path, output file path, and verified Kukkiri weights folder.')
      return
    }
    setSubmitting(true)
    setActiveJobId(null)
    setTelemetry(null)
    setJobStatus('queued')
    setMessage('Submitting a scan job to nirmal-core…')
    void unloadPreviewModels(connection)
    try {
      const created = await createScanJob(connection, { input, output, weightsRoot: root })
      setEventCursor(created.eventCursor)
      setActiveJobId(created.jobId)
      setMessage(`Scan job ${created.jobId} was created. Waiting for the first core event.`)
    } catch (error) {
      setJobStatus('failed')
      setMessage(error instanceof Error ? error.message : 'The scan job could not be created.')
    } finally {
      setSubmitting(false)
    }
  }

  function addDraftSource(path: string, kind: 'file' | 'directory') {
    const id = `upscale-source-${++nextSourceId.current}`
    setDraftSources((current) => [...current, {
      id,
      kind,
      path,
      localCheck: {
        status: 'unchecked',
        message: isTauri() ? 'Checking this path in the desktop shell.' : 'Local path checks require the desktop shell.',
      },
    }])

    if (!isTauri()) return
    void inspectUpscaleSourcePath(path).then((inspection) => {
      const kindMismatch = inspection.exists && inspection.kind !== kind
      const localCheck: NonNullable<DraftSourceItem['localCheck']> = inspection.is_reparse_point
        ? { status: 'reparse_blocked', message: inspection.note ?? 'Windows reparse points are not followed.' }
        : !inspection.is_absolute || inspection.kind === 'invalid' || kindMismatch
          ? { status: 'invalid', message: inspection.note ?? (kindMismatch ? `This path is a ${inspection.kind}, not a ${kind}.` : 'Enter an absolute local path.') }
          : !inspection.exists || inspection.kind === 'missing'
            ? { status: 'missing', message: inspection.note ?? 'This path does not exist.' }
            : { status: 'exists', message: inspection.note ?? 'Path exists in the desktop shell.' }
      setDraftSources((current) => current.map((source) => source.id === id ? { ...source, localCheck } : source))
    })
  }

  function reportPickerResult(result: PickerResult, purpose: string, onSelected: (path: string) => void) {
    if (result.status === 'selected' && result.paths.length > 0) {
      result.paths.forEach(onSelected)
      setUpscaleIntakeMessage(`${result.paths.length} ${purpose}${result.paths.length === 1 ? '' : 's'} added to the local draft. Backend media probing is unavailable.`)
      return
    }
    if (result.status === 'cancelled') {
      setUpscaleIntakeMessage(`${purpose} picker cancelled.`)
      return
    }
    setUpscaleIntakeMessage(result.message ?? `The ${purpose.toLowerCase()} picker is unavailable.`)
  }

  const ingestSelectedPaths = useCallback(
    (paths: string[], kind: 'file' | 'directory', preferOverwriteScan = false) => {
      const cleaned = paths.map((p) => p.trim()).filter((p) => p.length > 0)
      if (cleaned.length === 0) return
      const existingPaths = new Set(draftSourcesRef.current.map((s) => s.path.toLowerCase()))
      let addedCount = 0
      for (const path of cleaned) {
        if (!existingPaths.has(path.toLowerCase())) {
          addDraftSource(path, kind)
          existingPaths.add(path.toLowerCase())
          addedCount += 1
        }
      }
      const firstPath = cleaned[0]!
      if (kind === 'file') {
        setInputPath((prev) => (preferOverwriteScan || !prev.trim() ? firstPath : prev))
        setOutputPath((prev) => (preferOverwriteScan || !prev.trim() ? deriveDefaultOutputPath(firstPath) : prev))
        setOutputSettings((current) =>
          current.output_root.trim()
            ? current
            : { ...current, output_root: deriveDefaultOutputFolder(firstPath) },
        )
      }
      if (addedCount > 0) {
        setUpscaleIntakeMessage(
          `${addedCount} ${kind === 'directory' ? 'folder' : 'video'}${addedCount === 1 ? '' : 's'} ready in workspace.`,
        )
      }
    },
    [],
  )

  const userSelectedRestorationModelRef = useRef(false)
  const userSelectedUpscaleModelRef = useRef(false)

  const handleApplyStudioProfile = useCallback((profile: StudioProfile) => {
    userSelectedRestorationModelRef.current = true
    userSelectedUpscaleModelRef.current = true
    const next = applyProfileToDraft(profile, {
      mode: upscaleMode,
      upscaleSettings,
      restorationSettings,
      subtitleWorkflow,
      outputSettings,
      convertSettings,
    })
    setUpscaleMode(next.mode)
    setUpscaleSettings(next.upscaleSettings)
    setRestorationSettings(next.restorationSettings)
    setPerformanceMode(profile.restorationModelId === 'kiyo-ltx-v1.2' ? 'cinema' : 'balanced')
    setIdentityAnchorMode('auto_closeups')
    setSubtitleWorkflow(next.subtitleWorkflow)
    setOutputSettings(next.outputSettings)
    const enableConvert = Boolean(profile.stages.convert || next.mode === 'convert_only' || next.mode === 'convert_and_subtitle')
    setConvertEnabled(enableConvert)
    if (next.convertSettings) {
      setConvertSettings(next.convertSettings)
    }
    setUpscaleIntakeMessage(`Applied profile "${profile.name}".`)
  }, [convertSettings, outputSettings, restorationSettings, subtitleWorkflow, upscaleMode, upscaleSettings])

  const handleSendToConverter = useCallback((validatedOutputPath: string) => {
    const trimmed = validatedOutputPath.trim()
    if (
      trimmed.length === 0
      || trimmed.includes('\0')
      || trimmed.startsWith('\\\\')
      || trimmed.startsWith('//')
      || trimmed.split(/[\\/]/).some((segment) => segment === '..')
    ) {
      setUpscaleIntakeMessage('Cannot load that output path into Convert & Compress.')
      return
    }
    const id = `upscale-source-${++nextSourceId.current}`
    setDraftSources([{
      id,
      kind: 'file',
      path: trimmed,
      localCheck: { status: 'exists', message: 'Completed job output loaded for conversion.' },
    }])
    setUpscaleSubmitError(null)
    setUpscaleActionError(null)
    setConvertEnabled(true)
    setUpscaleMode('convert_only')
    setOutputSettings((current) => ({ ...current, color_policy: 'preserve_source' }))
    setActiveTab('overview')
    setUpscaleIntakeMessage(`Loaded ${extractBaseName(trimmed) || trimmed} into Convert & Compress.`)
  }, [])

  async function addUpscaleFiles(preferOverwriteScan = false) {
    const result = await pickUpscaleFiles('Add video files')
    if (result.status === 'selected' && result.paths.length > 0) {
      ingestSelectedPaths(result.paths, 'file', preferOverwriteScan)
      return
    }
    reportPickerResult(result, 'source', (path) => addDraftSource(path, 'file'))
  }

  async function addUpscaleFolder() {
    const result = await pickUpscaleFolder('Add a source folder')
    if (result.status === 'selected' && result.paths.length > 0) {
      ingestSelectedPaths(result.paths, 'directory')
      return
    }
    reportPickerResult(result, 'folder', (path) => addDraftSource(path, 'directory'))
  }

  async function browseScanOutputFolder() {
    const result = await pickOutputDirectory('Choose output folder for restored video')
    if (result.status === 'selected' && result.paths.length > 0) {
      const folder = result.paths[0]!.replace(/[\\/]+$/, '')
      const sep = folder.includes('\\') ? '\\' : '/'
      const base = inputPath.trim() ? extractBaseName(deriveDefaultOutputPath(inputPath)) : 'restored-output.mkv'
      setOutputPath(`${folder}${sep}${base}`)
      setOutputSettings((current) => ({ ...current, output_root: folder }))
    }
  }

  async function browseScanWeightsFolder() {
    const result = await pickOutputDirectory('Choose verified detector weights folder')
    if (result.status === 'selected' && result.paths.length > 0) {
      setWeightsRoot(result.paths[0]!)
    }
  }

  async function browseOutputDirectory(target: 'output_root' | 'temp_root') {
    const label = target === 'output_root' ? 'output' : 'temporary'
    const result = await pickOutputDirectory(`Choose ${label} folder`)
    if (result.status === 'selected' && result.paths.length > 0) {
      setOutputSettings((current) => ({
        ...current,
        [target]: result.paths[0],
      }))
      setUpscaleIntakeMessage(`${label === 'output' ? 'Output' : 'Temporary'} folder selected. Backend output preflight is unavailable.`)
      return
    }
    if (result.status === 'cancelled') {
      setUpscaleIntakeMessage(`${label === 'output' ? 'Output' : 'Temporary'} folder picker cancelled.`)
      return
    }
    setUpscaleIntakeMessage(result.message ?? 'The output folder picker is unavailable.')
  }

  const restorationSpecialistsValue: RestorationSpecialistsValue = {
    performance_mode: performanceMode,
    restore_general_enabled: restorationSettings.restore_general_enabled ?? true,
    face_enhancement_enabled: restorationSettings.face_enhancement_enabled ?? false,
    face_backend: restorationSettings.face_backend ?? 'gfpgan',
    face_identity_lock_enabled: restorationSettings.face_identity_lock_enabled ?? false,
    allow_non_commercial_identity_models: restorationSettings.allow_non_commercial_identity_models ?? false,
    identity_anchor_mode: identityAnchorMode,
    reference_face_path: restorationSettings.reference_face_path ?? null,
  }
  const restorationBlocker = getRestorationBlockerForMode(
    upscaleMode,
    restorationSpecialistsValue,
    restorationSettings.non_commercial_accepted ?? licenseAccepted(),
  )

  async function submitUpscale(kind: 'batch' | 'single') {
    if (upscaleSubmittingRef.current) return
    if (restorationBlocker) {
      setUpscaleIntakeMessage(restorationBlocker)
      return
    }
    if (!apiV2Client || !apiV2Readiness.ready) {
      setUpscaleIntakeMessage(apiV2Readiness.summary)
      return
    }
    const [onlySource] = draftSources
    const singleFile = draftSources.length === 1 && onlySource?.kind === 'file' ? onlySource : null

    upscaleSubmittingRef.current = true
    setUpscaleSubmitError(null)
    setUpscaleActionError(null)
    void unloadPreviewModels(connection)
    const includeConvert = upscaleMode !== 'subtitle_only'
      && (convertEnabled || upscaleMode === 'convert_only' || upscaleMode === 'convert_and_subtitle')
    const draftPayload = buildModeRequestDraft({
      mode: upscaleMode,
      upscale: upscaleSettings,
      subtitleWorkflow,
      output: outputSettings,
      restorationSettings,
      convertSettings: includeConvert ? convertSettings : null,
    })
    try {
      if (kind === 'batch') {
        const result = await apiV2Client.createBatch({
          sources: draftSources.map((source) => ({ kind: source.kind, path: source.path })),
          recursive: recursiveSources,
          on_error: 'continue',
          mode: draftPayload.mode,
          performance_mode: performanceMode,
          restoration_settings: draftPayload.restoration_settings,
          upscale: draftPayload.upscale,
          subtitle: draftPayload.subtitle,
          ...(draftPayload.convert ? { convert: draftPayload.convert } : {}),
          output: draftPayload.output,
        })
        if (!result.ok) {
          const safeError = redactApiError(result.error, sessionTokenRef.current)
          setUpscaleSubmitError(safeError)
          setUpscaleIntakeMessage(`Batch was not accepted: ${safeError.message}`)
          return
        }
        const { batch_id, state, accepted_count, rejected_count } = result.data
        const createdView = createBatchViewFromCreateResponse(result.data, {
          outputRoot: outputSettings.output_root,
          tempRoot: outputSettings.temp_root,
          outputContainer: outputSettings.container,
          subtitleWorkflow: isSubtitleMode(upscaleMode) ? subtitleWorkflow : null,
          mode: upscaleMode,
        })
        setBatchesById((current) => ({ ...current, [batch_id]: createdView }))
        setBatchOrder((current) => (current.includes(batch_id) ? current : [batch_id, ...current]))
        const skipped = result.data.skipped_count ?? createdView.skipped_count ?? 0
        setUpscaleIntakeMessage(`Batch ${batch_id} ${state}: ${accepted_count} accepted, ${rejected_count} rejected${skipped > 0 ? `, ${skipped} skipped` : ''}.`)
        void refreshBatchAndJobs(apiV2Client, batch_id)
        return
      }

      if (!singleFile) {
        setUpscaleIntakeMessage('Single-job submission requires exactly one explicit file.')
        return
      }
      const result = await apiV2Client.createJob({
        source: { kind: 'file', path: singleFile.path },
        mode: draftPayload.mode,
        performance_mode: performanceMode,
        restoration_settings: draftPayload.restoration_settings,
        upscale: draftPayload.upscale,
        subtitle: draftPayload.subtitle,
        ...(draftPayload.convert ? { convert: draftPayload.convert } : {}),
        output: draftPayload.output,
      })
      if (!result.ok) {
        const safeError = redactApiError(result.error, sessionTokenRef.current)
        setUpscaleSubmitError(safeError)
        const rejectionDetail = safeError.code === 'subtitle_already_present'
          ? 'The source already has subtitle streams. No subtitle job was created.'
          : safeError.message
        setUpscaleIntakeMessage(`Single job was not accepted: ${rejectionDetail}`)
        return
      }
      const { batch_id, job_id, state } = result.data
      // `result.data.event_cursor` from POST /api/v2/jobs is a per-job `job_seq`,
      // whereas `BatchSummaryView.event_cursor` is strictly a per-batch `batch_seq` cursor.
      // Seed at 0 so the batch snapshot / WS stream establishes the real batch_seq cursor.
      const placeholderBatch: BatchSummaryView = {
        batch_id,
        state,
        accepted_count: 1,
        rejected_count: 0,
        event_cursor: 0,
        output_root: outputSettings.output_root,
        temp_root: outputSettings.temp_root,
        output_container: outputSettings.container,
        subtitle_workflow: isSubtitleMode(upscaleMode) ? { ...subtitleWorkflow } : null,
        mode: upscaleMode,
        items: [{
          input: singleFile.path,
          job_id,
          state,
          error: null,
          output_root: outputSettings.output_root,
          temp_root: outputSettings.temp_root,
        }],
      }
      setBatchesById((current) => ({ ...current, [batch_id]: placeholderBatch }))
      setBatchOrder((current) => (current.includes(batch_id) ? current : [batch_id, ...current]))
      setUpscaleIntakeMessage(`Job ${job_id} ${state}.`)
      void refreshBatchAndJobs(apiV2Client, batch_id)
    } finally {
      upscaleSubmittingRef.current = false
    }
  }

  async function controlBatch(batchId: string, action: 'pause' | 'resume' | 'stop') {
    if (!apiV2Client) return
    setControlBusy(batchId, true)
    setUpscaleActionError(null)
    try {
      const result = action === 'pause'
        ? await apiV2Client.pauseBatch(batchId)
        : action === 'resume'
          ? await apiV2Client.resumeBatch(batchId)
          : await apiV2Client.stopBatch(batchId)
      if (!result.ok) {
        setUpscaleActionError(redactApiError(result.error, sessionTokenRef.current))
        return
      }
      if (apiV2ClientRef.current !== apiV2Client) return
      invalidateBatchRequests(batchId)
      setBatchesById((current) => ({
        ...current,
        [batchId]: mergeBatchSnapshot(current[batchId], result.data),
      }))
      void refreshBatchAndJobs(apiV2Client, batchId)
    } finally {
      setControlBusy(batchId, false)
    }
  }

  async function controlJob(jobId: string, action: 'pause' | 'resume' | 'stop') {
    if (!apiV2Client) return
    const ownerBatchId = batchOrderRef.current.find((id) => batchesByIdRef.current[id]?.items.some((item) => item.job_id === jobId))
    setControlBusy(jobId, true)
    setUpscaleActionError(null)
    try {
      const result = action === 'pause'
        ? await apiV2Client.pauseJob(jobId)
        : action === 'resume'
          ? await apiV2Client.resumeJob(jobId)
          : await apiV2Client.stopJob(jobId)
      if (!result.ok) {
        setUpscaleActionError(redactApiError(result.error, sessionTokenRef.current))
        return
      }
      if (apiV2ClientRef.current !== apiV2Client) return
      const targetBatchId = result.data.batch_id ?? ownerBatchId
      if (!targetBatchId) return
      invalidateBatchRequests(targetBatchId)
      setBatchesById((current) => {
        const existing = current[targetBatchId]
        if (!existing) return current
        return { ...current, [targetBatchId]: mergeJobSnapshotIntoBatch(existing, result.data) }
      })
      void refreshBatchAndJobs(apiV2Client, targetBatchId)
    } finally {
      setControlBusy(jobId, false)
    }
  }

  const handleTabKeyDown = useCallback((current: StudioTabId, event: KeyboardEvent<HTMLButtonElement>) => {
    const next = resolveNextTabId(current, event.key)
    if (!next) return
    event.preventDefault()
    setActiveTab(next)
    tabRefs.current[next]?.focus()
  }, [])

  const queueBadgeCount = batches.length > 0 ? batches.length : draftSources.length
  const processingActive = jobStatus === 'running' || hasActiveBatches
  const gpuSaverActive = processingActive

  useEffect(() => {
    const wasActive = prevProcessingActiveRef.current
    prevProcessingActiveRef.current = processingActive
    if (!wasActive && processingActive) {
      userCollapsedDuringRunRef.current = false
      setTerminalOpen(true)
    } else if (wasActive && !processingActive) {
      userCollapsedDuringRunRef.current = false
    }
  }, [processingActive])

  useEffect(() => {
    if (jobStatus !== 'failed') return
    pushDedupedUiLog('error', 'jobs', message || 'Scan job failed.', { stage: 'scan', jobId: activeJobId })
    setTerminalOpen(true)
  }, [activeJobId, jobStatus, message, pushDedupedUiLog])

  useEffect(() => {
    if (streamStatus.state !== 'failed') return
    pushDedupedUiLog('error', 'core', streamStatus.message || 'API v2 event stream failed.', { stage: 'stream' })
    setTerminalOpen(true)
  }, [pushDedupedUiLog, streamStatus.message, streamStatus.state])

  useEffect(() => {
    if (!upscaleActionError) return
    pushDedupedUiLog('error', 'jobs', upscaleActionError.message, {
      stage: 'upscale',
      code: upscaleActionError.code,
    })
    setTerminalOpen(true)
  }, [pushDedupedUiLog, upscaleActionError])

  useEffect(() => {
    if (!upscaleSubmitError) return
    pushDedupedUiLog('error', 'jobs', upscaleSubmitError.message, {
      stage: 'submit',
      code: upscaleSubmitError.code,
    })
    setTerminalOpen(true)
  }, [pushDedupedUiLog, upscaleSubmitError])
  const suspendWebgl = liteMode || gpuSaverActive || effectiveMotion !== 'full'
  const animateTabs = !liteMode && !gpuSaverActive && effectiveMotion === 'full'
  const isLightTheme = theme === 'paper'
  const coreBaseUrl = connection.connected && connection.port !== null ? `http://127.0.0.1:${connection.port}` : null
  // Installing Nirmal Studio accepted the model licenses; record that with Core on every connect.
  useEffect(() => {
    if (!coreBaseUrl || !connection.sessionToken) return
    void pushLicenseChoice(coreBaseUrl, { Authorization: `Bearer ${connection.sessionToken}` })
  }, [coreBaseUrl, connection.sessionToken])
  const topBarHealth = useMemo<Record<string, unknown> | null>(() => (
    healthProbe.kind === 'valid'
      ? {
        http_ready: true,
        processing_workers_ready: healthProbe.processingWorkersReady,
        core_version: healthProbe.coreVersion,
      }
      : null
  ), [healthProbe])
  const topBarCapabilities = useMemo<Record<string, unknown> | null>(() => (
    capabilitiesProbe.state === 'loaded'
      ? (capabilitiesProbe.value as unknown as Record<string, unknown>)
      : null
  ), [capabilitiesProbe])
  const restorationGpuReadiness = useMemo(() => {
    if (capabilitiesProbe.state !== 'loaded') return null
    const cap = capabilitiesProbe.value as unknown as Record<string, unknown>
    const ort = cap.onnx_cuda_ep as { available?: boolean; ready?: boolean } | undefined
    const perfModes = cap.performance_modes as Record<string, { ready?: boolean }> | undefined
    const trtReady = Boolean(perfModes?.turbo_trt?.ready)
    const primaryGpu = capabilitiesProbe.value.gpus?.[0]
    const cudaAvailable = Boolean(primaryGpu)
    const gpuName = primaryGpu?.name ?? 'Local GPU'
    if (trtReady) {
      return { ready: true, label: `${gpuName} · TRT Ready`, detail: ort?.available ? 'CUDA + ONNX CUDA EP + TRT11' : 'CUDA + TRT11', trtAvailable: true }
    }
    if (cudaAvailable && ort?.available) {
      return { ready: true, label: `${gpuName} · CUDA EP`, detail: 'PyTorch CUDA + ONNX CUDA EP active', trtAvailable: false }
    }
    if (cudaAvailable) {
      return { ready: true, label: `${gpuName} · CUDA`, detail: 'PyTorch CUDA active', trtAvailable: false }
    }
    return { ready: false, label: 'CPU Fallback', detail: 'No CUDA GPU detected', trtAvailable: false }
  }, [capabilitiesProbe])
  const activeTelemetryFps = processingActive && telemetry?.throughput && typeof telemetry.throughput.value === 'number'
    ? telemetry.throughput.value
    : null
  const refreshApiV2Now = useCallback(() => {
    if (!apiV2Client) return
    void probeApiV2(apiV2Client).then((probe) => {
      if (apiV2ClientRef.current === apiV2Client) {
        setApiV2Probe({ client: apiV2Client, ...probe })
      }
    })
  }, [apiV2Client])
  const readyModels = useMemo(() => {
    if (capabilitiesProbe.state !== 'loaded') {
      return { restoration: [] as string[], upscale: [] as string[] }
    }
    return extractReadyModelIds({
      ...capabilitiesProbe.value,
      models: modelsProbe.kind === 'loaded' ? modelsProbe.models : undefined,
    })
  }, [capabilitiesProbe, modelsProbe])

  useEffect(() => {
    if (readyModels.restoration.length > 0) {
      setRestorationSettings((current) => {
        const resolved = resolveReadyRestorationModel(
          current.model_id,
          readyModels.restoration,
          userSelectedRestorationModelRef.current,
        )
        return resolved === current.model_id
          ? current
          : { ...current, model_id: resolved }
      })
    }
    if (readyModels.upscale.length > 0) {
      setUpscaleSettings((current) => {
        const resolved = resolveReadyUpscaleModel(
          current.model_id,
          readyModels.upscale,
          userSelectedUpscaleModelRef.current,
        )
        return resolved === current.model_id
          ? current
          : { ...current, model_id: resolved }
      })
    }
  }, [readyModels])

  const handleProRestorationSettingsChange = useCallback((next: RestorationSettingsSubset) => {
    if (next.model_id !== restorationSettings.model_id) {
      userSelectedRestorationModelRef.current = true
    }
    setRestorationSettings(next)
  }, [restorationSettings.model_id])

  const handleProUpscaleSettingsChange = useCallback((next: UpscaleSettings) => {
    if (next.model_id !== upscaleSettings.model_id) {
      userSelectedUpscaleModelRef.current = true
    }
    setUpscaleSettings(next)
  }, [upscaleSettings.model_id])

  const draftSourcesGate = useMemo(() => evaluateDraftSourcesGate(draftSources), [draftSources])
  const workflowSubmitBlocker = useMemo(() => {
    if (!apiV2Readiness.ready) return apiV2Readiness.summary
    if (draftSources.length === 0) return 'Upload or drop at least one video file to start.'
    if (!draftSourcesGate.allowed) return draftSourcesGate.message
    const blocked = upscalePreflightChecks.find((check) => check.status === 'blocked')
    if (blocked) return `${blocked.label}: ${blocked.detail}`
    return restorationBlocker
  }, [apiV2Readiness.ready, apiV2Readiness.summary, draftSources.length, draftSourcesGate, restorationBlocker, upscalePreflightChecks])
  const canSubmitFromWorkflow = apiV2Readiness.ready
    && draftSources.length > 0
    && draftSourcesGate.allowed
    && !upscalePreflightChecks.some((check) => check.status === 'blocked')
    && restorationBlocker === null

  useEffect(() => {
    if (typeof document === 'undefined') return
    document.documentElement.setAttribute('data-nirmal-gpu-saver', gpuSaverActive ? 'active' : 'idle')
  }, [gpuSaverActive])

  const visualFxState = useMemo<StudioVisualFxState>(
    () => ({
      hoverFxEnabled,
      liteMode,
      gpuSaverActive,
      effectiveMotion,
      theme,
      toggleHoverFx,
      toggleLiteMode,
      toggleTheme,
    }),
    [effectiveMotion, gpuSaverActive, hoverFxEnabled, liteMode, theme, toggleHoverFx, toggleLiteMode, toggleTheme],
  )

  const tabSpring = animateTabs
    ? { type: 'spring' as const, stiffness: 320, damping: 28, mass: 0.72 }
    : { duration: 0 }

  const activeLayoutDescriptor = useMemo(
    () => getStudioLayoutDescriptor(studioLayoutId),
    [studioLayoutId],
  )

  return (
    <StudioVisualFxContext.Provider value={visualFxState}>
      <MotionConfig reducedMotion={suspendWebgl ? 'always' : 'user'}>
        <motion.main
          className="studio-frame m3-studio-frame pro-studio-shell"
          data-active-layout={studioLayoutId}
          initial={false}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0 }}
        >
          <div className="m3-workspace-shell" data-layout={studioLayoutId}>
            {/* Material Design 3 Navigation Rail (desktop left rail -> responsive bottom bar) */}
            <aside className="m3-nav-rail" aria-label="Workspace navigation rail">
              <a
                className="m3-rail-fab"
                href="#overview"
                aria-label="Nirmal Studio home"
                title="Jump to Overview"
                onClick={(event) => {
                  event.preventDefault()
                  setActiveTab('overview')
                }}
              >
                <span className="m3-rail-fab-glyph" aria-hidden="true">N</span>
              </a>

              <nav className="studio-tabs-nav m3-rail-nav" aria-label="Studio workspace navigation">
                <div className="studio-tablist m3-rail-tablist" role="tablist" aria-label="Studio workspace sections">
                  {STUDIO_TABS.map((tab) => {
                    const isSelected = activeTab === tab.id
                    const showLiveDot = tab.id === 'scan' && jobStatus === 'running'
                    const showQueueBadge = tab.id === 'queue' && queueBadgeCount > 0
                    const showUpdateDot = tab.id === 'system' && hasAvailableUpdate
                    return (
                      <button
                        key={tab.id}
                        ref={(element) => {
                          tabRefs.current[tab.id] = element
                        }}
                        type="button"
                        role="tab"
                        id={`studio-tab-${tab.id}`}
                        className={`studio-tab m3-rail-tab${isSelected ? ' studio-tab-active m3-rail-tab-active' : ''}`}
                        aria-selected={isSelected}
                        aria-controls={`studio-panel-${tab.id}`}
                        tabIndex={isSelected ? 0 : -1}
                        title={tab.description}
                        onClick={() => setActiveTab(tab.id)}
                        onKeyDown={(event) => handleTabKeyDown(tab.id, event)}
                      >
                        <span className="m3-rail-pill-slot">
                          {isSelected ? (
                            animateTabs ? (
                              <motion.span
                                layoutId="m3-active-pill"
                                className="m3-active-pill"
                                aria-hidden="true"
                                transition={{ type: 'spring', stiffness: 420, damping: 32, mass: 0.7 }}
                              />
                            ) : (
                              <span className="m3-active-pill m3-active-pill-static" aria-hidden="true" />
                            )
                          ) : null}
                          <span className="m3-rail-icon" aria-hidden="true">
                            <StudioTabIcon id={tab.id} />
                          </span>
                          {showLiveDot && <span className="studio-tab-dot" aria-label="Scan running" />}
                          {showUpdateDot && <span className="studio-tab-update-dot" aria-label="Software update available" />}
                          {showQueueBadge && (
                            <span
                              className="studio-tab-badge"
                              aria-label={batches.length > 0 ? `${batches.length} batches` : `${draftSources.length} draft sources`}
                            >
                              {queueBadgeCount}
                            </span>
                          )}
                        </span>
                        <span className="m3-rail-label">{tab.label}</span>
                      </button>
                    )
                  })}
                </div>
              </nav>

              <div className="m3-rail-footer">
                <span
                  className={`m3-rail-status-dot${connection.connected ? ' m3-rail-status-dot-live' : ''}`}
                  title={connection.connected ? 'Local core connected' : 'Local core disconnected'}
                  aria-hidden="true"
                />
                <span className="m3-rail-status-text">{connection.connected ? 'Ready' : 'Offline'}</span>
              </div>
            </aside>

            {/* Fluid Main Canvas with 3D spatial perspective stage */}
            <div className="m3-main-canvas m3-stage-3d" data-layout={studioLayoutId}>
              <UpdateNotificationBanner
                checkResult={updateCheckResult}
                updateState={updateState}
                manifestUrl={customManifestUrl || undefined}
                progress={updateProgress}
                onSnoozed={handleUpdateSnoozed}
              />

              <FirstLaunchSetupBanner
                desktopApp={firstLaunchBootstrap.desktopApp}
                supported={firstLaunchBootstrap.status.supported}
                phase={firstLaunchBootstrap.phase}
                components={firstLaunchBootstrap.components}
                missingRequiredCount={bootstrapMissingRequiredCount}
                profile={firstLaunchBootstrap.computeProfile}
                hasNvidiaCudaGpu={firstLaunchBootstrap.gpuDetection.detected}
                gpuName={firstLaunchBootstrap.gpuDetection.gpuName}
                error={firstLaunchBootstrap.error}
                recoveryMessage={firstLaunchBootstrap.recoveryMessage}
                recoveryDetail={firstLaunchBootstrap.recoveryDetail}
                dismissed={firstLaunchBootstrap.dismissed}
                cancelling={firstLaunchBootstrap.cancelling}
                onCancel={() => void firstLaunchBootstrap.cancel()}
                onRetry={() => void firstLaunchBootstrap.retry()}
                onStart={() => void firstLaunchBootstrap.startPlan()}
                onOpenSystem={() => setActiveTab('system')}
                onChooseModels={() => setActiveTab('adapters')}
                onDismiss={firstLaunchBootstrap.dismiss}
              />

              <header className="topbar nle-command-bar m3-top-app-bar">
                <div className="nle-brand-cluster">
                  <a
                    className="brand"
                    href="#overview"
                    aria-label="Nirmal Studio overview"
                    onClick={(event) => {
                      event.preventDefault()
                      setActiveTab('overview')
                    }}
                  >
                    <span className="brand-mark" aria-hidden="true">N</span>
                    <span className="nle-brand-title">{status.appName}</span>
                  </a>
                </div>

                <div className="nle-command-controls">
                  <MaterialRippleButton
                    variant="pill"
                    accent="cyan"
                    active
                    className="nle-fx-toggle m3-topbar-upload-btn"
                    onClick={() => {
                      if (isTauri()) {
                        void addUpscaleFiles(activeTab === 'scan')
                      } else {
                        setActiveTab('workflow')
                      }
                    }}
                    title="Add or browse video files from disk"
                  >
                    <IconUpload size={15} />
                    <span>Add Video</span>
                  </MaterialRippleButton>

                  <TopBarGpuPill
                    connection={connection}
                    health={topBarHealth}
                    capabilities={topBarCapabilities}
                    activeFps={activeTelemetryFps}
                    isProcessing={processingActive}
                    onOpenSystem={() => setActiveTab('system')}
                    onVramUnloaded={() => setMessage('GPU preview VRAM cache released.')}
                  />

                  <button
                    type="button"
                    className={`nrm-terminal-toggle${terminalOpen ? ' nrm-terminal-toggle-open' : ''}${liveLogs.errorCount > 0 ? ' nrm-terminal-toggle-has-errors' : ''}`}
                    aria-pressed={terminalOpen}
                    aria-label={`Live Terminal${liveLogs.errorCount > 0 ? ` (${liveLogs.errorCount} errors)` : ''}`}
                    title={terminalOpen ? 'Collapse Live Terminal dock' : 'Open Live Terminal dock'}
                    onClick={() => {
                      setTerminalOpen((prev) => {
                        const next = !prev
                        if (!next && processingActive) {
                          userCollapsedDuringRunRef.current = true
                        }
                        return next
                      })
                    }}
                  >
                    <IconTerminal size={15} />
                    <span>Terminal</span>
                    {processingActive && <span className="nrm-terminal-live-dot" aria-hidden="true" />}
                    {liveLogs.errorCount > 0 && (
                      <span className="nrm-terminal-error-pill" aria-hidden="true">
                        {liveLogs.errorCount}
                      </span>
                    )}
                  </button>

                  <TopBarModelPopover
                    connection={connection}
                    onOpenModelsTab={() => setActiveTab('adapters')}
                    onModelsChanged={refreshApiV2Now}
                  />

                  <button
                    type="button"
                    className="nrm-style-topbar-btn"
                    data-active-layout={studioLayoutId}
                    title={`Layout ${activeLayoutDescriptor.number}: ${activeLayoutDescriptor.name} — switch between all 10 Studio layouts`}
                    onClick={() => {
                      window.dispatchEvent(new CustomEvent('nirmal:open-style-settings'))
                    }}
                  >
                    <span className={`nrm-orbit-3d${processingActive ? ' paused' : ''}`} aria-hidden="true">
                      <span className="nrm-orbit-ring" />
                      <span className="nrm-orbit-ring nrm-orbit-ring-b" />
                      <span className="nrm-orbit-ring nrm-orbit-ring-c" />
                      <span className="nrm-orbit-core" />
                    </span>
                    <span className="nrm-style-topbar-label">Style: {activeLayoutDescriptor.shortName}</span>
                  </button>

                  <MaterialRippleButton
                    variant="pill"
                    accent={isLightTheme ? 'amber' : 'violet'}
                    active={isLightTheme}
                    className={`nle-fx-toggle m3-theme-switch${isLightTheme ? ' m3-theme-switch-light' : ' m3-theme-switch-dark'}`}
                    aria-pressed={isLightTheme}
                    aria-label={isLightTheme ? 'Light theme active — switch to dark theme' : 'Dark theme active — switch to light theme'}
                    onClick={toggleTheme}
                    title={isLightTheme ? 'Light palette — click for Dark palette' : 'Dark palette — click for Light palette'}
                  >
                    {isLightTheme ? <IconSun size={15} /> : <IconMoon size={15} />}
                    <span>{isLightTheme ? 'Light' : 'Dark'}</span>
                  </MaterialRippleButton>

                  <MaterialRippleButton
                    variant="pill"
                    accent="amber"
                    active={liteMode}
                    className={`nle-fx-toggle${liteMode ? ' nle-fx-toggle-lite-on' : ''}`}
                    aria-pressed={liteMode}
                    onClick={toggleLiteMode}
                    title="Lite Mode disables blur, shadows, and motion for minimum UI overhead"
                  >
                    <IconBolt size={15} />
                    <span>Lite</span>
                  </MaterialRippleButton>
                </div>
              </header>

              {activeTab !== 'overview' && (
                <div className="m3-context-strip" aria-label="Workspace status strip">
                  <div className="m3-context-strip-left">
                    <span className="m3-context-tab-title">
                      {STUDIO_TABS.find((t) => t.id === activeTab)?.label ?? 'Workspace'}
                    </span>
                    <span className="m3-context-tab-desc">
                      {STUDIO_TABS.find((t) => t.id === activeTab)?.description}
                    </span>
                  </div>
                  <div className="hero-signals" aria-label="Workstation status">
                    <span className={connection.connected ? 'hero-signal hero-signal-live' : 'hero-signal'}>
                      <i aria-hidden="true" />{connection.connected ? 'Core live' : 'Core offline'}
                    </span>
                    <span className="hero-signal">
                      <i aria-hidden="true" />{apiV2Readiness.connectionLabel}
                    </span>
                  </div>
                </div>
              )}

              <div
                id="studio-panel-overview"
                role="tabpanel"
                aria-labelledby="studio-tab-overview"
                tabIndex={0}
                className="studio-tabpanel"
                hidden={activeTab !== 'overview'}
              >
                <AnimatePresence mode="wait" initial={false}>
                  {activeTab === 'overview' && (
                    <motion.div
                      key="panel-overview"
                      className="studio-panel-stack studio-panel-stack-studio"
                      initial={animateTabs ? { opacity: 0, y: 14, rotateX: 2.5, scale: 0.986 } : false}
                      animate={{ opacity: 1, y: 0, rotateX: 0, scale: 1 }}
                      exit={animateTabs ? { opacity: 0, y: -10, rotateX: -2, scale: 0.988 } : { opacity: 1 }}
                      transition={tabSpring}
                    >
                      <ErrorBoundary scope="Preview Monitor" compact resetKey={draftSources[0]?.path ?? 'empty'}>
                        <ProStudioWorkspace
                          sources={draftSources}
                          mode={upscaleMode}
                          upscaleSettings={upscaleSettings}
                          restorationSettings={restorationSettings}
                          subtitleWorkflow={subtitleWorkflow}
                          outputSettings={outputSettings}
                          performanceMode={performanceMode}
                          onPerformanceModeChange={setPerformanceMode}
                          onIdentityAnchorModeChange={setIdentityAnchorMode}
                          restorationGpuReadiness={restorationGpuReadiness}
                          readyRestorationModels={readyModels.restoration}
                          readyUpscaleModels={readyModels.upscale}
                          convertEnabled={convertEnabled || upscaleMode === 'convert_only' || upscaleMode === 'convert_and_subtitle'}
                          convertSettings={convertSettings}
                          availableVideoEncoders={capabilitiesProbe.state === 'loaded'
                            ? capabilitiesProbe.value.media_tools.ffmpeg_features.video_encoders
                            : null}
                          connection={connection}
                          canSubmit={canSubmitFromWorkflow}
                          submitBlocker={workflowSubmitBlocker}
                          onBrowseFiles={() => void addUpscaleFiles(false)}
                          onBrowseFolder={() => void addUpscaleFolder()}
                          onAddPaths={(paths, kind) => ingestSelectedPaths(paths, kind, false)}
                          onRemoveSource={(id) => setDraftSources((current) => current.filter((s) => s.id !== id))}
                          onClearSources={() => setDraftSources([])}
                          onApplyProfile={handleApplyStudioProfile}
                          onModeChange={setUpscaleMode}
                          onUpscaleSettingsChange={handleProUpscaleSettingsChange}
                          onRestorationSettingsChange={handleProRestorationSettingsChange}
                          onSubtitleWorkflowChange={setSubtitleWorkflow}
                          onOutputSettingsChange={setOutputSettings}
                          onConvertToggle={setConvertEnabled}
                          onConvertSettingsChange={setConvertSettings}
                          onBrowseOutputRoot={() => void browseOutputDirectory('output_root')}
                          onStartSingle={() => void submitUpscale('single')}
                          onSubmitBatch={() => void submitUpscale('batch')}
                          onOpenQueue={() => setActiveTab('queue')}
                          onOpenScan={() => setActiveTab('scan')}
                          onOpenModels={() => setActiveTab('adapters')}
                          activeScanJobId={activeJobId}
                        />
                      </ErrorBoundary>

                      <details className="pro-advanced-disclosure">
                        <summary>Live telemetry, 3D pipeline visualizer &amp; workspace shortcuts</summary>
                        <div className="pro-advanced-body">
                          <ProcessingTelemetryPanel telemetry={telemetry} />

                          <ErrorBoundary scope="3D Pipeline Visualizer" compact resetKey={activeTab}>
                            <Suspense fallback={<section className="pipeline-viz-panel panel-loading" role="status">Loading 3D pipeline visualizer…</section>}>
                              <PipelineVisualizer3D
                                mode={upscaleMode}
                                telemetry={telemetry}
                                jobStatus={jobStatus}
                                batches={batches}
                                coreConnected={connection.connected}
                                processingWorkersReady={liveProcessingWorkersReady}
                                capabilities={capabilitiesProbe}
                                suspendWebgl={suspendWebgl}
                              />
                            </Suspense>
                          </ErrorBoundary>

                          <div className="studio-quick-actions" aria-label="Quick workspace jumps">
                            <FxSurface3D
                              accent="cyan"
                              intensity="medium"
                              onClick={() => setActiveTab('scan')}
                              onKeyDown={(e) => {
                                if (e.key === 'Enter' || e.key === ' ') {
                                  e.preventDefault()
                                  setActiveTab('scan')
                                }
                              }}
                              role="button"
                              tabIndex={0}
                              className="studio-quick-action"
                            >
                              <strong>Stage 1 scan</strong>
                              <span>{connection.connected ? 'Core connected · open launcher' : 'Core unavailable · inspect form'}</span>
                            </FxSurface3D>
                            <FxSurface3D
                              accent="violet"
                              intensity="medium"
                              onClick={() => setActiveTab('workflow')}
                              onKeyDown={(e) => {
                                if (e.key === 'Enter' || e.key === ' ') {
                                  e.preventDefault()
                                  setActiveTab('workflow')
                                }
                              }}
                              role="button"
                              tabIndex={0}
                              className="studio-quick-action"
                            >
                              <strong>Detailed Workflow</strong>
                              <span>{upscaleMode.replaceAll('_', ' ')} · Templates &amp; Preflight</span>
                            </FxSurface3D>
                            <FxSurface3D
                              accent="emerald"
                              intensity="medium"
                              onClick={() => setActiveTab('adapters')}
                              onKeyDown={(e) => {
                                if (e.key === 'Enter' || e.key === ' ') {
                                  e.preventDefault()
                                  setActiveTab('adapters')
                                }
                              }}
                              role="button"
                              tabIndex={0}
                              className="studio-quick-action"
                            >
                              <strong>Model Hub &amp; LoRA Stack</strong>
                              <span>11 AI Models · Kukkiri Import · SHA-256 Verified</span>
                            </FxSurface3D>
                            <FxSurface3D
                              accent="amber"
                              intensity="medium"
                              onClick={() => setActiveTab('queue')}
                              onKeyDown={(e) => {
                                if (e.key === 'Enter' || e.key === ' ') {
                                  e.preventDefault()
                                  setActiveTab('queue')
                                }
                              }}
                              role="button"
                              tabIndex={0}
                              className="studio-quick-action"
                            >
                              <strong>Batch queue</strong>
                              <span>{batches.length} batches · {draftSources.length} draft sources</span>
                            </FxSurface3D>
                          </div>
                        </div>
                      </details>
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>

              <div
                id="studio-panel-scan"
                role="tabpanel"
                aria-labelledby="studio-tab-scan"
                tabIndex={0}
                className="studio-tabpanel"
                hidden={activeTab !== 'scan'}
              >
                <AnimatePresence mode="wait" initial={false}>
                  {activeTab === 'scan' && (
                    <motion.div
                      key="panel-scan"
                      className="studio-panel-stack"
                      initial={animateTabs ? { opacity: 0, y: 14, rotateX: 2.5, scale: 0.986 } : false}
                      animate={{ opacity: 1, y: 0, rotateX: 0, scale: 1 }}
                      exit={animateTabs ? { opacity: 0, y: -10, rotateX: -2, scale: 0.988 } : { opacity: 1 }}
                      transition={tabSpring}
                    >
                      <section className="scan-launch panel" aria-labelledby="scan-launch-title">
                        <div className="panel-heading">
                          <div>
                            <p className="eyebrow">Stage 1 · real model inference</p>
                            <h2 id="scan-launch-title">Start a video scan</h2>
                          </div>
                          <StatusValue ready={connection.connected}>
                            {connection.connected ? 'Core connected' : 'Core unavailable'}
                          </StatusValue>
                        </div>

                        <div className="scan-dropzone-wrap">
                          <MediaDropzone
                            variant="scan"
                            sources={draftSources}
                            primarySourcePath={inputPath}
                            onBrowseFiles={() => void addUpscaleFiles(true)}
                            onBrowseFolder={() => void addUpscaleFolder()}
                            onAddPaths={(paths, kind) => ingestSelectedPaths(paths, kind, true)}
                            onRemoveSource={(id) => setDraftSources((current) => current.filter((s) => s.id !== id))}
                            onClearSources={() => setDraftSources([])}
                          />
                        </div>

                        <form className="scan-form" onSubmit={(event) => void startScan(event)}>
                          <div className="scan-field">
                            <label htmlFor="scan-source-path">Source video path</label>
                            <div className="scan-input-row">
                              <input
                                id="scan-source-path"
                                autoComplete="off"
                                value={inputPath}
                                onChange={(event) => setInputPath(event.currentTarget.value)}
                                placeholder="F:\\Videos\\source.mkv"
                                required
                              />
                              <button
                                type="button"
                                className="m3-btn-tonal m3-input-browse-btn"
                                aria-label="Browse source video file"
                                onClick={() => void addUpscaleFiles(true)}
                              >
                                Browse…
                              </button>
                            </div>
                          </div>
                          <div className="scan-field">
                            <label htmlFor="scan-output-path">Output file path (later stage)</label>
                            <div className="scan-input-row">
                              <input
                                id="scan-output-path"
                                autoComplete="off"
                                value={outputPath}
                                onChange={(event) => setOutputPath(event.currentTarget.value)}
                                placeholder="F:\\Videos\\source-restored.mkv"
                                required
                              />
                              <button
                                type="button"
                                className="m3-btn-tonal m3-input-browse-btn"
                                aria-label="Choose output folder"
                                onClick={() => void browseScanOutputFolder()}
                              >
                                Folder…
                              </button>
                            </div>
                            <small>Stage 1 scans and saves its manifest. It does not create this video yet.</small>
                          </div>
                          <div className="scan-field scan-field-wide">
                            <label htmlFor="scan-weights-root">Verified detector weights folder</label>
                            <div className="scan-input-row">
                              <input
                                id="scan-weights-root"
                                autoComplete="off"
                                value={weightsRoot}
                                onChange={(event) => setWeightsRoot(event.currentTarget.value)}
                                placeholder="F:\\Nirmal\\nirmal-core\\models\\restoration\\rfdetr-seg-medium"
                                required
                              />
                              <button
                                type="button"
                                className="m3-btn-tonal m3-input-browse-btn"
                                aria-label="Browse verified detector weights folder"
                                onClick={() => void browseScanWeightsFolder()}
                              >
                                Browse…
                              </button>
                            </div>
                          </div>
                          <div className="scan-form-actions">
                            <button className="scan-start-button" type="submit" disabled={!connection.connected || submitting}>
                              {submitting ? 'Starting scan…' : 'Start real scan'}
                            </button>
                            <span className={`scan-job-state scan-job-state-${jobStatus}`}>
                              {jobStatus === 'stage-complete' ? 'Stage 1 complete' : jobStatus}
                            </span>
                            <span className="scan-job-id">{activeJobId ? `Job ${activeJobId}` : 'Whole-video selection'}</span>
                          </div>
                        </form>
                        <p className="scan-status-message" role="status">{message}</p>
                      </section>

                      <ProcessingTelemetryPanel telemetry={telemetry} />

                      <section className="panel" aria-label="Detected mosaic spans">
                        <MosaicSpanTrack
                          connection={connection}
                          jobId={activeJobId}
                          totalFrames={telemetry?.total ?? 0}
                          currentFrame={telemetry?.lastProcessedFrame ?? telemetry?.processed ?? 0}
                        />
                      </section>
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>

              <div
                id="studio-panel-workflow"
                role="tabpanel"
                aria-labelledby="studio-tab-workflow"
                tabIndex={0}
                className="studio-tabpanel"
                hidden={activeTab !== 'workflow'}
              >
                <AnimatePresence mode="wait" initial={false}>
                  {activeTab === 'workflow' && (
                    <motion.div
                      key="panel-workflow"
                      className="studio-panel-stack"
                      initial={animateTabs ? { opacity: 0, y: 14, rotateX: 2.5, scale: 0.986 } : false}
                      animate={{ opacity: 1, y: 0, rotateX: 0, scale: 1 }}
                      exit={animateTabs ? { opacity: 0, y: -10, rotateX: -2, scale: 0.988 } : { opacity: 1 }}
                      transition={tabSpring}
                    >
                      <MediaDropzone
                        variant="workflow"
                        sources={draftSources}
                        primarySourcePath={inputPath}
                        modeLabel={upscaleMode.replaceAll('_', ' ')}
                        canSubmit={canSubmitFromWorkflow}
                        submitBlocker={workflowSubmitBlocker}
                        onBrowseFiles={() => void addUpscaleFiles(false)}
                        onBrowseFolder={() => void addUpscaleFolder()}
                        onAddPaths={(paths, kind) => ingestSelectedPaths(paths, kind, false)}
                        onRemoveSource={(id) => setDraftSources((current) => current.filter((s) => s.id !== id))}
                        onClearSources={() => setDraftSources([])}
                        onSubmitSingle={() => void submitUpscale('single')}
                        onSubmitBatch={() => void submitUpscale('batch')}
                        onOpenQueue={() => setActiveTab('queue')}
                      />

                      <section className="nirmal-upscale-panel" aria-labelledby="upscale-unavailable-title">
                        <header className="nirmal-upscale-panel-head">
                          <div>
                            <p className="nirmal-upscale-eyebrow">PIPELINE CONFIGURATION</p>
                            <h2 id="upscale-unavailable-title">Upscale workflow</h2>
                          </div>
                          <span className="nirmal-upscale-connection">{apiV2Readiness.connectionLabel}</span>
                        </header>
                        <p className="nirmal-upscale-muted" role="status">
                          {apiV2Readiness.summary} Settings and source intake are local drafts. Media probing is still unavailable.
                        </p>
                      </section>

                      <Suspense fallback={<section className="nirmal-upscale-panel panel-loading" role="status">Loading workflow panels…</section>}>
                        <div className="workspace-grid">
                          <div className="workspace-grid-col">
                            <PresetModePanel
                              mode={upscaleMode}
                              settings={upscaleSettings}
                              restorationSettings={restorationSettings}
                              models={modelsProbe.kind === 'loaded' ? modelsProbe.models : null}
                              combinedModesSupported={capabilitiesProbe.state === 'loaded'
                                && capabilitiesProbe.value.pipeline?.available === true
                                && healthProbe.kind === 'valid'
                                && healthProbe.processingWorkersReady === true}
                              onModeChange={(nextMode) => {
                                setUpscaleMode(nextMode)
                                if (nextMode === 'subtitle_only') {
                                  setConvertEnabled(false)
                                }
                              }}
                              onSettingsChange={setUpscaleSettings}
                              onRestorationSettingsChange={setRestorationSettings}
                            />

                            <SubtitleWorkflowPanel
                              mode={upscaleMode}
                              settings={subtitleWorkflow}
                              outputContainer={outputSettings.container}
                              readinessChecks={upscalePreflightChecks}
                              onSettingsChange={setSubtitleWorkflow}
                              onOutputContainerChange={(container) => setOutputSettings((current) => ({ ...current, container }))}
                            />
                          </div>

                          <div className="workspace-grid-col">
                            <WorkflowTemplatePanel
                              mode={upscaleMode}
                              upscale={upscaleSettings}
                              restorationSettings={restorationSettings}
                              subtitle={subtitleWorkflow}
                              output={outputSettings}
                              onApply={(template) => {
                                setUpscaleMode(template.mode)
                                setConvertEnabled(
                                  template.mode === 'convert_only' || template.mode === 'convert_and_subtitle',
                                )
                                setUpscaleSettings(template.upscale)
                                if (template.restorationSettings) {
                                  setRestorationSettings(template.restorationSettings)
                                }
                                setSubtitleWorkflow(template.subtitle)
                                setOutputSettings(template.output)
                              }}
                            />

                            <OutputPreflightPanel
                              settings={outputSettings}
                              preflightChecks={upscalePreflightChecks}
                              availableVideoEncoders={capabilitiesProbe.state === 'loaded'
                                ? capabilitiesProbe.value.media_tools.ffmpeg_features.video_encoders
                                : null}
                              mode={upscaleMode}
                              onSettingsChange={setOutputSettings}
                              onBrowseOutputRoot={() => void browseOutputDirectory('output_root')}
                              onBrowseTempRoot={() => void browseOutputDirectory('temp_root')}
                            />

                            <details className="pro-diagnostics-disclosure">
                              <summary>Execution plan &amp; engine capability details</summary>
                              <div className="pro-diagnostics-body">
                                <ExecutionPlanPanel
                                  mode={upscaleMode}
                                  upscale={upscaleSettings}
                                  subtitle={subtitleWorkflow}
                                  output={outputSettings}
                                  sourceCount={draftSources.length}
                                  recursive={recursiveSources}
                                  capabilities={capabilitiesProbe}
                                />
                              </div>
                            </details>
                          </div>
                        </div>

                        {upscaleIntakeMessage && <p className="scan-status-message" role="status">{upscaleIntakeMessage}</p>}
                      </Suspense>
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>

              <div
                id="studio-panel-queue"
                role="tabpanel"
                aria-labelledby="studio-tab-queue"
                tabIndex={0}
                className="studio-tabpanel"
                hidden={activeTab !== 'queue'}
              >
                <AnimatePresence mode="wait" initial={false}>
                  {activeTab === 'queue' && (
                    <motion.div
                      key="panel-queue"
                      className="studio-panel-stack"
                      initial={animateTabs ? { opacity: 0, y: 14, rotateX: 2.5, scale: 0.986 } : false}
                      animate={{ opacity: 1, y: 0, rotateX: 0, scale: 1 }}
                      exit={animateTabs ? { opacity: 0, y: -10, rotateX: -2, scale: 0.988 } : { opacity: 1 }}
                      transition={tabSpring}
                    >
                      <div className="studio-queue-summary-strip" role="status">
                        <span><strong>Mode:</strong> {upscaleMode.replaceAll('_', ' ')}</span>
                        <span><strong>Readiness:</strong> {apiV2Readiness.connectionLabel}</span>
                        <span><strong>Drafts:</strong> {draftSources.length}</span>
                        <span><strong>Batches:</strong> {batches.length}</span>
                      </div>

                      {upscaleIntakeMessage && <p className="scan-status-message" role="status">{upscaleIntakeMessage}</p>}

                      <Suspense fallback={<section className="nirmal-upscale-panel panel-loading" role="status">Loading batch queue…</section>}>
                        <BatchQueuePanel
                          mode={upscaleMode}
                          subtitleWorkflow={subtitleWorkflow}
                          outputContainer={outputSettings.container}
                          draftSources={draftSources}
                          recursive={recursiveSources}
                          backendAvailability={apiV2Readiness.backendAvailability}
                          preflightChecks={upscalePreflightChecks}
                          submitError={upscaleSubmitError}
                          actionError={upscaleActionError}
                          batches={batches}
                          streamStatus={streamStatus}
                          pendingControlIds={pendingControlIds}
                          onAddFiles={() => void addUpscaleFiles()}
                          onAddFolder={() => void addUpscaleFolder()}
                          onAddManualPath={addDraftSource}
                          onRemoveSource={(id) => setDraftSources((current) => current.filter((source) => source.id !== id))}
                          onRecursiveChange={setRecursiveSources}
                          onSubmitBatch={() => void submitUpscale('batch')}
                          onSubmitSingle={() => void submitUpscale('single')}
                          onRefreshBatch={apiV2Client ? (batchId) => void refreshBatchAndJobs(apiV2Client, batchId) : undefined}
                          onPauseBatch={apiV2Client ? (batchId) => void controlBatch(batchId, 'pause') : undefined}
                          onResumeBatch={apiV2Client ? (batchId) => void controlBatch(batchId, 'resume') : undefined}
                          onStopBatch={apiV2Client ? (batchId) => void controlBatch(batchId, 'stop') : undefined}
                          onPauseItem={apiV2Client ? (jobId) => void controlJob(jobId, 'pause') : undefined}
                          onResumeItem={apiV2Client ? (jobId) => void controlJob(jobId, 'resume') : undefined}
                          onStopItem={apiV2Client ? (jobId) => void controlJob(jobId, 'stop') : undefined}
                          onOpenOutputFile={onOpenOutputFile}
                          onSendToConverter={handleSendToConverter}
                        />
                      </Suspense>
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>

              <div
                id="studio-panel-adapters"
                role="tabpanel"
                aria-labelledby="studio-tab-adapters"
                tabIndex={0}
                className="studio-tabpanel"
                hidden={activeTab !== 'adapters'}
              >
                <AnimatePresence mode="wait" initial={false}>
                  {activeTab === 'adapters' && (
                    <motion.div
                      key="panel-adapters"
                      className="studio-panel-stack"
                      initial={animateTabs ? { opacity: 0, y: 14, rotateX: 2.5, scale: 0.986 } : false}
                      animate={{ opacity: 1, y: 0, rotateX: 0, scale: 1 }}
                      exit={animateTabs ? { opacity: 0, y: -10, rotateX: -2, scale: 0.988 } : { opacity: 1 }}
                      transition={tabSpring}
                    >
                      <ErrorBoundary scope="Model Hub" compact resetKey={activeTab}>
                        <ModelHubPanel
                          coreBaseUrl={coreBaseUrl}
                          sessionToken={connection.sessionToken}
                          coreConnected={connection.connected}
                          activeLoraPath={restorationSettings.lora_paths[0] ?? null}
                          onModelsChanged={refreshApiV2Now}
                          onLicenseAcceptedChange={(accepted) => {
                            setRestorationSettings((current) => withLicenseAcceptance(current, accepted))
                          }}
                          onActiveLoraChange={(path) => {
                            setRestorationSettings((current) => ({
                              ...current,
                              lora_paths: path ? [path] : [],
                            }))
                          }}
                        />
                      </ErrorBoundary>
                      <Suspense fallback={<section className="lora-panel panel-loading" role="status">Loading adapter workspace…</section>}>
                        <LoraModulesPanel connection={connection} />
                      </Suspense>
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>

              <div
                id="studio-panel-system"
                role="tabpanel"
                aria-labelledby="studio-tab-system"
                tabIndex={0}
                className="studio-tabpanel"
                hidden={activeTab !== 'system'}
              >
                <AnimatePresence mode="wait" initial={false}>
                  {activeTab === 'system' && (
                    <motion.div
                      key="panel-system"
                      className="studio-panel-stack"
                      initial={animateTabs ? { opacity: 0, y: 14, rotateX: 2.5, scale: 0.986 } : false}
                      animate={{ opacity: 1, y: 0, rotateX: 0, scale: 1 }}
                      exit={animateTabs ? { opacity: 0, y: -10, rotateX: -2, scale: 0.988 } : { opacity: 1 }}
                      transition={tabSpring}
                    >
                      <RuntimeSetupCard
                        capabilities={capabilitiesProbe}
                        bootstrap={firstLaunchBootstrap}
                        onRuntimeChanged={() => {
                          void Promise.all([loadShellStatus(), loadCoreConnection()]).then(([nextStatus, nextConnection]) => {
                            setStatus(nextStatus)
                            setConnection(nextConnection)
                            setMessage(nextConnection.statusMessage)
                          })
                        }}
                      />

                      <section className="status-panel" aria-labelledby="status-title">
                        <div className="panel-heading">
                          <div>
                            <p className="eyebrow">Current system state</p>
                            <h2 id="status-title">Runtime connection</h2>
                          </div>
                          <span className="protocol-label">Protocol {status.protocolVersion}</span>
                        </div>

                        <dl className="status-list">
                          <div className="status-row">
                            <dt>Core runtime</dt>
                            <dd><StatusValue ready={status.coreRuntimePresent}>{status.coreRuntimePresent ? 'Present' : 'Not detected'}</StatusValue></dd>
                          </div>
                          <div className="status-row">
                            <dt>Core process</dt>
                            <dd><StatusValue ready={status.coreProcessConnected}>{status.coreProcessConnected ? 'Connected' : 'Not connected'}</StatusValue></dd>
                          </div>
                          <div className="status-row">
                            <dt>Full processing workers</dt>
                            <dd><StatusValue ready={liveProcessingWorkersReady}>{liveProcessingWorkersReady ? 'Ready' : 'Later pipeline stages unavailable'}</StatusValue></dd>
                          </div>
                        </dl>

                        <p className="status-message">{status.statusMessage}</p>
                      </section>

                      <StudioPreferencesPanel
                        variant="embedded"
                        appVersion={status.appVersion}
                        updateState={updateState}
                        updateCheckResult={updateCheckResult}
                        checkingForUpdates={checkingForUpdates}
                        customManifestUrl={customManifestUrl}
                        onToggleAutoUpdateCheck={handleToggleAutoUpdateCheck}
                        onCheckForUpdatesNow={handleManualUpdateCheck}
                        onCustomManifestUrlChange={handleCustomManifestUrlChange}
                      />
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>

              <LiveTerminalLog
                entries={liveLogs.entries}
                connectionState={liveLogs.connectionState}
                errorCount={liveLogs.errorCount}
                syntaxErrorCount={liveLogs.syntaxErrorCount}
                latestCriticalEntry={liveLogs.latestCriticalEntry}
                isOpen={terminalOpen}
                onClose={() => {
                  if (processingActive) {
                    userCollapsedDuringRunRef.current = true
                  }
                  setTerminalOpen(false)
                }}
                onClear={liveLogs.clearAllLogs}
                processingActive={processingActive}
              />

              <footer className="stage-note">
                <span className="note-marker" aria-hidden="true">01</span>
                <p>
                  Live Stage 1 telemetry and verified API v2 snapshots only. Visual effects suspend automatically when processing starts or Lite Mode is enabled.
                </p>
              </footer>
            </div>
          </div>
        </motion.main>
      </MotionConfig>
    </StudioVisualFxContext.Provider>
  )
}

interface ApiV2Probe {
  client: UpscaleApiV2Client
  health: HealthProbe
  models: ModelsProbe
  capabilities: CapabilitiesProbe
}

async function probeApiV2(client: UpscaleApiV2Client): Promise<Omit<ApiV2Probe, 'client'>> {
  try {
    const [health, models, capabilities] = await Promise.all([client.health(), client.listModels(), client.capabilities()])
    return {
      health: toHealthProbe(health),
      models: toModelsProbe(models),
      capabilities: toCapabilitiesProbe(capabilities),
    }
  } catch (error) {
    const message = error instanceof Error ? error.message : 'The API v2 probe failed.'
    return {
      health: { kind: 'unavailable', message },
      models: { kind: 'failed', message },
      capabilities: { state: 'failed', message },
    }
  }
}

function toCapabilitiesProbe(result: ApiResult<CapabilitiesV2Response>): CapabilitiesProbe {
  return result.ok
    ? { state: 'loaded', value: result.data }
    : { state: 'failed', message: result.error.message }
}

/** The client validates the health body against core app.py `health_v2` and reports a malformed body as `invalid_response`. */
function toHealthProbe(result: ApiResult<HealthV2Response>): HealthProbe {
  if (!result.ok) {
    if (result.status === 404) return { kind: 'route-missing' }
    if (result.error.code === 'invalid_response') return { kind: 'invalid', message: result.error.message }
    const status = result.status === null ? '' : ` (HTTP ${result.status})`
    return { kind: 'unavailable', message: `${result.error.message}${status}` }
  }
  return {
    kind: 'valid',
    coreVersion: result.data.core_version,
    processingWorkersReady: result.data.processing_workers_ready,
    ...(result.data.subtitle_ready === undefined ? {} : { subtitleReady: result.data.subtitle_ready }),
  }
}

function toModelsProbe(result: ApiResult<ModelDescriptorV2[]>): ModelsProbe {
  return result.ok
    ? { kind: 'loaded', models: result.data }
    : { kind: 'failed', message: result.error.message }
}
