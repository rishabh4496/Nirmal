import { MotionConfig, motion } from 'framer-motion'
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
  createDefaultOutputSettings,
  createDefaultSubtitleWorkflowSettings,
  createDefaultUpscaleSettings,
} from './components/upscale/types'
import {
  buildApiV2Readiness,
  buildModeRequestDraft,
  isSubtitleMode,
  restorationSettingsCheck,
  type CapabilitiesProbe,
  type HealthProbe,
  type ModelsProbe,
} from './components/upscale/subtitleWorkflow'
import type {
  BatchSummaryView,
  DraftSourceItem,
  OutputSettings,
  StreamStatusView,
  SubtitleWorkflowSettings,
  UpscaleMode,
  UpscaleSettings,
} from './components/upscale/types'
import type { ApiV2EventsSubscriber } from './components/upscale/v2StreamContract'
import {
  createUpscaleApiV2Client,
  type ApiResult,
  type ApiV2Error,
  type HealthV2Response,
  type CapabilitiesV2Response,
  type ModelDescriptorV2,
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
import { FxSurface3D, StudioVisualFxContext, type StudioVisualFxState } from './components/FxSurface3D'
import { StudioTimelinePreview } from './components/StudioTimelinePreview'
import { ModelHubPanel } from './components/ModelHubPanel'
import { AdvancedSettingsStudio } from './components/AdvancedSettingsStudio'
import {
  loadStudioPreferences,
  readOsPrefersReducedMotion,
  resolveEffectiveMotion,
  type EffectiveMotion,
  type StudioPreferences,
} from './components/StudioPreferencesPanel'

const StudioEmblem = lazy(() => import('./components/StudioEmblem'))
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
  { id: 'overview', label: 'Overview', description: '3D pipeline view and live Stage 1 telemetry' },
  { id: 'scan', label: 'Scan', description: 'Launch Stage 1 detector scan and watch progress' },
  { id: 'workflow', label: 'Workflow', description: 'Mode, quality, templates, subtitles, and preflight plan' },
  { id: 'queue', label: 'Queue', description: 'Draft sources, batch submissions, and live job controls' },
  { id: 'adapters', label: 'Adapters', description: 'Optional LoRA adapter readiness and verification' },
  { id: 'system', label: 'System', description: 'Desktop shell and core runtime connection status' },
] as const

export function resolveNextTabId(current: StudioTabId, key: string): StudioTabId | null {
  const index = STUDIO_TABS.findIndex((tab) => tab.id === current)
  if (index < 0) return null
  if (key === 'ArrowRight') return STUDIO_TABS[(index + 1) % STUDIO_TABS.length]!.id
  if (key === 'ArrowLeft') return STUDIO_TABS[(index - 1 + STUDIO_TABS.length) % STUDIO_TABS.length]!.id
  if (key === 'Home') return STUDIO_TABS[0]!.id
  if (key === 'End') return STUDIO_TABS[STUDIO_TABS.length - 1]!.id
  return null
}

const initialStatus: ShellStatus = {
  appName: 'Nirmal Studio',
  appVersion: '0.1.0',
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
  onOpenOutputFile?: (validatedPath: string) => void | Promise<void>
  /** Optional initial active workspace tab. */
  initialTab?: StudioTabId
}

export default function App({
  apiV2EventsSubscriber = null,
  onOpenOutputFile,
  initialTab = 'overview',
}: AppProps = {}) {
  const [activeTab, setActiveTab] = useState<StudioTabId>(initialTab)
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
  const [subtitleWorkflow, setSubtitleWorkflow] = useState<SubtitleWorkflowSettings>(createDefaultSubtitleWorkflowSettings)
  const [outputSettings, setOutputSettings] = useState<OutputSettings>(createDefaultOutputSettings)
  const [draftSources, setDraftSources] = useState<DraftSourceItem[]>([])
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
  const [liteMode, setLiteMode] = useState<boolean>(() => loadStudioPreferences().liteMode)
  const [effectiveMotion, setEffectiveMotion] = useState<EffectiveMotion>(() =>
    resolveEffectiveMotion(loadStudioPreferences().animation, readOsPrefersReducedMotion()),
  )
  const [simulateProcessingSaver, setSimulateProcessingSaver] = useState(false)

  useEffect(() => {
    if (typeof window === 'undefined') return
    const onPrefsChange = (event: Event) => {
      const detail = (event as CustomEvent<{ preferences?: StudioPreferences; effectiveMotion?: EffectiveMotion }>).detail
      if (detail?.preferences) {
        setLiteMode(Boolean(detail.preferences.liteMode))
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

  const toggleLiteMode = useCallback(() => {
    setLiteMode((prev) => {
      const next = !prev
      if (typeof window !== 'undefined' && typeof window.dispatchEvent === 'function') {
        window.dispatchEvent(new CustomEvent('nirmal:set-lite-mode', { detail: { liteMode: next } }))
      }
      if (typeof document !== 'undefined') {
        document.documentElement.setAttribute('data-nirmal-lite', next ? 'on' : 'off')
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
  const restorationBlocker = restorationSettingsCheck(upscaleMode)
  const apiV2Readiness = buildApiV2Readiness(healthProbe, modelsProbe, upscaleSettings, upscaleMode, subtitleWorkflow, capabilitiesProbe)
  const upscalePreflightChecks = apiV2Readiness.checks

  useEffect(() => {
    let active = true
    void Promise.all([loadShellStatus(), loadCoreConnection()]).then(([loadedStatus, loadedConnection]) => {
      if (!active) return
      setStatus(loadedStatus)
      setConnection(loadedConnection)
      setMessage(loadedConnection.connected ? 'Core connected. Ready to start a scan.' : loadedConnection.statusMessage)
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

  async function addUpscaleFiles() {
    reportPickerResult(await pickUpscaleFiles('Add video files'), 'source', (path) => addDraftSource(path, 'file'))
  }

  async function addUpscaleFolder() {
    reportPickerResult(await pickUpscaleFolder('Add a source folder'), 'folder', (path) => addDraftSource(path, 'directory'))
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

  async function submitUpscale(kind: 'batch' | 'single') {
    if (upscaleSubmittingRef.current) return
    if (restorationBlocker) {
      setUpscaleIntakeMessage(`${restorationBlocker.label}: ${restorationBlocker.detail}`)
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
    const draftPayload = buildModeRequestDraft({
      mode: upscaleMode,
      upscale: upscaleSettings,
      subtitleWorkflow,
      output: outputSettings,
    })
    try {
      if (kind === 'batch') {
        const result = await apiV2Client.createBatch({
          sources: draftSources.map((source) => ({ kind: source.kind, path: source.path })),
          recursive: recursiveSources,
          on_error: 'continue',
          mode: draftPayload.mode,
          restoration_settings: draftPayload.restoration_settings,
          upscale: draftPayload.upscale,
          subtitle: draftPayload.subtitle,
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
        restoration_settings: draftPayload.restoration_settings,
        upscale: draftPayload.upscale,
        subtitle: draftPayload.subtitle,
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
  const gpuSaverActive = processingActive || simulateProcessingSaver
  const suspendWebgl = liteMode || gpuSaverActive || effectiveMotion !== 'full'
  const coreBaseUrl = connection.connected && connection.port !== null ? `http://127.0.0.1:${connection.port}` : null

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
      toggleHoverFx,
      toggleLiteMode,
    }),
    [effectiveMotion, gpuSaverActive, hoverFxEnabled, liteMode, toggleHoverFx, toggleLiteMode],
  )

  return (
    <StudioVisualFxContext.Provider value={visualFxState}>
      <MotionConfig reducedMotion={suspendWebgl ? 'always' : 'user'}>
        <motion.main
          className="studio-frame"
          initial={suspendWebgl ? false : { opacity: 0, y: 16 }}
          animate={{ opacity: 1, y: 0 }}
          transition={suspendWebgl ? { duration: 0 } : { type: 'spring', stiffness: 90, damping: 22, mass: 0.85 }}
        >
          {!suspendWebgl ? (
            <div className="nle-aurora-backdrop" aria-hidden="true">
              <div className="nle-aurora-orb nle-aurora-orb-1" />
              <div className="nle-aurora-orb nle-aurora-orb-2" />
              <div className="nle-aurora-orb nle-aurora-orb-3" />
            </div>
          ) : null}

          <header className="topbar nle-command-bar">
            <div className="nle-brand-cluster">
              <a
                className="brand"
                href="#overview"
                aria-label="Nirmal Studio home"
                onClick={(event) => {
                  event.preventDefault()
                  setActiveTab('overview')
                }}
              >
                <span className="brand-mark" aria-hidden="true">N</span>
                <span className="nle-brand-title">{status.appName}</span>
              </a>
              <span className="nle-brand-badge">2027 Pro NLE · Local GPU</span>
            </div>

            <div className="nle-command-controls">
              <button
                type="button"
                className={`nle-fx-toggle${hoverFxEnabled && !suspendWebgl ? ' nle-fx-toggle-on' : ''}`}
                aria-pressed={hoverFxEnabled}
                onClick={toggleHoverFx}
                disabled={liteMode || gpuSaverActive}
                title="Toggle 3D perspective tilt, cursor spotlight, and neon border hover effects"
              >
                <span>✦ 3D Hover FX: {hoverFxEnabled && !suspendWebgl ? 'ON' : 'OFF'}</span>
              </button>

              <button
                type="button"
                className={`nle-fx-toggle${liteMode ? ' nle-fx-toggle-lite-on' : ''}`}
                aria-pressed={liteMode}
                onClick={toggleLiteMode}
                title="Lite Mode disables all 3D WebGL, blur, and motion for zero GPU overhead"
              >
                <span>⚡ Lite Mode: {liteMode ? 'ON (Basic)' : 'OFF'}</span>
              </button>

              <button
                type="button"
                className={`nle-gpu-saver-pill${gpuSaverActive ? ' nle-gpu-saver-pill-active' : ''}`}
                onClick={() => setSimulateProcessingSaver((prev) => !prev)}
                title="Automatically suspends 3D & FX whenever CUDA processing starts (click to preview GPU Saver state)"
              >
                {gpuSaverActive
                  ? '● GPU Saver Active · 3D Paused for CUDA'
                  : '○ Auto GPU Saver: Armed'}
              </button>

              <div className="topbar-meta">
                <span className="stage-tag">{status.stage}</span>
                <span className="version-label">v{status.appVersion}</span>
              </div>
            </div>
          </header>

          <FxSurface3D accent="cyan" intensity="subtle" as="section" className="hero studio-hero-compact" id="overview" aria-labelledby="hero-title">
            <div className="hero-copy">
              <p className="eyebrow">Local GPU Video Restoration · LTX-2.5 · Spandrel · Whisper</p>
              <h1 id="hero-title">Precision restoration. Frame by frame.</h1>
              <p className="hero-description">
                2027-grade offline Windows 11 workstation for continuous-span LTX-2.5 de-pixelation, photorealistic prior-demosaic rescue, 4× Spandrel upscaling, and local subtitle generation. Visual FX auto-suspend to zero GPU overhead during processing.
              </p>
              <div className="hero-signals" aria-label="Workstation status">
                <span className={connection.connected ? 'hero-signal hero-signal-live' : 'hero-signal'}>
                  <i aria-hidden="true" />{connection.connected ? 'Local core connected' : 'Waiting for local core'}
                </span>
                <span className="hero-signal"><i aria-hidden="true" />Measured scan telemetry</span>
                <span className="hero-signal">
                  <i aria-hidden="true" />{apiV2Readiness.connectionLabel}
                </span>
              </div>
            </div>
            <div className="emblem-panel studio-emblem-compact" aria-label="Decorative wireframe emblem">
              <Suspense fallback={<div className="emblem-fallback" aria-hidden="true" />}>
                <StudioEmblem paused={gpuSaverActive} suspendWebgl={suspendWebgl} />
              </Suspense>
              <span className="emblem-caption">{suspendWebgl ? 'LITE / GPU SAVER' : 'NIRMAL / 3D ENGINE'}</span>
            </div>
          </FxSurface3D>

        <nav className="studio-tabs-nav" aria-label="Studio workspace navigation">
          <div className="studio-tablist" role="tablist" aria-label="Studio workspace sections">
            {STUDIO_TABS.map((tab) => {
              const isSelected = activeTab === tab.id
              const showLiveDot = tab.id === 'scan' && jobStatus === 'running'
              const showQueueBadge = tab.id === 'queue' && queueBadgeCount > 0
              return (
                <button
                  key={tab.id}
                  ref={(element) => {
                    tabRefs.current[tab.id] = element
                  }}
                  type="button"
                  role="tab"
                  id={`studio-tab-${tab.id}`}
                  className={`studio-tab${isSelected ? ' studio-tab-active' : ''}`}
                  aria-selected={isSelected}
                  aria-controls={`studio-panel-${tab.id}`}
                  tabIndex={isSelected ? 0 : -1}
                  title={tab.description}
                  onClick={() => setActiveTab(tab.id)}
                  onKeyDown={(event) => handleTabKeyDown(tab.id, event)}
                >
                  <span>{tab.label}</span>
                  {showLiveDot && <span className="studio-tab-dot" aria-label="Scan running" />}
                  {showQueueBadge && (
                    <span
                      className="studio-tab-badge"
                      aria-label={batches.length > 0 ? `${batches.length} batches` : `${draftSources.length} draft sources`}
                    >
                      {queueBadgeCount}
                    </span>
                  )}
                </button>
              )
            })}
          </div>
        </nav>

        <div
          id="studio-panel-overview"
          role="tabpanel"
          aria-labelledby="studio-tab-overview"
          tabIndex={0}
          className="studio-tabpanel"
          hidden={activeTab !== 'overview'}
        >
          {activeTab === 'overview' && (
            <div className="studio-panel-stack">
              <Suspense fallback={<section className="pipeline-viz-panel panel-loading" role="status">Loading 3D pipeline visualizer…</section>}>
                <PipelineVisualizer3D
                  mode={upscaleMode}
                  telemetry={telemetry}
                  jobStatus={jobStatus}
                  batches={batches}
                  coreConnected={connection.connected}
                  processingWorkersReady={status.processingWorkersReady}
                  capabilities={capabilitiesProbe}
                  suspendWebgl={suspendWebgl}
                />
              </Suspense>

              <StudioTimelinePreview
                sourcePath={inputPath}
                onJumpToScan={() => setActiveTab('scan')}
              />

              <ProcessingTelemetryPanel telemetry={telemetry} />

              <div className="studio-quick-actions" aria-label="Quick workspace jumps">
                <FxSurface3D accent="cyan" intensity="medium" onClick={() => setActiveTab('scan')} role="button" tabIndex={0} className="studio-quick-action">
                  <strong>Stage 1 scan</strong>
                  <span>{connection.connected ? 'Core connected · open launcher' : 'Core unavailable · inspect form'}</span>
                </FxSurface3D>
                <FxSurface3D accent="violet" intensity="medium" onClick={() => setActiveTab('workflow')} role="button" tabIndex={0} className="studio-quick-action">
                  <strong>Workflow &amp; Advanced Studio</strong>
                  <span>{upscaleMode.replaceAll('_', ' ')} · Presets, Rescue &amp; Caps</span>
                </FxSurface3D>
                <FxSurface3D accent="emerald" intensity="medium" onClick={() => setActiveTab('adapters')} role="button" tabIndex={0} className="studio-quick-action">
                  <strong>Model Hub &amp; LoRA Stack</strong>
                  <span>11 AI Models · Kukkiri Import · SHA-256 Verified</span>
                </FxSurface3D>
                <FxSurface3D accent="amber" intensity="medium" onClick={() => setActiveTab('queue')} role="button" tabIndex={0} className="studio-quick-action">
                  <strong>Batch queue</strong>
                  <span>{batches.length} batches · {draftSources.length} draft sources</span>
                </FxSurface3D>
              </div>
            </div>
          )}
        </div>

        <div
          id="studio-panel-scan"
          role="tabpanel"
          aria-labelledby="studio-tab-scan"
          tabIndex={0}
          className="studio-tabpanel"
          hidden={activeTab !== 'scan'}
        >
          {activeTab === 'scan' && (
            <div className="studio-panel-stack">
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
                <form className="scan-form" onSubmit={(event) => void startScan(event)}>
                  <label className="scan-field">
                    <span>Source video path</span>
                    <input
                      autoComplete="off"
                      value={inputPath}
                      onChange={(event) => setInputPath(event.currentTarget.value)}
                      placeholder="F:\\Videos\\source.mkv"
                      required
                    />
                  </label>
                  <label className="scan-field">
                    <span>Output file path (later stage)</span>
                    <input
                      autoComplete="off"
                      value={outputPath}
                      onChange={(event) => setOutputPath(event.currentTarget.value)}
                      placeholder="F:\\Videos\\source-restored.mkv"
                      required
                    />
                    <small>Stage 1 scans and saves its manifest. It does not create this video yet.</small>
                  </label>
                  <label className="scan-field scan-field-wide">
                    <span>Verified detector weights folder</span>
                    <input
                      autoComplete="off"
                      value={weightsRoot}
                      onChange={(event) => setWeightsRoot(event.currentTarget.value)}
                      placeholder="F:\\path\\to\\kukkiri\\models"
                      required
                    />
                  </label>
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
            </div>
          )}
        </div>

        <div
          id="studio-panel-workflow"
          role="tabpanel"
          aria-labelledby="studio-tab-workflow"
          tabIndex={0}
          className="studio-tabpanel"
          hidden={activeTab !== 'workflow'}
        >
          {activeTab === 'workflow' && (
            <div className="studio-panel-stack">
              <section className="nirmal-upscale-panel" aria-labelledby="upscale-unavailable-title">
                <header className="nirmal-upscale-panel-head">
                  <div>
                    <p className="nirmal-upscale-eyebrow">LATER PIPELINE STAGE</p>
                    <h2 id="upscale-unavailable-title">Upscale workflow</h2>
                  </div>
                  <span className="nirmal-upscale-connection">{apiV2Readiness.connectionLabel}</span>
                </header>
                <p className="nirmal-upscale-muted" role="status">
                  {apiV2Readiness.summary} Settings and source intake are local drafts. Media probing is still unavailable.
                </p>
                {restorationBlocker && (
                  <div className="nirmal-upscale-notice nirmal-upscale-notice-warning" role="status">
                    <span><strong>{restorationBlocker.label}:</strong> {restorationBlocker.detail}</span>
                  </div>
                )}
              </section>

              <Suspense fallback={<section className="nirmal-upscale-panel panel-loading" role="status">Loading workflow panels…</section>}>
                <div className="workspace-grid">
                  <div className="workspace-grid-col">
                    <PresetModePanel
                      mode={upscaleMode}
                      settings={upscaleSettings}
                      models={modelsProbe.kind === 'loaded' ? modelsProbe.models : null}
                      onModeChange={setUpscaleMode}
                      onSettingsChange={setUpscaleSettings}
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
                      subtitle={subtitleWorkflow}
                      output={outputSettings}
                      onApply={(template) => {
                        setUpscaleMode(template.mode)
                        setUpscaleSettings(template.upscale)
                        setSubtitleWorkflow(template.subtitle)
                        setOutputSettings(template.output)
                      }}
                    />

                    <ExecutionPlanPanel
                      mode={upscaleMode}
                      upscale={upscaleSettings}
                      subtitle={subtitleWorkflow}
                      output={outputSettings}
                      sourceCount={draftSources.length}
                      recursive={recursiveSources}
                      capabilities={capabilitiesProbe}
                    />

                    <OutputPreflightPanel
                      settings={outputSettings}
                      preflightChecks={upscalePreflightChecks}
                      availableVideoEncoders={capabilitiesProbe.state === 'loaded'
                        ? capabilitiesProbe.value.media_tools.ffmpeg_features.video_encoders
                        : null}
                      onSettingsChange={setOutputSettings}
                      onBrowseOutputRoot={() => void browseOutputDirectory('output_root')}
                      onBrowseTempRoot={() => void browseOutputDirectory('temp_root')}
                    />
                  </div>
                </div>

                {upscaleIntakeMessage && <p className="scan-status-message" role="status">{upscaleIntakeMessage}</p>}
              </Suspense>

              <AdvancedSettingsStudio />
            </div>
          )}
        </div>

        <div
          id="studio-panel-queue"
          role="tabpanel"
          aria-labelledby="studio-tab-queue"
          tabIndex={0}
          className="studio-tabpanel"
          hidden={activeTab !== 'queue'}
        >
          {activeTab === 'queue' && (
            <div className="studio-panel-stack">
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
                />
              </Suspense>
            </div>
          )}
        </div>

        <div
          id="studio-panel-adapters"
          role="tabpanel"
          aria-labelledby="studio-tab-adapters"
          tabIndex={0}
          className="studio-tabpanel"
          hidden={activeTab !== 'adapters'}
        >
          {activeTab === 'adapters' && (
            <div className="studio-panel-stack">
              <ModelHubPanel
                coreBaseUrl={coreBaseUrl}
                sessionToken={connection.sessionToken}
                coreConnected={connection.connected}
              />
              <Suspense fallback={<section className="lora-panel panel-loading" role="status">Loading adapter workspace…</section>}>
                <LoraModulesPanel connection={connection} />
              </Suspense>
            </div>
          )}
        </div>

        <div
          id="studio-panel-system"
          role="tabpanel"
          aria-labelledby="studio-tab-system"
          tabIndex={0}
          className="studio-tabpanel"
          hidden={activeTab !== 'system'}
        >
          {activeTab === 'system' && (
            <div className="studio-panel-stack">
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
                    <dd><StatusValue ready={status.processingWorkersReady}>{status.processingWorkersReady ? 'Ready' : 'Later pipeline stages unavailable'}</StatusValue></dd>
                  </div>
                </dl>

                <p className="status-message">{status.statusMessage}</p>
              </section>
            </div>
          )}
        </div>

        <footer className="stage-note">
          <span className="note-marker" aria-hidden="true">01</span>
          <p>
            This workspace reports live Stage 1 scan events and verified API v2 snapshots only. Visual 3D FX automatically pause whenever CUDA processing starts or Lite Mode is enabled.
          </p>
        </footer>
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
  }
}

function toModelsProbe(result: ApiResult<ModelDescriptorV2[]>): ModelsProbe {
  return result.ok
    ? { kind: 'loaded', models: result.data }
    : { kind: 'failed', message: result.error.message }
}
