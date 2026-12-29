import { MotionConfig, motion } from 'framer-motion'
import { lazy, Suspense, useEffect, useMemo, useRef, useState, type FormEvent } from 'react'
import { isTauri } from '@tauri-apps/api/core'
import { LoraModulesPanel } from './components/LoraModulesPanel'
import { ProcessingTelemetryPanel, type ProcessingTelemetry, type ProcessingStatus } from './components/ProcessingTelemetry'
import {
  BatchQueuePanel,
  createDefaultOutputSettings,
  createDefaultUpscaleSettings,
  OutputPreflightPanel,
  PresetModePanel,
  type BackendAvailability,
  type DraftSourceItem,
  type OutputSettings,
  type PreflightCheck,
  type UpscaleMode,
  type UpscaleSettings,
} from './components/upscale'
import {
  createUpscaleApiV2Client,
  type ApiResult,
  type ApiV2Error,
  type HealthV2Response,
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

const StudioEmblem = lazy(() => import('./components/StudioEmblem'))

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

export default function App() {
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
  const [outputSettings, setOutputSettings] = useState<OutputSettings>(createDefaultOutputSettings)
  const [draftSources, setDraftSources] = useState<DraftSourceItem[]>([])
  const [recursiveSources, setRecursiveSources] = useState(false)
  const [upscaleIntakeMessage, setUpscaleIntakeMessage] = useState('')
  const nextSourceId = useRef(0)
  const upscaleSubmittingRef = useRef(false)
  const [upscaleSubmitError, setUpscaleSubmitError] = useState<ApiV2Error | null>(null)
  const [apiV2Probe, setApiV2Probe] = useState<ApiV2Probe | null>(null)

  const apiV2Client = useMemo<UpscaleApiV2Client | null>(() => (
    connection.connected && connection.port !== null && connection.sessionToken
      ? createUpscaleApiV2Client({
        baseUrl: `http://127.0.0.1:${connection.port}`,
        token: connection.sessionToken,
      })
      : null
  ), [connection.connected, connection.port, connection.sessionToken])

  // A probe result is only trusted for the client that produced it, so a reconnect never shows stale health.
  const currentProbe = apiV2Client !== null && apiV2Probe?.client === apiV2Client ? apiV2Probe : null
  const healthProbe: HealthProbe = apiV2Client === null
    ? { kind: 'unavailable', message: connection.statusMessage }
    : currentProbe?.health ?? { kind: 'pending' }
  const modelsProbe: ModelsProbe = apiV2Client === null
    ? { kind: 'failed', message: 'API v2 is not connected, so the model registry was not requested.' }
    : currentProbe?.models ?? { kind: 'pending' }
  const restorationBlocker = restorationSettingsCheck(upscaleMode)
  const apiV2Readiness = buildApiV2Readiness(healthProbe, modelsProbe, upscaleSettings, upscaleMode)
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
    if (!apiV2Client) return
    let active = true
    void probeApiV2(apiV2Client).then((probe) => {
      if (active) setApiV2Probe({ client: apiV2Client, ...probe })
    })
    return () => {
      active = false
    }
  }, [apiV2Client])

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
        setTelemetry((current) => current
          ? { ...current, status: nextStatus }
          : nextStatus === 'stage-complete' && activeJobId !== null
            ? stageCompleteTelemetry(activeJobId)
            : current)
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
    try {
      if (kind === 'batch') {
        const result = await apiV2Client.createBatch({
          sources: draftSources.map((source) => ({ kind: source.kind, path: source.path })),
          recursive: recursiveSources,
          on_error: 'continue',
          mode: upscaleMode,
          restoration_settings: null,
          upscale: upscaleSettings,
          output: outputSettings,
        })
        if (!result.ok) {
          setUpscaleSubmitError(result.error)
          setUpscaleIntakeMessage(`Batch was not accepted: ${result.error.message}`)
          return
        }
        const { batch_id, state, accepted_count, rejected_count } = result.data
        setUpscaleIntakeMessage(`Batch ${batch_id} ${state}: ${accepted_count} accepted, ${rejected_count} rejected.`)
        return
      }

      if (!singleFile) {
        setUpscaleIntakeMessage('Single-job submission requires exactly one explicit file.')
        return
      }
      const result = await apiV2Client.createJob({
        source: { kind: 'file', path: singleFile.path },
        mode: upscaleMode,
        restoration_settings: null,
        upscale: upscaleSettings,
        output: outputSettings,
      })
      if (!result.ok) {
        setUpscaleSubmitError(result.error)
        setUpscaleIntakeMessage(`Single job was not accepted: ${result.error.message}`)
        return
      }
      setUpscaleIntakeMessage(`Job ${result.data.job_id} ${result.data.state}.`)
    } finally {
      upscaleSubmittingRef.current = false
    }
  }

  return (
    <MotionConfig reducedMotion="user">
      <motion.main
        className="studio-frame"
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ duration: 0.32, ease: 'easeOut' }}
      >
        <header className="topbar">
          <a className="brand" href="#overview" aria-label="Nirmal Studio home">
            <span className="brand-mark" aria-hidden="true">N</span>
            <span>{status.appName}</span>
          </a>
          <div className="topbar-meta">
            <span className="stage-tag">{status.stage}</span>
            <span className="version-label">v{status.appVersion}</span>
          </div>
        </header>

        <section className="hero" id="overview" aria-labelledby="hero-title">
          <div className="hero-copy">
            <p className="eyebrow">Local video restoration · desktop shell</p>
            <h1 id="hero-title">A foundation for careful restoration.</h1>
            <p className="hero-description">
              Start a real detector scan and watch phase progress, measured throughput, and ETA from the local core.
            </p>
          </div>
          <div className="emblem-panel" aria-label="Decorative wireframe emblem">
            <Suspense fallback={<div className="emblem-fallback" aria-hidden="true" />}>
              <StudioEmblem />
            </Suspense>
            <span className="emblem-caption">NIRMAL / STUDIO</span>
          </div>
        </section>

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

        <LoraModulesPanel connection={connection} />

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

        <PresetModePanel
          mode={upscaleMode}
          settings={upscaleSettings}
          models={modelsProbe.kind === 'loaded' ? modelsProbe.models : null}
          onModeChange={setUpscaleMode}
          onSettingsChange={setUpscaleSettings}
        />

        <OutputPreflightPanel
          settings={outputSettings}
          preflightChecks={upscalePreflightChecks}
          onSettingsChange={setOutputSettings}
          onBrowseOutputRoot={() => void browseOutputDirectory('output_root')}
          onBrowseTempRoot={() => void browseOutputDirectory('temp_root')}
        />

        {upscaleIntakeMessage && <p className="scan-status-message" role="status">{upscaleIntakeMessage}</p>}

        <BatchQueuePanel
          draftSources={draftSources}
          recursive={recursiveSources}
          backendAvailability={apiV2Readiness.backendAvailability}
          preflightChecks={upscalePreflightChecks}
          submitError={upscaleSubmitError}
          onAddFiles={() => void addUpscaleFiles()}
          onAddFolder={() => void addUpscaleFolder()}
          onAddManualPath={addDraftSource}
          onRemoveSource={(id) => setDraftSources((current) => current.filter((source) => source.id !== id))}
          onRecursiveChange={setRecursiveSources}
          onSubmitBatch={() => void submitUpscale('batch')}
          onSubmitSingle={() => void submitUpscale('single')}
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
              <dd><StatusValue ready={status.processingWorkersReady}>{status.processingWorkersReady ? 'Ready' : 'Later pipeline stages unavailable'}</StatusValue></dd>
            </div>
          </dl>

          <p className="status-message">{status.statusMessage}</p>
        </section>

        <footer className="stage-note">
          <span className="note-marker" aria-hidden="true">01</span>
          <p>
            This panel reports live Stage 1 scan events only. Generative restoration, verification, and final muxing remain separate pipeline work.
          </p>
        </footer>
      </motion.main>
    </MotionConfig>
  )
}

function stageCompleteTelemetry(jobId: string): ProcessingTelemetry {
  return {
    jobId,
    status: 'stage-complete',
    stage: 'scan',
    phase: 'Stage 1 complete',
    progressScope: 'stage',
    processed: null,
    total: null,
    progressPercent: null,
    unit: 'frames',
    throughput: null,
    elapsedSeconds: null,
    etaSeconds: null,
    cleanFrames: null,
    positiveFrames: null,
    lastProcessedFrame: null,
  }
}

type HealthProbe =
  | { kind: 'pending' }
  | { kind: 'valid'; coreVersion: string; processingWorkersReady: boolean }
  | { kind: 'route-missing' }
  | { kind: 'invalid'; message: string }
  | { kind: 'unavailable'; message: string }

type ModelsProbe =
  | { kind: 'pending' }
  | { kind: 'loaded'; models: ModelDescriptorV2[] }
  | { kind: 'failed'; message: string }

interface ApiV2Probe {
  client: UpscaleApiV2Client
  health: HealthProbe
  models: ModelsProbe
}

interface ApiV2Readiness {
  ready: boolean
  connectionLabel: string
  summary: string
  checks: PreflightCheck[]
  backendAvailability: BackendAvailability
}

async function probeApiV2(client: UpscaleApiV2Client): Promise<Omit<ApiV2Probe, 'client'>> {
  try {
    const [health, models] = await Promise.all([client.health(), client.listModels()])
    return { health: toHealthProbe(health), models: toModelsProbe(models) }
  } catch (error) {
    const message = error instanceof Error ? error.message : 'The API v2 probe failed.'
    return { health: { kind: 'unavailable', message }, models: { kind: 'failed', message } }
  }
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

function buildApiV2Readiness(
  health: HealthProbe,
  models: ModelsProbe,
  settings: UpscaleSettings,
  mode: UpscaleMode,
): ApiV2Readiness {
  const route = routeCheck(health)
  const restoration = restorationSettingsCheck(mode)
  const checks = [route, workersCheck(health), modelCheck(models, settings), ...(restoration ? [restoration] : [])]
  const ready = checks.every((check) => check.status === 'ready')
  const firstIssue = checks.find((check) => check.status === 'blocked') ?? checks.find((check) => check.status === 'pending')
  const connectionLabel = ready
    ? 'API v2 ready'
    : health.kind === 'valid'
      ? 'API v2 blocked'
      : health.kind === 'pending'
        ? 'Checking API v2'
        : 'API v2 unavailable'
  return {
    ready,
    connectionLabel,
    summary: ready
      ? 'API v2 preflight passed: health is valid, processing workers are ready, and the selected model is selectable.'
      : `Submission blocked. ${firstIssue ? `${firstIssue.label}: ${firstIssue.detail}` : 'Preflight has not reported.'}`,
    checks,
    backendAvailability: {
      connected: health.kind === 'valid',
      protocolVersion: health.kind === 'valid' ? 2 : null,
      statusMessage: route.detail,
    },
  }
}

function restorationSettingsCheck(mode: UpscaleMode): PreflightCheck | null {
  if (mode !== 'restore_then_upscale') return null
  return {
    id: 'restoration-settings',
    label: 'Restoration settings',
    status: 'blocked',
    detail: 'Restore + upscale requires a valid API v2 restoration_settings payload, which this UI does not collect yet. Submission is blocked until restoration settings are available; switch to Standalone upscaling (upscale_only) to submit without restoration.',
  }
}

function routeCheck(health: HealthProbe): PreflightCheck {
  const base = { id: 'api-v2-route', label: 'API v2 route' }
  switch (health.kind) {
    case 'pending':
      return { ...base, status: 'pending', detail: 'Checking GET /api/v2/health.' }
    case 'valid':
      return { ...base, status: 'ready', detail: `GET /api/v2/health is valid (protocol 2, core ${health.coreVersion ?? 'version not reported'}).` }
    case 'route-missing':
      return { ...base, status: 'blocked', detail: 'GET /api/v2/health returned 404. The connected core does not expose API v2 routes.' }
    case 'invalid':
      return { ...base, status: 'blocked', detail: `GET /api/v2/health responded with an unexpected body. ${health.message}` }
    case 'unavailable':
      return { ...base, status: 'blocked', detail: `API v2 is unavailable: ${health.message}` }
  }
}

function workersCheck(health: HealthProbe): PreflightCheck {
  const base = { id: 'processing-workers', label: 'Processing workers' }
  if (health.kind === 'pending') {
    return { ...base, status: 'pending', detail: 'Waiting for GET /api/v2/health to report processing_workers_ready.' }
  }
  if (health.kind !== 'valid') {
    return { ...base, status: 'blocked', detail: 'Not verified: API v2 health is unavailable.' }
  }
  if (health.processingWorkersReady) {
    return { ...base, status: 'ready', detail: 'processing_workers_ready is true.' }
  }
  return {
    ...base,
    status: 'blocked',
    detail: 'processing_workers_ready is false. This core build has no connected video processing worker, so batches and jobs cannot be queued.',
  }
}

function modelCheck(models: ModelsProbe, settings: UpscaleSettings): PreflightCheck {
  const base = { id: 'model-selection', label: 'Selected model' }
  if (models.kind === 'pending') {
    return { ...base, status: 'pending', detail: 'Checking GET /api/v2/models.' }
  }
  if (models.kind === 'failed') {
    return { ...base, status: 'blocked', detail: `Model registry unavailable: ${models.message}` }
  }
  // The client rejects model_id "auto" at submission, so a concrete selectable model must be chosen.
  if (settings.model_id === 'auto') {
    return { ...base, status: 'blocked', detail: 'Choose a specific model. "auto" is not accepted for submission.' }
  }
  const model = models.models.find((candidate) => candidate.model_id === settings.model_id)
  if (!model) {
    return { ...base, status: 'blocked', detail: `${settings.model_id} is not in the core model registry.` }
  }
  const name = model.display_name || model.model_id
  if (model.family !== settings.family) {
    return { ...base, status: 'blocked', detail: `${name} is a ${model.family} model, but the selected family is ${settings.family}.` }
  }
  if (!model.selectable) {
    return { ...base, status: 'blocked', detail: `${name} is not selectable (verification: ${model.verification_state}).` }
  }
  return { ...base, status: 'ready', detail: `${name} is selectable.` }
}
