import { MotionConfig, motion } from 'framer-motion'
import { lazy, Suspense, useEffect, useRef, useState, type FormEvent } from 'react'
import { LoraModulesPanel } from './components/LoraModulesPanel'
import { ProcessingTelemetryPanel, type ProcessingTelemetry, type ProcessingStatus } from './components/ProcessingTelemetry'
import {
  createScanJob,
  disconnectedCore,
  loadCoreConnection,
  subscribeToScanJob,
  type CoreConnection,
  type ScanSubscription,
} from './lib/coreClient'
import { loadShellStatus, type ShellStatus } from './lib/shell'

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
