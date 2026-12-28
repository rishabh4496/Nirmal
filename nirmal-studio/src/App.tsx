import { MotionConfig, motion } from 'framer-motion'
import { lazy, Suspense, useEffect, useState } from 'react'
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

  useEffect(() => {
    let active = true
    void loadShellStatus().then((loadedStatus) => {
      if (active) setStatus(loadedStatus)
    })
    return () => {
      active = false
    }
  }, [])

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
            <span className="brand-mark" aria-hidden="true">
              N
            </span>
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
              Nirmal Studio is being built as a local-first workspace for video restoration.
              This Stage 1 shell establishes the desktop frontend and its runtime status contract.
            </p>
          </div>
          <div className="emblem-panel" aria-label="Decorative wireframe emblem">
            <Suspense fallback={<div className="emblem-fallback" aria-hidden="true" />}>
              <StudioEmblem />
            </Suspense>
            <span className="emblem-caption">NIRMAL / STUDIO</span>
          </div>
        </section>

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
              <dt>Core runtime scaffold</dt>
              <dd>
                <StatusValue ready={status.coreRuntimePresent}>
                  {status.coreRuntimePresent ? 'Present in repository' : 'Not detected'}
                </StatusValue>
              </dd>
            </div>
            <div className="status-row">
              <dt>Core process</dt>
              <dd>
                <StatusValue ready={status.coreProcessConnected}>
                  {status.coreProcessConnected ? 'Connected' : 'Not connected'}
                </StatusValue>
              </dd>
            </div>
            <div className="status-row">
              <dt>Video processing workers</dt>
              <dd>
                <StatusValue ready={status.processingWorkersReady}>
                  {status.processingWorkersReady ? 'Ready' : 'Not implemented'}
                </StatusValue>
              </dd>
            </div>
          </dl>

          <p className="status-message">{status.statusMessage}</p>
        </section>

        <footer className="stage-note">
          <span className="note-marker" aria-hidden="true">01</span>
          <p>
            This shell has not connected to <code>nirmal-core</code>. Video processing workers and
            the Stage 5 product interface are not implemented yet.
          </p>
        </footer>
      </motion.main>
    </MotionConfig>
  )
}
