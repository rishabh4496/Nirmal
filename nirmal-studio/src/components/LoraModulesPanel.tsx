import { useCallback, useEffect, useRef, useState, type FormEvent } from 'react'
import type { CoreConnection } from '../lib/coreClient'
import {
  fetchLoraModules,
  formatBytes,
  LoraClientError,
  shortDigest,
  verifyVideoAdapterManifest,
  type LoraModulesStatus,
  type NeMoComponentStatus,
  type VerifyVideoAdapterResult,
} from '../lib/loraClient'

export interface LoraModulesPanelProps {
  connection: CoreConnection
}

type BadgeTone = 'muted' | 'ready' | 'info' | 'warn' | 'error'

function Badge({ tone, children }: { tone: BadgeTone; children: string }) {
  return (
    <span className={`lora-badge lora-badge-${tone}`}>
      <span className="lora-badge-dot" aria-hidden="true" />
      {children}
    </span>
  )
}

function componentTone(status: NeMoComponentStatus): BadgeTone {
  if (status.available && status.state === 'available') return 'ready'
  if (status.state === 'not_applicable') return 'muted'
  if (status.state === 'unprobed') return 'warn'
  return 'error'
}

function componentLabel(status: NeMoComponentStatus): string {
  return status.state.replaceAll('_', ' ')
}

function PrereqRow({ label, status }: { label: string; status: NeMoComponentStatus }) {
  const note = status.reason ?? status.detail ?? status.path
  return (
    <div className="lora-prereq-row">
      <dt>{label}</dt>
      <dd>
        <Badge tone={componentTone(status)}>{componentLabel(status)}</Badge>
        {note ? <span className="lora-prereq-note" title={note}>{note}</span> : null}
      </dd>
    </div>
  )
}

function formatError(error: unknown, fallback: string): { message: string; isOffline: boolean } {
  if (error instanceof LoraClientError) {
    return {
      message: error.code ? `${error.message} (${error.code})` : error.message,
      isOffline: error.kind === 'offline',
    }
  }
  return {
    message: error instanceof Error ? error.message : fallback,
    isOffline: false,
  }
}

export function LoraModulesPanel({ connection }: LoraModulesPanelProps) {
  const [modules, setModules] = useState<LoraModulesStatus | null>(null)
  const [loading, setLoading] = useState(false)
  const [statusError, setStatusError] = useState<string | null>(null)
  const [apiOffline, setApiOffline] = useState(!connection.connected)

  const [manifestPath, setManifestPath] = useState('')
  const [allowedRoot, setAllowedRoot] = useState('')
  const [verifying, setVerifying] = useState(false)
  const [verifyError, setVerifyError] = useState<string | null>(null)
  const [verifyResult, setVerifyResult] = useState<VerifyVideoAdapterResult | null>(null)

  const statusAbortRef = useRef<AbortController | null>(null)
  const verifyAbortRef = useRef<AbortController | null>(null)

  const refreshStatus = useCallback(async () => {
    statusAbortRef.current?.abort()
    if (!connection.connected) {
      setModules(null)
      setStatusError(null)
      setApiOffline(true)
      return
    }

    const controller = new AbortController()
    statusAbortRef.current = controller
    setLoading(true)
    setStatusError(null)
    setApiOffline(false)

    try {
      const result = await fetchLoraModules(connection, { signal: controller.signal })
      if (statusAbortRef.current !== controller) return
      setModules(result)
      setApiOffline(false)
    } catch (error) {
      if (statusAbortRef.current !== controller) return
      if (error instanceof LoraClientError && error.kind === 'aborted') return
      const formatted = formatError(error, 'Could not load optional LoRA module status.')
      setModules(null)
      setApiOffline(formatted.isOffline)
      setStatusError(formatted.message)
    } finally {
      if (statusAbortRef.current === controller) {
        statusAbortRef.current = null
        setLoading(false)
      }
    }
  }, [connection])

  useEffect(() => {
    void refreshStatus()
    return () => {
      statusAbortRef.current?.abort()
      statusAbortRef.current = null
      verifyAbortRef.current?.abort()
      verifyAbortRef.current = null
    }
  }, [refreshStatus])

  async function handleVerify(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (verifying) return
    verifyAbortRef.current?.abort()
    setVerifyError(null)
    setVerifyResult(null)

    if (!connection.connected) {
      setApiOffline(true)
      setVerifyError('Core API is offline. Connect to nirmal-core before verifying a manifest.')
      return
    }

    const controller = new AbortController()
    verifyAbortRef.current = controller
    setVerifying(true)
    try {
      const verified = await verifyVideoAdapterManifest(
        connection,
        { manifestPath, allowedRoot },
        { signal: controller.signal },
      )
      if (verifyAbortRef.current !== controller) return
      setVerifyResult(verified)
      setApiOffline(false)
    } catch (error) {
      if (verifyAbortRef.current !== controller) return
      if (error instanceof LoraClientError && error.kind === 'aborted') return
      const formatted = formatError(error, 'Manifest verification failed.')
      if (formatted.isOffline) setApiOffline(true)
      setVerifyError(formatted.message)
    } finally {
      if (verifyAbortRef.current === controller) {
        verifyAbortRef.current = null
        setVerifying(false)
      }
    }
  }

  const verifierDisabled = !connection.connected
    || verifying
    || (modules !== null && !modules.video.verifierAvailable)

  const headerBadge: { tone: BadgeTone; label: string } = !connection.connected || apiOffline
    ? { tone: 'error', label: 'API offline' }
    : loading
      ? { tone: 'muted', label: 'Checking…' }
      : statusError
        ? { tone: 'warn', label: 'Status unavailable' }
        : modules
          ? { tone: 'info', label: 'Read-only status' }
          : { tone: 'muted', label: 'Not loaded' }

  return (
    <section className="lora-panel" aria-labelledby="lora-modules-title">
      <div className="panel-heading lora-panel-head">
        <div>
          <p className="eyebrow">Optional modules · strictly separated</p>
          <h2 id="lora-modules-title">LoRA modules</h2>
        </div>
        <div className="lora-head-actions">
          <Badge tone={headerBadge.tone}>{headerBadge.label}</Badge>
          <button
            className="lora-secondary-button"
            type="button"
            onClick={() => void refreshStatus()}
            disabled={!connection.connected || loading}
          >
            {loading ? 'Refreshing…' : 'Refresh status'}
          </button>
        </div>
      </div>

      {!connection.connected ? (
        <p className="lora-banner lora-banner-error" role="status">
          API offline — {connection.statusMessage} Live LoRA prerequisites and manifest verification cannot run until nirmal-core connects.
        </p>
      ) : statusError ? (
        <p className="lora-banner lora-banner-warn" role="alert">
          {statusError}
        </p>
      ) : null}

      {modules ? (
        <div className="lora-grid">
          <article className="lora-card" aria-labelledby="lora-video-title">
            <div className="lora-card-head">
              <div>
                <p className="eyebrow">Video restoration</p>
                <h3 id="lora-video-title">LTX video adapters</h3>
              </div>
              <Badge tone="info">Inference unavailable</Badge>
            </div>

            <dl className="lora-meta-list">
              <div className="lora-meta-row">
                <dt>Adapter family</dt>
                <dd><code>{modules.video.adapterFamily}</code></dd>
              </div>
              <div className="lora-meta-row">
                <dt>Manifest format</dt>
                <dd><code>{modules.video.manifestFormat}</code></dd>
              </div>
              <div className="lora-meta-row">
                <dt>Manifest verifier</dt>
                <dd>
                  <Badge tone={modules.video.verifierAvailable ? 'ready' : 'error'}>
                    {modules.video.verifierAvailable ? 'Available' : 'Unavailable'}
                  </Badge>
                </dd>
              </div>
              <div className="lora-meta-row">
                <dt>Video inference engine</dt>
                <dd>
                  <Badge tone={modules.video.inferenceAvailable ? 'warn' : 'error'}>
                    {modules.video.inferenceAvailable ? 'Reported available' : 'Unavailable'}
                  </Badge>
                </dd>
              </div>
              <div className="lora-meta-row">
                <dt>Local training</dt>
                <dd>
                  <Badge tone={modules.video.trainingAvailable ? 'warn' : 'muted'}>
                    {modules.video.trainingAvailable ? 'Reported available' : 'Unavailable'}
                  </Badge>
                </dd>
              </div>
            </dl>

            <p className="lora-reason">{modules.video.reason}</p>
          </article>

          <article className="lora-card" aria-labelledby="lora-nemo-title">
            <div className="lora-card-head">
              <div>
                <p className="eyebrow">LLM / VLM only · not for video</p>
                <h3 id="lora-nemo-title">NVIDIA NeMo RL</h3>
              </div>
              <Badge tone={!modules.nemoRl.prerequisites.containerReady ? 'error' : 'warn'}>
                {!modules.nemoRl.prerequisites.containerReady
                  ? 'Blocked'
                  : modules.nemoRl.executionAvailable
                    ? 'Execution path ready · unverified'
                    : 'Container image unavailable'}
              </Badge>
            </div>

            <dl className="lora-meta-list">
              <div className="lora-meta-row">
                <dt>Adapter family</dt>
                <dd><code>{modules.nemoRl.adapterFamily}</code></dd>
              </div>
              <div className="lora-meta-row">
                <dt>Scope</dt>
                <dd>LLM / VLM only (never video restoration)</dd>
              </div>
              <div className="lora-meta-row">
                <dt>Workflows</dt>
                <dd className="lora-chip-row">
                  {modules.nemoRl.workflowSupport.length > 0
                    ? modules.nemoRl.workflowSupport.map((workflow) => (
                      <code className="lora-chip" key={workflow}>{workflow}</code>
                    ))
                    : 'None reported'}
                </dd>
              </div>
              <div className="lora-meta-row">
                <dt>Backends</dt>
                <dd className="lora-chip-row">
                  {modules.nemoRl.backends.kind === 'list'
                    ? (modules.nemoRl.backends.items.length > 0
                      ? modules.nemoRl.backends.items.map((backend) => (
                        <code className="lora-chip" key={backend}>{backend}</code>
                      ))
                      : 'None reported')
                    : (modules.nemoRl.backends.entries.length > 0
                      ? modules.nemoRl.backends.entries.map((entry) => (
                        <code className="lora-chip" key={entry.name} title={entry.configPrefix}>
                          {entry.name}: {entry.configPrefix}
                        </code>
                      ))
                      : 'None reported')}
                </dd>
              </div>
              <div className="lora-meta-row">
                <dt>Container plan</dt>
                <dd>
                  <Badge tone={modules.nemoRl.containerPlanAvailable ? 'info' : 'muted'}>
                    {modules.nemoRl.containerPlanAvailable ? 'Available' : 'Unavailable'}
                  </Badge>
                </dd>
              </div>
              <div className="lora-meta-row">
                <dt>Execution</dt>
                <dd>
                  <Badge tone={modules.nemoRl.executionAvailable ? 'warn' : 'error'}>
                    {modules.nemoRl.executionAvailable ? 'Reported available' : 'Unavailable'}
                  </Badge>
                </dd>
              </div>
              <div className="lora-meta-row">
                <dt>Local training verified</dt>
                <dd><Badge tone="muted">No</Badge></dd>
              </div>
            </dl>

            <p className="lora-reason">{modules.nemoRl.reason}</p>

            <div className="lora-subsection">
              <p className="lora-subhead">
                Live prerequisites ({modules.nemoRl.prerequisites.hostOs} · {modules.nemoRl.prerequisites.hostPlatform})
              </p>
              <dl className="lora-prereq-list">
                <PrereqRow label="Docker CLI" status={modules.nemoRl.prerequisites.dockerCli} />
                <PrereqRow label="Docker daemon" status={modules.nemoRl.prerequisites.dockerDaemon} />
                <PrereqRow label="NVIDIA container runtime" status={modules.nemoRl.prerequisites.nvidiaContainerRuntime} />
                <PrereqRow label="WSL" status={modules.nemoRl.prerequisites.wsl} />
                <PrereqRow label="nvidia-smi" status={modules.nemoRl.prerequisites.nvidiaSmi} />
                <PrereqRow label="NeMo RL image" status={modules.nemoRl.prerequisites.nemoRlImage} />
                <div className="lora-prereq-row">
                  <dt>Detected GPUs</dt>
                  <dd>
                    {modules.nemoRl.prerequisites.gpus.length > 0
                      ? modules.nemoRl.prerequisites.gpus.map((gpu) => (
                        <span className="lora-prereq-note" key={gpu.uuid}>
                          {gpu.name} ({formatBytes(gpu.vramTotalBytes)} total)
                        </span>
                      ))
                      : <span className="lora-prereq-note">None reported</span>}
                  </dd>
                </div>
              </dl>
            </div>

            {modules.nemoRl.prerequisites.blockers.length > 0 ? (
              <div className="lora-blockers" role="note">
                <p className="lora-subhead">Docker / WSL blockers</p>
                <ul>
                  {modules.nemoRl.prerequisites.blockers.map((blocker, index) => (
                    <li key={`${index}-${blocker}`}>{blocker}</li>
                  ))}
                </ul>
              </div>
            ) : null}
          </article>

          <article className="lora-card lora-card-wide" aria-labelledby="lora-qlora-title">
            <div className="lora-card-head">
              <div>
                <p className="eyebrow">Separate workflow</p>
                <h3 id="lora-qlora-title">NeMo Framework QLoRA</h3>
              </div>
              <Badge tone="muted">Unavailable · no QLoRA here</Badge>
            </div>
            <p className="lora-reason">
              Distinct from NeMo RL LoRA. There is no supported QLoRA option in this build.{' '}
              {modules.nemoFrameworkQlora.reason}
            </p>
          </article>
        </div>
      ) : null}

      <div className="lora-verify-section">
        <div className="lora-card-head lora-verify-head">
          <div>
            <p className="eyebrow">Read-only verification · no weights loaded</p>
            <h3>Verify local video adapter manifest</h3>
          </div>
          <Badge tone="info">Validated only · not applied</Badge>
        </div>

        <form className="scan-form lora-verify-form" onSubmit={(event) => void handleVerify(event)}>
          <label className="scan-field">
            <span>Manifest JSON path</span>
            <input
              autoComplete="off"
              value={manifestPath}
              onChange={(event) => setManifestPath(event.currentTarget.value)}
              placeholder="F:\\adapters\\video-stack.json"
              required
            />
          </label>
          <label className="scan-field">
            <span>Allowed root directory</span>
            <input
              autoComplete="off"
              value={allowedRoot}
              onChange={(event) => setAllowedRoot(event.currentTarget.value)}
              placeholder="F:\\adapters"
              required
            />
          </label>
          <div className="scan-form-actions">
            <button
              className="lora-secondary-button"
              type="submit"
              disabled={verifierDisabled}
            >
              {verifying ? 'Verifying…' : 'Verify manifest'}
            </button>
            <span className="lora-verify-hint">
              Checks manifest schema, pinned base model, safetensors headers, and SHA-256 read-only.
            </span>
          </div>
        </form>

        {verifyError ? (
          <p className="lora-banner lora-banner-error" role="alert">
            {verifyError}
          </p>
        ) : null}

        {verifyResult ? (
          <div className="lora-verify-result" aria-live="polite">
            <p className="lora-banner lora-banner-info" role="note">
              Video inference engine remains unavailable. Weights were not loaded and no adapters are active.{' '}
              {verifyResult.reason}
            </p>

            <dl className="lora-meta-list lora-result-meta">
              <div className="lora-meta-row">
                <dt>Base model</dt>
                <dd>
                  <code>{verifyResult.descriptor.baseModel.modelId}</code>
                  {' · '}
                  <code>{verifyResult.descriptor.baseModel.modelFamily}</code>
                </dd>
              </div>
              <div className="lora-meta-row">
                <dt>Pinned revision</dt>
                <dd><code>{verifyResult.descriptor.baseModel.revision}</code></dd>
              </div>
              <div className="lora-meta-row">
                <dt>Runtime state</dt>
                <dd>
                  <Badge tone="info">{verifyResult.descriptor.runtimeState}</Badge>
                </dd>
              </div>
              <div className="lora-meta-row">
                <dt>Local training</dt>
                <dd>
                  <Badge tone="muted">Unavailable</Badge>
                </dd>
              </div>
            </dl>

            <div className="lora-subsection">
              <p className="lora-subhead">
                Verified adapter stack ({verifyResult.descriptor.adapters.length})
              </p>
              {verifyResult.descriptor.adapters.length === 0 ? (
                <p className="lora-reason">Manifest verified with zero adapters.</p>
              ) : (
                <ol className="lora-adapter-list">
                  {verifyResult.descriptor.adapters.map((adapter) => (
                    <li className="lora-adapter-item" key={adapter.adapterId}>
                      <div className="lora-adapter-head">
                        <div>
                          <span className="lora-adapter-order">#{adapter.orderIndex + 1}</span>
                          <strong>{adapter.displayName}</strong>
                          <code className="lora-adapter-id">{adapter.adapterId}</code>
                        </div>
                        <div className="lora-chip-row">
                          <Badge tone={adapter.enabled ? 'info' : 'muted'}>
                            {adapter.enabled ? 'Enabled in manifest' : 'Disabled'}
                          </Badge>
                          <Badge tone="muted">Not loaded</Badge>
                        </div>
                      </div>
                      <div className="lora-adapter-details">
                        <span>Format: <code>{adapter.adapterFormat}</code> ({adapter.weightFormat})</span>
                        <span>Strength: <code>{adapter.weight}</code></span>
                        <span>Size: {formatBytes(adapter.bytes)}</span>
                        <span>Tensors: {adapter.safetensors.tensorCount} ({adapter.safetensors.dtypes.join(', ')})</span>
                        <span>
                          License: <code>{adapter.license.licenseId}</code> ({adapter.license.status})
                        </span>
                        <span title={adapter.sha256}>SHA-256: <code>{shortDigest(adapter.sha256)}</code></span>
                        <span className="lora-adapter-path" title={adapter.path}>
                          Path: <code>{adapter.path}</code>
                        </span>
                      </div>
                    </li>
                  ))}
                </ol>
              )}
            </div>

            {verifyResult.descriptor.orderedLoraPaths.length > 0 ? (
              <div className="lora-subsection">
                <p className="lora-subhead">Ordered enabled paths</p>
                <ol className="lora-path-order">
                  {verifyResult.descriptor.orderedLoraPaths.map((path, index) => (
                    <li key={`${index}-${path}`}><code>{path}</code></li>
                  ))}
                </ol>
              </div>
            ) : null}

            <p className="lora-reason">{verifyResult.descriptor.localTrainingReason}</p>
          </div>
        ) : null}
      </div>
    </section>
  )
}
