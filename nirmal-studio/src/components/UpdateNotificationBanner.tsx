import { useCallback, useEffect, useState } from 'react'
import { VersionHistoryPanel } from './VersionHistoryPanel'
import {
  CURRENT_APP_VERSION,
  applyStagedUpdate,
  downloadAndStageUpdate,
  shouldShowUpdateNotification,
  snoozeUpdate,
  type ApplyUpdateResult,
  type StagedUpdateResult,
  type UpdateCheckResult,
  type UpdateProgressEvent,
  type UpdateState,
} from '../lib/updaterClient'

export type UpdateInstallFlowState = 'idle' | 'staging' | 'applying' | 'applied' | 'error'

export interface UpdateNotificationBannerProps {
  checkResult: UpdateCheckResult | null
  updateState?: Pick<UpdateState, 'snoozed_version' | 'snoozed_until'> | null
  manifestUrl?: string
  progress?: UpdateProgressEvent | null
  onSnoozed?: (state: UpdateState, version: string) => void
  onApplied?: (result: ApplyUpdateResult) => void
  onDismissed?: () => void
  /** When true, opens point-wise release notes and version history immediately. */
  defaultExpanded?: boolean
  /** Optional dependency overrides for tests. */
  downloadAndStage?: (manifestUrl?: string) => Promise<StagedUpdateResult>
  applyStaged?: (stagedId?: string, launchAfter?: boolean) => Promise<ApplyUpdateResult>
  snooze?: (version: string, hours?: number) => Promise<UpdateState>
}

function formatBytes(bytes: number | null): string | null {
  if (bytes === null || !Number.isFinite(bytes) || bytes <= 0) return null
  if (bytes >= 1024 * 1024 * 1024) {
    return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GiB`
  }
  if (bytes >= 1024 * 1024) {
    return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`
  }
  if (bytes >= 1024) {
    return `${Math.round(bytes / 1024)} KiB`
  }
  return `${bytes} B`
}

export function describeProgressPhase(
  flowState: UpdateInstallFlowState,
  progress: UpdateProgressEvent | null | undefined,
): string {
  if (progress?.message && progress.message.trim().length > 0) {
    return progress.message
  }
  switch (progress?.phase?.trim().toLowerCase()) {
    case 'download':
    case 'downloading':
      return 'Downloading update package…'
    case 'verify':
    case 'verifying':
      return 'Verifying SHA-256 signature…'
    case 'extract':
    case 'extracting':
      return 'Extracting update archive…'
    case 'staging':
      return 'Staging verified installer…'
    case 'apply':
    case 'applying':
      return 'Applying staged update…'
    case 'restart':
    case 'restarting':
      return 'Restarting Nirmal Studio…'
    default:
      return flowState === 'applying' ? 'Applying staged update…' : 'Downloading and verifying update…'
  }
}

export function UpdateNotificationBanner({
  checkResult,
  updateState = null,
  manifestUrl,
  progress = null,
  onSnoozed,
  onApplied,
  onDismissed,
  defaultExpanded = false,
  downloadAndStage = downloadAndStageUpdate,
  applyStaged = applyStagedUpdate,
  snooze = snoozeUpdate,
}: UpdateNotificationBannerProps) {
  const [notesExpanded, setNotesExpanded] = useState(defaultExpanded)
  const [flowState, setFlowState] = useState<UpdateInstallFlowState>('idle')
  const [errorMessage, setErrorMessage] = useState<string | null>(null)
  const [applyResult, setApplyResult] = useState<ApplyUpdateResult | null>(null)
  const [snoozing, setSnoozing] = useState(false)
  const [hiddenVersion, setHiddenVersion] = useState<string | null>(null)

  const targetVersion = checkResult?.target_version ?? null
  const currentVersion = checkResult?.current_version ?? CURRENT_APP_VERSION

  useEffect(() => {
    if (targetVersion && hiddenVersion && hiddenVersion !== targetVersion) {
      setHiddenVersion(null)
    }
  }, [hiddenVersion, targetVersion])

  const shouldShowFromCheck = shouldShowUpdateNotification(checkResult, updateState)
  const isBusyOrTerminal = flowState === 'staging'
    || flowState === 'applying'
    || flowState === 'applied'
    || flowState === 'error'
  const isHiddenLocally = Boolean(targetVersion && hiddenVersion === targetVersion)

  const visible = Boolean(targetVersion) && !isHiddenLocally && (shouldShowFromCheck || isBusyOrTerminal)

  const handleUpdateNow = useCallback(async () => {
    if (!targetVersion || flowState === 'staging' || flowState === 'applying') return
    setErrorMessage(null)
    setApplyResult(null)
    setFlowState('staging')

    try {
      const staged = await downloadAndStage(manifestUrl)
      if (!staged.ok) {
        setFlowState('error')
        setErrorMessage(staged.error || staged.message || 'Update download or verification failed.')
        return
      }

      setFlowState('applying')
      const applied = await applyStaged(staged.staged_id ?? undefined, true)
      if (!applied.ok || !applied.applied) {
        setFlowState('error')
        setErrorMessage(applied.error || applied.message || 'Could not apply staged update.')
        return
      }

      setApplyResult(applied)
      setFlowState('applied')
      onApplied?.(applied)
    } catch (error) {
      setFlowState('error')
      setErrorMessage(error instanceof Error ? error.message : 'Update failed unexpectedly.')
    }
  }, [applyStaged, downloadAndStage, flowState, manifestUrl, onApplied, targetVersion])

  const handleLater = useCallback(async () => {
    if (!targetVersion || snoozing || flowState === 'staging' || flowState === 'applying') return
    setSnoozing(true)
    setErrorMessage(null)
    try {
      const nextState = await snooze(targetVersion, 24)
      setHiddenVersion(targetVersion)
      setFlowState('idle')
      setErrorMessage(null)
      onSnoozed?.(nextState, targetVersion)
      onDismissed?.()
    } catch (error) {
      setFlowState('error')
      setErrorMessage(
        error instanceof Error && error.message.trim().length > 0
          ? error.message.trim()
          : 'Could not snooze update notification.',
      )
    } finally {
      setSnoozing(false)
    }
  }, [flowState, onDismissed, onSnoozed, snooze, snoozing, targetVersion])

  if (!visible || !targetVersion) {
    return null
  }

  const isUpdating = flowState === 'staging' || flowState === 'applying'
  const progressPercent = typeof progress?.percent === 'number' && Number.isFinite(progress.percent)
    ? Math.min(100, Math.max(0, Math.round(progress.percent)))
    : null
  const downloadedLabel = formatBytes(progress?.downloaded_bytes ?? null)
  const totalLabel = formatBytes(progress?.total_bytes ?? checkResult?.size_bytes ?? null)
  const sizeBadge = formatBytes(checkResult?.size_bytes ?? null)
  const hasNotes = Boolean(checkResult?.release_notes && checkResult.release_notes.trim().length > 0)

  return (
    <section
      className="nrm-update-banner"
      role="region"
      aria-label="Software update available"
      data-update-state={flowState}
    >
      <div className="nrm-update-banner-main">
        <div className="nrm-update-banner-lead">
          <span className="nrm-update-beacon" aria-hidden="true" />
          <div className="nrm-update-copy">
            <div className="nrm-update-headline-row">
              <strong className="nrm-update-headline">
                Nirmal v{targetVersion} is available (installed: v{currentVersion})
              </strong>
              {sizeBadge && <span className="nrm-update-meta-chip">{sizeBadge}</span>}
              <button
                type="button"
                className="nrm-update-notes-toggle"
                aria-expanded={notesExpanded}
                onClick={() => setNotesExpanded((open) => !open)}
              >
                {notesExpanded ? 'Hide release notes & history' : 'Release notes & version history'}
              </button>
            </div>
            {!isUpdating && flowState !== 'applied' && (
              <p className="nrm-update-subcopy">
                Verified offline-safe desktop update. Install now or snooze for 24 hours without interrupting active work.
              </p>
            )}
          </div>
        </div>

        <div className="nrm-update-actions">
          {flowState === 'applied' ? (
            <button
              type="button"
              className="nrm-update-btn-secondary"
              onClick={() => {
                setHiddenVersion(targetVersion)
                onDismissed?.()
              }}
            >
              {applyResult?.restarting ? 'Restarting…' : 'Dismiss'}
            </button>
          ) : (
            <>
              <button
                type="button"
                className="nrm-update-btn-primary"
                disabled={isUpdating}
                onClick={() => void handleUpdateNow()}
              >
                {flowState === 'staging'
                  ? 'Downloading…'
                  : flowState === 'applying'
                    ? 'Installing & Restarting…'
                    : flowState === 'error'
                      ? 'Retry Update'
                      : 'Download & Update Now'}
              </button>
              <button
                type="button"
                className="nrm-update-btn-secondary"
                disabled={isUpdating || snoozing}
                onClick={() => void handleLater()}
              >
                {snoozing ? 'Snoozing…' : 'Later'}
              </button>
            </>
          )}
        </div>
      </div>

      {isUpdating && (
        <div className="nrm-update-progress" aria-live="polite">
          <div className="nrm-update-progress-meta">
            <span>{describeProgressPhase(flowState, progress)}</span>
            <span className="nrm-update-progress-stats">
              {downloadedLabel && totalLabel ? `${downloadedLabel} / ${totalLabel}` : null}
              {progressPercent !== null ? `${downloadedLabel && totalLabel ? ' · ' : ''}${progressPercent}%` : null}
            </span>
          </div>
          <div
            className="nrm-update-progress-track"
            role="progressbar"
            aria-label="Update installation progress"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={progressPercent ?? undefined}
          >
            <div
              className={`nrm-update-progress-fill${progressPercent === null ? ' nrm-update-progress-fill-indeterminate' : ''}`}
              style={progressPercent !== null ? { transform: `scaleX(${progressPercent / 100})` } : undefined}
            />
          </div>
        </div>
      )}

      {flowState === 'error' && errorMessage && (
        <div className="nrm-update-error" role="alert">
          <strong>Update failed:</strong> {errorMessage}
        </div>
      )}

      {flowState === 'applied' && (
        <div className="nrm-update-applied" role="status">
          <strong>Update v{applyResult?.target_version ?? targetVersion} applied.</strong>{' '}
          {applyResult?.restarting
            ? 'Nirmal Studio is restarting to complete installation.'
            : (applyResult?.message || 'Restart Nirmal Studio to complete installation.')}
        </div>
      )}

      {notesExpanded && (
        <div className="nrm-update-notes">
          <VersionHistoryPanel
            currentVersion={currentVersion}
            targetVersion={targetVersion}
            remoteNotes={hasNotes ? checkResult?.release_notes : null}
            remotePublishedAt={checkResult?.published_at ?? null}
          />
        </div>
      )}
    </section>
  )
}
