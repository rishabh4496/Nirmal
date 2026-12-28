import { useId, useState } from 'react';
import type {
  ApiV2Error,
  BackendAvailability,
  BatchItemState,
  BatchSummaryView,
  DraftSourceItem,
  SourceEntry,
  UpscaleProgressSnapshot,
} from './types.ts';
import './upscale.css';

export type BatchQueuePanelProps = {
  sources: DraftSourceItem[];
  recursive: boolean;
  onRecursiveChange: (recursive: boolean) => void;
  onAddFiles?: () => void;
  onAddFolder?: () => void;
  onAddManualPath?: (entry: SourceEntry) => void;
  onRemoveSource: (id: string) => void;
  backend: BackendAvailability;
  preflightBlocked?: boolean;
  submitBlockerReason?: string | null;
  submitError?: ApiV2Error | null;
  submitting?: boolean;
  onSubmitBatch?: () => void;
  onSubmitSingle?: () => void;
  batch?: BatchSummaryView | null;
  progressByJobId?: Record<string, UpscaleProgressSnapshot>;
  controlsDisabled?: boolean;
  onPauseBatch?: (batchId: string) => void;
  onResumeBatch?: (batchId: string) => void;
  onCancelBatch?: (batchId: string) => void;
  onPauseJob?: (jobId: string) => void;
  onResumeJob?: (jobId: string) => void;
  onCancelJob?: (jobId: string) => void;
};

type LocalCheckStatus = NonNullable<DraftSourceItem['localCheck']>['status'];

const LOCAL_CHECK_BADGE_CLASS: Record<LocalCheckStatus, string> = {
  unchecked: 'nirmal-upscale-badge-pending',
  exists: 'nirmal-upscale-badge-ready',
  missing: 'nirmal-upscale-badge-blocked',
  reparse_blocked: 'nirmal-upscale-badge-blocked',
  invalid: 'nirmal-upscale-badge-blocked',
};

const LOCAL_CHECK_LABELS: Record<LocalCheckStatus, string> = {
  unchecked: 'local: unchecked',
  exists: 'local: exists',
  missing: 'local: missing',
  reparse_blocked: 'local: reparse blocked',
  invalid: 'local: invalid',
};

const ITEM_STATE_BADGE_CLASS: Record<BatchItemState, string> = {
  queued: 'nirmal-upscale-badge-pending',
  rejected: 'nirmal-upscale-badge-blocked',
  probing: 'nirmal-upscale-badge-pending',
  scanning: 'nirmal-upscale-badge-ready',
  restoring: 'nirmal-upscale-badge-ready',
  verifying: 'nirmal-upscale-badge-ready',
  upscaling: 'nirmal-upscale-badge-ready',
  output_verifying: 'nirmal-upscale-badge-ready',
  assembling: 'nirmal-upscale-badge-ready',
  paused: 'nirmal-upscale-badge-warning',
  cancelling: 'nirmal-upscale-badge-warning',
  completed: 'nirmal-upscale-badge-ready',
  failed: 'nirmal-upscale-badge-blocked',
  cancelled: 'nirmal-upscale-badge-skipped',
};

const TERMINAL_STATES: ReadonlySet<BatchItemState> = new Set([
  'rejected',
  'completed',
  'failed',
  'cancelled',
]);

const KNOWN_ERROR_HINTS: Record<string, string> = {
  unsupported_color_profile:
    'Input is outside the supported sdr_bt709_only color policy and was blocked by preflight.',
  model_unverified:
    'Selected model artifact or license is unverified and cannot run a verified job.',
  output_collision:
    'An output file already exists under overwrite=reject. Switch to replace or change output_root.',
  engine_not_available:
    'Requested engine or runtime dependency is not installed/available on the backend host.',
  batch_item_rejected:
    'One or more items failed validation. Valid siblings remain independent under on_error=continue.',
};

function isLikelyAbsolutePath(path: string): boolean {
  const trimmed = path.trim();
  if (trimmed === '') return false;
  // Windows drive letter (e.g. F:\media\clip.mkv or F:/media/clip.mkv), UNC, or POSIX root
  return /^[A-Za-z]:[\\/]/.test(trimmed) || trimmed.startsWith('\\\\') || trimmed.startsWith('/');
}

function hasAnyProgressField(snapshot: UpscaleProgressSnapshot): boolean {
  return (
    snapshot.model_id != null ||
    snapshot.current_frame != null ||
    snapshot.completed_windows != null ||
    snapshot.total_windows != null ||
    snapshot.effective_resolution != null ||
    snapshot.effective_device != null
  );
}

export function BatchQueuePanel({
  sources,
  recursive,
  onRecursiveChange,
  onAddFiles,
  onAddFolder,
  onAddManualPath,
  onRemoveSource,
  backend,
  preflightBlocked = false,
  submitBlockerReason = null,
  submitError = null,
  submitting = false,
  onSubmitBatch,
  onSubmitSingle,
  batch = null,
  progressByJobId,
  controlsDisabled = false,
  onPauseBatch,
  onResumeBatch,
  onCancelBatch,
  onPauseJob,
  onResumeJob,
  onCancelJob,
}: BatchQueuePanelProps) {
  const baseId = useId();
  const [manualKind, setManualKind] = useState<SourceEntry['kind']>('file');
  const [manualPath, setManualPath] = useState('');
  const [manualError, setManualError] = useState<string | null>(null);

  const backendReady = backend.connected && backend.protocolVersion === 2;

  const computedBlocker = !backend.connected
    ? `Core backend unavailable: ${backend.statusMessage}`
    : backend.protocolVersion !== 2
      ? `API v2 required (protocol_version: 2; connected: ${
          backend.protocolVersion === null ? 'unknown' : String(backend.protocolVersion)
        }).`
      : preflightBlocked
        ? 'Blocked by preflight checks. Resolve blocked items above before submitting.'
        : submitBlockerReason
          ? submitBlockerReason
          : sources.length === 0
            ? 'Add at least one source file or folder before submitting.'
            : null;

  const singleFileEligible =
    sources.length === 1 && sources[0]?.kind === 'file';

  const canSubmitBatch = Boolean(onSubmitBatch) && !submitting && computedBlocker === null;
  const canSubmitSingle =
    Boolean(onSubmitSingle) && !submitting && computedBlocker === null && singleFileEligible;

  const handleManualSubmit = () => {
    const trimmed = manualPath.trim();
    if (!isLikelyAbsolutePath(trimmed)) {
      setManualError('Enter an absolute local file or directory path (e.g. F:\\media\\clip.mkv).');
      return;
    }
    setManualError(null);
    onAddManualPath?.({ kind: manualKind, path: trimmed });
    setManualPath('');
  };

  return (
    <section className="nirmal-upscale-card" aria-labelledby={`${baseId}-heading`}>
      <header className="nirmal-upscale-card-header">
        <div>
          <p className="nirmal-upscale-eyebrow">API v2 Intake &amp; Batch Queue</p>
          <h2 id={`${baseId}-heading`} className="nirmal-upscale-title">
            Sources, Submission &amp; Durable Batch Status
          </h2>
          <p className="nirmal-upscale-subtitle">
            Each accepted file becomes an independent durable job. No fake probes or simulated
            progress bars are rendered.
          </p>
        </div>
        <span
          className={`nirmal-upscale-badge ${
            backendReady ? 'nirmal-upscale-badge-ready' : 'nirmal-upscale-badge-blocked'
          }`}
        >
          <span className="nirmal-upscale-dot" aria-hidden="true" />
          {backendReady ? 'api v2 connected' : 'api v2 offline'}
        </span>
      </header>

      <div className="nirmal-upscale-card-body">
        {/* Source intake toolbar */}
        <div className="nirmal-upscale-section">
          <div className="nirmal-upscale-label-row">
            <span className="nirmal-upscale-label">Source Intake</span>
            <span className="nirmal-upscale-help">
              Draft items: <strong className="nirmal-upscale-stat-value">{sources.length}</strong>
            </span>
          </div>

          <div className="nirmal-upscale-toolbar">
            <button
              type="button"
              className="nirmal-upscale-btn"
              disabled={!onAddFiles}
              title={!onAddFiles ? 'File picker callback not connected' : undefined}
              onClick={onAddFiles}
            >
              Add Files
            </button>
            <button
              type="button"
              className="nirmal-upscale-btn"
              disabled={!onAddFolder}
              title={!onAddFolder ? 'Folder picker callback not connected' : undefined}
              onClick={onAddFolder}
            >
              Add Folder
            </button>
          </div>

          {onAddManualPath && (
            <div>
              <div className="nirmal-upscale-manual-row">
                <label htmlFor={`${baseId}-manual-kind`} className="nirmal-upscale-sr-only">
                  Path kind
                </label>
                <select
                  id={`${baseId}-manual-kind`}
                  className="nirmal-upscale-select"
                  value={manualKind}
                  onChange={(e) => setManualKind(e.target.value as SourceEntry['kind'])}
                >
                  <option value="file">file</option>
                  <option value="directory">directory</option>
                </select>
                <label htmlFor={`${baseId}-manual-path`} className="nirmal-upscale-sr-only">
                  Absolute source path
                </label>
                <input
                  id={`${baseId}-manual-path`}
                  type="text"
                  className="nirmal-upscale-input nirmal-upscale-mono"
                  placeholder={
                    manualKind === 'file'
                      ? 'Absolute file path (e.g. F:\\media\\clip.mkv)'
                      : 'Absolute folder path (e.g. F:\\media\\to-upscale)'
                  }
                  value={manualPath}
                  aria-invalid={manualError !== null}
                  onChange={(e) => {
                    setManualPath(e.target.value);
                    if (manualError) setManualError(null);
                  }}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') {
                      e.preventDefault();
                      handleManualSubmit();
                    }
                  }}
                />
                <button
                  type="button"
                  className="nirmal-upscale-btn"
                  onClick={handleManualSubmit}
                >
                  Add Path
                </button>
              </div>
              {manualError && (
                <p className="nirmal-upscale-field-error" role="alert">
                  {manualError}
                </p>
              )}
            </div>
          )}

          <label className="nirmal-upscale-checkbox-row" htmlFor={`${baseId}-recursive`}>
            <input
              id={`${baseId}-recursive`}
              type="checkbox"
              checked={recursive}
              onChange={(e) => onRecursiveChange(e.target.checked)}
            />
            <span>
              <strong>Recursive folder expansion (opt-in)</strong> — expansion runs once at batch
              acceptance and persists a frozen ordered file manifest. It does{' '}
              <strong>not</strong> follow Windows reparse points or junctions, and files added
              later do not join an existing batch.
            </span>
          </label>
        </div>

        {/* Draft sources list */}
        <div className="nirmal-upscale-section">
          <div className="nirmal-upscale-label-row">
            <span className="nirmal-upscale-label">Draft Sources (Pre-Submission)</span>
            <span className="nirmal-upscale-help">
              Local path checks are non-authoritative
            </span>
          </div>

          {sources.length === 0 ? (
            <div className="nirmal-upscale-empty">
              No draft sources queued. Add local video files or folders above to prepare a batch.
            </div>
          ) : (
            <ul className="nirmal-upscale-source-list">
              {sources.map((item) => {
                const checkStatus: LocalCheckStatus = item.localCheck?.status ?? 'unchecked';
                return (
                  <li key={item.id} className="nirmal-upscale-source-row">
                    <div className="nirmal-upscale-source-main">
                      <div className="nirmal-upscale-source-path-row">
                        <span className="nirmal-upscale-badge">
                          {item.kind === 'directory' ? 'dir' : 'file'}
                        </span>
                        <span className="nirmal-upscale-path">{item.path}</span>
                      </div>
                      <div className="nirmal-upscale-source-meta">
                        <span
                          className={`nirmal-upscale-badge ${LOCAL_CHECK_BADGE_CLASS[checkStatus]}`}
                        >
                          {LOCAL_CHECK_LABELS[checkStatus]}
                        </span>
                        {item.localCheck?.message && <span>{item.localCheck.message}</span>}
                        <span>Media probe: pending backend</span>
                      </div>
                    </div>
                    <button
                      type="button"
                      className="nirmal-upscale-btn nirmal-upscale-btn-sm"
                      aria-label={`Remove source ${item.path}`}
                      onClick={() => onRemoveSource(item.id)}
                    >
                      Remove
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </div>

        {/* Submit controls & errors */}
        <div className="nirmal-upscale-section">
          <div className="nirmal-upscale-submit-row">
            <div className="nirmal-upscale-submit-buttons">
              <button
                type="button"
                className="nirmal-upscale-btn nirmal-upscale-btn-primary"
                disabled={!canSubmitBatch}
                onClick={onSubmitBatch}
              >
                {submitting ? 'Submitting…' : 'Submit Batch'}
                <span className="nirmal-upscale-mono nirmal-upscale-help">
                  POST /api/v2/batches
                </span>
              </button>
              <button
                type="button"
                className="nirmal-upscale-btn"
                disabled={!canSubmitSingle}
                title={
                  !singleFileEligible
                    ? 'Select exactly 1 explicit file to submit a single job'
                    : undefined
                }
                onClick={onSubmitSingle}
              >
                Submit Single
                <span className="nirmal-upscale-mono nirmal-upscale-help">
                  POST /api/v2/jobs
                </span>
              </button>
            </div>
            {!singleFileEligible && sources.length > 0 && (
              <span className="nirmal-upscale-help">
                Single-job shortcut requires exactly 1 explicit <code className="nirmal-upscale-mono">file</code>.
              </span>
            )}
          </div>

          <div aria-live="polite">
            {computedBlocker && (
              <div className="nirmal-upscale-callout nirmal-upscale-callout-warning">
                <span className="nirmal-upscale-callout-title">Submission unavailable</span>
                <span>{computedBlocker}</span>
              </div>
            )}

            {submitError && (
              <div
                className="nirmal-upscale-callout nirmal-upscale-callout-error"
                role="alert"
                style={{ marginTop: computedBlocker ? 8 : 0 }}
              >
                <div className="nirmal-upscale-callout-row">
                  <span className="nirmal-upscale-callout-title">
                    Error: <code className="nirmal-upscale-mono">{submitError.code}</code>
                  </span>
                  {submitError.retryable !== undefined && (
                    <span className="nirmal-upscale-badge">
                      {submitError.retryable ? 'retryable' : 'non-retryable'}
                    </span>
                  )}
                </div>
                <span>{submitError.message}</span>
                {KNOWN_ERROR_HINTS[submitError.code] && (
                  <span className="nirmal-upscale-help">
                    {KNOWN_ERROR_HINTS[submitError.code]}
                  </span>
                )}
                {submitError.details && Object.keys(submitError.details).length > 0 && (
                  <span className="nirmal-upscale-mono nirmal-upscale-help">
                    Details: {JSON.stringify(submitError.details)}
                  </span>
                )}
              </div>
            )}
          </div>
        </div>

        {/* Submitted batch status */}
        <div className="nirmal-upscale-section">
          <div className="nirmal-upscale-label-row">
            <span className="nirmal-upscale-label">Submitted Batch Status</span>
          </div>

          {!batch ? (
            <div className="nirmal-upscale-empty" aria-live="polite">
              No batch submitted yet. After acceptance by API v2, the frozen manifest and per-file
              job states will appear here.
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }} aria-live="polite">
              <div className="nirmal-upscale-summary-bar">
                <div className="nirmal-upscale-summary-stats">
                  <span>
                    Batch:{' '}
                    <code className="nirmal-upscale-stat-value">{batch.batch_id}</code>
                  </span>
                  <span className="nirmal-upscale-badge nirmal-upscale-badge-pending">
                    {batch.state}
                  </span>
                  <span>
                    Accepted:{' '}
                    <strong className="nirmal-upscale-stat-value">{batch.accepted_count}</strong>
                  </span>
                  <span>
                    Rejected:{' '}
                    <strong className="nirmal-upscale-stat-value">{batch.rejected_count}</strong>
                  </span>
                  {batch.settings_revision != null && (
                    <span>
                      Settings rev:{' '}
                      <strong className="nirmal-upscale-stat-value">
                        {batch.settings_revision}
                      </strong>
                    </span>
                  )}
                </div>

                <div className="nirmal-upscale-actions-inline">
                  <button
                    type="button"
                    className="nirmal-upscale-btn nirmal-upscale-btn-sm"
                    disabled={controlsDisabled || !onPauseBatch}
                    onClick={() => onPauseBatch?.(batch.batch_id)}
                  >
                    Pause Batch
                  </button>
                  <button
                    type="button"
                    className="nirmal-upscale-btn nirmal-upscale-btn-sm"
                    disabled={controlsDisabled || !onResumeBatch}
                    onClick={() => onResumeBatch?.(batch.batch_id)}
                  >
                    Resume Batch
                  </button>
                  <button
                    type="button"
                    className="nirmal-upscale-btn nirmal-upscale-btn-danger nirmal-upscale-btn-sm"
                    disabled={controlsDisabled || !onCancelBatch}
                    onClick={() => onCancelBatch?.(batch.batch_id)}
                  >
                    Cancel Batch
                  </button>
                </div>
              </div>

              <div className="nirmal-upscale-table-wrap">
                <table className="nirmal-upscale-table">
                  <thead>
                    <tr>
                      <th scope="col">Input / Output</th>
                      <th scope="col">State &amp; Stage</th>
                      <th scope="col">Job ID</th>
                      <th scope="col">Progress (Backend)</th>
                      <th scope="col">Controls</th>
                    </tr>
                  </thead>
                  <tbody>
                    {batch.items.map((item) => {
                      const rowKey = item.job_id ?? item.input;
                      const snapshot = item.job_id ? progressByJobId?.[item.job_id] : undefined;
                      const hasProgress = snapshot !== undefined && hasAnyProgressField(snapshot);
                      const isTerminal = TERMINAL_STATES.has(item.state);
                      const jobId = item.job_id;

                      return (
                        <tr key={rowKey}>
                          <td>
                            <div className="nirmal-upscale-path">{item.input}</div>
                            {item.output_path && (
                              <div className="nirmal-upscale-cell-sub nirmal-upscale-mono">
                                Output: {item.output_path}
                              </div>
                            )}
                            {item.note && (
                              <div className="nirmal-upscale-cell-sub">{item.note}</div>
                            )}
                            {item.error && (
                              <div className="nirmal-upscale-cell-error" role="alert">
                                <code className="nirmal-upscale-mono">{item.error.code}</code>:{' '}
                                {item.error.message}
                              </div>
                            )}
                          </td>
                          <td>
                            <span
                              className={`nirmal-upscale-badge ${
                                ITEM_STATE_BADGE_CLASS[item.state]
                              }`}
                            >
                              {item.state}
                            </span>
                            {item.stage && (
                              <div className="nirmal-upscale-cell-sub nirmal-upscale-mono">
                                stage: {item.stage}
                              </div>
                            )}
                          </td>
                          <td>
                            {jobId ? (
                              <code className="nirmal-upscale-mono">{jobId}</code>
                            ) : (
                              <span className="nirmal-upscale-help">—</span>
                            )}
                          </td>
                          <td>
                            {hasProgress && snapshot ? (
                              <div className="nirmal-upscale-progress-grid">
                                {snapshot.model_id != null && (
                                  <span>model: {snapshot.model_id}</span>
                                )}
                                {snapshot.current_frame != null && (
                                  <span>frame: {snapshot.current_frame}</span>
                                )}
                                {(snapshot.completed_windows != null ||
                                  snapshot.total_windows != null) && (
                                  <span>
                                    windows: {snapshot.completed_windows ?? '—'} /{' '}
                                    {snapshot.total_windows ?? '—'}
                                  </span>
                                )}
                                {snapshot.effective_resolution != null && (
                                  <span>res: {snapshot.effective_resolution}</span>
                                )}
                                {snapshot.effective_device != null && (
                                  <span>dev: {snapshot.effective_device}</span>
                                )}
                              </div>
                            ) : (
                              <span className="nirmal-upscale-help">
                                No backend progress reported yet
                              </span>
                            )}
                          </td>
                          <td>
                            {jobId ? (
                              <div className="nirmal-upscale-actions-inline">
                                <button
                                  type="button"
                                  className="nirmal-upscale-btn nirmal-upscale-btn-sm"
                                  disabled={
                                    controlsDisabled ||
                                    !onPauseJob ||
                                    isTerminal ||
                                    item.state === 'paused' ||
                                    item.state === 'cancelling'
                                  }
                                  onClick={() => onPauseJob?.(jobId)}
                                >
                                  Pause
                                </button>
                                <button
                                  type="button"
                                  className="nirmal-upscale-btn nirmal-upscale-btn-sm"
                                  disabled={
                                    controlsDisabled ||
                                    !onResumeJob ||
                                    isTerminal ||
                                    item.state !== 'paused'
                                  }
                                  onClick={() => onResumeJob?.(jobId)}
                                >
                                  Resume
                                </button>
                                <button
                                  type="button"
                                  className="nirmal-upscale-btn nirmal-upscale-btn-danger nirmal-upscale-btn-sm"
                                  disabled={
                                    controlsDisabled ||
                                    !onCancelJob ||
                                    isTerminal ||
                                    item.state === 'cancelling'
                                  }
                                  onClick={() => onCancelJob?.(jobId)}
                                >
                                  Cancel
                                </button>
                              </div>
                            ) : (
                              <span className="nirmal-upscale-help">—</span>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
