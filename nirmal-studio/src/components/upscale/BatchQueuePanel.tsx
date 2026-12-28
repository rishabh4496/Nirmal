import { Fragment, useId, useState } from 'react';
import type {
  ApiV2Error,
  BackendAvailability,
  BatchItemState,
  BatchSummaryView,
  DraftBatchView,
  DraftSourceItem,
  PartManifestView,
  PartState,
  SourceEntry,
  UpscaleMode,
  UpscaleProgressSnapshot,
} from './types.ts';
import { MODE_DISPLAY_LABELS } from './types.ts';
import './upscale.css';

export type BatchQueuePanelProps = {
  sources: DraftSourceItem[];
  recursive: boolean;
  onRecursiveChange: (recursive: boolean) => void;
  activeMode?: UpscaleMode;
  onAddFiles?: () => void;
  onAddFolder?: () => void;
  onAddManualPath?: (entry: SourceEntry) => void;
  onRemoveSource: (id: string) => void;
  draftBatches?: DraftBatchView[];
  onStageDraftBatch?: () => void;
  onRemoveDraftBatch?: (draftId: string) => void;
  onSubmitDraftBatch?: (draftId: string) => void;
  backend: BackendAvailability;
  preflightBlocked?: boolean;
  submitBlockerReason?: string | null;
  submitError?: ApiV2Error | null;
  batchErrors?: Record<string, ApiV2Error>;
  submitting?: boolean;
  onSubmitBatch?: () => void;
  onSubmitSingle?: () => void;
  /** Multiple independent submitted batches, each with its own immutable mode/settings. */
  batches?: BatchSummaryView[];
  /** Backward-compatible single-batch prop (used when `batches` is omitted). */
  batch?: BatchSummaryView | null;
  progressByJobId?: Record<string, UpscaleProgressSnapshot>;
  controlsDisabled?: boolean;
  onPauseBatch?: (batchId: string) => void;
  onResumeBatch?: (batchId: string) => void;
  onStopBatch?: (batchId: string) => void;
  /** Compatibility alias for non-destructive graceful Stop. */
  onCancelBatch?: (batchId: string) => void;
  onPauseJob?: (jobId: string) => void;
  onResumeJob?: (jobId: string) => void;
  onStopJob?: (jobId: string) => void;
  /** Compatibility alias for non-destructive graceful Stop. */
  onCancelJob?: (jobId: string) => void;
  onOpenOutputPath?: (path: string) => void;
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
  stopping: 'nirmal-upscale-badge-warning',
  stopped: 'nirmal-upscale-badge-warning',
  cancelling: 'nirmal-upscale-badge-warning',
  completed: 'nirmal-upscale-badge-ready',
  failed: 'nirmal-upscale-badge-blocked',
  cancelled: 'nirmal-upscale-badge-skipped',
};

const PART_STATE_BADGE_CLASS: Record<PartState, string> = {
  queued: 'nirmal-upscale-badge-pending',
  processing: 'nirmal-upscale-badge-ready',
  finalizing: 'nirmal-upscale-badge-warning',
  ready: 'nirmal-upscale-badge-ready',
  partial_ready: 'nirmal-upscale-badge-warning',
  failed: 'nirmal-upscale-badge-blocked',
};

const TERMINAL_STATES: ReadonlySet<BatchItemState> = new Set([
  'rejected',
  'stopped',
  'completed',
  'failed',
  'cancelled',
]);

function isOpenablePart(part: PartManifestView): boolean {
  return (
    (part.state === 'ready' || part.state === 'partial_ready') &&
    typeof part.output_path === 'string' &&
    part.output_path.trim().length > 0
  );
}

function formatVerificationLabel(
  verification: PartManifestView['verification'],
): string | null {
  if (!verification) return null;
  if (typeof verification === 'string') return verification;
  if (verification.summary) return verification.summary;
  if (verification.verdict) return `verify: ${verification.verdict}`;
  return null;
}

function formatPartError(error: PartManifestView['error']): string | null {
  if (!error) return null;
  if (typeof error === 'string') return error;
  return `${error.code}: ${error.message}`;
}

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
  activeMode = 'upscale_only',
  onAddFiles,
  onAddFolder,
  onAddManualPath,
  onRemoveSource,
  draftBatches = [],
  onStageDraftBatch,
  onRemoveDraftBatch,
  onSubmitDraftBatch,
  backend,
  preflightBlocked = false,
  submitBlockerReason = null,
  submitError = null,
  batchErrors = {},
  submitting = false,
  onSubmitBatch,
  onSubmitSingle,
  batches,
  batch = null,
  progressByJobId,
  controlsDisabled = false,
  onPauseBatch,
  onResumeBatch,
  onStopBatch,
  onCancelBatch,
  onPauseJob,
  onResumeJob,
  onStopJob,
  onCancelJob,
  onOpenOutputPath,
}: BatchQueuePanelProps) {
  const stopBatchHandler = onStopBatch ?? onCancelBatch;
  const stopJobHandler = onStopJob ?? onCancelJob;
  const submittedBatches: BatchSummaryView[] = batches ?? (batch ? [batch] : []);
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
              {onStageDraftBatch && (
                <button
                  type="button"
                  className="nirmal-upscale-btn"
                  disabled={submitting || sources.length === 0}
                  onClick={onStageDraftBatch}
                >
                  Stage Draft Batch
                  <span className="nirmal-upscale-mono nirmal-upscale-help">
                    {MODE_DISPLAY_LABELS[activeMode]}
                  </span>
                </button>
              )}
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

        {/* Staged multi-batch drafts (isolated immutable snapshots) */}
        {draftBatches.length > 0 && (
          <div className="nirmal-upscale-section" aria-live="polite">
            <div className="nirmal-upscale-label-row">
              <span className="nirmal-upscale-label">
                Staged Draft Batches ({draftBatches.length})
              </span>
              <span className="nirmal-upscale-help">
                Each staged batch keeps its own frozen mode &amp; settings snapshot.
              </span>
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              {draftBatches.map((draft) => {
                const draftErr = batchErrors[draft.id];
                const snap = draft.settings_snapshot;
                const draftSubmitDisabled =
                  !backendReady || submitting || !onSubmitDraftBatch || Boolean(draft.blocker_reason);

                return (
                  <div key={draft.id} className="nirmal-upscale-batch-card">
                    <div className="nirmal-upscale-summary-bar">
                      <div className="nirmal-upscale-summary-stats">
                        <strong className="nirmal-upscale-stat-value">{draft.label}</strong>
                        <span
                          className={`nirmal-upscale-badge nirmal-upscale-mode-badge-${draft.mode}`}
                        >
                          {MODE_DISPLAY_LABELS[draft.mode]}
                        </span>
                        <span className="nirmal-upscale-badge nirmal-upscale-badge-pending">
                          draft · frozen snapshot
                        </span>
                        <span>
                          Sources:{' '}
                          <strong className="nirmal-upscale-stat-value">
                            {draft.sources.length}
                          </strong>
                        </span>
                        <span>
                          recursive:{' '}
                          <code className="nirmal-upscale-mono">{String(draft.recursive)}</code>
                        </span>
                      </div>
                      <div className="nirmal-upscale-actions-inline">
                        <button
                          type="button"
                          className="nirmal-upscale-btn nirmal-upscale-btn-primary nirmal-upscale-btn-sm"
                          disabled={draftSubmitDisabled}
                          title={draft.blocker_reason ?? undefined}
                          onClick={() => onSubmitDraftBatch?.(draft.id)}
                        >
                          Submit Batch
                        </button>
                        <button
                          type="button"
                          className="nirmal-upscale-btn nirmal-upscale-btn-sm"
                          disabled={submitting || !onRemoveDraftBatch}
                          onClick={() => onRemoveDraftBatch?.(draft.id)}
                        >
                          Remove
                        </button>
                      </div>
                    </div>

                    <div className="nirmal-upscale-batch-snapshot">
                      <span>mode={snap.mode}</span>
                      {snap.mode === 'restore_only' ? (
                        <span>upscale=null</span>
                      ) : (
                        <>
                          {snap.upscale_family && <span>family={snap.upscale_family}</span>}
                          {snap.upscale_model_id && <span>model={snap.upscale_model_id}</span>}
                          {snap.upscale_scale && <span>scale={snap.upscale_scale}</span>}
                        </>
                      )}
                      {snap.segmentation_summary && <span>{snap.segmentation_summary}</span>}
                      <span>out={snap.output_root || '(unset)'}</span>
                      <span>
                        {snap.container}/{snap.codec} · overwrite={snap.overwrite}
                      </span>
                    </div>

                    <ul className="nirmal-upscale-parts-list">
                      {draft.sources.map((src) => (
                        <li key={src.id} className="nirmal-upscale-part-item">
                          <span className="nirmal-upscale-path nirmal-upscale-mono">
                            [{src.kind}] {src.path}
                          </span>
                          <span className="nirmal-upscale-help">
                            inherits {MODE_DISPLAY_LABELS[draft.mode]}
                          </span>
                        </li>
                      ))}
                    </ul>

                    {draft.blocker_reason && (
                      <div className="nirmal-upscale-help">{draft.blocker_reason}</div>
                    )}
                    {draftErr && (
                      <div className="nirmal-upscale-cell-error" role="alert">
                        <code className="nirmal-upscale-mono">{draftErr.code}</code>:{' '}
                        {draftErr.message}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {/* Submitted batch status (multi-batch, isolated cards) */}
        <div className="nirmal-upscale-section">
          <div className="nirmal-upscale-label-row">
            <span className="nirmal-upscale-label">
              Submitted Batches ({submittedBatches.length})
            </span>
            <span className="nirmal-upscale-help">
              Each batch runs independently with its own immutable mode/settings snapshot.
            </span>
          </div>

          {submittedBatches.length === 0 ? (
            <div className="nirmal-upscale-empty" aria-live="polite">
              No batch submitted yet. After acceptance by API v2, each frozen batch manifest and
              per-file job state will appear separately here.
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }} aria-live="polite">
              {submittedBatches.map((currentBatch) => {
                const batchError = batchErrors[currentBatch.batch_id];
                const batchMode = currentBatch.mode ?? currentBatch.settings_snapshot?.mode ?? null;
                const snap = currentBatch.settings_snapshot ?? null;

                return (
                  <article
                    key={currentBatch.batch_id}
                    className="nirmal-upscale-batch-card"
                    aria-label={`Batch ${currentBatch.batch_id}`}
                  >
                    <div className="nirmal-upscale-summary-bar">
                      <div className="nirmal-upscale-summary-stats">
                        <span>
                          Batch:{' '}
                          <code className="nirmal-upscale-stat-value">
                            {currentBatch.batch_id}
                          </code>
                        </span>
                        {batchMode && (
                          <span
                            className={`nirmal-upscale-badge nirmal-upscale-mode-badge-${batchMode}`}
                          >
                            {MODE_DISPLAY_LABELS[batchMode]}
                          </span>
                        )}
                        <span className="nirmal-upscale-badge nirmal-upscale-badge-pending">
                          {currentBatch.state}
                        </span>
                        <span>
                          Accepted:{' '}
                          <strong className="nirmal-upscale-stat-value">
                            {currentBatch.accepted_count}
                          </strong>
                        </span>
                        <span>
                          Rejected:{' '}
                          <strong className="nirmal-upscale-stat-value">
                            {currentBatch.rejected_count}
                          </strong>
                        </span>
                        {currentBatch.settings_revision != null && (
                          <span>
                            Settings rev:{' '}
                            <strong className="nirmal-upscale-stat-value">
                              {currentBatch.settings_revision}
                            </strong>
                          </span>
                        )}
                      </div>

                      <div className="nirmal-upscale-actions-inline">
                        <button
                          type="button"
                          className="nirmal-upscale-btn nirmal-upscale-btn-sm"
                          disabled={controlsDisabled || !onPauseBatch}
                          onClick={() => onPauseBatch?.(currentBatch.batch_id)}
                        >
                          Pause Batch
                        </button>
                        <button
                          type="button"
                          className="nirmal-upscale-btn nirmal-upscale-btn-sm"
                          disabled={controlsDisabled || !onResumeBatch}
                          onClick={() => onResumeBatch?.(currentBatch.batch_id)}
                        >
                          Resume Batch
                        </button>
                        <button
                          type="button"
                          className="nirmal-upscale-btn nirmal-upscale-btn-stop nirmal-upscale-btn-sm"
                          disabled={controlsDisabled || !stopBatchHandler}
                          onClick={() => stopBatchHandler?.(currentBatch.batch_id)}
                        >
                          Stop Batch
                        </button>
                      </div>
                    </div>

                    {snap && (
                      <div className="nirmal-upscale-batch-snapshot">
                        <span>snapshot: immutable</span>
                        <span>mode={snap.mode}</span>
                        {snap.mode === 'restore_only' ? (
                          <span>upscale=null</span>
                        ) : (
                          <>
                            {snap.upscale_family && <span>family={snap.upscale_family}</span>}
                            {snap.upscale_model_id && <span>model={snap.upscale_model_id}</span>}
                            {snap.upscale_scale && <span>scale={snap.upscale_scale}</span>}
                          </>
                        )}
                        {snap.segmentation_summary && <span>{snap.segmentation_summary}</span>}
                        <span>out={snap.output_root}</span>
                        <span>
                          {snap.container}/{snap.codec} · overwrite={snap.overwrite}
                        </span>
                      </div>
                    )}

                    {batchError && (
                      <div className="nirmal-upscale-cell-error" role="alert">
                        <code className="nirmal-upscale-mono">{batchError.code}</code>:{' '}
                        {batchError.message}
                      </div>
                    )}

                    <p className="nirmal-upscale-help" style={{ margin: 0 }}>
                      Graceful Stop drains active jobs to a safe boundary, retains all committed
                      ready and partial-ready parts, and attempts verified partial assembly (
                      <code className="nirmal-upscale-mono">
                        &lt;stem&gt;.partial.&lt;container&gt;
                      </code>
                      ). Stop never deletes committed parts or checkpoints.
                      {currentBatch.last_event_cursor != null && (
                        <>
                          {' '}
                          Last durable cursor:{' '}
                          <code className="nirmal-upscale-mono">
                            {currentBatch.last_event_cursor}
                          </code>
                          .
                        </>
                      )}
                    </p>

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
                          {currentBatch.items.map((item) => {
                            const rowKey = item.job_id ?? item.input;
                            const snapshot = item.job_id
                              ? progressByJobId?.[item.job_id]
                              : undefined;
                            const hasProgress =
                              snapshot !== undefined && hasAnyProgressField(snapshot);
                            const isTerminal = TERMINAL_STATES.has(item.state);
                            const jobId = item.job_id;
                            const canResume =
                              !controlsDisabled &&
                              Boolean(onResumeJob) &&
                              (item.state === 'paused' ||
                                (item.state === 'stopped' && item.resume_eligible === true));
                            const canStop =
                              !controlsDisabled &&
                              Boolean(stopJobHandler) &&
                              !isTerminal &&
                              item.state !== 'stopping' &&
                              item.state !== 'cancelling';
                            const parts = item.parts ?? [];
                            const showPartsOrStopRow =
                              parts.length > 0 ||
                              item.state === 'stopping' ||
                              item.state === 'stopped' ||
                              Boolean(item.partial_output_path) ||
                              Boolean(item.assembly_error) ||
                              item.resume_eligible != null;

                            const readyCount = parts.filter((p) => p.state === 'ready').length;
                            const partialReadyCount = parts.filter(
                              (p) => p.state === 'partial_ready',
                            ).length;
                            const activeCount = parts.filter(
                              (p) => p.state === 'processing' || p.state === 'finalizing',
                            ).length;
                            const failedCount = parts.filter((p) => p.state === 'failed').length;
                            const partialOutput = item.partial_output ?? null;
                            const partialVerification = formatVerificationLabel(
                              partialOutput?.verification,
                            );

                            return (
                              <Fragment key={rowKey}>
                                <tr>
                                  <td>
                                    <div className="nirmal-upscale-path">{item.input}</div>
                                    {batchMode && (
                                      <div className="nirmal-upscale-cell-sub">
                                        mode: {MODE_DISPLAY_LABELS[batchMode]}
                                      </div>
                                    )}
                                    {item.output_path && (
                                      <div
                                        className="nirmal-upscale-actions-inline"
                                        style={{ marginTop: 4, alignItems: 'center' }}
                                      >
                                        <span className="nirmal-upscale-cell-sub nirmal-upscale-mono">
                                          Output: {item.output_path}
                                        </span>
                                        {item.state === 'completed' && onOpenOutputPath && (
                                          <button
                                            type="button"
                                            className="nirmal-upscale-btn nirmal-upscale-btn-sm"
                                            onClick={() => onOpenOutputPath(item.output_path!)}
                                          >
                                            Open Output
                                          </button>
                                        )}
                                      </div>
                                    )}
                                    {item.note && (
                                      <div className="nirmal-upscale-cell-sub">{item.note}</div>
                                    )}
                                    {item.error && (
                                      <div className="nirmal-upscale-cell-error" role="alert">
                                        <code className="nirmal-upscale-mono">
                                          {item.error.code}
                                        </code>
                                        : {item.error.message}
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
                                    {item.completed_percent != null && (
                                      <div className="nirmal-upscale-cell-sub nirmal-upscale-mono">
                                        completed: {item.completed_percent.toFixed(1)}%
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
                                            item.state === 'stopping' ||
                                            item.state === 'cancelling'
                                          }
                                          onClick={() => onPauseJob?.(jobId)}
                                        >
                                          Pause
                                        </button>
                                        <button
                                          type="button"
                                          className="nirmal-upscale-btn nirmal-upscale-btn-sm"
                                          disabled={!canResume}
                                          onClick={() => onResumeJob?.(jobId)}
                                        >
                                          Resume
                                        </button>
                                        <button
                                          type="button"
                                          className="nirmal-upscale-btn nirmal-upscale-btn-stop nirmal-upscale-btn-sm"
                                          disabled={!canStop}
                                          onClick={() => stopJobHandler?.(jobId)}
                                        >
                                          Stop
                                        </button>
                                      </div>
                                    ) : (
                                      <span className="nirmal-upscale-help">—</span>
                                    )}
                                  </td>
                                </tr>

                                {showPartsOrStopRow && (
                                  <tr className="nirmal-upscale-parts-row">
                                    <td colSpan={5}>
                                      <div className="nirmal-upscale-parts-panel">
                                        {(item.state === 'stopping' ||
                                          item.state === 'stopped' ||
                                          item.partial_output_path ||
                                          item.assembly_error ||
                                          item.resume_eligible != null) && (
                                          <div
                                            className={`nirmal-upscale-partial-box${
                                              item.partial_output_path
                                                ? ' nirmal-upscale-partial-box-ready'
                                                : ''
                                            }`}
                                          >
                                            <div className="nirmal-upscale-partial-details">
                                              {item.state === 'stopping' && (
                                                <div>
                                                  <strong>Graceful Stop in progress</strong>
                                                  {item.draining
                                                    ? ' — draining active engine to safe boundary…'
                                                    : ' — finalizing ready parts…'}
                                                </div>
                                              )}
                                              {item.last_committed_frame != null && (
                                                <div className="nirmal-upscale-mono">
                                                  Last committed frame: {item.last_committed_frame}
                                                  {item.last_committed_pts != null
                                                    ? ` (PTS ${item.last_committed_pts})`
                                                    : ''}
                                                </div>
                                              )}
                                              {item.partial_output_path ? (
                                                <>
                                                  <div>
                                                    <strong>Verified partial output ready:</strong>{' '}
                                                    <code className="nirmal-upscale-mono">
                                                      {item.partial_output_path}
                                                    </code>
                                                  </div>
                                                  {partialOutput && (
                                                    <div className="nirmal-upscale-help nirmal-upscale-mono">
                                                      parts: {partialOutput.included_part_ids.length}
                                                      {partialOutput.start_frame != null &&
                                                        partialOutput.end_frame != null &&
                                                        ` · frames ${partialOutput.start_frame}–${partialOutput.end_frame}`}
                                                      {partialOutput.frame_count != null &&
                                                        ` (${partialOutput.frame_count} frames)`}
                                                      {partialVerification &&
                                                        ` · ${partialVerification}`}
                                                    </div>
                                                  )}
                                                </>
                                              ) : (
                                                item.state === 'stopped' && (
                                                  <div className="nirmal-upscale-help">
                                                    No verified partial output available (no usable
                                                    contiguous range was finalized).
                                                  </div>
                                                )
                                              )}
                                              {item.assembly_error && (
                                                <div
                                                  className="nirmal-upscale-cell-error"
                                                  role="alert"
                                                >
                                                  Assembly error: {item.assembly_error}. Committed
                                                  ready parts remain preserved.
                                                </div>
                                              )}
                                              {item.resume_eligible != null && (
                                                <div>
                                                  <span
                                                    className={`nirmal-upscale-badge ${
                                                      item.resume_eligible
                                                        ? 'nirmal-upscale-badge-ready'
                                                        : 'nirmal-upscale-badge-pending'
                                                    }`}
                                                  >
                                                    {item.resume_eligible
                                                      ? 'resume eligible'
                                                      : 'not resumable'}
                                                  </span>
                                                </div>
                                              )}
                                            </div>

                                            {item.partial_output_path && onOpenOutputPath && (
                                              <button
                                                type="button"
                                                className="nirmal-upscale-btn nirmal-upscale-btn-sm"
                                                onClick={() =>
                                                  onOpenOutputPath(item.partial_output_path!)
                                                }
                                              >
                                                Open Partial Output
                                              </button>
                                            )}
                                          </div>
                                        )}

                                        {parts.length > 0 && (
                                          <>
                                            <div className="nirmal-upscale-parts-header">
                                              <span className="nirmal-upscale-parts-title">
                                                Durable Parts ({parts.length})
                                              </span>
                                              <div className="nirmal-upscale-parts-counts">
                                                {readyCount > 0 && (
                                                  <span className="nirmal-upscale-badge nirmal-upscale-badge-ready">
                                                    ready: {readyCount}
                                                  </span>
                                                )}
                                                {partialReadyCount > 0 && (
                                                  <span className="nirmal-upscale-badge nirmal-upscale-badge-warning">
                                                    partial_ready: {partialReadyCount}
                                                  </span>
                                                )}
                                                {activeCount > 0 && (
                                                  <span className="nirmal-upscale-badge nirmal-upscale-badge-pending">
                                                    active: {activeCount}
                                                  </span>
                                                )}
                                                {failedCount > 0 && (
                                                  <span className="nirmal-upscale-badge nirmal-upscale-badge-blocked">
                                                    failed: {failedCount}
                                                  </span>
                                                )}
                                              </div>
                                            </div>

                                            <ul className="nirmal-upscale-parts-list">
                                              {parts.map((part) => {
                                                const openable = isOpenablePart(part);
                                                const verificationText = formatVerificationLabel(
                                                  part.verification,
                                                );
                                                const partError = formatPartError(part.error);

                                                return (
                                                  <li
                                                    key={part.part_id}
                                                    className="nirmal-upscale-part-item"
                                                  >
                                                    <div className="nirmal-upscale-part-meta">
                                                      <div className="nirmal-upscale-part-headline">
                                                        <strong className="nirmal-upscale-mono">
                                                          Part {part.part_index + 1}
                                                        </strong>
                                                        <span
                                                          className={`nirmal-upscale-badge ${
                                                            PART_STATE_BADGE_CLASS[part.state]
                                                          }`}
                                                        >
                                                          {part.state}
                                                        </span>
                                                        <span className="nirmal-upscale-help nirmal-upscale-mono">
                                                          {part.start_frame != null &&
                                                          part.end_frame != null
                                                            ? `frames ${part.start_frame}–${part.end_frame}`
                                                            : 'frame range pending'}
                                                        </span>
                                                        {part.current_frame != null &&
                                                          !openable && (
                                                            <span className="nirmal-upscale-help nirmal-upscale-mono">
                                                              current: {part.current_frame}
                                                            </span>
                                                          )}
                                                        {part.progress_percent != null && (
                                                          <span className="nirmal-upscale-help nirmal-upscale-mono">
                                                            {part.progress_percent.toFixed(1)}%
                                                          </span>
                                                        )}
                                                      </div>
                                                      {openable && part.output_path ? (
                                                        <div className="nirmal-upscale-help nirmal-upscale-mono">
                                                          {part.output_path}
                                                          {part.frame_count != null &&
                                                            ` · ${part.frame_count} frames`}
                                                          {part.first_pts != null &&
                                                            part.last_pts != null &&
                                                            ` · PTS ${part.first_pts}–${part.last_pts}`}
                                                          {verificationText &&
                                                            ` · ${verificationText}`}
                                                        </div>
                                                      ) : (
                                                        <div className="nirmal-upscale-help">
                                                          {part.state === 'failed'
                                                            ? 'Part failed before verification.'
                                                            : 'Hidden until finalized and media-verified.'}
                                                        </div>
                                                      )}
                                                      {partError && (
                                                        <div
                                                          className="nirmal-upscale-cell-error"
                                                          role="alert"
                                                        >
                                                          {partError}
                                                        </div>
                                                      )}
                                                    </div>

                                                    {openable &&
                                                      part.output_path &&
                                                      onOpenOutputPath && (
                                                        <button
                                                          type="button"
                                                          className="nirmal-upscale-btn nirmal-upscale-btn-sm"
                                                          onClick={() =>
                                                            onOpenOutputPath(part.output_path!)
                                                          }
                                                        >
                                                          Open Part
                                                        </button>
                                                      )}
                                                  </li>
                                                );
                                              })}
                                            </ul>
                                          </>
                                        )}
                                      </div>
                                    </td>
                                  </tr>
                                )}
                              </Fragment>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  </article>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
