import { useState } from 'react';
import type {
  ApiV2Error,
  BackendAvailability,
  BatchItemState,
  BatchItemView,
  BatchSummaryView,
  DraftSourceItem,
  PreflightCheck,
  UpscaleProgressSnapshot,
} from './types';
import './upscale.css';

export type BatchQueuePanelProps = {
  draftSources: DraftSourceItem[];
  recursive: boolean;
  backendAvailability: BackendAvailability;
  preflightChecks: PreflightCheck[];
  submitError?: ApiV2Error | null;
  batch?: BatchSummaryView | null;
  progressByJobId?: Record<string, UpscaleProgressSnapshot | undefined>;
  onAddFiles?: () => void;
  onAddFolder?: () => void;
  onAddManualPath?: (path: string, kind: 'file' | 'directory') => void;
  onRemoveSource: (id: string) => void;
  onRecursiveChange: (recursive: boolean) => void;
  onSubmitBatch: () => void;
  onSubmitSingle: () => void;
  onPauseBatch?: (batchId: string) => void;
  onResumeBatch?: (batchId: string) => void;
  onCancelBatch?: (batchId: string) => void;
  onPauseItem?: (jobId: string) => void;
  onResumeItem?: (jobId: string) => void;
  onCancelItem?: (jobId: string) => void;
};

const ITEM_STATE_LABELS: Record<BatchItemState, string> = {
  queued: 'queued',
  rejected: 'rejected',
  probing: 'probing',
  scanning: 'scanning',
  restoring: 'restoring',
  verifying: 'verifying',
  upscaling: 'upscaling',
  output_verifying: 'output_verifying',
  assembling: 'assembling',
  paused: 'paused',
  stopping: 'stopping',
  stopped: 'stopped',
  cancelling: 'cancelling',
  completed: 'completed',
  failed: 'failed',
  cancelled: 'cancelled',
};

const TERMINAL_STATES = new Set<BatchItemState>(['rejected', 'completed', 'failed', 'cancelled']);
const TRANSITION_STATES = new Set<BatchItemState>(['stopping', 'cancelling']);
const ACTIVE_STATES = new Set<BatchItemState>(['probing', 'scanning', 'restoring', 'verifying', 'upscaling', 'output_verifying', 'assembling']);
const BATCH_NON_PAUSEABLE_STATES = new Set(['paused', 'stopping', 'stopped', 'completed', 'failed', 'cancelled']);
const BATCH_NON_CANCELLABLE_STATES = new Set(['stopping', 'stopped', 'completed', 'failed', 'cancelled']);

function isKnownItemState(state: string): state is BatchItemState {
  return Object.prototype.hasOwnProperty.call(ITEM_STATE_LABELS, state);
}

function availabilityBlocker(availability: BackendAvailability): string | null {
  if (!availability.connected) return availability.statusMessage || 'Core backend API v2 is not connected.';
  if (availability.protocolVersion !== 2) {
    return `Connected backend protocol version is ${availability.protocolVersion ?? 'unknown'}; API v2 is required.`;
  }
  return null;
}

function preflightBlocker(checks: PreflightCheck[]): string | null {
  const blocked = checks.find((check) => check.status === 'blocked');
  if (blocked) return `${blocked.label}: ${blocked.detail}`;
  const pending = checks.find((check) => check.status === 'pending');
  if (pending) return `${pending.label}: ${pending.detail}`;
  if (checks.length === 0) return 'Backend preflight has not reported results yet.';
  return null;
}

function progressLines(progress: UpscaleProgressSnapshot): string[] {
  const lines: string[] = [];
  if (progress.model_id) lines.push(`Model: ${progress.model_id}`);
  if (progress.current_frame !== null && progress.current_frame !== undefined) lines.push(`Current frame: ${progress.current_frame}`);
  if (progress.completed_windows !== null && progress.completed_windows !== undefined) {
    const total = progress.total_windows === null || progress.total_windows === undefined ? 'not reported' : String(progress.total_windows);
    lines.push(`Windows: ${progress.completed_windows} completed; ${total} total`);
  } else if (progress.total_windows !== null && progress.total_windows !== undefined) {
    lines.push(`Total windows: ${progress.total_windows}`);
  }
  if (progress.effective_resolution) lines.push(`Effective resolution: ${progress.effective_resolution}`);
  if (progress.effective_device) lines.push(`Effective device: ${progress.effective_device}`);
  return lines;
}

function ItemControls({
  item,
  onPause,
  onResume,
  onCancel,
}: {
  item: BatchItemView;
  onPause?: (jobId: string) => void;
  onResume?: (jobId: string) => void;
  onCancel?: (jobId: string) => void;
}) {
  if (
    !item.job_id ||
    !isKnownItemState(item.state) ||
    TERMINAL_STATES.has(item.state) ||
    TRANSITION_STATES.has(item.state) ||
    item.state === 'stopped'
  ) {
    return null;
  }
  return (
    <div className="nirmal-upscale-row-actions" aria-label={`Controls for ${item.input}`}>
      {item.state === 'paused' ? (
        <button className="nirmal-upscale-button nirmal-upscale-button-small" type="button" onClick={() => onResume?.(item.job_id!)} disabled={!onResume}>Resume</button>
      ) : (
        <button className="nirmal-upscale-button nirmal-upscale-button-small" type="button" onClick={() => onPause?.(item.job_id!)} disabled={!onPause || !ACTIVE_STATES.has(item.state)}>Pause</button>
      )}
      <button className="nirmal-upscale-button nirmal-upscale-button-small nirmal-upscale-button-danger" type="button" onClick={() => onCancel?.(item.job_id!)} disabled={!onCancel}>Cancel</button>
    </div>
  );
}

export function BatchQueuePanel({
  draftSources,
  recursive,
  backendAvailability,
  preflightChecks,
  submitError,
  batch,
  progressByJobId = {},
  onAddFiles,
  onAddFolder,
  onAddManualPath,
  onRemoveSource,
  onRecursiveChange,
  onSubmitBatch,
  onSubmitSingle,
  onPauseBatch,
  onResumeBatch,
  onCancelBatch,
  onPauseItem,
  onResumeItem,
  onCancelItem,
}: BatchQueuePanelProps) {
  const [manualPath, setManualPath] = useState('');
  const [manualKind, setManualKind] = useState<'file' | 'directory'>('file');
  const backendBlocker = availabilityBlocker(backendAvailability);
  const checksBlocker = preflightBlocker(preflightChecks);
  const draftBlocker = draftSources.length === 0 ? 'Add at least one file or folder before submitting.' : null;
  const submitBlocker = backendBlocker ?? checksBlocker ?? draftBlocker;
  const hasOneExplicitFile = draftSources.length === 1 && draftSources[0]?.kind === 'file';
  const singleBlocker = backendBlocker ?? checksBlocker ?? (hasOneExplicitFile ? null : 'Single-job submission requires exactly one explicit file.');
  const canSubmitBatch = submitBlocker === null;
  const canSubmitSingle = singleBlocker === null;

  const addManualPath = () => {
    const trimmed = manualPath.trim();
    if (!trimmed || !onAddManualPath) return;
    onAddManualPath(trimmed, manualKind);
    setManualPath('');
  };

  const renderItem = (item: BatchItemView) => {
    const progress = item.job_id ? progressByJobId[item.job_id] : undefined;
    const lines = progress ? progressLines(progress) : [];
    const stateKnown = isKnownItemState(item.state);
    const stateClass = stateKnown
      ? `nirmal-upscale-state nirmal-upscale-state-${item.state}`
      : 'nirmal-upscale-state nirmal-upscale-state-unknown';
    const stateLabel = stateKnown ? ITEM_STATE_LABELS[item.state] : String(item.state);
    return (
      <tr key={`${item.input}-${item.job_id ?? 'rejected'}`}>
        <td>
          <div className="nirmal-upscale-item-path">{item.input}</div>
          {item.note && <small className="nirmal-upscale-hint">{item.note}</small>}
        </td>
        <td><span className={stateClass}>{stateLabel}</span></td>
        <td><code>{item.job_id ?? '—'}</code></td>
        <td>{item.stage ?? '—'}</td>
        <td>{item.output_path ? <code>{item.output_path}</code> : '—'}</td>
        <td>
          {item.error ? (
            <span className="nirmal-upscale-error-detail"><strong>{item.error.code}</strong>: {item.error.message}</span>
          ) : progress && lines.length > 0 ? (
            <ul className="nirmal-upscale-progress-lines">{lines.map((line) => <li key={line}>{line}</li>)}</ul>
          ) : progress ? (
            <span className="nirmal-upscale-muted">Backend sent a progress snapshot with no populated fields.</span>
          ) : (
            <span className="nirmal-upscale-muted">No backend progress reported yet.</span>
          )}
          <ItemControls item={item} onPause={onPauseItem} onResume={onResumeItem} onCancel={onCancelItem} />
        </td>
      </tr>
    );
  };

  return (
    <section className="nirmal-upscale-panel" aria-labelledby="nirmal-upscale-queue-title">
      <header className="nirmal-upscale-panel-head">
        <div>
          <p className="nirmal-upscale-eyebrow">BATCH INTAKE</p>
          <h2 id="nirmal-upscale-queue-title">Queue</h2>
        </div>
        <span className={`nirmal-upscale-connection ${backendAvailability.connected ? 'nirmal-upscale-connection-online' : ''}`}>
          {backendAvailability.connected ? `API v${backendAvailability.protocolVersion ?? '?'}` : 'Backend disconnected'}
        </span>
      </header>

      <div className="nirmal-upscale-queue-body">
        <div className="nirmal-upscale-toolbar" aria-label="Add video sources">
          <button className="nirmal-upscale-button" type="button" onClick={onAddFiles} disabled={!onAddFiles}>Add files</button>
          <button className="nirmal-upscale-button nirmal-upscale-button-secondary" type="button" onClick={onAddFolder} disabled={!onAddFolder}>Add folder</button>
        </div>

        <form className="nirmal-upscale-manual-source" onSubmit={(event) => { event.preventDefault(); addManualPath(); }}>
          <label className="nirmal-upscale-field" htmlFor="nirmal-upscale-manual-path">
            <span>Manual absolute path</span>
            <input id="nirmal-upscale-manual-path" value={manualPath} onChange={(event) => setManualPath(event.currentTarget.value)} placeholder="F:\\media\\video.mkv" />
          </label>
          <label className="nirmal-upscale-field" htmlFor="nirmal-upscale-manual-kind">
            <span>Path type</span>
            <select id="nirmal-upscale-manual-kind" value={manualKind} onChange={(event) => setManualKind(event.currentTarget.value as 'file' | 'directory')}>
              <option value="file">File</option>
              <option value="directory">Folder</option>
            </select>
          </label>
          <button className="nirmal-upscale-button nirmal-upscale-button-secondary" type="submit" disabled={!manualPath.trim() || !onAddManualPath}>Add path</button>
        </form>

        <label className="nirmal-upscale-checkbox nirmal-upscale-recursive">
          <input type="checkbox" checked={recursive} onChange={(event) => onRecursiveChange(event.currentTarget.checked)} />
          Recursively expand folders
        </label>
        <p className="nirmal-upscale-hint">Recursion is off by default. Folder contents are snapshotted once when the batch is accepted; expansion does not follow Windows reparse points or junctions. New files do not join an existing batch.</p>

        {draftSources.length === 0 ? (
          <p className="nirmal-upscale-empty">No draft sources. Media probe: pending backend.</p>
        ) : (
          <ul className="nirmal-upscale-source-list" aria-label="Draft sources">
            {draftSources.map((source) => (
              <li className="nirmal-upscale-source" key={source.id}>
                <span className="nirmal-upscale-kind">{source.kind}</span>
                <div className="nirmal-upscale-source-main">
                  <code>{source.path}</code>
                  <span className={`nirmal-upscale-local-check nirmal-upscale-local-check-${source.localCheck?.status ?? 'unchecked'}`}>
                    Local path check: {source.localCheck?.status ?? 'unchecked'}
                    {source.localCheck?.message ? ` — ${source.localCheck.message}` : ''}
                  </span>
                  <span className="nirmal-upscale-muted">Media probe: pending backend</span>
                </div>
                <button className="nirmal-upscale-button nirmal-upscale-button-small nirmal-upscale-button-danger" type="button" onClick={() => onRemoveSource(source.id)} aria-label={`Remove ${source.path}`}>Remove</button>
              </li>
            ))}
          </ul>
        )}

        <div className="nirmal-upscale-submit-row">
          <div className="nirmal-upscale-submit-actions">
            <button className="nirmal-upscale-button nirmal-upscale-button-primary" type="button" onClick={onSubmitBatch} disabled={!canSubmitBatch} title={submitBlocker ?? undefined}>Submit batch</button>
            <button className="nirmal-upscale-button" type="button" onClick={onSubmitSingle} disabled={!canSubmitSingle} title={singleBlocker ?? undefined}>Submit single</button>
          </div>
          {submitBlocker && <p className="nirmal-upscale-blocker" role="status">Batch submission blocked: {submitBlocker}</p>}
          {!backendBlocker && checksBlocker && <p className="nirmal-upscale-muted">Preflight checks shown here are backend results; pending checks are not treated as passed.</p>}
        </div>
        {submitError && (
          <p className="nirmal-upscale-error-banner" role="alert" aria-live="polite">
            <strong>{submitError.code}</strong>: {submitError.message}
          </p>
        )}
      </div>

      {batch && (
        <section className="nirmal-upscale-batch-result" aria-labelledby="nirmal-upscale-batch-result-title" aria-live="polite">
          <div className="nirmal-upscale-batch-head">
            <div>
              <p className="nirmal-upscale-eyebrow">SUBMITTED BATCH</p>
              <h3 id="nirmal-upscale-batch-result-title">Batch <code>{batch.batch_id}</code></h3>
              <p className="nirmal-upscale-summary-line">
                State: <strong>{batch.state}</strong> · {batch.accepted_count} accepted · {batch.rejected_count} rejected
                {batch.settings_revision !== undefined && batch.settings_revision !== null ? ` · Settings revision ${batch.settings_revision}` : ''}
              </p>
            </div>
            <div className="nirmal-upscale-toolbar" aria-label="Batch controls">
              <button className="nirmal-upscale-button nirmal-upscale-button-small" type="button" disabled={!onPauseBatch || BATCH_NON_PAUSEABLE_STATES.has(batch.state)} onClick={() => onPauseBatch?.(batch.batch_id)}>Pause</button>
              <button className="nirmal-upscale-button nirmal-upscale-button-small" type="button" disabled={!onResumeBatch || batch.state !== 'paused'} onClick={() => onResumeBatch?.(batch.batch_id)}>Resume</button>
              <button className="nirmal-upscale-button nirmal-upscale-button-small nirmal-upscale-button-danger" type="button" disabled={!onCancelBatch || BATCH_NON_CANCELLABLE_STATES.has(batch.state)} onClick={() => onCancelBatch?.(batch.batch_id)}>Cancel</button>
            </div>
          </div>
          <div className="nirmal-upscale-table-wrap">
            <table className="nirmal-upscale-table">
              <thead><tr><th scope="col">Input</th><th scope="col">State</th><th scope="col">Job ID</th><th scope="col">Stage</th><th scope="col">Output</th><th scope="col">Error / backend progress</th></tr></thead>
              <tbody>{batch.items.map(renderItem)}</tbody>
            </table>
          </div>
        </section>
      )}
    </section>
  );
}
