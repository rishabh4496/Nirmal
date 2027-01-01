import { useEffect, useRef, useState } from 'react';
import {
  validateLocalOutputFilePath,
  validateVerifiedPartialOutput,
  validateVerifiedPartOutput,
  verifyLocalOutputBeforeOpen,
} from './outputPathValidation';
import type {
  ApiV2Error,
  BackendAvailability,
  BatchItemState,
  BatchItemView,
  BatchSummaryView,
  DraftSourceItem,
  JobPartView,
  OutputContainer,
  PreflightCheck,
  StreamStatusView,
  SubtitleWorkflowSettings,
  UpscaleMode,
  UpscaleProgressSnapshot,
} from './types';
import {
  NIR013_PINNED_CHECKPOINT,
  buildBatchQueueModeSummary,
  describeSubtitleContainerBehavior,
  evaluateDraftSourcesGate,
  isSubtitleMode,
} from './subtitleWorkflow';
import {
  ACTIVE_ITEM_STATES,
  BATCH_NON_PAUSEABLE_STATES,
  BATCH_NON_STOPPABLE_STATES,
  computeItemProgress,
  evaluateItemTelemetry,
  formatBytes,
  formatCount,
  formatDuration,
  formatThroughput,
  TERMINAL_ITEM_STATES,
  TRANSITION_ITEM_STATES,
} from './v2QueueState';
import { ITEM_STATE_DISPLAY, V2ProgressBar } from './V2ProgressBar';
import './upscale.css';

export type BatchQueuePanelProps = {
  mode?: UpscaleMode;
  subtitleWorkflow?: SubtitleWorkflowSettings | null;
  outputContainer?: OutputContainer;
  draftSources: DraftSourceItem[];
  recursive: boolean;
  backendAvailability: BackendAvailability;
  preflightChecks: PreflightCheck[];
  submitError?: ApiV2Error | null;
  actionError?: ApiV2Error | null;
  /** Multiple independent accepted batches (preferred). */
  batches?: BatchSummaryView[];
  /** Legacy single-batch prop retained for compatibility. */
  batch?: BatchSummaryView | null;
  progressByJobId?: Record<string, UpscaleProgressSnapshot | undefined>;
  streamStatus?: StreamStatusView | null;
  pendingControlIds?: ReadonlySet<string>;
  onAddFiles?: () => void;
  onAddFolder?: () => void;
  onAddManualPath?: (path: string, kind: 'file' | 'directory') => void;
  onRemoveSource: (id: string) => void;
  onRecursiveChange: (recursive: boolean) => void;
  onSubmitBatch: () => void;
  onSubmitSingle: () => void;
  onRefreshBatch?: (batchId: string) => void;
  onPauseBatch?: (batchId: string) => void;
  onResumeBatch?: (batchId: string) => void;
  onStopBatch?: (batchId: string) => void;
  onPauseItem?: (jobId: string) => void;
  onResumeItem?: (jobId: string) => void;
  onStopItem?: (jobId: string) => void;
  /** Optional desktop file opener; called only after lexical + non-following shell validation passes. */
  onOpenOutputFile?: (validatedPath: string) => void | DesktopOutputOpenResult | Promise<void | DesktopOutputOpenResult>;
  /** Optional 1-click route to load a completed output into Convert & Compress. */
  onSendToConverter?: (validatedPath: string) => void;
};

function isKnownItemState(state: string): state is BatchItemState {
  return Object.prototype.hasOwnProperty.call(ITEM_STATE_DISPLAY, state);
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

function fileNameFromPath(path: string): string {
  const trimmed = path.replace(/[\\/]+$/, '');
  const idx = Math.max(trimmed.lastIndexOf('\\'), trimmed.lastIndexOf('/'));
  return idx >= 0 && idx < trimmed.length - 1 ? trimmed.slice(idx + 1) : path;
}

function formatTimeBase(num: number | null, den: number | null): string {
  return num && den ? `${num}/${den}` : '—';
}

function mergeLegacyProgress(
  item: BatchItemView,
  legacy: UpscaleProgressSnapshot | undefined,
): BatchItemView {
  if (!legacy || item.progress) return item;
  return { ...item, progress: legacy };
}

type DesktopOutputOpenResult = { ok: boolean; message: string };
type PathActionState = { status: 'verifying' | 'valid' | 'blocked' | 'copied'; message: string };

function VerifiedPathActions({
  path,
  label,
  sourceInputPath,
  allowedRoot,
  lexicalValid,
  lexicalReason,
  onOpenOutputFile,
}: {
  path: string;
  label: string;
  sourceInputPath?: string | null;
  allowedRoot?: string | null;
  lexicalValid: boolean;
  lexicalReason?: string;
  onOpenOutputFile?: (validatedPath: string) => void | DesktopOutputOpenResult | Promise<void | DesktopOutputOpenResult>;
}) {
  const [actionState, setActionState] = useState<PathActionState | null>(null);
  const mountedRef = useRef(true);
  const requestIdRef = useRef(0);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const isVerifying = actionState?.status === 'verifying';

  const runVerify = async (openAfter: boolean) => {
    const requestId = ++requestIdRef.current;
    const isCurrent = () => mountedRef.current && requestIdRef.current === requestId;
    setActionState({ status: 'verifying', message: 'Validating local path…' });
    let result: Awaited<ReturnType<typeof verifyLocalOutputBeforeOpen>>;
    try {
      result = await verifyLocalOutputBeforeOpen(path, {
        sourceInputPath,
        allowedRoot: allowedRoot ?? null,
        requireAllowedRoot: true,
      });
    } catch (error) {
      if (isCurrent()) {
        setActionState({
          status: 'blocked',
          message: error instanceof Error ? error.message : 'Could not validate this output path.',
        });
      }
      return;
    }
    if (!isCurrent()) return;
    if (!result.valid) {
      setActionState({ status: 'blocked', message: result.reason });
      return;
    }
    if (openAfter && onOpenOutputFile) {
      try {
        const openResult = await onOpenOutputFile(result.normalizedPath);
        if (isCurrent()) {
          setActionState(openResult && !openResult.ok
            ? { status: 'blocked', message: openResult.message || 'Desktop file opener failed.' }
            : { status: 'valid', message: openResult?.message || 'Opened in Explorer.' });
        }
      } catch (error) {
        if (isCurrent()) {
          setActionState({
            status: 'blocked',
            message: error instanceof Error ? error.message : 'Desktop file opener failed.',
          });
        }
      }
      return;
    }
    setActionState({ status: 'valid', message: result.note });
  };

  const copyPath = async () => {
    if (!lexicalValid) return;
    const requestId = ++requestIdRef.current;
    const isCurrent = () => mountedRef.current && requestIdRef.current === requestId;
    try {
      await navigator.clipboard.writeText(path);
      if (isCurrent()) {
        setActionState({ status: 'copied', message: 'Validated path copied to clipboard.' });
      }
    } catch {
      if (isCurrent()) {
        setActionState({ status: 'blocked', message: 'Clipboard access was denied.' });
      }
    }
  };

  if (!lexicalValid) {
    return (
      <span className="nirmal-v2-path-blocked" role="note">
        Path blocked: {lexicalReason ?? 'Failed validation.'}
      </span>
    );
  }

  return (
    <div className="nirmal-v2-path-actions">
      <button
        className="nirmal-upscale-button nirmal-upscale-button-small"
        type="button"
        disabled={isVerifying}
        onClick={() => void runVerify(false)}
        aria-label={`Verify ${label}`}
      >
        Verify file
      </button>
      {onOpenOutputFile && (
        <button
          className="nirmal-upscale-button nirmal-upscale-button-small"
          type="button"
          disabled={isVerifying}
          onClick={() => void runVerify(true)}
          aria-label={`Validate and open ${label}`}
        >
          Open
        </button>
      )}
      <button
        className="nirmal-upscale-button nirmal-upscale-button-small nirmal-upscale-button-secondary"
        type="button"
        onClick={() => void copyPath()}
        aria-label={`Copy path for ${label}`}
      >
        Copy path
      </button>
      {actionState && (
        <span
          className={`nirmal-v2-path-feedback nirmal-v2-path-feedback-${actionState.status}`}
          role="status"
        >
          {actionState.message}
        </span>
      )}
    </div>
  );
}

function ItemControls({
  item,
  busy,
  onPause,
  onResume,
  onStop,
}: {
  item: BatchItemView;
  busy: boolean;
  onPause?: (jobId: string) => void;
  onResume?: (jobId: string) => void;
  onStop?: (jobId: string) => void;
}) {
  if (
    !item.job_id
    || !isKnownItemState(item.state)
    || TERMINAL_ITEM_STATES.has(item.state)
    || TRANSITION_ITEM_STATES.has(item.state)
  ) {
    return null;
  }

  const canResume = item.state === 'paused' || (item.state === 'stopped' && item.resume_eligible === true);
  const canPause = ACTIVE_ITEM_STATES.has(item.state);
  const canStop = item.state !== 'stopped';
  const label = fileNameFromPath(item.input);

  if (!canResume && !canPause && !canStop) return null;

  return (
    <div className="nirmal-upscale-row-actions" role="group" aria-label={`Controls for ${label}`}>
      {canResume ? (
        <button
          className="nirmal-upscale-button nirmal-upscale-button-small"
          type="button"
          onClick={() => onResume?.(item.job_id!)}
          disabled={busy || !onResume}
          aria-label={`Resume ${label}`}
        >
          <span aria-hidden="true">▶️ </span>Resume
        </button>
      ) : (
        <button
          className="nirmal-upscale-button nirmal-upscale-button-small"
          type="button"
          onClick={() => onPause?.(item.job_id!)}
          disabled={busy || !onPause || !canPause}
          aria-label={`Pause ${label}`}
        >
          <span aria-hidden="true">⏸️ </span>Pause
        </button>
      )}
      {canStop && (
        <button
          className="nirmal-upscale-button nirmal-upscale-button-small nirmal-upscale-button-danger"
          type="button"
          onClick={() => onStop?.(item.job_id!)}
          disabled={busy || !onStop}
          title="Gracefully stop at a safe frame boundary, retain verified parts, and attempt playable partial assembly."
          aria-label={`Stop ${label} gracefully`}
        >
          <span aria-hidden="true">⏹️ </span>Stop
        </button>
      )}
    </div>
  );
}

function PartArtifactRow({
  part,
  item,
  onOpenOutputFile,
}: {
  part: JobPartView;
  item: BatchItemView;
  onOpenOutputFile?: (validatedPath: string) => void | DesktopOutputOpenResult | Promise<void | DesktopOutputOpenResult>;
}) {
  const partRoot = item.temp_root ?? item.output_root ?? null;
  const validation = validateVerifiedPartOutput(part, {
    root: partRoot,
    sourceInputPath: item.input,
  });
  const isVerifiedReady = part.state === 'ready' || part.state === 'partial_ready';

  return (
    <li className={`nirmal-v2-part-row nirmal-v2-part-row-${part.state}`}>
      <div className="nirmal-v2-part-head">
        <strong>Part #{part.part_index}</strong>
        <span className={`nirmal-v2-part-badge nirmal-v2-part-badge-${part.state}`}>
          {part.state === 'partial_ready' ? 'partial ready' : part.state}
        </span>
        <span className="nirmal-upscale-muted">
          Frames {formatCount(part.start_frame)}–{formatCount(part.end_frame)}
          {' · '}PTS {formatCount(part.first_pts)}–{formatCount(part.last_pts)} ({formatTimeBase(part.time_base_num, part.time_base_den)})
        </span>
      </div>
      {part.frame_count !== null && (
        <span className="nirmal-upscale-muted">
          {formatCount(part.frame_count)} frames
          {part.sha256 ? ` · SHA-256 ${part.sha256.slice(0, 12)}…` : ''}
          {part.verification_result ? ` · verify: ${part.verification_result.verdict}` : ''}
        </span>
      )}
      {isVerifiedReady && (
        <div className="nirmal-v2-artifact-path">
          <code>{validation.valid ? validation.normalizedPath : part.output_relpath}</code>
          <VerifiedPathActions
            path={validation.valid ? validation.normalizedPath : part.output_relpath}
            label={`part ${part.part_index}`}
            sourceInputPath={item.input}
            allowedRoot={partRoot}
            lexicalValid={validation.valid}
            lexicalReason={validation.valid ? undefined : validation.reason}
            onOpenOutputFile={onOpenOutputFile}
          />
        </div>
      )}
      {part.failure_details && (
        <span className="nirmal-upscale-error-detail">
          <strong>{part.failure_details.code}</strong>: {part.failure_details.message}
        </span>
      )}
    </li>
  );
}

function ItemCard({
  item,
  busy,
  nowMs,
  onPauseItem,
  onResumeItem,
  onStopItem,
  onOpenOutputFile,
  onSendToConverter,
}: {
  item: BatchItemView;
  busy: boolean;
  nowMs: number | null;
  onPauseItem?: (jobId: string) => void;
  onResumeItem?: (jobId: string) => void;
  onStopItem?: (jobId: string) => void;
  onOpenOutputFile?: (validatedPath: string) => void | DesktopOutputOpenResult | Promise<void | DesktopOutputOpenResult>;
  onSendToConverter?: (validatedPath: string) => void;
}) {
  const label = fileNameFromPath(item.input);
  const stateKnown = isKnownItemState(item.state);
  const stateInfo = stateKnown ? ITEM_STATE_DISPLAY[item.state] : { label: String(item.state), icon: 'ℹ️' };
  const stateClass = stateKnown
    ? `nirmal-upscale-state nirmal-upscale-state-${item.state}`
    : 'nirmal-upscale-state nirmal-upscale-state-unknown';
  const progress = computeItemProgress(item);
  const rawProgress = item.progress;
  const freshTelemetry = nowMs === null
    ? {
        observed_throughput: item.observed_throughput ?? null,
        observed_eta: item.observed_eta ?? null,
        telemetry_stalled: item.telemetry_stalled ?? false,
      }
    : evaluateItemTelemetry(item, nowMs);
  const throughputText = formatThroughput(freshTelemetry.observed_throughput);
  const etaText = freshTelemetry.observed_eta ? formatDuration(freshTelemetry.observed_eta.seconds) : '—';
  const throughputDetail = freshTelemetry.observed_throughput
    ? `${freshTelemetry.observed_throughput.sampleCount} samples · ${freshTelemetry.observed_throughput.spanSeconds.toFixed(1)}s span`
    : freshTelemetry.telemetry_stalled
      ? 'Stalled — no recent advancing samples'
      : ACTIVE_ITEM_STATES.has(item.state)
        ? 'Needs ≥2 advancing samples'
        : 'No active measurement';
  const etaDetail = freshTelemetry.observed_eta
    ? `${freshTelemetry.observed_eta.basis} · ${freshTelemetry.observed_eta.sampleCount} samples`
    : freshTelemetry.telemetry_stalled
      ? 'Stalled — estimate paused'
      : ACTIVE_ITEM_STATES.has(item.state)
        ? 'Needs ≥3 samples (≥5s) & total'
        : 'Unavailable';

  const confirmedOutputRoot = item.output_root ?? null;
  const partialValidation = item.partial_output
    ? validateVerifiedPartialOutput(item.partial_output, {
        sourceInputPath: item.input,
        allowedRoot: confirmedOutputRoot,
        requireAllowedRoot: true,
      })
    : null;
  const isSnapshotOnlyPartial = Boolean(
    item.partial_output
    && item.partial_output.source === 'snapshot'
    && item.partial_output.verification_verdict === null,
  );
  const partialRegionLabel = partialValidation?.valid
    ? isSnapshotOnlyPartial
      ? `Persisted partial output for ${label} (verdict details not in snapshot)`
      : `Verified partial output for ${label}`
    : `Unverified or blocked partial output for ${label}`;

  const finalOutputValidation = item.state === 'completed' && item.output_path
    ? validateLocalOutputFilePath(item.output_path, {
        sourceInputPath: item.input,
        allowedRoot: confirmedOutputRoot,
        requireAllowedRoot: true,
      })
    : null;

  const verifiedParts = (item.parts ?? []).filter(
    (part) => part.state === 'ready' || part.state === 'partial_ready',
  );
  const showDetails = Boolean(
    item.partial_output
    || (item.parts && item.parts.length > 0)
    || item.profile
    || item.output_verification
    || item.stopped_summary,
  );

  return (
    <article className="nirmal-v2-item-card" aria-label={`Queue item ${label}`}>
      <header className="nirmal-v2-item-head">
        <div className="nirmal-v2-item-identity">
          <div className="nirmal-upscale-item-path" title={item.input}>
            <strong>{label}</strong>
          </div>
          <code className="nirmal-v2-item-fullpath">{item.input}</code>
          <div className="nirmal-v2-item-meta">
            <span>Job: <code>{item.job_id ?? '—'}</code></span>
            {item.requested_action && (
              <span className="nirmal-v2-pending-action">Pending: {item.requested_action}</span>
            )}
            {item.state === 'stopped' && item.resume_eligible === true && (
              <span className="nirmal-v2-resume-pill">Checkpoint resumable</span>
            )}
          </div>
        </div>
        <div className="nirmal-v2-item-status-col">
          <span className={stateClass} role="status" aria-label={`State: ${stateInfo.label}`}>
            <span aria-hidden="true">{stateInfo.icon} </span>
            {stateInfo.label}
          </span>
          <ItemControls
            item={item}
            busy={busy}
            onPause={onPauseItem}
            onResume={onResumeItem}
            onStop={onStopItem}
          />
        </div>
      </header>

      {item.state === 'skipped' ? (
        <p className="nirmal-upscale-muted nirmal-v2-inline-notice" role="status">
          Skipped without creating a job or output{item.reason ? `: ${item.reason}` : '.'}
        </p>
      ) : (
        <V2ProgressBar
          itemLabel={label}
          itemState={item.state}
          currentStage={item.stage}
          stages={item.stages}
          measurement={progress}
        />
      )}

      {item.state !== 'skipped' && <dl className="nirmal-v2-telemetry-grid">
        <div className="nirmal-v2-metric">
          <dt>Observed throughput</dt>
          <dd>{throughputText}</dd>
          <small>{throughputDetail}</small>
        </div>
        <div className="nirmal-v2-metric">
          <dt>Observed ETA</dt>
          <dd>{etaText}</dd>
          <small>{etaDetail}</small>
        </div>
        <div className="nirmal-v2-metric">
          <dt>Frame / windows</dt>
          <dd>
            {rawProgress?.current_frame !== null && rawProgress?.current_frame !== undefined
              ? `f${formatCount(rawProgress.current_frame)}`
              : '—'}
            {rawProgress?.completed_windows !== null && rawProgress?.completed_windows !== undefined
              ? ` · w${formatCount(rawProgress.completed_windows)}${rawProgress.total_windows ? `/${formatCount(rawProgress.total_windows)}` : ''}`
              : ''}
          </dd>
          <small>{rawProgress?.model_id ?? 'Model not reported'}</small>
        </div>
        <div className="nirmal-v2-metric">
          <dt>Resolution / device</dt>
          <dd>{rawProgress?.effective_resolution ?? '—'}</dd>
          <small>{rawProgress?.effective_device ?? item.profile?.selected_device ?? 'Device not reported'}</small>
        </div>
      </dl>}

      {item.error && (
        <p className="nirmal-upscale-error-detail nirmal-v2-inline-notice" role="alert">
          <strong>{item.error.code}</strong>: {item.error.message}
        </p>
      )}

      {item.output_path && item.state !== 'completed' && (
        <p className="nirmal-upscale-muted nirmal-v2-planned-output">
          Planned output (not yet complete): <code>{item.output_path}</code>
        </p>
      )}

      {finalOutputValidation && item.output_path && (
        <div className="nirmal-v2-output-box nirmal-v2-output-box-complete">
          <p className="nirmal-upscale-eyebrow">COMPLETED OUTPUT</p>
          <code>{finalOutputValidation.valid ? finalOutputValidation.normalizedPath : item.output_path}</code>
          <VerifiedPathActions
            path={finalOutputValidation.valid ? finalOutputValidation.normalizedPath : item.output_path}
            label={`completed output for ${label}`}
            sourceInputPath={item.input}
            allowedRoot={confirmedOutputRoot}
            lexicalValid={finalOutputValidation.valid}
            lexicalReason={finalOutputValidation.valid ? undefined : finalOutputValidation.reason}
            onOpenOutputFile={onOpenOutputFile}
          />
          {onSendToConverter && finalOutputValidation.valid && (
            <button
              type="button"
              className="nirmal-upscale-button nirmal-upscale-button-small nirmal-upscale-button-secondary"
              onClick={() => onSendToConverter(finalOutputValidation.normalizedPath)}
              aria-label={`Send ${label} output to Converter`}
            >
              Send to Converter
            </button>
          )}
        </div>
      )}

      {item.partial_output && partialValidation && (
        <div
          className={`nirmal-v2-output-box ${partialValidation.valid ? 'nirmal-v2-output-box-partial' : 'nirmal-v2-output-box-blocked'}`}
          role="region"
          aria-label={partialRegionLabel}
        >
          <p className="nirmal-upscale-eyebrow">
            {!partialValidation.valid
              ? '⚠️ UNVERIFIED PARTIAL OUTPUT'
              : isSnapshotOnlyPartial
                ? 'PARTIAL OUTPUT (persisted by backend; verdict details not in snapshot)'
                : '✅ VERIFIED PARTIAL-READY OUTPUT'}
          </p>
          <code>{partialValidation.valid ? partialValidation.normalizedPath : item.partial_output.output_path}</code>
          <span className="nirmal-upscale-muted">
            {item.partial_output.start_frame !== null && item.partial_output.end_frame !== null
              ? `Frames ${formatCount(item.partial_output.start_frame)}–${formatCount(item.partial_output.end_frame)} · `
              : ''}
            {item.partial_output.frame_count !== null ? `${formatCount(item.partial_output.frame_count)} frames · ` : ''}
            {item.partial_output.included_part_ids.length > 0
              ? `${item.partial_output.included_part_ids.length} committed part(s) · `
              : ''}
            verdict: {item.partial_output.verification_verdict ?? (isSnapshotOnlyPartial ? 'unreported (snapshot-only)' : 'unreported')}
            {' · '}playable: {item.partial_output.playable === null ? 'unreported' : item.partial_output.playable ? 'yes' : 'no'}
          </span>
          <VerifiedPathActions
            path={partialValidation.valid ? partialValidation.normalizedPath : item.partial_output.output_path}
            label={`partial output for ${label}`}
            sourceInputPath={item.input}
            allowedRoot={confirmedOutputRoot}
            lexicalValid={partialValidation.valid}
            lexicalReason={partialValidation.valid ? undefined : partialValidation.reason}
            onOpenOutputFile={onOpenOutputFile}
          />
        </div>
      )}

      {showDetails && (
        <details className="nirmal-v2-item-details">
          <summary>
            Parts, profile, and verification
            {verifiedParts.length > 0 ? ` (${verifiedParts.length} verified part${verifiedParts.length === 1 ? '' : 's'})` : ''}
          </summary>
          <div className="nirmal-v2-item-details-body">
            {item.stopped_summary && (
              <div className="nirmal-v2-detail-block">
                <h4>Stop summary</h4>
                <p className="nirmal-upscale-muted">
                  Ready parts: {item.stopped_summary.ready_part_ids.length}
                  {' · '}Partial-ready parts: {item.stopped_summary.partial_ready_part_ids.length}
                  {' · '}Resume eligible:{' '}
                  {item.stopped_summary.resume_eligible === true
                    ? 'yes'
                    : item.stopped_summary.resume_eligible === false
                      ? 'no'
                      : 'unknown'}
                  {item.stopped_summary.server_completed_percent !== null
                    ? ` · Server-reported completed: ${item.stopped_summary.server_completed_percent}%`
                    : ''}
                  {item.stopped_summary.draining ? ' · Draining to safe frame boundary' : ''}
                </p>
                {item.stopped_summary.last_committed_frame !== null && (
                  <p className="nirmal-upscale-muted">
                    Last committed frame: {formatCount(item.stopped_summary.last_committed_frame)}
                    {item.stopped_summary.last_committed_pts !== null ? ` · PTS ${formatCount(item.stopped_summary.last_committed_pts)}` : ''}
                  </p>
                )}
                {item.stopped_summary.assembly_error && (
                  <p className="nirmal-upscale-error-detail">
                    <strong>{item.stopped_summary.assembly_error.code}</strong>: {item.stopped_summary.assembly_error.message}
                  </p>
                )}
              </div>
            )}

            {item.stages && item.stages.length > 0 && (
              <div className="nirmal-v2-detail-block">
                <h4>Stage history</h4>
                <ol className="nirmal-v2-stage-history" aria-label="Persisted stage history">
                  {item.stages.map((stage, index) => (
                    <li key={`${stage.stage}-${stage.at ?? index}-${stage.attempt}`}>
                      <span className={`nirmal-v2-stage-history-state nirmal-v2-stage-history-${stage.state}`}>
                        {stage.state}
                      </span>
                      <strong>{stage.stage.replaceAll('_', ' ')}</strong>
                      <small>Attempt {stage.attempt}</small>
                      {stage.at && <time dateTime={stage.at}>{new Date(stage.at).toLocaleString()}</time>}
                      {stage.finished_at && <small>Finished {new Date(stage.finished_at).toLocaleString()}</small>}
                      {stage.reason && <p>{stage.reason}</p>}
                      {stage.error && <p className="nirmal-upscale-error-detail">{stage.error.code}: {stage.error.message}</p>}
                    </li>
                  ))}
                </ol>
              </div>
            )}

            {item.profile && (
              <div className="nirmal-v2-detail-block">
                <h4>Measured runtime profile</h4>
                <p className="nirmal-upscale-muted">
                  VRAM: {formatBytes(item.profile.vram_bytes)}
                  {' · '}RAM: {formatBytes(item.profile.ram_bytes)}
                  {' · '}Elapsed: {formatDuration(item.profile.elapsed_seconds)}
                  {item.profile.selected_device ? ` · Device: ${item.profile.selected_device}` : ''}
                </p>
                {item.profile.device_rationale && (
                  <p className="nirmal-upscale-muted">{item.profile.device_rationale}</p>
                )}
              </div>
            )}

            {item.output_verification && (
              <div className="nirmal-v2-detail-block">
                <h4>
                  Output verification:{' '}
                  <span className={`nirmal-v2-verdict nirmal-v2-verdict-${item.output_verification.verdict}`}>
                    {item.output_verification.verdict}
                  </span>
                </h4>
                {item.output_verification.checks.length > 0 && (
                  <ul className="nirmal-v2-check-list">
                    {item.output_verification.checks.map((check) => (
                      <li key={check.name}>
                        <span className={`nirmal-v2-verdict nirmal-v2-verdict-${check.verdict}`}>{check.verdict}</span>
                        <strong>{check.name}</strong>
                        <span className="nirmal-upscale-muted">
                          {check.measured === null ? '—' : String(check.measured)}
                          {check.expected !== undefined && check.expected !== null ? ` (expected ${String(check.expected)})` : ''}
                          {check.detail ? ` · ${check.detail}` : ''}
                        </span>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            )}

            {item.parts && item.parts.length > 0 && (
              <div className="nirmal-v2-detail-block">
                <h4>Parts manifest</h4>
                <ul className="nirmal-v2-parts-list">
                  {item.parts.map((part) => (
                    <PartArtifactRow
                      key={part.part_id}
                      part={part}
                      item={item}
                      onOpenOutputFile={onOpenOutputFile}
                    />
                  ))}
                </ul>
              </div>
            )}
          </div>
        </details>
      )}
    </article>
  );
}

export function BatchQueuePanel({
  mode,
  subtitleWorkflow,
  outputContainer = 'auto',
  draftSources,
  recursive,
  backendAvailability,
  preflightChecks,
  submitError,
  actionError,
  batches,
  batch,
  progressByJobId = {},
  streamStatus,
  pendingControlIds,
  onAddFiles,
  onAddFolder,
  onAddManualPath,
  onRemoveSource,
  onRecursiveChange,
  onSubmitBatch,
  onSubmitSingle,
  onRefreshBatch,
  onPauseBatch,
  onResumeBatch,
  onStopBatch,
  onPauseItem,
  onResumeItem,
  onStopItem,
  onOpenOutputFile,
  onSendToConverter,
}: BatchQueuePanelProps) {
  const [manualPath, setManualPath] = useState('');
  const [manualKind, setManualKind] = useState<'file' | 'directory'>('file');
  const backendBlocker = availabilityBlocker(backendAvailability);
  const checksBlocker = preflightBlocker(preflightChecks);
  const draftSourcesGate = evaluateDraftSourcesGate(draftSources);
  const sourceBlocker = draftSourcesGate.allowed ? null : draftSourcesGate.message;
  const submitBlocker = sourceBlocker ?? backendBlocker ?? checksBlocker;
  const hasOneExplicitFile = draftSources.length === 1 && draftSources[0]?.kind === 'file';
  const singleBlocker = sourceBlocker ?? backendBlocker ?? checksBlocker ?? (hasOneExplicitFile ? null : 'Single-job submission requires exactly one explicit file.');
  const canSubmitBatch = submitBlocker === null;
  const canSubmitSingle = singleBlocker === null;
  const subtitleOnly = mode === 'subtitle_only';
  const combinedSubtitle = mode !== undefined && isSubtitleMode(mode) && mode !== 'subtitle_only';
  const effectiveSubtitleWorkflow: SubtitleWorkflowSettings = subtitleWorkflow ?? {
    source_language: 'auto',
    output_language: 'en',
    skip_if_subtitles_exist: true,
    checkpoint: NIR013_PINNED_CHECKPOINT,
    device: 'auto',
  };
  const queueSummary = mode
    ? buildBatchQueueModeSummary(mode, effectiveSubtitleWorkflow, outputContainer)
    : null;

  const activeBatches: BatchSummaryView[] = batches && batches.length > 0
    ? batches
    : batch
      ? [batch]
      : [];
  const hasLiveRateTelemetry = activeBatches.some((entry) =>
    entry.items.some((item) =>
      ACTIVE_ITEM_STATES.has(item.state)
      && (item.observed_throughput !== null && item.observed_throughput !== undefined
        || item.observed_eta !== null && item.observed_eta !== undefined),
    ),
  );
  const [stallNowMs, setStallNowMs] = useState<number | null>(null);

  useEffect(() => {
    if (!hasLiveRateTelemetry) {
      setStallNowMs(null);
      return;
    }
    const timer = window.setInterval(() => {
      setStallNowMs(Date.now());
    }, 5_000);
    return () => {
      window.clearInterval(timer);
    };
  }, [hasLiveRateTelemetry]);

  const addManualPath = () => {
    const trimmed = manualPath.trim();
    if (!trimmed || !onAddManualPath) return;
    onAddManualPath(trimmed, manualKind);
    setManualPath('');
  };

  return (
    <section className="nirmal-upscale-panel" aria-labelledby="nirmal-upscale-queue-title">
      <header className="nirmal-upscale-panel-head">
        <div>
          <p className="nirmal-upscale-eyebrow">BATCH INTAKE</p>
          <h2 id="nirmal-upscale-queue-title">{subtitleOnly ? 'Subtitle queue' : combinedSubtitle ? 'Combined workflow queue' : 'Queue'}</h2>
        </div>
        <div className="nirmal-v2-header-pills">
          {streamStatus && (
            <span
              className={`nirmal-upscale-connection nirmal-v2-stream-${streamStatus.state}`}
              role="status"
              title={streamStatus.message}
            >
              {streamStatus.state === 'connected'
                ? 'Stream live'
                : streamStatus.state === 'polling'
                  ? 'Snapshot refresh'
                  : streamStatus.state === 'connecting' || streamStatus.state === 'authenticating' || streamStatus.state === 'reconnecting'
                    ? 'Stream connecting'
                    : streamStatus.state === 'error' || streamStatus.state === 'failed'
                      ? 'Stream error'
                      : streamStatus.state === 'unconfigured'
                        ? 'Stream client pending'
                        : streamStatus.state === 'closed'
                          ? 'Stream closed'
                          : !backendAvailability.connected && streamStatus.state === 'idle'
                            ? 'Stream disconnected'
                            : 'Stream idle'}
            </span>
          )}
          <span className={`nirmal-upscale-connection ${backendAvailability.connected ? 'nirmal-upscale-connection-online' : ''}`}>
            {backendAvailability.connected ? `API v${backendAvailability.protocolVersion ?? '?'}` : 'Backend disconnected'}
          </span>
        </div>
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
        {queueSummary && (
          <dl className="nirmal-v2-telemetry-grid nirmal-queue-settings-summary" aria-label="Batch queue settings">
            <div className="nirmal-v2-metric">
              <dt>Mode</dt>
              <dd>{queueSummary.modeLabel}</dd>
              <small><code>{queueSummary.mode}</code></small>
            </div>
            {queueSummary.includesSubtitles && (
              <>
                <div className="nirmal-v2-metric">
                  <dt>Source language</dt>
                  <dd>Auto-detect</dd>
                  <small>Client-captured draft ({queueSummary.sourceLanguage}); not sent or probed</small>
                </div>
                <div className="nirmal-v2-metric">
                  <dt>Subtitle output</dt>
                  <dd>English (en)</dd>
                  <small>Client-captured draft; transcribe/translate to English SRT</small>
                </div>
                <div className="nirmal-v2-metric">
                  <dt>Existing subtitles</dt>
                  <dd>{queueSummary.skipIfSubtitlesExist ? 'Skip if present' : 'Do not skip'}</dd>
                  <small>{queueSummary.skipIfSubtitlesExist ? 'Client-captured policy; backend skips/preserves embedded tracks' : 'Client-captured override; unsupported and blocked'}</small>
                </div>
              </>
            )}
            <div className="nirmal-v2-metric">
              <dt>Output container</dt>
              <dd>{queueSummary.outputContainer.toUpperCase()}</dd>
              <small>{queueSummary.containerBehavior}</small>
            </div>
          </dl>
        )}
        {subtitleOnly && (
          <p className="nirmal-upscale-hint">Subtitle-only batch items that already have subtitle streams are reported as skipped, with no job or output.</p>
        )}
        {combinedSubtitle && (
          <p className="nirmal-upscale-hint">Combined subtitle modes preserve existing subtitle streams. Source-specific subtitle actions are shown only when reported by the backend.</p>
        )}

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
            <button className="nirmal-upscale-button" type="button" onClick={onSubmitSingle} disabled={!canSubmitSingle} title={singleBlocker ?? undefined}>{subtitleOnly ? 'Submit subtitle job' : combinedSubtitle ? 'Submit combined job' : 'Submit single'}</button>
          </div>
          {submitBlocker && <p className="nirmal-upscale-blocker" role="status">Batch submission blocked: {submitBlocker}</p>}
          {!backendBlocker && checksBlocker && <p className="nirmal-upscale-muted">Preflight checks shown here are backend results; pending checks are not treated as passed.</p>}
        </div>

        {submitError && (
          <p className="nirmal-upscale-error-banner" role="alert" aria-live="polite">
            <strong>{submitError.code}</strong>: {submitError.message}
          </p>
        )}
        {actionError && (
          <p className="nirmal-upscale-error-banner" role="alert" aria-live="polite">
            <strong>{actionError.code}</strong>: {actionError.message}
          </p>
        )}
      </div>

      {activeBatches.map((currentBatch) => {
        const batchBusy = pendingControlIds?.has(currentBatch.batch_id) ?? false;
        const canResumeBatch = currentBatch.state === 'paused'
          || currentBatch.items.some((item) => item.state === 'stopped' && item.resume_eligible === true);
        return (
          <section
            key={currentBatch.batch_id}
            className="nirmal-upscale-batch-result"
            aria-labelledby={`nirmal-upscale-batch-${currentBatch.batch_id}`}
          >
            <div className="nirmal-upscale-batch-head">
              <div>
                <p className="nirmal-upscale-eyebrow">
                  {currentBatch.mode ? `SUBMITTED BATCH · ${currentBatch.mode}` : 'SUBMITTED BATCH'}
                </p>
                <h3 id={`nirmal-upscale-batch-${currentBatch.batch_id}`}>Batch <code>{currentBatch.batch_id}</code></h3>
                <p className="nirmal-upscale-summary-line">
                  State: <strong>{currentBatch.state}</strong> · {currentBatch.accepted_count} accepted · {currentBatch.rejected_count} rejected
                  {currentBatch.skipped_count !== undefined && currentBatch.skipped_count > 0
                    ? ` · ${currentBatch.skipped_count} skipped`
                    : ''}
                  {currentBatch.output_container
                    ? ` · Container: ${currentBatch.output_container.toUpperCase()}`
                    : ''}
                  {currentBatch.settings_revision !== undefined && currentBatch.settings_revision !== null
                    ? ` · Settings rev ${currentBatch.settings_revision}`
                    : ''}
                  {currentBatch.event_cursor !== undefined && currentBatch.event_cursor > 0
                    ? ` · Cursor ${currentBatch.event_cursor}`
                    : ''}
                </p>
                {currentBatch.subtitle_workflow && (
                  <p className="nirmal-upscale-muted">
                    Client-captured draft settings (not echoed by backend or sent in <code>request.subtitle</code>): source {currentBatch.subtitle_workflow.source_language} → output {currentBatch.subtitle_workflow.output_language} · {currentBatch.subtitle_workflow.skip_if_subtitles_exist ? 'skip if subtitles exist' : 'no-skip requested (unsupported)'} · {describeSubtitleContainerBehavior(currentBatch.output_container ?? 'auto')}
                  </p>
                )}
              </div>
              <div className="nirmal-upscale-toolbar" role="group" aria-label={`Controls for batch ${currentBatch.batch_id}`}>
                {onRefreshBatch && (
                  <button
                    className="nirmal-upscale-button nirmal-upscale-button-small nirmal-upscale-button-secondary"
                    type="button"
                    disabled={batchBusy}
                    onClick={() => onRefreshBatch(currentBatch.batch_id)}
                    aria-label={`Refresh batch ${currentBatch.batch_id}`}
                  >
                    Refresh
                  </button>
                )}
                <button
                  className="nirmal-upscale-button nirmal-upscale-button-small"
                  type="button"
                  disabled={batchBusy || !onPauseBatch || BATCH_NON_PAUSEABLE_STATES.has(currentBatch.state)}
                  onClick={() => onPauseBatch?.(currentBatch.batch_id)}
                  aria-label={`Pause batch ${currentBatch.batch_id}`}
                >
                  <span aria-hidden="true">⏸️ </span>Pause
                </button>
                <button
                  className="nirmal-upscale-button nirmal-upscale-button-small"
                  type="button"
                  disabled={batchBusy || !onResumeBatch || !canResumeBatch}
                  onClick={() => onResumeBatch?.(currentBatch.batch_id)}
                  aria-label={`Resume batch ${currentBatch.batch_id}`}
                >
                  <span aria-hidden="true">▶️ </span>Resume
                </button>
                <button
                  className="nirmal-upscale-button nirmal-upscale-button-small nirmal-upscale-button-danger"
                  type="button"
                  disabled={batchBusy || !onStopBatch || BATCH_NON_STOPPABLE_STATES.has(currentBatch.state)}
                  title="Gracefully stop active jobs at a safe boundary and retain verified parts."
                  onClick={() => onStopBatch?.(currentBatch.batch_id)}
                  aria-label={`Stop batch ${currentBatch.batch_id}`}
                >
                  <span aria-hidden="true">⏹️ </span>Stop
                </button>
              </div>
            </div>

            <div className="nirmal-v2-items-list">
              {currentBatch.items.length === 0 ? (
                <p className="nirmal-upscale-empty">No items reported in this batch snapshot yet.</p>
              ) : (
                currentBatch.items.map((rawItem) => {
                  const item = mergeLegacyProgress(
                    rawItem,
                    rawItem.job_id ? progressByJobId[rawItem.job_id] : undefined,
                  );
                  const itemBusy = item.job_id ? (pendingControlIds?.has(item.job_id) ?? false) : false;
                  return (
                    <ItemCard
                      key={`${currentBatch.batch_id}-${item.input}-${item.job_id ?? 'rejected'}`}
                      item={item}
                      busy={batchBusy || itemBusy}
                      nowMs={stallNowMs}
                      onPauseItem={onPauseItem}
                      onResumeItem={onResumeItem}
                      onStopItem={onStopItem}
                      onOpenOutputFile={onOpenOutputFile}
                      onSendToConverter={onSendToConverter}
                    />
                  );
                })
              )}
            </div>
          </section>
        );
      })}
    </section>
  );
}
