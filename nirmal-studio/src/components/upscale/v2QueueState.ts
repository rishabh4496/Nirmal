/**
 * Pure state reducers, observed-rate telemetry estimators, and formatting helpers
 * for the API v2 Studio batch queue (NIR-004).
 *
 * Strict honesty rules:
 *   - Never synthesize progress, ETA, FPS, or completed percentages.
 *   - Observed throughput requires >= 2 monotonically advancing timestamped samples
 *     spanning >= MIN_THROUGHPUT_SPAN_SECONDS.
 *   - ETA requires >= MIN_ETA_SAMPLES advancing samples spanning >= MIN_ETA_SPAN_SECONDS
 *     AND a real remaining total reported by the backend.
 *   - Events/updates for one batch_id never mutate a sibling batch.
 */

import type {
  BatchCreateResponse,
  BatchSnapshot,
  JobSnapshotV2,
} from '../../lib/upscaleApiV2.ts';
import type {
  BatchItemState,
  BatchItemView,
  BatchSummaryView,
  JobPartView,
  JobStageView,
  ObservedEta,
  ObservedThroughput,
  OutputContainer,
  PartialOutputView,
  ProgressMeasurement,
  StageKey,
  StageRunState,
  SubtitleWorkflowSettings,
  TelemetrySample,
  UpscaleProgressSnapshot,
} from './types.ts';
import {
  asFiniteNonNegative,
  asNonEmptyString,
  asSafeInt,
  asSafeNonNegativeInt,
  asSafePositiveInt,
  isBatchItemState,
  isRecord,
  isStageKey,
  parseApiV2Error,
  parseJobStoppedData,
  parseJobStoppingData,
  parseOutputVerificationData,
  parsePartialOutputReadyData,
  parsePartProgressData,
  parsePartReadyData,
  parsePartVerificationSummary,
  parseUpscaleProfileData,
  parseUpscaleProgressData,
  type ApiV2EventEnvelope,
} from './v2StreamContract.ts';

export const MIN_THROUGHPUT_SAMPLES = 2;
export const MIN_THROUGHPUT_SPAN_SECONDS = 0.25;
export const MIN_ETA_SAMPLES = 3;
export const MIN_ETA_SPAN_SECONDS = 5;
export const MAX_TELEMETRY_SAMPLES = 24;
export const STALL_TIMEOUT_SECONDS = 30;

export const TERMINAL_ITEM_STATES = new Set<BatchItemState>([
  'rejected',
  'completed',
  'failed',
  'cancelled',
  'skipped',
]);

export const ACTIVE_ITEM_STATES = new Set<BatchItemState>([
  'probing',
  'scanning',
  'restoring',
  'verifying',
  'upscaling',
  'output_verifying',
  'assembling',
]);

export const TRANSITION_ITEM_STATES = new Set<BatchItemState>(['stopping', 'cancelling']);

export const BATCH_NON_PAUSEABLE_STATES = new Set([
  'paused',
  'stopping',
  'stopped',
  'completed',
  'failed',
  'cancelled',
  'no_work',
]);

export const BATCH_NON_STOPPABLE_STATES = new Set([
  'stopping',
  'stopped',
  'completed',
  'failed',
  'cancelled',
  'no_work',
]);

const STAGE_RUN_STATES = new Set<string>(['queued', 'running', 'paused', 'completed', 'failed', 'skipped']);

/** Map persisted `job.state` item states to pipeline stages (no `stage.changed` event in API v2). */
const ITEM_STATE_STAGE_MAP: Partial<Record<BatchItemState, StageKey>> = {
  scanning: 'scan',
  restoring: 'restore',
  verifying: 'verify',
  upscaling: 'upscale',
  assembling: 'assemble',
  output_verifying: 'output_verify',
};

function asStageRunState(value: unknown): StageRunState {
  return typeof value === 'string' && STAGE_RUN_STATES.has(value) ? (value as StageRunState) : 'queued';
}

function parseTimestampMs(value: string | null | undefined): number | null {
  if (typeof value !== 'string') return null;
  const parsed = Date.parse(value);
  return Number.isFinite(parsed) ? parsed : null;
}

function extractRootFromObject(obj: unknown): { output_root: string | null; temp_root: string | null } {
  if (!isRecord(obj)) return { output_root: null, temp_root: null };
  return {
    output_root: asNonEmptyString(obj.output_root),
    temp_root: asNonEmptyString(obj.temp_root),
  };
}

function parseTotalFramesFromSegmentPlan(plan: unknown): number | null {
  if (!Array.isArray(plan) || plan.length === 0) return null;
  let total = 0;
  for (const segment of plan) {
    if (!isRecord(segment)) return null;
    const count = asSafePositiveInt(segment.frame_count);
    if (count === null) return null;
    total += count;
  }
  return total > 0 ? total : null;
}

function parseStageRuns(rawStages: unknown): JobStageView[] | undefined {
  if (!Array.isArray(rawStages)) return undefined;
  const stages: JobStageView[] = [];
  for (const entry of rawStages) {
    if (!isRecord(entry) || !isStageKey(entry.stage)) continue;
    stages.push({
      stage: entry.stage,
      attempt: asSafePositiveInt(entry.attempt) ?? 1,
      state: asStageRunState(entry.state),
      at: asNonEmptyString(entry.at),
      finished_at: asNonEmptyString(entry.finished_at),
      reason: asNonEmptyString(entry.reason),
      error: parseApiV2Error(entry.error),
    });
  }
  return stages;
}

function parseJobPart(raw: unknown): JobPartView | null {
  if (!isRecord(raw)) return null;
  const partId = asNonEmptyString(raw.part_id);
  const jobId = asNonEmptyString(raw.job_id);
  const partIndex = asSafeNonNegativeInt(raw.part_index);
  const startFrame = asSafeNonNegativeInt(raw.start_frame);
  const endFrame = asSafeNonNegativeInt(raw.end_frame);
  const firstPts = asSafeInt(raw.first_pts);
  const lastPts = asSafeInt(raw.last_pts);
  const timeBaseNum = asSafePositiveInt(raw.time_base_num);
  const timeBaseDen = asSafePositiveInt(raw.time_base_den);
  const outputRelpath = asNonEmptyString(raw.output_relpath);
  const stateRaw = raw.state;
  const validStates = new Set(['queued', 'processing', 'finalizing', 'ready', 'partial_ready', 'failed']);
  if (
    !partId
    || !jobId
    || partIndex === null
    || startFrame === null
    || endFrame === null
    || firstPts === null
    || lastPts === null
    || timeBaseNum === null
    || timeBaseDen === null
    || !outputRelpath
    || typeof stateRaw !== 'string'
    || !validStates.has(stateRaw)
  ) {
    return null;
  }
  return {
    part_id: partId,
    job_id: jobId,
    part_index: partIndex,
    start_frame: startFrame,
    end_frame: endFrame,
    first_pts: firstPts,
    last_pts: lastPts,
    time_base_num: timeBaseNum,
    time_base_den: timeBaseDen,
    ...(asSafeNonNegativeInt(raw.engine_context_start) !== null ? { engine_context_start: asSafeNonNegativeInt(raw.engine_context_start)! } : {}),
    ...(asSafeNonNegativeInt(raw.engine_context_end) !== null ? { engine_context_end: asSafeNonNegativeInt(raw.engine_context_end)! } : {}),
    state: stateRaw as JobPartView['state'],
    output_relpath: outputRelpath,
    sha256: asNonEmptyString(raw.sha256),
    frame_count: asSafePositiveInt(raw.frame_count),
    verification_result: parsePartVerificationSummary(raw.verification_result),
    failure_details: parseApiV2Error(raw.failure_details),
  };
}

function mergeParts(existing: JobPartView[] | undefined, incoming: JobPartView[]): JobPartView[] {
  const byId = new Map<string, JobPartView>();
  for (const part of existing ?? []) byId.set(part.part_id, part);
  for (const part of incoming) {
    const prev = byId.get(part.part_id);
    byId.set(part.part_id, prev ? { ...prev, ...part } : part);
  }
  return [...byId.values()].sort((a, b) => a.part_index - b.part_index);
}

function appendSample(
  existing: TelemetrySample[] | undefined,
  next: TelemetrySample,
  stallTimeoutSeconds: number = STALL_TIMEOUT_SECONDS,
): TelemetrySample[] {
  const base = existing ?? [];
  const last = base[base.length - 1];
  // Reset window when stage/model changes, counter regresses, or advancing work resumes after a stall.
  if (
    last
    && (
      last.stage !== next.stage
      || last.modelId !== next.modelId
      || last.unit !== next.unit
      || next.value < last.value
      || (next.value > last.value && (next.timestampMs - last.timestampMs) / 1000 >= stallTimeoutSeconds)
    )
  ) {
    return [next];
  }
  if (last && next.timestampMs <= last.timestampMs) {
    return base;
  }
  if (last && next.value === last.value) {
    // Keep the first sample at this plateau value to avoid shrinking the advancing span artificially.
    return base;
  }
  const appended = [...base, next];
  return appended.length > MAX_TELEMETRY_SAMPLES ? appended.slice(appended.length - MAX_TELEMETRY_SAMPLES) : appended;
}

function isSampleStale(
  samples: TelemetrySample[] | undefined,
  asOfMs: number | null,
  stallTimeoutSeconds: number = STALL_TIMEOUT_SECONDS,
): boolean {
  if (!samples || samples.length === 0 || asOfMs === null || !Number.isFinite(asOfMs)) {
    return false;
  }
  const last = samples[samples.length - 1]!;
  return (asOfMs - last.timestampMs) / 1000 >= stallTimeoutSeconds;
}

function sampleMatchesContext(
  samples: TelemetrySample[] | undefined,
  stage: StageKey | null | undefined,
  modelId: string | null | undefined,
): boolean {
  if (!samples || samples.length === 0) return true;
  const last = samples[samples.length - 1]!;
  if (stage !== undefined && last.stage !== stage) return false;
  if (modelId !== undefined && modelId !== null && last.modelId !== null && last.modelId !== modelId) {
    return false;
  }
  return true;
}

function computeRate(
  samples: TelemetrySample[] | undefined,
  minSamples: number,
  minSpanSeconds: number,
): { rate: number; sampleCount: number; spanSeconds: number } | null {
  if (!samples || samples.length < minSamples) return null;
  const first = samples[0];
  const last = samples[samples.length - 1];
  if (!first || !last) return null;
  const spanSeconds = (last.timestampMs - first.timestampMs) / 1000;
  const deltaWork = last.value - first.value;
  if (!Number.isFinite(spanSeconds) || spanSeconds < minSpanSeconds || !Number.isFinite(deltaWork) || deltaWork <= 0) {
    return null;
  }
  const rate = deltaWork / spanSeconds;
  if (!Number.isFinite(rate) || rate <= 0) return null;
  return { rate, sampleCount: samples.length, spanSeconds };
}

/**
 * Evaluate fresh throughput/ETA for an item as of `nowMs`, keeping units
 * consistent across throughput and ETA and expiring stale samples on a stall.
 */
export function evaluateItemTelemetry(
  item: BatchItemView,
  nowMs?: number | null,
  stallTimeoutSeconds: number = STALL_TIMEOUT_SECONDS,
): {
  observed_throughput: ObservedThroughput | null;
  observed_eta: ObservedEta | null;
  telemetry_stalled: boolean;
} {
  if (!ACTIVE_ITEM_STATES.has(item.state)) {
    return {
      observed_throughput: null,
      observed_eta: null,
      telemetry_stalled: false,
    };
  }

  const asOfMs = typeof nowMs === 'number' && Number.isFinite(nowMs)
    ? nowMs
    : parseTimestampMs(item.updated_at);
  const currentStage = item.stage ?? null;
  const currentModelId = item.progress?.model_id ?? null;
  const frameSamples = sampleMatchesContext(item.frame_samples, currentStage, currentModelId)
    ? item.frame_samples
    : [];
  const windowSamples = sampleMatchesContext(item.window_samples, currentStage, currentModelId)
    ? item.window_samples
    : [];

  const frameStale = isSampleStale(frameSamples, asOfMs, stallTimeoutSeconds);
  const windowStale = isSampleStale(windowSamples, asOfMs, stallTimeoutSeconds);

  const frameRate = frameStale
    ? null
    : computeRate(frameSamples, MIN_THROUGHPUT_SAMPLES, MIN_THROUGHPUT_SPAN_SECONDS);
  const windowRate = windowStale
    ? null
    : computeRate(windowSamples, MIN_THROUGHPUT_SAMPLES, MIN_THROUGHPUT_SPAN_SECONDS);

  const totalWindows = asSafePositiveInt(item.progress?.total_windows);
  const completedWindows = asSafeNonNegativeInt(item.progress?.completed_windows);
  const totalFrames = asSafePositiveInt(item.total_frames_planned);
  const currentFrame = asSafeNonNegativeInt(item.progress?.current_frame);

  const hasWindowTotal = totalWindows !== null && completedWindows !== null && completedWindows <= totalWindows;
  const hasFrameTotal = totalFrames !== null && currentFrame !== null && currentFrame <= totalFrames;

  let observedThroughput: ObservedThroughput | null = null;
  let observedEta: ObservedEta | null = null;

  // Pick one consistent basis across throughput and ETA (matching computeItemProgress,
  // which prefers windows when a valid window total is reported).
  if (hasWindowTotal && windowRate) {
    observedThroughput = {
      value: windowRate.rate,
      unit: 'windows/s',
      sampleCount: windowRate.sampleCount,
      spanSeconds: windowRate.spanSeconds,
    };
    const etaRate = computeRate(windowSamples, MIN_ETA_SAMPLES, MIN_ETA_SPAN_SECONDS);
    if (etaRate) {
      observedEta = {
        seconds: Math.max(0, totalWindows - completedWindows) / etaRate.rate,
        sampleCount: etaRate.sampleCount,
        spanSeconds: etaRate.spanSeconds,
        basis: 'windows',
      };
    }
  } else if (frameRate) {
    observedThroughput = {
      value: frameRate.rate,
      unit: 'frames/s',
      sampleCount: frameRate.sampleCount,
      spanSeconds: frameRate.spanSeconds,
    };
    if (hasFrameTotal) {
      const etaRate = computeRate(frameSamples, MIN_ETA_SAMPLES, MIN_ETA_SPAN_SECONDS);
      if (etaRate) {
        observedEta = {
          seconds: Math.max(0, totalFrames - currentFrame) / etaRate.rate,
          sampleCount: etaRate.sampleCount,
          spanSeconds: etaRate.spanSeconds,
          basis: 'frames',
        };
      }
    }
  } else if (windowRate) {
    observedThroughput = {
      value: windowRate.rate,
      unit: 'windows/s',
      sampleCount: windowRate.sampleCount,
      spanSeconds: windowRate.spanSeconds,
    };
  }

  const hasTrackedSamples = (frameSamples?.length ?? 0) > 0 || (windowSamples?.length ?? 0) > 0;
  const telemetryStalled = observedThroughput === null && hasTrackedSamples && (frameStale || windowStale);

  return {
    observed_throughput: observedThroughput,
    observed_eta: observedEta,
    telemetry_stalled: telemetryStalled,
  };
}

function recomputeDerivedTelemetry(item: BatchItemView, nowMs?: number | null): BatchItemView {
  const evaluated = evaluateItemTelemetry(item, nowMs);
  return {
    ...item,
    observed_throughput: evaluated.observed_throughput,
    observed_eta: evaluated.observed_eta,
    telemetry_stalled: evaluated.telemetry_stalled,
  };
}

/**
 * Derive an adaptive, strictly honest progress measurement from real backend
 * counts. Returns `ratio: null` whenever no real numerator and positive total
 * are reported by the backend.
 */
export function computeItemProgress(item: BatchItemView): ProgressMeasurement {
  const progress = item.progress;
  const completedWindows = asSafeNonNegativeInt(progress?.completed_windows);
  const totalWindows = asSafePositiveInt(progress?.total_windows);
  const currentFrame = asSafeNonNegativeInt(progress?.current_frame);
  const totalFrames = asSafePositiveInt(item.total_frames_planned);

  if (item.state === 'completed') {
    return {
      ratio: 1,
      label: 'Completed',
      ariaValueNow: 100,
      ariaValueMax: 100,
      ariaValueText: 'Completed (100%)',
      scope: 'parts',
    };
  }

  if (completedWindows !== null && totalWindows !== null && completedWindows <= totalWindows) {
    const ratio = Math.max(0, Math.min(1, completedWindows / totalWindows));
    const pct = Math.round(ratio * 100);
    return {
      ratio,
      label: `${formatCount(completedWindows)} / ${formatCount(totalWindows)} windows (${pct}%)`,
      ariaValueNow: completedWindows,
      ariaValueMax: totalWindows,
      ariaValueText: `${formatCount(completedWindows)} of ${formatCount(totalWindows)} windows (${pct}%)`,
      scope: 'windows',
    };
  }

  if (currentFrame !== null && totalFrames !== null && currentFrame <= totalFrames) {
    const ratio = Math.max(0, Math.min(1, currentFrame / totalFrames));
    const pct = Math.round(ratio * 100);
    return {
      ratio,
      label: `Frame ${formatCount(currentFrame)} / ${formatCount(totalFrames)} (${pct}%)`,
      ariaValueNow: currentFrame,
      ariaValueMax: totalFrames,
      ariaValueText: `Frame ${formatCount(currentFrame)} of ${formatCount(totalFrames)} (${pct}%)`,
      scope: 'frames',
    };
  }

  const parts = item.parts ?? [];
  const committedFrames = parts
    .filter((part) => (part.state === 'ready' || part.state === 'partial_ready') && part.frame_count !== null)
    .reduce((sum, part) => sum + (part.frame_count ?? 0), 0);

  if (committedFrames > 0 && totalFrames !== null && committedFrames <= totalFrames) {
    const ratio = Math.max(0, Math.min(1, committedFrames / totalFrames));
    const pct = Math.round(ratio * 100);
    return {
      ratio,
      label: `${formatCount(committedFrames)} / ${formatCount(totalFrames)} verified frames (${pct}%)`,
      ariaValueNow: committedFrames,
      ariaValueMax: totalFrames,
      ariaValueText: `${formatCount(committedFrames)} of ${formatCount(totalFrames)} verified frames (${pct}%)`,
      scope: 'parts',
    };
  }

  if (item.state === 'queued') {
    return {
      ratio: null,
      label: 'Queued',
      ariaValueText: 'Queued — waiting to start',
      scope: 'unavailable',
    };
  }
  if (item.state === 'paused') {
    return {
      ratio: null,
      label: 'Paused · progress total not reported',
      ariaValueText: 'Paused — backend has not reported a total',
      scope: 'unavailable',
    };
  }
  if (item.state === 'stopping' || item.state === 'cancelling') {
    return {
      ratio: null,
      label: committedFrames > 0
        ? `Stopping · ${formatCount(committedFrames)} verified frames saved`
        : 'Stopping · draining to safe boundary',
      ariaValueText: committedFrames > 0
        ? `Stopping — draining to safe boundary with ${formatCount(committedFrames)} verified frames retained`
        : 'Stopping — draining to a safe frame boundary',
      scope: 'unavailable',
    };
  }
  if (item.state === 'stopped' || item.state === 'cancelled') {
    return {
      ratio: null,
      label: committedFrames > 0 ? `${formatCount(committedFrames)} verified frames saved` : 'Stopped · no verified frames',
      ariaValueText: committedFrames > 0
        ? `Stopped with ${formatCount(committedFrames)} verified frames retained`
        : 'Stopped — no verified output frames recorded',
      scope: 'unavailable',
    };
  }
  if (item.state === 'failed' || item.state === 'rejected' || item.state === 'skipped') {
    return {
      ratio: null,
      label: item.state === 'rejected' ? 'Rejected' : item.state === 'skipped' ? 'Skipped' : 'Failed',
      ariaValueText: item.state === 'rejected'
        ? 'Item rejected during intake'
        : item.state === 'skipped'
          ? 'Skipped — no job created'
          : 'Job failed',
      scope: 'unavailable',
    };
  }
  return {
    ratio: null,
    label: 'Progress total not reported',
    ariaValueText: 'In progress — backend has not reported a completion total',
    scope: 'unavailable',
  };
}

function manifestItemsFromUnknown(raw: unknown): BatchItemView[] {
  if (!Array.isArray(raw)) return [];
  const items: BatchItemView[] = [];
  for (const entry of raw) {
    if (!isRecord(entry)) continue;
    const input = asNonEmptyString(entry.input);
    if (!input || !isBatchItemState(entry.state)) continue;
    items.push({
      input,
      job_id: asNonEmptyString(entry.job_id),
      state: entry.state,
      error: parseApiV2Error(entry.error),
      reason: asNonEmptyString(entry.reason),
      output_path: asNonEmptyString(entry.output_path),
      output_path_verified: entry.state === 'completed' && asNonEmptyString(entry.output_path) !== null,
    });
  }
  return items;
}

function mergeBatchItems(
  existing: BatchItemView[],
  incoming: BatchItemView[],
  batchState?: string,
): BatchItemView[] {
  const byJobId = new Map<string, BatchItemView>();
  const byInput = new Map<string, BatchItemView>();
  for (const item of existing) {
    if (item.job_id) byJobId.set(item.job_id, item);
    byInput.set(item.input, item);
  }
  return incoming.map((next) => {
    const prev = (next.job_id ? byJobId.get(next.job_id) : undefined) ?? byInput.get(next.input);
    if (!prev) return next;
    // Preserve richer job-snapshot / event state when a coarse batch manifest lags behind:
    // - `control_v2_batch(..., 'stop')` writes manifest 'cancelled' before `getJob` resolves 'stopped'.
    // - Active/stopping jobs still read 'queued' in the batch manifest between mutations.
    const preserveStopped = (prev.state === 'stopped' || prev.state === 'stopping') && next.state === 'cancelled';
    const preserveStopTransition = (batchState === 'stopping' || batchState === 'stopped')
      && next.state === 'cancelled'
      && prev.state !== 'cancelled';
    const preserveActive = (ACTIVE_ITEM_STATES.has(prev.state) || TRANSITION_ITEM_STATES.has(prev.state))
      && next.state === 'queued';
    const nextState: BatchItemState = preserveStopped || preserveActive
      ? prev.state
      : preserveStopTransition
        ? (prev.state === 'stopped' ? 'stopped' : 'stopping')
        : next.state;
    const nextStage: StageKey | null = next.stage ?? ITEM_STATE_STAGE_MAP[nextState] ?? prev.stage ?? null;
    const prevStage = prev.stage ?? null;
    const stageChanged = nextStage !== null && prevStage !== null && nextStage !== prevStage;
    const resetSamples = stageChanged || !ACTIVE_ITEM_STATES.has(nextState);
    return recomputeDerivedTelemetry({
      ...prev,
      ...next,
      state: nextState,
      stage: nextStage,
      progress: stageChanged ? null : prev.progress,
      frame_samples: resetSamples ? [] : prev.frame_samples,
      window_samples: resetSamples ? [] : prev.window_samples,
      error: next.error ?? prev.error,
      reason: next.reason ?? prev.reason,
      output_path: next.output_path ?? prev.output_path,
      output_path_verified: nextState === 'completed' && (next.output_path ?? prev.output_path ?? null) !== null,
    });
  });
}

function countsFromItems(items: BatchItemView[], countsObj?: Record<string, number>): { accepted: number; rejected: number } {
  if (countsObj && typeof countsObj === 'object') {
    const rejected = asSafeNonNegativeInt(countsObj.rejected);
    const queued = asSafeNonNegativeInt(countsObj.queued) ?? 0;
    const active = asSafeNonNegativeInt(countsObj.active) ?? 0;
    const paused = asSafeNonNegativeInt(countsObj.paused) ?? 0;
    const stopping = asSafeNonNegativeInt(countsObj.stopping) ?? 0;
    const stopped = asSafeNonNegativeInt(countsObj.stopped) ?? 0;
    const cancelling = asSafeNonNegativeInt(countsObj.cancelling) ?? 0;
    const completed = asSafeNonNegativeInt(countsObj.completed) ?? 0;
    const failed = asSafeNonNegativeInt(countsObj.failed) ?? 0;
    const cancelled = asSafeNonNegativeInt(countsObj.cancelled) ?? 0;
    const skipped = asSafeNonNegativeInt(countsObj.skipped) ?? 0;
    if (rejected !== null) {
      return {
        accepted: queued + active + paused + stopping + stopped + cancelling + completed + failed + cancelled + skipped,
        rejected,
      };
    }
  }
  return {
    accepted: items.filter((item) => item.state !== 'rejected' && item.job_id !== null).length,
    rejected: items.filter((item) => item.state === 'rejected').length,
  };
}

export function createBatchViewFromCreateResponse(
  response: BatchCreateResponse,
  meta: {
    outputRoot?: string | null;
    tempRoot?: string | null;
    outputContainer?: OutputContainer | null;
    subtitleWorkflow?: SubtitleWorkflowSettings | null;
    mode?: BatchSummaryView['mode'];
  } = {},
): BatchSummaryView {
  const items: BatchItemView[] = response.items.map((item) => ({
    input: item.input,
    job_id: item.job_id,
    state: item.state,
    error: item.error,
    reason: item.reason ?? null,
    output_root: meta.outputRoot ?? null,
    temp_root: meta.tempRoot ?? null,
  }));
  const skippedCount = response.skipped_count ?? items.filter((item) => item.state === 'skipped').length;
  return {
    batch_id: response.batch_id,
    state: response.state,
    accepted_count: response.accepted_count,
    rejected_count: response.rejected_count,
    skipped_count: skippedCount,
    event_cursor: 0,
    output_root: meta.outputRoot ?? null,
    temp_root: meta.tempRoot ?? null,
    output_container: meta.outputContainer ?? null,
    subtitle_workflow: meta.subtitleWorkflow ? { ...meta.subtitleWorkflow } : null,
    mode: meta.mode ?? null,
    items,
  };
}

export function mergeBatchSnapshot(
  existing: BatchSummaryView | undefined,
  snapshot: BatchSnapshot,
): BatchSummaryView {
  const nextCursor = asSafeNonNegativeInt(snapshot.event_cursor);
  // Ignore out-of-order HTTP batch snapshots whose batch_seq cursor regresses behind applied state.
  if (existing?.event_cursor !== undefined && nextCursor !== null && nextCursor < existing.event_cursor) {
    return existing;
  }
  const rawItems = snapshot.manifest ?? snapshot.items;
  const parsedIncoming = snapshot.items
    ? snapshot.items.map((item): BatchItemView => ({
        input: item.input,
        job_id: item.job_id,
        state: item.state,
        error: item.error,
        reason: item.reason ?? null,
      }))
    : manifestItemsFromUnknown(rawItems);
  const items = existing ? mergeBatchItems(existing.items, parsedIncoming, snapshot.state) : parsedIncoming;
  const derivedCounts = countsFromItems(items, snapshot.counts);
  const roots = extractRootFromObject(snapshot.output);
  const outputRoot = roots.output_root ?? existing?.output_root ?? null;
  const tempRoot = roots.temp_root ?? existing?.temp_root ?? null;
  const withRoots = items.map((item) => ({
    ...item,
    output_root: item.output_root ?? outputRoot,
    temp_root: item.temp_root ?? tempRoot,
  }));
  const skippedFromCounts = snapshot.counts ? asSafeNonNegativeInt(snapshot.counts.skipped) : null;
  const skippedCount = asSafeNonNegativeInt(snapshot.skipped_count)
    ?? skippedFromCounts
    ?? items.filter((item) => item.state === 'skipped').length;
  return {
    batch_id: snapshot.batch_id,
    state: snapshot.state,
    accepted_count: asSafeNonNegativeInt(snapshot.accepted_count) ?? derivedCounts.accepted,
    rejected_count: asSafeNonNegativeInt(snapshot.rejected_count) ?? derivedCounts.rejected,
    skipped_count: skippedCount,
    settings_revision: snapshot.settings_revision ?? existing?.settings_revision ?? null,
    event_cursor: Math.max(existing?.event_cursor ?? 0, nextCursor ?? 0),
    output_root: outputRoot,
    temp_root: tempRoot,
    output_container: existing?.output_container ?? null,
    subtitle_workflow: existing?.subtitle_workflow ?? null,
    mode: snapshot.mode ?? existing?.mode ?? null,
    created_at: snapshot.created_at ?? existing?.created_at ?? null,
    items: withRoots,
  };
}

export function mergeJobSnapshotIntoBatch(
  batch: BatchSummaryView,
  snapshot: JobSnapshotV2,
): BatchSummaryView {
  if (snapshot.batch_id && snapshot.batch_id !== batch.batch_id) return batch;
  const index = batch.items.findIndex((item) => item.job_id === snapshot.job_id);
  if (index === -1) return batch;

  const existing = batch.items[index]!;
  // `getJob`'s `event_cursor` is strictly a per-job `job_seq`; ignore snapshots that regress behind applied state.
  const incomingJobCursor = asSafeNonNegativeInt(snapshot.event_cursor);
  if (existing.event_cursor !== undefined && incomingJobCursor !== null && incomingJobCursor < existing.event_cursor) {
    return batch;
  }

  const requestOutput = isRecord(snapshot.request) ? extractRootFromObject(snapshot.request.output) : { output_root: null, temp_root: null };
  const outputRoot = requestOutput.output_root ?? existing.output_root ?? batch.output_root ?? null;
  const tempRoot = requestOutput.temp_root ?? existing.temp_root ?? batch.temp_root ?? null;
  const stage: StageKey | null = isStageKey(snapshot.stage)
    ? snapshot.stage
    : ITEM_STATE_STAGE_MAP[snapshot.state] ?? existing.stage ?? null;
  const stageChanged = stage !== null && existing.stage !== null && existing.stage !== undefined && stage !== existing.stage;
  const parsedProgress = isRecord(snapshot.progress) ? parseUpscaleProgressData(snapshot.progress) : null;
  const modelChanged = !stageChanged
    && parsedProgress?.model_id !== null
    && parsedProgress?.model_id !== undefined
    && existing.progress?.model_id !== null
    && existing.progress?.model_id !== undefined
    && parsedProgress.model_id !== existing.progress.model_id;
  const baseProgress = stageChanged || modelChanged ? null : existing.progress;
  const progress: UpscaleProgressSnapshot | null = parsedProgress
    ? {
        job_id: snapshot.job_id,
        model_id: parsedProgress.model_id ?? baseProgress?.model_id ?? null,
        current_frame: parsedProgress.current_frame ?? baseProgress?.current_frame ?? null,
        current_window: parsedProgress.current_window ?? baseProgress?.current_window ?? null,
        completed_windows: parsedProgress.completed_windows ?? baseProgress?.completed_windows ?? null,
        total_windows: parsedProgress.total_windows ?? baseProgress?.total_windows ?? null,
        effective_resolution: parsedProgress.effective_resolution ?? baseProgress?.effective_resolution ?? null,
        effective_device: parsedProgress.effective_device ?? baseProgress?.effective_device ?? null,
      }
    : baseProgress ?? null;

  const incomingParts: JobPartView[] = Array.isArray(snapshot.parts)
    ? snapshot.parts.map(parseJobPart).filter((part): part is JobPartView => part !== null)
    : [];
  const mergedParts = incomingParts.length > 0 ? mergeParts(existing.parts, incomingParts) : existing.parts;

  const readyPartPaths = Array.isArray(snapshot.ready_part_paths)
    ? snapshot.ready_part_paths.filter((p): p is string => typeof p === 'string' && p.trim().length > 0)
    : existing.ready_part_paths;

  const snapshotPartialPath = asNonEmptyString(snapshot.partial_output_path);
  let partialOutput: PartialOutputView | null = existing.partial_output ?? null;
  if (snapshotPartialPath) {
    if (partialOutput && partialOutput.output_path === snapshotPartialPath) {
      // Preserve existing event/snapshot verification metadata when paths match.
      partialOutput = { ...partialOutput };
    } else {
      const committedParts = (mergedParts ?? []).filter((part) => part.state === 'ready' || part.state === 'partial_ready');
      const totalCommittedFrames = committedParts.reduce((sum, part) => sum + (part.frame_count ?? 0), 0);
      partialOutput = {
        output_path: snapshotPartialPath,
        included_part_ids: committedParts.map((part) => part.part_id),
        start_frame: committedParts[0]?.start_frame ?? null,
        end_frame: committedParts[committedParts.length - 1]?.end_frame ?? null,
        first_pts: committedParts[0]?.first_pts ?? null,
        last_pts: committedParts[committedParts.length - 1]?.last_pts ?? null,
        time_base_num: committedParts[committedParts.length - 1]?.time_base_num ?? null,
        time_base_den: committedParts[committedParts.length - 1]?.time_base_den ?? null,
        frame_count: totalCommittedFrames > 0 ? totalCommittedFrames : null,
        // `store.py` only persists `partial_output_path` after `_verify_partial_media` passes,
        // but the snapshot does not include verdict/playable fields — never fabricate them.
        verified: true,
        verification_verdict: null,
        playable: null,
        source: 'snapshot',
      };
    }
  } else if (snapshot.partial_output_path === null) {
    const keepEventPartial = partialOutput?.source === 'event'
      && (incomingJobCursor === null || existing.event_cursor === undefined || incomingJobCursor <= existing.event_cursor);
    if (!keepEventPartial) {
      partialOutput = null;
    }
  }

  const timestampMs = parseTimestampMs(snapshot.updated_at);
  let frameSamples = stageChanged || modelChanged ? [] : existing.frame_samples;
  let windowSamples = stageChanged || modelChanged ? [] : existing.window_samples;
  const stateReset = existing.state !== snapshot.state && !ACTIVE_ITEM_STATES.has(snapshot.state);
  if (stateReset) {
    frameSamples = [];
    windowSamples = [];
  } else if (timestampMs !== null && ACTIVE_ITEM_STATES.has(snapshot.state)) {
    if (progress?.current_frame !== null && progress?.current_frame !== undefined) {
      frameSamples = appendSample(frameSamples, {
        timestampMs,
        value: progress.current_frame,
        unit: 'frames',
        stage,
        modelId: progress.model_id ?? null,
      });
    }
    if (progress?.completed_windows !== null && progress?.completed_windows !== undefined) {
      windowSamples = appendSample(windowSamples, {
        timestampMs,
        value: progress.completed_windows,
        unit: 'windows',
        stage,
        modelId: progress.model_id ?? null,
      });
    }
  }

  const resumeEligible = typeof snapshot.resume_eligible === 'boolean'
    ? snapshot.resume_eligible
    : existing.resume_eligible ?? null;

  let stoppedSummary = existing.stopped_summary ?? null;
  if (snapshot.state === 'stopped') {
    const allParts = mergedParts ?? [];
    const readyPartIds = allParts.filter((part) => part.state === 'ready').map((part) => part.part_id);
    const partialReadyPartIds = allParts.filter((part) => part.state === 'partial_ready').map((part) => part.part_id);
    stoppedSummary = {
      ready_part_ids: stoppedSummary?.ready_part_ids.length ? stoppedSummary.ready_part_ids : readyPartIds,
      partial_ready_part_ids: stoppedSummary?.partial_ready_part_ids.length ? stoppedSummary.partial_ready_part_ids : partialReadyPartIds,
      partial_output_path: snapshotPartialPath ?? stoppedSummary?.partial_output_path ?? null,
      resume_eligible: resumeEligible,
      assembly_error: stoppedSummary?.assembly_error ?? null,
      last_committed_frame: stoppedSummary?.last_committed_frame ?? null,
      last_committed_pts: stoppedSummary?.last_committed_pts ?? null,
      draining: false,
      // Never invent `server_completed_percent` in polling mode.
      server_completed_percent: stoppedSummary?.server_completed_percent ?? null,
    };
  }

  const nextOutputPath = asNonEmptyString(snapshot.output_path) ?? existing.output_path ?? null;
  const nextJobCursor = incomingJobCursor !== null
    ? Math.max(existing.event_cursor ?? 0, incomingJobCursor)
    : existing.event_cursor;
  const updatedItem = recomputeDerivedTelemetry({
    ...existing,
    state: snapshot.state,
    stage,
    stages: parseStageRuns(snapshot.stages) ?? existing.stages,
    output_path: nextOutputPath,
    output_path_verified: snapshot.state === 'completed' && nextOutputPath !== null,
    output_root: outputRoot,
    temp_root: tempRoot,
    requested_action: asNonEmptyString(snapshot.requested_action),
    resume_eligible: resumeEligible,
    ...(nextJobCursor !== undefined ? { event_cursor: nextJobCursor } : {}),
    error: snapshot.error === undefined ? existing.error : snapshot.error,
    progress,
    parts: mergedParts,
    ready_part_paths: readyPartPaths,
    partial_output: partialOutput,
    stopped_summary: stoppedSummary,
    total_frames_planned: parseTotalFramesFromSegmentPlan(snapshot.segment_plan) ?? existing.total_frames_planned ?? null,
    frame_samples: frameSamples,
    window_samples: windowSamples,
    updated_at: snapshot.updated_at ?? existing.updated_at ?? null,
  }, timestampMs);

  const nextItems = [...batch.items];
  nextItems[index] = updatedItem;
  return {
    ...batch,
    items: nextItems,
  };
}

/**
 * Apply a validated API v2 WebSocket event to its owning batch ONLY.
 * Returns the original map reference when the event is stale, invalid, unparseable,
 * or targets an unknown batch/job — guaranteeing strict sibling-batch isolation and
 * cursor monotonicity without permanently skipping unapplied events.
 */
export function applyApiV2EventToBatches(
  batchesById: Record<string, BatchSummaryView>,
  event: ApiV2EventEnvelope,
): Record<string, BatchSummaryView> {
  if (!isRecord(event.data)) return batchesById;
  const data = event.data;

  const seq = asSafePositiveInt(event.seq);
  const batchSeq = asSafePositiveInt(event.batch_seq);
  if (seq === null || batchSeq === null || seq !== batchSeq) {
    return batchesById;
  }

  const targetBatchId = asNonEmptyString(event.batch_id)
    ?? asNonEmptyString(data.batch_id)
    ?? (event.job_id ? findBatchIdForJob(batchesById, event.job_id) : null);
  if (!targetBatchId) return batchesById;

  const batch = batchesById[targetBatchId];
  if (!batch) return batchesById;

  const currentCursor = batch.event_cursor ?? 0;
  if (batchSeq <= currentCursor) {
    return batchesById;
  }

  let nextBatch: BatchSummaryView = batch;
  let applied = false;
  const eventTs = parseTimestampMs(event.at);
  const dataJobId = asNonEmptyString(event.job_id) ?? asNonEmptyString(data.job_id);
  const jobSeq = asSafePositiveInt(event.job_seq);

  switch (event.type) {
    case 'batch.snapshot': {
      const nextState = asNonEmptyString(data.state) ?? batch.state;
      const manifestItems = manifestItemsFromUnknown(data.manifest ?? data.items);
      const rawCounts = isRecord(data.counts)
        ? (data.counts as Record<string, number>)
        : undefined;
      const explicitSkipped = asSafeNonNegativeInt(data.skipped_count);
      if (
        !asNonEmptyString(data.state)
        && manifestItems.length === 0
        && !rawCounts
        && !asNonEmptyString(data.batch_id)
        && explicitSkipped === null
      ) {
        break;
      }
      const nextItems = manifestItems.length > 0 ? mergeBatchItems(batch.items, manifestItems, nextState) : batch.items;
      const counts = countsFromItems(nextItems, rawCounts);
      const skippedFromCounts = rawCounts ? asSafeNonNegativeInt(rawCounts.skipped) : null;
      const skippedCount = explicitSkipped
        ?? skippedFromCounts
        ?? (manifestItems.length > 0
          ? nextItems.filter((item) => item.state === 'skipped').length
          : batch.skipped_count ?? 0);
      nextBatch = {
        ...batch,
        state: nextState,
        settings_revision: asSafeNonNegativeInt(data.settings_revision) ?? batch.settings_revision ?? null,
        accepted_count: asSafeNonNegativeInt(data.accepted_count) ?? counts.accepted,
        rejected_count: asSafeNonNegativeInt(data.rejected_count) ?? counts.rejected,
        skipped_count: skippedCount,
        items: nextItems,
      };
      applied = true;
      break;
    }

    case 'batch.item': {
      const input = asNonEmptyString(data.input);
      const state = data.state;
      if (input && isBatchItemState(state)) {
        const incoming: BatchItemView = {
          input,
          job_id: dataJobId,
          state,
          error: parseApiV2Error(data.error),
          reason: asNonEmptyString(data.reason),
          output_path: asNonEmptyString(data.output_path),
        };
        const prevItem = batch.items.find(
          (item) => (incoming.job_id && item.job_id === incoming.job_id) || item.input === incoming.input,
        );
        // mergeBatchItems(items, [incoming]) returns only the merged incoming row, so
        // replace prevItem in place and keep every sibling row of the batch.
        const merged = prevItem
          ? mergeBatchItems(batch.items, [incoming], batch.state)[0]
          : undefined;
        const nextItems = merged && prevItem
          ? batch.items.map((it) => (it === prevItem ? merged : it))
          : [...batch.items, incoming];
        const itemSkippedCount = nextItems.filter((item) => item.state === 'skipped').length;
        const wasSkipped = prevItem?.state === 'skipped';
        const isSkipped = state === 'skipped';
        const nextSkippedCount = isSkipped && !wasSkipped
          ? Math.max(itemSkippedCount, batch.skipped_count ?? 0)
          : wasSkipped && !isSkipped
            ? Math.max(itemSkippedCount, Math.max(0, (batch.skipped_count ?? 0) - 1))
            : batch.skipped_count ?? itemSkippedCount;
        nextBatch = {
          ...batch,
          items: nextItems,
          skipped_count: nextSkippedCount,
        };
        applied = true;
      }
      break;
    }

    case 'job.snapshot': {
      const rawJobId = dataJobId;
      const rawState = data.state;
      if (rawJobId && isBatchItemState(rawState)) {
        const existingItem = batch.items.find((item) => item.job_id === rawJobId);
        if (!existingItem) break;
        const incomingJobCursor = asSafeNonNegativeInt(data.event_cursor) ?? jobSeq;
        if (existingItem.event_cursor !== undefined && incomingJobCursor !== null && incomingJobCursor < existingItem.event_cursor) {
          break;
        }
        nextBatch = mergeJobSnapshotIntoBatch(batch, {
          ...data,
          job_id: rawJobId,
          batch_id: targetBatchId,
          state: rawState,
          ...(incomingJobCursor !== null ? { event_cursor: incomingJobCursor } : {}),
        });
        applied = true;
      }
      break;
    }

    case 'job.state': {
      if (dataJobId && isBatchItemState(data.state) && hasJobInBatch(batch, dataJobId)) {
        const nextState = data.state;
        nextBatch = updateJobItem(batch, dataJobId, (item) => {
          const nextStage = ITEM_STATE_STAGE_MAP[nextState] ?? item.stage ?? null;
          const stageChanged = nextStage !== null && item.stage !== null && item.stage !== undefined && nextStage !== item.stage;
          const resetSamples = stageChanged || !ACTIVE_ITEM_STATES.has(nextState);
          const nextJobCursor = jobSeq !== null ? Math.max(item.event_cursor ?? 0, jobSeq) : item.event_cursor;
          return recomputeDerivedTelemetry({
            ...item,
            state: nextState,
            stage: nextStage,
            progress: stageChanged ? null : item.progress,
            requested_action: nextState === 'paused' || nextState === 'queued' || nextState === 'completed' || nextState === 'stopped'
              ? null
              : item.requested_action,
            output_path_verified: nextState === 'completed' && Boolean(item.output_path),
            ...(nextJobCursor !== undefined ? { event_cursor: nextJobCursor } : {}),
            frame_samples: resetSamples ? [] : item.frame_samples,
            window_samples: resetSamples ? [] : item.window_samples,
            updated_at: event.at,
          }, eventTs);
        });
        applied = true;
      }
      break;
    }

    case 'upscale.progress': {
      const parsed = parseUpscaleProgressData(data);
      const jobId = dataJobId ?? parsed.job_id;
      if (jobId && hasJobInBatch(batch, jobId)) {
        nextBatch = updateJobItem(batch, jobId, (item) => {
          const stageChanged = item.stage !== null && item.stage !== undefined && item.stage !== 'upscale';
          const modelChanged = !stageChanged
            && parsed.model_id !== null
            && item.progress?.model_id !== null
            && item.progress?.model_id !== undefined
            && parsed.model_id !== item.progress.model_id;
          const baseProgress = stageChanged || modelChanged ? null : item.progress;
          const nextProgress: UpscaleProgressSnapshot = {
            job_id: jobId,
            model_id: parsed.model_id ?? baseProgress?.model_id ?? null,
            current_frame: parsed.current_frame ?? baseProgress?.current_frame ?? null,
            current_window: parsed.current_window ?? baseProgress?.current_window ?? null,
            completed_windows: parsed.completed_windows ?? baseProgress?.completed_windows ?? null,
            total_windows: parsed.total_windows ?? baseProgress?.total_windows ?? null,
            effective_resolution: parsed.effective_resolution ?? baseProgress?.effective_resolution ?? null,
            effective_device: parsed.effective_device ?? baseProgress?.effective_device ?? null,
          };
          let frameSamples = stageChanged || modelChanged ? [] : item.frame_samples;
          let windowSamples = stageChanged || modelChanged ? [] : item.window_samples;
          if (eventTs !== null) {
            if (parsed.current_frame !== null) {
              frameSamples = appendSample(frameSamples, {
                timestampMs: eventTs,
                value: parsed.current_frame,
                unit: 'frames',
                stage: 'upscale',
                modelId: nextProgress.model_id ?? null,
              });
            }
            if (parsed.completed_windows !== null) {
              windowSamples = appendSample(windowSamples, {
                timestampMs: eventTs,
                value: parsed.completed_windows,
                unit: 'windows',
                stage: 'upscale',
                modelId: nextProgress.model_id ?? null,
              });
            }
          }
          const nextJobCursor = jobSeq !== null ? Math.max(item.event_cursor ?? 0, jobSeq) : item.event_cursor;
          return recomputeDerivedTelemetry({
            ...item,
            stage: 'upscale',
            progress: nextProgress,
            ...(nextJobCursor !== undefined ? { event_cursor: nextJobCursor } : {}),
            frame_samples: frameSamples,
            window_samples: windowSamples,
            updated_at: event.at,
          }, eventTs);
        });
        applied = true;
      }
      break;
    }

    case 'upscale.profile': {
      const parsed = parseUpscaleProfileData(data);
      const jobId = dataJobId ?? parsed.job_id;
      if (jobId && hasJobInBatch(batch, jobId)) {
        nextBatch = updateJobItem(batch, jobId, (item) => {
          const nextJobCursor = jobSeq !== null ? Math.max(item.event_cursor ?? 0, jobSeq) : item.event_cursor;
          return {
            ...item,
            profile: {
              model_id: parsed.model_id ?? item.profile?.model_id ?? null,
              vram_bytes: parsed.vram_bytes ?? item.profile?.vram_bytes ?? null,
              ram_bytes: parsed.ram_bytes ?? item.profile?.ram_bytes ?? null,
              elapsed_seconds: parsed.elapsed_seconds ?? item.profile?.elapsed_seconds ?? null,
              selected_device: parsed.selected_device ?? item.profile?.selected_device ?? null,
              device_rationale: parsed.device_rationale ?? item.profile?.device_rationale ?? null,
            },
            ...(nextJobCursor !== undefined ? { event_cursor: nextJobCursor } : {}),
            updated_at: event.at,
          };
        });
        applied = true;
      }
      break;
    }

    case 'output_verification.result': {
      const parsed = parseOutputVerificationData(data);
      const jobId = dataJobId ?? parsed?.job_id ?? null;
      if (parsed && jobId && hasJobInBatch(batch, jobId)) {
        nextBatch = updateJobItem(batch, jobId, (item) => {
          const nextJobCursor = jobSeq !== null ? Math.max(item.event_cursor ?? 0, jobSeq) : item.event_cursor;
          return {
            ...item,
            output_verification: {
              verdict: parsed.verdict,
              checks: parsed.checks,
            },
            ...(nextJobCursor !== undefined ? { event_cursor: nextJobCursor } : {}),
            updated_at: event.at,
          };
        });
        applied = true;
      }
      break;
    }

    case 'part.progress': {
      const parsed = parsePartProgressData(data);
      const jobId = dataJobId ?? parsed?.job_id ?? null;
      if (parsed && jobId && hasJobInBatch(batch, jobId)) {
        nextBatch = updateJobItem(batch, jobId, (item) => {
          const prevParts = item.parts ?? [];
          const exists = prevParts.some((part) => part.part_id === parsed.part_id);
          const nextParts = exists
            ? prevParts.map((part) => part.part_id === parsed.part_id
                ? {
                    ...part,
                    state: parsed.state ?? part.state,
                    current_frame: parsed.current_frame ?? part.current_frame,
                    progress: parsed.progress ?? part.progress,
                  }
                : part)
            : prevParts;
          const nextJobCursor = jobSeq !== null ? Math.max(item.event_cursor ?? 0, jobSeq) : item.event_cursor;
          return {
            ...item,
            parts: nextParts,
            ...(nextJobCursor !== undefined ? { event_cursor: nextJobCursor } : {}),
            updated_at: event.at,
          };
        });
        applied = true;
      }
      break;
    }

    case 'part.ready': {
      const parsed = parsePartReadyData(data);
      const jobId = dataJobId ?? parsed?.job_id ?? null;
      if (parsed && jobId && hasJobInBatch(batch, jobId)) {
        nextBatch = updateJobItem(batch, jobId, (item) => {
          const partView: JobPartView = {
            part_id: parsed.part_id,
            job_id: jobId,
            part_index: parsed.part_index,
            start_frame: parsed.start_frame,
            end_frame: parsed.end_frame,
            first_pts: parsed.first_pts,
            last_pts: parsed.last_pts,
            time_base_num: parsed.time_base_num,
            time_base_den: parsed.time_base_den,
            engine_context_start: parsed.engine_context_start,
            engine_context_end: parsed.engine_context_end,
            state: parsed.state,
            output_relpath: parsed.output_relpath,
            sha256: parsed.sha256,
            frame_count: parsed.frame_count,
            verification_result: parsed.verification_result,
            failure_details: null,
          };
          const nextParts = mergeParts(item.parts, [partView]);
          const nextPaths = nextParts
            .filter((part) => part.state === 'ready' || part.state === 'partial_ready')
            .map((part) => part.output_relpath);
          const nextJobCursor = jobSeq !== null ? Math.max(item.event_cursor ?? 0, jobSeq) : item.event_cursor;
          return {
            ...item,
            parts: nextParts,
            ready_part_paths: nextPaths,
            ...(nextJobCursor !== undefined ? { event_cursor: nextJobCursor } : {}),
            updated_at: event.at,
          };
        });
        applied = true;
      }
      break;
    }

    case 'output.partial_ready': {
      const parsed = parsePartialOutputReadyData(data);
      const jobId = dataJobId ?? parsed?.job_id ?? null;
      if (parsed && jobId && hasJobInBatch(batch, jobId)) {
        const verified = parsed.verification_verdict === 'pass' && parsed.playable !== false;
        nextBatch = updateJobItem(batch, jobId, (item) => {
          const nextJobCursor = jobSeq !== null ? Math.max(item.event_cursor ?? 0, jobSeq) : item.event_cursor;
          return {
            ...item,
            partial_output: {
              output_path: parsed.output_path,
              included_part_ids: parsed.included_part_ids,
              start_frame: parsed.start_frame,
              end_frame: parsed.end_frame,
              first_pts: parsed.first_pts,
              last_pts: parsed.last_pts,
              time_base_num: parsed.time_base_num,
              time_base_den: parsed.time_base_den,
              frame_count: parsed.frame_count,
              verified,
              verification_verdict: parsed.verification_verdict,
              playable: parsed.playable,
              source: 'event',
            },
            ...(nextJobCursor !== undefined ? { event_cursor: nextJobCursor } : {}),
            updated_at: event.at,
          };
        });
        applied = true;
      }
      break;
    }

    case 'job.stopping': {
      const parsed = parseJobStoppingData(data);
      const jobId = dataJobId ?? parsed.job_id;
      if (jobId && hasJobInBatch(batch, jobId)) {
        nextBatch = updateJobItem(batch, jobId, (item) => {
          const nextJobCursor = jobSeq !== null ? Math.max(item.event_cursor ?? 0, jobSeq) : item.event_cursor;
          return recomputeDerivedTelemetry({
            ...item,
            state: 'stopping',
            requested_action: 'stop',
            ...(nextJobCursor !== undefined ? { event_cursor: nextJobCursor } : {}),
            stopped_summary: {
              ready_part_ids: item.stopped_summary?.ready_part_ids ?? [],
              partial_ready_part_ids: item.stopped_summary?.partial_ready_part_ids ?? [],
              partial_output_path: item.stopped_summary?.partial_output_path ?? null,
              resume_eligible: item.resume_eligible ?? null,
              assembly_error: item.stopped_summary?.assembly_error ?? null,
              last_committed_frame: parsed.last_committed_frame,
              last_committed_pts: parsed.last_committed_pts,
              draining: parsed.draining,
              server_completed_percent: null,
            },
            updated_at: event.at,
          });
        });
        applied = true;
      }
      break;
    }

    case 'job.stopped': {
      const parsed = parseJobStoppedData(data);
      const jobId = dataJobId ?? parsed.job_id;
      if (jobId && hasJobInBatch(batch, jobId)) {
        nextBatch = updateJobItem(batch, jobId, (item) => {
          const nextJobCursor = jobSeq !== null ? Math.max(item.event_cursor ?? 0, jobSeq) : item.event_cursor;
          return recomputeDerivedTelemetry({
            ...item,
            state: 'stopped',
            requested_action: null,
            resume_eligible: parsed.resume_eligible,
            ...(nextJobCursor !== undefined ? { event_cursor: nextJobCursor } : {}),
            frame_samples: [],
            window_samples: [],
            stopped_summary: {
              ready_part_ids: parsed.ready_part_ids,
              partial_ready_part_ids: parsed.partial_ready_part_ids,
              partial_output_path: parsed.partial_output_path,
              resume_eligible: parsed.resume_eligible,
              assembly_error: parsed.assembly_error,
              last_committed_frame: item.stopped_summary?.last_committed_frame ?? null,
              last_committed_pts: item.stopped_summary?.last_committed_pts ?? null,
              draining: false,
              // Only preserve server_completed_percent when frame totals actually exist (never show a fabricated 0%).
              server_completed_percent: item.total_frames_planned !== null && item.total_frames_planned !== undefined && item.total_frames_planned > 0
                ? parsed.completed_percent
                : null,
            },
            updated_at: event.at,
          });
        });
        applied = true;
      }
      break;
    }
  }

  if (!applied) {
    return batchesById;
  }

  return {
    ...batchesById,
    [targetBatchId]: {
      ...nextBatch,
      event_cursor: Math.max(currentCursor, batchSeq),
    },
  };
}

function hasJobInBatch(batch: BatchSummaryView, jobId: string): boolean {
  return batch.items.some((item) => item.job_id === jobId);
}

function updateJobItem(
  batch: BatchSummaryView,
  jobId: string,
  updater: (item: BatchItemView) => BatchItemView,
): BatchSummaryView {
  const index = batch.items.findIndex((item) => item.job_id === jobId);
  if (index === -1) return batch;
  const nextItems = [...batch.items];
  nextItems[index] = updater(nextItems[index]!);
  return {
    ...batch,
    items: nextItems,
  };
}

function findBatchIdForJob(
  batchesById: Record<string, BatchSummaryView>,
  jobId: string,
): string | null {
  for (const [batchId, batch] of Object.entries(batchesById)) {
    if (batch.items.some((item) => item.job_id === jobId)) return batchId;
  }
  return null;
}

export function batchHasActiveWork(batch: BatchSummaryView): boolean {
  if (batch.state === 'stopping') return true;
  if (batch.items.length === 0) {
    return !BATCH_NON_STOPPABLE_STATES.has(batch.state) && batch.state !== 'paused';
  }
  if (batch.state === 'queued' || batch.state === 'paused' || BATCH_NON_STOPPABLE_STATES.has(batch.state)) {
    return batch.items.some(
      (item) => item.job_id !== null && !TERMINAL_ITEM_STATES.has(item.state) && item.state !== 'stopped' && item.state !== 'paused',
    );
  }
  return true;
}

export function formatCount(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  return new Intl.NumberFormat(undefined, { maximumFractionDigits: 0 }).format(value);
}

export function formatDuration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds) || seconds < 0) return '—';
  const whole = Math.floor(seconds);
  const hours = Math.floor(whole / 3600);
  const minutes = Math.floor((whole % 3600) / 60);
  const rem = whole % 60;
  if (hours > 0) return `${hours}h ${minutes}m`;
  if (minutes > 0) return `${minutes}m ${rem}s`;
  return `${rem}s`;
}

export function formatThroughput(throughput: ObservedThroughput | null | undefined): string {
  if (!throughput || !Number.isFinite(throughput.value) || throughput.value <= 0) return '—';
  const formatted = new Intl.NumberFormat(undefined, { maximumFractionDigits: 2 }).format(throughput.value);
  return `${formatted} ${throughput.unit}`;
}

export function formatBytes(bytes: number | null | undefined): string {
  const safe = asFiniteNonNegative(bytes);
  if (safe === null) return '—';
  const gib = safe / (1024 ** 3);
  if (gib >= 1) return `${gib.toFixed(1)} GiB`;
  const mib = safe / (1024 ** 2);
  if (mib >= 1) return `${mib.toFixed(0)} MiB`;
  return `${Math.round(safe / 1024)} KiB`;
}
