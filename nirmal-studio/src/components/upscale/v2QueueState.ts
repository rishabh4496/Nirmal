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
} from '../../lib/upscaleApiV2';
import type {
  BatchItemState,
  BatchItemView,
  BatchSummaryView,
  JobPartView,
  JobStageView,
  ObservedEta,
  ObservedThroughput,
  PartialOutputView,
  ProgressMeasurement,
  StageKey,
  StageRunState,
  TelemetrySample,
  UpscaleProgressSnapshot,
} from './types';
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
} from './v2StreamContract';

export const MIN_THROUGHPUT_SAMPLES = 2;
export const MIN_THROUGHPUT_SPAN_SECONDS = 0.25;
export const MIN_ETA_SAMPLES = 3;
export const MIN_ETA_SPAN_SECONDS = 5;
export const MAX_TELEMETRY_SAMPLES = 24;

export const TERMINAL_ITEM_STATES = new Set<BatchItemState>([
  'rejected',
  'completed',
  'failed',
  'cancelled',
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
]);

export const BATCH_NON_STOPPABLE_STATES = new Set([
  'stopping',
  'stopped',
  'completed',
  'failed',
  'cancelled',
]);

const STAGE_RUN_STATES = new Set<string>(['queued', 'running', 'paused', 'completed', 'failed', 'skipped']);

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
): TelemetrySample[] {
  const base = existing ?? [];
  const last = base[base.length - 1];
  // Reset window when stage/model changes or counter regresses (e.g. new run after resume/retry).
  if (last && (last.stage !== next.stage || last.modelId !== next.modelId || last.unit !== next.unit || next.value < last.value)) {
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

function recomputeDerivedTelemetry(item: BatchItemView): BatchItemView {
  if (!ACTIVE_ITEM_STATES.has(item.state)) {
    return {
      ...item,
      observed_throughput: null,
      observed_eta: null,
    };
  }

  const frameRate = computeRate(item.frame_samples, MIN_THROUGHPUT_SAMPLES, MIN_THROUGHPUT_SPAN_SECONDS);
  const windowRate = computeRate(item.window_samples, MIN_THROUGHPUT_SAMPLES, MIN_THROUGHPUT_SPAN_SECONDS);

  let observedThroughput: ObservedThroughput | null = null;
  if (frameRate) {
    observedThroughput = {
      value: frameRate.rate,
      unit: 'frames/s',
      sampleCount: frameRate.sampleCount,
      spanSeconds: frameRate.spanSeconds,
    };
  } else if (windowRate) {
    observedThroughput = {
      value: windowRate.rate,
      unit: 'windows/s',
      sampleCount: windowRate.sampleCount,
      spanSeconds: windowRate.spanSeconds,
    };
  }

  let observedEta: ObservedEta | null = null;
  const totalWindows = asSafePositiveInt(item.progress?.total_windows);
  const completedWindows = asSafeNonNegativeInt(item.progress?.completed_windows);
  const totalFrames = asSafePositiveInt(item.total_frames_planned);
  const currentFrame = asSafeNonNegativeInt(item.progress?.current_frame);

  // Prefer window-based ETA when backend explicitly reports completed & total windows.
  if (totalWindows !== null && completedWindows !== null && completedWindows <= totalWindows) {
    const etaRate = computeRate(item.window_samples, MIN_ETA_SAMPLES, MIN_ETA_SPAN_SECONDS);
    if (etaRate) {
      const remaining = Math.max(0, totalWindows - completedWindows);
      observedEta = {
        seconds: remaining / etaRate.rate,
        sampleCount: etaRate.sampleCount,
        spanSeconds: etaRate.spanSeconds,
        basis: 'windows',
      };
    }
  }
  if (!observedEta && totalFrames !== null && currentFrame !== null && currentFrame <= totalFrames) {
    const etaRate = computeRate(item.frame_samples, MIN_ETA_SAMPLES, MIN_ETA_SPAN_SECONDS);
    if (etaRate) {
      const remaining = Math.max(0, totalFrames - currentFrame);
      observedEta = {
        seconds: remaining / etaRate.rate,
        sampleCount: etaRate.sampleCount,
        spanSeconds: etaRate.spanSeconds,
        basis: 'frames',
      };
    }
  }

  return {
    ...item,
    observed_throughput: observedThroughput,
    observed_eta: observedEta,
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
  if (item.state === 'failed' || item.state === 'rejected') {
    return {
      ratio: null,
      label: item.state === 'rejected' ? 'Rejected' : 'Failed',
      ariaValueText: item.state === 'rejected' ? 'Item rejected during intake' : 'Job failed',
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
      output_path: asNonEmptyString(entry.output_path),
      output_path_verified: entry.state === 'completed' && asNonEmptyString(entry.output_path) !== null,
    });
  }
  return items;
}

function mergeBatchItems(existing: BatchItemView[], incoming: BatchItemView[]): BatchItemView[] {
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
    // - `control_v2_batch(..., 'stop')` writes manifest 'cancelled' for a 'stopped' job.
    // - Active/stopping jobs still read 'queued' in the batch manifest between mutations.
    const preserveStopped = prev.state === 'stopped' && next.state === 'cancelled';
    const preserveActive = (ACTIVE_ITEM_STATES.has(prev.state) || TRANSITION_ITEM_STATES.has(prev.state))
      && next.state === 'queued';
    const nextState = preserveStopped || preserveActive ? prev.state : next.state;
    return recomputeDerivedTelemetry({
      ...prev,
      ...next,
      state: nextState,
      error: next.error ?? prev.error,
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
    const completed = asSafeNonNegativeInt(countsObj.completed) ?? 0;
    const failed = asSafeNonNegativeInt(countsObj.failed) ?? 0;
    const cancelled = asSafeNonNegativeInt(countsObj.cancelled) ?? 0;
    if (rejected !== null) {
      return {
        accepted: queued + active + completed + failed + cancelled,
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
  meta: { outputRoot?: string | null; tempRoot?: string | null; mode?: BatchSummaryView['mode'] } = {},
): BatchSummaryView {
  const items: BatchItemView[] = response.items.map((item) => ({
    input: item.input,
    job_id: item.job_id,
    state: item.state,
    error: item.error,
    output_root: meta.outputRoot ?? null,
    temp_root: meta.tempRoot ?? null,
  }));
  return {
    batch_id: response.batch_id,
    state: response.state,
    accepted_count: response.accepted_count,
    rejected_count: response.rejected_count,
    output_root: meta.outputRoot ?? null,
    temp_root: meta.tempRoot ?? null,
    mode: meta.mode ?? null,
    items,
  };
}

export function mergeBatchSnapshot(
  existing: BatchSummaryView | undefined,
  snapshot: BatchSnapshot,
): BatchSummaryView {
  const rawItems = snapshot.manifest ?? snapshot.items;
  const parsedIncoming = snapshot.items
    ? snapshot.items.map((item): BatchItemView => ({
        input: item.input,
        job_id: item.job_id,
        state: item.state,
        error: item.error,
      }))
    : manifestItemsFromUnknown(rawItems);
  const items = existing ? mergeBatchItems(existing.items, parsedIncoming) : parsedIncoming;
  const derivedCounts = countsFromItems(items, snapshot.counts);
  const roots = extractRootFromObject(snapshot.output);
  const outputRoot = roots.output_root ?? existing?.output_root ?? null;
  const tempRoot = roots.temp_root ?? existing?.temp_root ?? null;
  const withRoots = items.map((item) => ({
    ...item,
    output_root: item.output_root ?? outputRoot,
    temp_root: item.temp_root ?? tempRoot,
  }));
  const nextCursor = asSafeNonNegativeInt(snapshot.event_cursor);
  return {
    batch_id: snapshot.batch_id,
    state: snapshot.state,
    accepted_count: asSafeNonNegativeInt(snapshot.accepted_count) ?? derivedCounts.accepted,
    rejected_count: asSafeNonNegativeInt(snapshot.rejected_count) ?? derivedCounts.rejected,
    settings_revision: snapshot.settings_revision ?? existing?.settings_revision ?? null,
    event_cursor: Math.max(existing?.event_cursor ?? 0, nextCursor ?? 0),
    output_root: outputRoot,
    temp_root: tempRoot,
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
  const requestOutput = isRecord(snapshot.request) ? extractRootFromObject(snapshot.request.output) : { output_root: null, temp_root: null };
  const outputRoot = requestOutput.output_root ?? existing.output_root ?? batch.output_root ?? null;
  const tempRoot = requestOutput.temp_root ?? existing.temp_root ?? batch.temp_root ?? null;
  const parsedProgress = isRecord(snapshot.progress) ? parseUpscaleProgressData(snapshot.progress) : null;
  const progress: UpscaleProgressSnapshot | null = parsedProgress
    ? {
        job_id: snapshot.job_id,
        model_id: parsedProgress.model_id ?? existing.progress?.model_id ?? null,
        current_frame: parsedProgress.current_frame ?? existing.progress?.current_frame ?? null,
        current_window: parsedProgress.current_window ?? existing.progress?.current_window ?? null,
        completed_windows: parsedProgress.completed_windows ?? existing.progress?.completed_windows ?? null,
        total_windows: parsedProgress.total_windows ?? existing.progress?.total_windows ?? null,
        effective_resolution: parsedProgress.effective_resolution ?? existing.progress?.effective_resolution ?? null,
        effective_device: parsedProgress.effective_device ?? existing.progress?.effective_device ?? null,
      }
    : existing.progress ?? null;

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
      partialOutput = { ...partialOutput, verified: true };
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
        // `store.py` only persists `partial_output_path` after `_verify_partial_media` passes.
        verified: true,
        verification_verdict: 'pass',
        playable: true,
        source: 'snapshot',
      };
    }
  } else if (snapshot.partial_output_path === null) {
    partialOutput = null;
  }

  const stage: StageKey | null = isStageKey(snapshot.stage) ? snapshot.stage : existing.stage ?? null;
  const timestampMs = parseTimestampMs(snapshot.updated_at);
  let frameSamples = existing.frame_samples;
  let windowSamples = existing.window_samples;
  const stateReset = existing.state !== snapshot.state && (snapshot.state === 'paused' || snapshot.state === 'stopped' || snapshot.state === 'queued');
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

  const nextOutputPath = asNonEmptyString(snapshot.output_path) ?? existing.output_path ?? null;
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
    resume_eligible: typeof snapshot.resume_eligible === 'boolean' ? snapshot.resume_eligible : existing.resume_eligible,
    error: snapshot.error === undefined ? existing.error : snapshot.error,
    progress,
    parts: mergedParts,
    ready_part_paths: readyPartPaths,
    partial_output: partialOutput,
    total_frames_planned: parseTotalFramesFromSegmentPlan(snapshot.segment_plan) ?? existing.total_frames_planned ?? null,
    frame_samples: frameSamples,
    window_samples: windowSamples,
    updated_at: snapshot.updated_at ?? existing.updated_at ?? null,
  });

  const nextItems = [...batch.items];
  nextItems[index] = updatedItem;
  return {
    ...batch,
    items: nextItems,
  };
}

/**
 * Apply a validated API v2 WebSocket event to its owning batch ONLY.
 * Returns the original map reference when the event is stale or unrelated,
 * guaranteeing strict sibling-batch isolation.
 */
export function applyApiV2EventToBatches(
  batchesById: Record<string, BatchSummaryView>,
  event: ApiV2EventEnvelope,
): Record<string, BatchSummaryView> {
  const targetBatchId = event.batch_id
    ?? asNonEmptyString(event.data.batch_id)
    ?? (event.job_id ? findBatchIdForJob(batchesById, event.job_id) : null);
  if (!targetBatchId) return batchesById;

  const batch = batchesById[targetBatchId];
  if (!batch) return batchesById;

  const currentCursor = batch.event_cursor ?? 0;
  if (event.seq > 0 && event.seq <= currentCursor) {
    return batchesById;
  }

  let nextBatch: BatchSummaryView = {
    ...batch,
    event_cursor: Math.max(currentCursor, event.seq),
  };
  const eventTs = parseTimestampMs(event.at);
  const dataJobId = event.job_id ?? asNonEmptyString(event.data.job_id);

  switch (event.type) {
    case 'batch.snapshot': {
      const nextState = asNonEmptyString(event.data.state) ?? batch.state;
      const manifestItems = manifestItemsFromUnknown(event.data.manifest ?? event.data.items);
      const nextItems = manifestItems.length > 0 ? mergeBatchItems(batch.items, manifestItems) : batch.items;
      const rawCounts = isRecord(event.data.counts)
        ? (event.data.counts as Record<string, number>)
        : undefined;
      const counts = countsFromItems(nextItems, rawCounts);
      nextBatch = {
        ...nextBatch,
        state: nextState,
        settings_revision: asSafeNonNegativeInt(event.data.settings_revision) ?? batch.settings_revision ?? null,
        accepted_count: asSafeNonNegativeInt(event.data.accepted_count) ?? counts.accepted,
        rejected_count: asSafeNonNegativeInt(event.data.rejected_count) ?? counts.rejected,
        items: nextItems,
      };
      break;
    }

    case 'batch.item': {
      const input = asNonEmptyString(event.data.input);
      const state = event.data.state;
      if (input && isBatchItemState(state)) {
        const incoming: BatchItemView = {
          input,
          job_id: dataJobId,
          state,
          error: parseApiV2Error(event.data.error),
          output_path: asNonEmptyString(event.data.output_path),
        };
        const exists = batch.items.some((item) => (incoming.job_id && item.job_id === incoming.job_id) || item.input === incoming.input);
        nextBatch = {
          ...nextBatch,
          items: exists ? mergeBatchItems(batch.items, [incoming]) : [...batch.items, incoming],
        };
      }
      break;
    }

    case 'job.snapshot': {
      const rawJobId = dataJobId;
      const rawState = event.data.state;
      if (rawJobId && isBatchItemState(rawState)) {
        nextBatch = mergeJobSnapshotIntoBatch(nextBatch, {
          ...(event.data as Record<string, unknown>),
          job_id: rawJobId,
          batch_id: targetBatchId,
          state: rawState,
        });
      }
      break;
    }

    case 'job.state': {
      if (dataJobId && isBatchItemState(event.data.state)) {
        const nextState = event.data.state;
        nextBatch = updateJobItem(nextBatch, dataJobId, (item) => {
          const resetSamples = nextState === 'paused' || nextState === 'stopped' || nextState === 'queued';
          return recomputeDerivedTelemetry({
            ...item,
            state: nextState,
            requested_action: nextState === 'paused' || nextState === 'queued' || nextState === 'completed' || nextState === 'stopped'
              ? null
              : item.requested_action,
            output_path_verified: nextState === 'completed' && Boolean(item.output_path),
            frame_samples: resetSamples ? [] : item.frame_samples,
            window_samples: resetSamples ? [] : item.window_samples,
            updated_at: event.at,
          });
        });
      }
      break;
    }

    case 'stage.changed': {
      if (dataJobId && isStageKey(event.data.stage)) {
        const stageKey = event.data.stage;
        const stageState = asStageRunState(event.data.state);
        nextBatch = updateJobItem(nextBatch, dataJobId, (item) => {
          const prevStages = item.stages ?? [];
          const hasStage = prevStages.some((entry) => entry.stage === stageKey);
          const nextStages = hasStage
            ? prevStages.map((entry) => entry.stage === stageKey ? { ...entry, state: stageState, reason: asNonEmptyString(event.data.reason) ?? entry.reason } : entry)
            : [...prevStages, { stage: stageKey, attempt: 1, state: stageState, at: event.at, reason: asNonEmptyString(event.data.reason) }];
          return recomputeDerivedTelemetry({
            ...item,
            stage: stageState === 'running' ? stageKey : item.stage,
            stages: nextStages,
            updated_at: event.at,
          });
        });
      }
      break;
    }

    case 'upscale.progress': {
      const parsed = parseUpscaleProgressData(event.data);
      const jobId = dataJobId ?? parsed.job_id;
      if (jobId) {
        nextBatch = updateJobItem(nextBatch, jobId, (item) => {
          const nextProgress: UpscaleProgressSnapshot = {
            job_id: jobId,
            model_id: parsed.model_id ?? item.progress?.model_id ?? null,
            current_frame: parsed.current_frame ?? item.progress?.current_frame ?? null,
            current_window: parsed.current_window ?? item.progress?.current_window ?? null,
            completed_windows: parsed.completed_windows ?? item.progress?.completed_windows ?? null,
            total_windows: parsed.total_windows ?? item.progress?.total_windows ?? null,
            effective_resolution: parsed.effective_resolution ?? item.progress?.effective_resolution ?? null,
            effective_device: parsed.effective_device ?? item.progress?.effective_device ?? null,
          };
          let frameSamples = item.frame_samples;
          let windowSamples = item.window_samples;
          if (eventTs !== null) {
            if (parsed.current_frame !== null) {
              frameSamples = appendSample(frameSamples, {
                timestampMs: eventTs,
                value: parsed.current_frame,
                unit: 'frames',
                stage: item.stage ?? 'upscale',
                modelId: nextProgress.model_id ?? null,
              });
            }
            if (parsed.completed_windows !== null) {
              windowSamples = appendSample(windowSamples, {
                timestampMs: eventTs,
                value: parsed.completed_windows,
                unit: 'windows',
                stage: item.stage ?? 'upscale',
                modelId: nextProgress.model_id ?? null,
              });
            }
          }
          return recomputeDerivedTelemetry({
            ...item,
            stage: item.stage ?? 'upscale',
            progress: nextProgress,
            frame_samples: frameSamples,
            window_samples: windowSamples,
            updated_at: event.at,
          });
        });
      }
      break;
    }

    case 'upscale.profile': {
      const parsed = parseUpscaleProfileData(event.data);
      const jobId = dataJobId ?? parsed.job_id;
      if (jobId) {
        nextBatch = updateJobItem(nextBatch, jobId, (item) => ({
          ...item,
          profile: {
            model_id: parsed.model_id ?? item.profile?.model_id ?? null,
            vram_bytes: parsed.vram_bytes ?? item.profile?.vram_bytes ?? null,
            ram_bytes: parsed.ram_bytes ?? item.profile?.ram_bytes ?? null,
            elapsed_seconds: parsed.elapsed_seconds ?? item.profile?.elapsed_seconds ?? null,
            selected_device: parsed.selected_device ?? item.profile?.selected_device ?? null,
            device_rationale: parsed.device_rationale ?? item.profile?.device_rationale ?? null,
          },
          updated_at: event.at,
        }));
      }
      break;
    }

    case 'output_verification.result': {
      const parsed = parseOutputVerificationData(event.data);
      const jobId = dataJobId ?? parsed?.job_id ?? null;
      if (parsed && jobId) {
        nextBatch = updateJobItem(nextBatch, jobId, (item) => ({
          ...item,
          output_verification: {
            verdict: parsed.verdict,
            checks: parsed.checks,
          },
          updated_at: event.at,
        }));
      }
      break;
    }

    case 'part.progress': {
      const parsed = parsePartProgressData(event.data);
      const jobId = dataJobId ?? parsed?.job_id ?? null;
      if (parsed && jobId) {
        nextBatch = updateJobItem(nextBatch, jobId, (item) => {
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
          return {
            ...item,
            parts: nextParts,
            updated_at: event.at,
          };
        });
      }
      break;
    }

    case 'part.ready': {
      const parsed = parsePartReadyData(event.data);
      const jobId = dataJobId ?? parsed?.job_id ?? null;
      if (parsed && jobId) {
        nextBatch = updateJobItem(nextBatch, jobId, (item) => {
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
          return {
            ...item,
            parts: nextParts,
            ready_part_paths: nextPaths,
            updated_at: event.at,
          };
        });
      }
      break;
    }

    case 'output.partial_ready': {
      const parsed = parsePartialOutputReadyData(event.data);
      const jobId = dataJobId ?? parsed?.job_id ?? null;
      if (parsed && jobId) {
        const verified = parsed.verification_verdict === 'pass' && parsed.playable !== false;
        nextBatch = updateJobItem(nextBatch, jobId, (item) => ({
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
          updated_at: event.at,
        }));
      }
      break;
    }

    case 'job.stopping': {
      const parsed = parseJobStoppingData(event.data);
      const jobId = dataJobId ?? parsed.job_id;
      if (jobId) {
        nextBatch = updateJobItem(nextBatch, jobId, (item) => recomputeDerivedTelemetry({
          ...item,
          state: 'stopping',
          requested_action: 'stop',
          stopped_summary: {
            ready_part_ids: item.stopped_summary?.ready_part_ids ?? [],
            partial_ready_part_ids: item.stopped_summary?.partial_ready_part_ids ?? [],
            partial_output_path: item.stopped_summary?.partial_output_path ?? null,
            resume_eligible: item.resume_eligible ?? false,
            assembly_error: item.stopped_summary?.assembly_error ?? null,
            last_committed_frame: parsed.last_committed_frame,
            last_committed_pts: parsed.last_committed_pts,
            draining: parsed.draining,
            server_completed_percent: null,
          },
          updated_at: event.at,
        }));
      }
      break;
    }

    case 'job.stopped': {
      const parsed = parseJobStoppedData(event.data);
      const jobId = dataJobId ?? parsed.job_id;
      if (jobId) {
        nextBatch = updateJobItem(nextBatch, jobId, (item) => recomputeDerivedTelemetry({
          ...item,
          state: 'stopped',
          requested_action: null,
          resume_eligible: parsed.resume_eligible,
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
        }));
      }
      break;
    }
  }

  return {
    ...batchesById,
    [targetBatchId]: nextBatch,
  };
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
  if (!BATCH_NON_STOPPABLE_STATES.has(batch.state) && batch.state !== 'paused') {
    return true;
  }
  if (batch.state === 'stopping') return true;
  return batch.items.some(
    (item) => item.job_id !== null && !TERMINAL_ITEM_STATES.has(item.state) && item.state !== 'stopped' && item.state !== 'paused',
  );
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
