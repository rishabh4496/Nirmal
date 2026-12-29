/**
 * UI-local subscription contract for API v2 live events (NIR-004).
 *
 * The API client streaming worker (NIR-003) is implemented separately and MUST
 * NOT be modified here (`src/lib/upscaleApiV2.ts` stays untouched).
 *
 * Integration reconciliation:
 *   Adapt the NIR-003 WebSocket client to satisfy `ApiV2EventsSubscriber` and
 *   pass it into `<App apiV2EventsSubscriber={...} />`.
 *
 * Security rule:
 *   Implementations must authenticate `/api/v2/events` using the first JSON
 *   auth frame (`{ type: "auth", protocol_version: 2, token }`) and never place
 *   bearer tokens in URLs, query parameters, or logs.
 */

import type {
  ApiV2Error,
  BatchItemState,
  JobPartState,
  OutputVerificationCheck,
  PartVerificationSummary,
  StageKey,
  VerificationVerdict,
} from './types.ts';
import { STAGE_ORDER } from './types.ts';

export const API_V2_STREAM_CONTRACT_NAME = 'ApiV2EventsSubscriber' as const;
export const API_V2_STREAM_CONTRACT_VERSION = 2 as const;

/** Exact 12 persisted event types from `nirmal-core` `schema.py` `v2_events` CHECK constraint and NIR-003. */
export const API_V2_PERSISTED_EVENT_TYPES = [
  'batch.snapshot',
  'batch.item',
  'upscale.progress',
  'upscale.profile',
  'output_verification.result',
  'part.progress',
  'part.ready',
  'output.partial_ready',
  'job.stopping',
  'job.stopped',
  'job.state',
  'job.snapshot',
] as const;

export type ApiV2StreamEventType = typeof API_V2_PERSISTED_EVENT_TYPES[number];

const KNOWN_EVENT_TYPES = new Set<string>(API_V2_PERSISTED_EVENT_TYPES);

const KNOWN_ITEM_STATES = new Set<string>([
  'queued',
  'rejected',
  'probing',
  'scanning',
  'restoring',
  'verifying',
  'upscaling',
  'output_verifying',
  'assembling',
  'paused',
  'stopping',
  'stopped',
  'cancelling',
  'completed',
  'failed',
  'cancelled',
  'skipped',
]);

const KNOWN_STAGES = new Set<string>(STAGE_ORDER);
const KNOWN_PART_STATES = new Set<string>(['queued', 'processing', 'finalizing', 'ready', 'partial_ready', 'failed']);
const KNOWN_VERDICTS = new Set<string>(['pass', 'borderline', 'fail']);

/** Wire envelope emitted by `nirmal-core` `JobStore.v2_events_after` and NIR-003 `WsV2Event`. */
export interface ApiV2EventEnvelope<TData = unknown> {
  protocol_version: 2;
  batch_id: string;
  job_id: string | null;
  seq: number;
  batch_seq: number;
  job_seq: number | null;
  at: string;
  type: ApiV2StreamEventType;
  data: TData;
}

/** Matches NIR-003 `WsV2SubscriptionStatus`. */
export type ApiV2SubscriptionState =
  | 'connecting'
  | 'authenticating'
  | 'connected'
  | 'reconnecting'
  | 'failed'
  | 'closed';

/** Matches NIR-003 `WsV2InvalidEventInfo`. */
export interface ApiV2InvalidEventInfo {
  reason: string;
  eventType?: string;
}

/** Matches NIR-003 `WsV2Subscription` (getters optional for lightweight fakes/adapters). */
export interface ApiV2StreamSubscription {
  close(): void;
  getStatus?(): ApiV2SubscriptionState;
  getCursors?(): Record<string, number>;
}

/** Matches NIR-003 `WsV2SubscribeOptions` (batch target) 1:1. */
export interface ApiV2SubscribeEventsParams {
  batchIds: readonly string[];
  jobIds?: never;
  afterSeq?: number;
  afterSeqByBatch?: Readonly<Record<string, number>>;
  onEvent: (event: ApiV2EventEnvelope) => void;
  onStatus?: (status: ApiV2SubscriptionState, message: string) => void;
  onError?: (error: ApiV2Error) => void;
  onInvalidEvent?: (info: ApiV2InvalidEventInfo) => void;
  onAuthenticated?: (sessionId: string) => void;
}

/** Structural subset of NIR-003 `UpscaleApiV2Client` for live event streaming. */
export interface ApiV2EventsSubscriber {
  subscribeEvents(options: ApiV2SubscribeEventsParams): ApiV2StreamSubscription;
}

/** Parsed typed payloads derived strictly from documented backend schemas. */
export interface ParsedUpscaleProgressData {
  job_id: string | null;
  model_id: string | null;
  current_frame: number | null;
  current_window: number | null;
  completed_windows: number | null;
  total_windows: number | null;
  effective_resolution: string | null;
  effective_device: string | null;
}

export interface ParsedUpscaleProfileData {
  job_id: string | null;
  model_id: string | null;
  vram_bytes: number | null;
  ram_bytes: number | null;
  elapsed_seconds: number | null;
  selected_device: string | null;
  device_rationale: string | null;
}

export interface ParsedOutputVerificationData {
  job_id: string | null;
  verdict: VerificationVerdict;
  checks: OutputVerificationCheck[];
}

export interface ParsedPartProgressData {
  job_id: string | null;
  part_id: string;
  part_index: number | null;
  start_frame: number | null;
  end_frame: number | null;
  current_frame: number | null;
  state: JobPartState | null;
  progress: number | null;
}

export interface ParsedPartReadyData {
  part_id: string;
  job_id: string | null;
  part_index: number;
  start_frame: number;
  end_frame: number;
  first_pts: number;
  last_pts: number;
  time_base_num: number;
  time_base_den: number;
  engine_context_start?: number;
  engine_context_end?: number;
  state: 'ready' | 'partial_ready';
  output_relpath: string;
  sha256: string;
  frame_count: number;
  verification_result: PartVerificationSummary | null;
}

export interface ParsedPartialOutputReadyData {
  job_id: string | null;
  output_path: string;
  included_part_ids: string[];
  start_frame: number | null;
  end_frame: number | null;
  first_pts: number | null;
  last_pts: number | null;
  time_base_num: number | null;
  time_base_den: number | null;
  frame_count: number | null;
  verification_verdict: VerificationVerdict | null;
  playable: boolean | null;
}

export interface ParsedJobStoppingData {
  job_id: string | null;
  draining: boolean;
  last_committed_frame: number | null;
  last_committed_pts: number | null;
}

export interface ParsedJobStoppedData {
  job_id: string | null;
  ready_part_ids: string[];
  partial_ready_part_ids: string[];
  partial_output_path: string | null;
  resume_eligible: boolean | null;
  assembly_error: ApiV2Error | null;
  completed_percent: number | null;
}

export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

export function isBatchItemState(value: unknown): value is BatchItemState {
  return typeof value === 'string' && KNOWN_ITEM_STATES.has(value);
}

export function isStageKey(value: unknown): value is StageKey {
  return typeof value === 'string' && KNOWN_STAGES.has(value);
}

export function isPartState(value: unknown): value is JobPartState {
  return typeof value === 'string' && KNOWN_PART_STATES.has(value);
}

export function isVerificationVerdict(value: unknown): value is VerificationVerdict {
  return typeof value === 'string' && KNOWN_VERDICTS.has(value);
}

export function asFiniteNonNegative(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : null;
}

export function asSafeNonNegativeInt(value: unknown): number | null {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 ? value : null;
}

export function asSafePositiveInt(value: unknown): number | null {
  return typeof value === 'number' && Number.isSafeInteger(value) && value > 0 ? value : null;
}

export function asSafeInt(value: unknown): number | null {
  return typeof value === 'number' && Number.isSafeInteger(value) ? value : null;
}

export function asNonEmptyString(value: unknown): string | null {
  return typeof value === 'string' && value.trim().length > 0 ? value : null;
}

export function parseApiV2Error(value: unknown): ApiV2Error | null {
  if (!isRecord(value)) return null;
  const code = asNonEmptyString(value.code);
  const message = asNonEmptyString(value.message);
  if (!code || !message) return null;
  return {
    code,
    message,
    ...(typeof value.retryable === 'boolean' ? { retryable: value.retryable } : {}),
    ...(isRecord(value.details) ? { details: value.details } : {}),
  };
}

/** Validate a raw WebSocket envelope strictly before it enters UI state. */
export function parseApiV2EventEnvelope(raw: unknown): ApiV2EventEnvelope<Record<string, unknown>> | null {
  if (!isRecord(raw)) return null;
  if (raw.protocol_version !== 2) return null;
  if (typeof raw.type !== 'string' || !KNOWN_EVENT_TYPES.has(raw.type)) return null;
  const seq = asSafePositiveInt(raw.seq);
  if (seq === null) return null;
  let batchSeq = seq;
  if (raw.batch_seq !== undefined && raw.batch_seq !== null) {
    const parsedBatchSeq = asSafePositiveInt(raw.batch_seq);
    if (parsedBatchSeq === null || parsedBatchSeq !== seq) return null;
    batchSeq = parsedBatchSeq;
  }
  let jobSeq: number | null = null;
  if (raw.job_seq !== undefined && raw.job_seq !== null) {
    const parsedJobSeq = asSafePositiveInt(raw.job_seq);
    if (parsedJobSeq === null) return null;
    jobSeq = parsedJobSeq;
  }
  if (typeof raw.at !== 'string' || !Number.isFinite(Date.parse(raw.at))) return null;
  const batchId = asNonEmptyString(raw.batch_id);
  if (!batchId) return null;
  let jobId: string | null = null;
  if (raw.job_id !== undefined && raw.job_id !== null) {
    const parsedJobId = asNonEmptyString(raw.job_id);
    if (!parsedJobId) return null;
    jobId = parsedJobId;
  }
  if (!isRecord(raw.data)) return null;
  return {
    protocol_version: 2,
    batch_id: batchId,
    job_id: jobId,
    seq,
    batch_seq: batchSeq,
    job_seq: jobSeq,
    at: raw.at,
    type: raw.type as ApiV2StreamEventType,
    data: raw.data,
  };
}

export function parseUpscaleProgressData(data: Record<string, unknown>): ParsedUpscaleProgressData {
  return {
    job_id: asNonEmptyString(data.job_id),
    model_id: asNonEmptyString(data.model_id),
    current_frame: asSafeNonNegativeInt(data.current_frame),
    current_window: asSafeNonNegativeInt(data.current_window),
    completed_windows: asSafeNonNegativeInt(data.completed_windows),
    total_windows: asSafeNonNegativeInt(data.total_windows),
    effective_resolution: asNonEmptyString(data.effective_resolution),
    effective_device: asNonEmptyString(data.effective_device),
  };
}

export function parseUpscaleProfileData(data: Record<string, unknown>): ParsedUpscaleProfileData {
  return {
    job_id: asNonEmptyString(data.job_id),
    model_id: asNonEmptyString(data.model_id),
    vram_bytes: asFiniteNonNegative(data.vram_bytes),
    ram_bytes: asFiniteNonNegative(data.ram_bytes),
    elapsed_seconds: asFiniteNonNegative(data.elapsed_seconds),
    selected_device: asNonEmptyString(data.selected_device),
    device_rationale: asNonEmptyString(data.device_rationale),
  };
}

export function parseOutputVerificationData(data: Record<string, unknown>): ParsedOutputVerificationData | null {
  if (!isVerificationVerdict(data.verdict)) return null;
  const checks: OutputVerificationCheck[] = [];
  if (Array.isArray(data.checks)) {
    for (const rawCheck of data.checks) {
      if (!isRecord(rawCheck)) continue;
      const name = asNonEmptyString(rawCheck.name);
      if (!name || !isVerificationVerdict(rawCheck.verdict)) continue;
      const measured = rawCheck.measured;
      const validMeasured = measured === null
        || typeof measured === 'string'
        || typeof measured === 'number'
        || typeof measured === 'boolean'
        ? measured
        : null;
      const expected = rawCheck.expected;
      const validExpected = expected === undefined
        || expected === null
        || typeof expected === 'string'
        || typeof expected === 'number'
        || typeof expected === 'boolean'
        ? expected
        : undefined;
      checks.push({
        name,
        verdict: rawCheck.verdict,
        measured: validMeasured,
        ...(validExpected !== undefined ? { expected: validExpected } : {}),
        ...(typeof rawCheck.detail === 'string' || rawCheck.detail === null ? { detail: rawCheck.detail } : {}),
      });
    }
  }
  return {
    job_id: asNonEmptyString(data.job_id),
    verdict: data.verdict,
    checks,
  };
}

export function parsePartProgressData(data: Record<string, unknown>): ParsedPartProgressData | null {
  const partId = asNonEmptyString(data.part_id);
  if (!partId) return null;
  const rawProgress = asFiniteNonNegative(data.progress);
  return {
    job_id: asNonEmptyString(data.job_id),
    part_id: partId,
    part_index: asSafeNonNegativeInt(data.part_index),
    start_frame: asSafeNonNegativeInt(data.start_frame),
    end_frame: asSafeNonNegativeInt(data.end_frame),
    current_frame: asSafeNonNegativeInt(data.current_frame),
    state: isPartState(data.state) ? data.state : null,
    progress: rawProgress !== null && rawProgress <= 100 ? rawProgress : null,
  };
}

export function parsePartVerificationSummary(raw: unknown): PartVerificationSummary | null {
  if (!isRecord(raw) || !isVerificationVerdict(raw.verdict)) return null;
  return {
    verdict: raw.verdict,
    ...(typeof raw.playable === 'boolean' ? { playable: raw.playable } : {}),
    frame_count: asSafeNonNegativeInt(raw.frame_count),
    first_pts: asSafeInt(raw.first_pts),
    last_pts: asSafeInt(raw.last_pts),
    time_base_num: asSafePositiveInt(raw.time_base_num),
    time_base_den: asSafePositiveInt(raw.time_base_den),
  };
}

export function parsePartReadyData(data: Record<string, unknown>): ParsedPartReadyData | null {
  const partId = asNonEmptyString(data.part_id);
  const outputRelpath = asNonEmptyString(data.output_relpath);
  const sha256 = asNonEmptyString(data.sha256);
  const partIndex = asSafeNonNegativeInt(data.part_index);
  const startFrame = asSafeNonNegativeInt(data.start_frame);
  const endFrame = asSafeNonNegativeInt(data.end_frame);
  const firstPts = asSafeInt(data.first_pts);
  const lastPts = asSafeInt(data.last_pts);
  const timeBaseNum = asSafePositiveInt(data.time_base_num);
  const timeBaseDen = asSafePositiveInt(data.time_base_den);
  const frameCount = asSafePositiveInt(data.frame_count);
  if (
    !partId
    || !outputRelpath
    || !sha256
    || partIndex === null
    || startFrame === null
    || endFrame === null
    || endFrame < startFrame
    || firstPts === null
    || lastPts === null
    || timeBaseNum === null
    || timeBaseDen === null
    || frameCount === null
  ) {
    return null;
  }
  const state = data.state === 'partial_ready' ? 'partial_ready' : data.state === 'ready' ? 'ready' : null;
  if (!state) return null;
  return {
    part_id: partId,
    job_id: asNonEmptyString(data.job_id),
    part_index: partIndex,
    start_frame: startFrame,
    end_frame: endFrame,
    first_pts: firstPts,
    last_pts: lastPts,
    time_base_num: timeBaseNum,
    time_base_den: timeBaseDen,
    ...(asSafeNonNegativeInt(data.engine_context_start) !== null ? { engine_context_start: asSafeNonNegativeInt(data.engine_context_start)! } : {}),
    ...(asSafeNonNegativeInt(data.engine_context_end) !== null ? { engine_context_end: asSafeNonNegativeInt(data.engine_context_end)! } : {}),
    state,
    output_relpath: outputRelpath,
    sha256,
    frame_count: frameCount,
    verification_result: parsePartVerificationSummary(data.verification_result),
  };
}

export function parsePartialOutputReadyData(data: Record<string, unknown>): ParsedPartialOutputReadyData | null {
  const outputPath = asNonEmptyString(data.output_path);
  if (!outputPath) return null;
  const verification = isRecord(data.verification) ? data.verification : null;
  const verdict = verification && isVerificationVerdict(verification.verdict) ? verification.verdict : null;
  const playable = verification && typeof verification.playable === 'boolean' ? verification.playable : null;
  const includedPartIds = Array.isArray(data.included_part_ids)
    ? data.included_part_ids.filter((id): id is string => typeof id === 'string' && id.trim().length > 0)
    : [];
  return {
    job_id: asNonEmptyString(data.job_id),
    output_path: outputPath,
    included_part_ids: includedPartIds,
    start_frame: asSafeNonNegativeInt(data.start_frame),
    end_frame: asSafeNonNegativeInt(data.end_frame),
    first_pts: asSafeInt(data.first_pts),
    last_pts: asSafeInt(data.last_pts),
    time_base_num: asSafePositiveInt(data.time_base_num),
    time_base_den: asSafePositiveInt(data.time_base_den),
    frame_count: asSafePositiveInt(data.frame_count),
    verification_verdict: verdict,
    playable,
  };
}

export function parseJobStoppingData(data: Record<string, unknown>): ParsedJobStoppingData {
  return {
    job_id: asNonEmptyString(data.job_id),
    draining: data.draining === true,
    last_committed_frame: asSafeNonNegativeInt(data.last_committed_frame),
    last_committed_pts: asSafeInt(data.last_committed_pts),
  };
}

export function parseJobStoppedData(data: Record<string, unknown>): ParsedJobStoppedData {
  const readyPartIds = Array.isArray(data.ready_part_ids)
    ? data.ready_part_ids.filter((id): id is string => typeof id === 'string' && id.trim().length > 0)
    : [];
  const partialReadyPartIds = Array.isArray(data.partial_ready_part_ids)
    ? data.partial_ready_part_ids.filter((id): id is string => typeof id === 'string' && id.trim().length > 0)
    : [];
  const rawPct = asFiniteNonNegative(data.completed_percent);
  return {
    job_id: asNonEmptyString(data.job_id),
    ready_part_ids: readyPartIds,
    partial_ready_part_ids: partialReadyPartIds,
    partial_output_path: asNonEmptyString(data.partial_output_path),
    resume_eligible: typeof data.resume_eligible === 'boolean' ? data.resume_eligible : null,
    assembly_error: parseApiV2Error(data.assembly_error),
    completed_percent: rawPct !== null && rawPct <= 100 ? rawPct : null,
  };
}
