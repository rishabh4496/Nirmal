import type { CoreConnection } from './coreClient'

export type MosaicSpanKind = 'clean_passthrough' | 'mosaic_ltx' | 'prior_demosaic_rescue'

export type MosaicSpanState =
  | 'detected'
  | 'restoring'
  | 'verifying'
  | 'verified'
  | 'retry_pending'
  | 'flagged'
  | 'disabled'
  | 'failed'

export interface MosaicSpan {
  spanId: string
  revision: number
  startFrame: number
  endFrame: number
  kind: MosaicSpanKind
  state: MosaicSpanState
  shotId: number | null
  confidence: number | null
  manualRois: unknown[]
  enabled: boolean
}

export interface SpanManifestResult {
  jobId: string
  revision: number
  spans: MosaicSpan[]
}

export type JobSpanManifest = SpanManifestResult

export interface SpanPatch {
  expectedRevision: number
  enabled?: boolean
  manualRois?: unknown[]
}

export interface SpanRequestOptions {
  fetchImpl?: typeof fetch
}

export type SpanClientErrorCode =
  | 'unavailable'
  | 'invalid_request'
  | 'network'
  | 'http'
  | 'conflict'
  | 'invalid_response'

export class SpanClientError extends Error {
  readonly code: SpanClientErrorCode
  readonly status: number | null

  constructor(code: SpanClientErrorCode, message: string, status: number | null = null) {
    super(message)
    this.name = 'SpanClientError'
    this.code = code
    this.status = status
  }
}

const UUID_V4 = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i
const SPAN_KINDS = new Set<MosaicSpanKind>([
  'clean_passthrough',
  'mosaic_ltx',
  'prior_demosaic_rescue',
])
const SPAN_STATES = new Set<MosaicSpanState>([
  'detected',
  'restoring',
  'verifying',
  'verified',
  'retry_pending',
  'flagged',
  'disabled',
  'failed',
])

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function isNonNegativeInteger(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0
}

function isNullableNonNegativeInteger(value: unknown): value is number | null {
  return value === null || isNonNegativeInteger(value)
}

function isNullableConfidence(value: unknown): value is number | null {
  return value === null || (typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1)
}

function invalidResponse(): never {
  throw new SpanClientError('invalid_response', 'Core returned an invalid span manifest.')
}

function parseManifest(payload: unknown, expectedJobId: string): SpanManifestResult {
  if (
    !isRecord(payload)
    || payload.manifest_version !== 1
    || typeof payload.job_id !== 'string'
    || payload.job_id.toLowerCase() !== expectedJobId.toLowerCase()
    || !isNonNegativeInteger(payload.revision)
    || !Array.isArray(payload.spans)
  ) {
    return invalidResponse()
  }

  const spans: MosaicSpan[] = []
  for (const item of payload.spans) {
    if (
      !isRecord(item)
      || typeof item.span_id !== 'string'
      || !item.span_id.trim()
      || !isNonNegativeInteger(item.revision)
      || !isNonNegativeInteger(item.start_frame)
      || !isNonNegativeInteger(item.end_frame)
      || item.start_frame > item.end_frame
      || typeof item.kind !== 'string'
      || !SPAN_KINDS.has(item.kind as MosaicSpanKind)
      || typeof item.state !== 'string'
      || !SPAN_STATES.has(item.state as MosaicSpanState)
      || !isNullableNonNegativeInteger(item.shot_id)
      || !isNullableConfidence(item.confidence)
      || !Array.isArray(item.manual_rois)
    ) {
      return invalidResponse()
    }

    spans.push({
      spanId: item.span_id,
      revision: item.revision,
      startFrame: item.start_frame,
      endFrame: item.end_frame,
      kind: item.kind as MosaicSpanKind,
      state: item.state as MosaicSpanState,
      shotId: item.shot_id,
      confidence: item.confidence,
      manualRois: item.manual_rois,
      enabled: item.state !== 'disabled',
    })
  }

  return { jobId: payload.job_id, revision: payload.revision, spans }
}

function requestUrl(connection: CoreConnection, jobId: string, suffix: string): string {
  if (!connection.connected || !Number.isInteger(connection.port) || connection.port === null
    || connection.port < 1 || connection.port > 65_535
    || typeof connection.sessionToken !== 'string' || connection.sessionToken.trim().length === 0) {
    throw new SpanClientError('unavailable', 'The desktop core connection is unavailable.')
  }
  return `http://127.0.0.1:${connection.port}/api/v1/jobs/${encodeURIComponent(jobId)}/spans${suffix}`
}

function validateJobId(jobId: string): void {
  if (!UUID_V4.test(jobId)) {
    throw new SpanClientError('invalid_request', 'A valid job ID is required.')
  }
}

async function requestManifest(
  connection: CoreConnection,
  jobId: string,
  suffix: string,
  init: RequestInit,
  options: SpanRequestOptions,
): Promise<SpanManifestResult> {
  const url = requestUrl(connection, jobId, suffix)
  const fetchImpl = options.fetchImpl ?? fetch
  let response: Response
  try {
    response = await fetchImpl(url, {
      ...init,
      headers: {
        Accept: 'application/json',
        ...(init.body === undefined ? {} : { 'Content-Type': 'application/json' }),
        Authorization: `Bearer ${connection.sessionToken}`,
      },
    })
  } catch {
    throw new SpanClientError('network', 'The span request could not reach the desktop core.')
  }

  if (!response.ok) {
    if (response.status === 409) {
      throw new SpanClientError('conflict', 'The span manifest changed or the span can no longer be edited. Refresh the manifest and try again.', 409)
    }
    throw new SpanClientError('http', `The span request failed (HTTP ${response.status}).`, response.status)
  }

  let payload: unknown
  try {
    payload = await response.json() as unknown
  } catch {
    return invalidResponse()
  }
  return parseManifest(payload, jobId)
}

export async function fetchJobSpans(
  connection: CoreConnection,
  jobId: string,
  options: SpanRequestOptions = {},
): Promise<SpanManifestResult> {
  validateJobId(jobId)
  return requestManifest(connection, jobId, '', { method: 'GET' }, options)
}

export async function patchJobSpan(
  connection: CoreConnection,
  jobId: string,
  spanId: string,
  patch: SpanPatch,
  options: SpanRequestOptions = {},
): Promise<SpanManifestResult> {
  validateJobId(jobId)
  if (typeof spanId !== 'string' || !spanId.trim()) {
    throw new SpanClientError('invalid_request', 'A non-empty span ID is required.')
  }
  if (!isRecord(patch)) {
    throw new SpanClientError('invalid_request', 'A valid span patch is required.')
  }
  if (!isNonNegativeInteger(patch.expectedRevision)
    || (patch.enabled !== undefined && typeof patch.enabled !== 'boolean')
    || (patch.manualRois !== undefined && !Array.isArray(patch.manualRois))
    || (patch.enabled === undefined && patch.manualRois === undefined)) {
    throw new SpanClientError('invalid_request', 'A valid span patch is required.')
  }

  const payload: Record<string, unknown> = { expected_revision: patch.expectedRevision }
  if (patch.enabled !== undefined) payload.enabled = patch.enabled
  if (patch.manualRois !== undefined) payload.manual_rois = patch.manualRois

  let body: string
  try {
    body = JSON.stringify(payload)
  } catch {
    throw new SpanClientError('invalid_request', 'The span patch could not be serialized.')
  }
  return requestManifest(
    connection,
    jobId,
    `/${encodeURIComponent(spanId.trim())}`,
    { method: 'PATCH', body },
    options,
  )
}
