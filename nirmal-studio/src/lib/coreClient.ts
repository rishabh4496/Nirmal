import { invoke, isTauri } from '@tauri-apps/api/core'
import {
  STAGE_1_COMPLETE_LABEL,
  createStageCompleteTelemetry,
  telemetryFromProgressEvent,
  type ProcessingProgressEvent,
  type ProcessingStatus,
  type ProcessingTelemetry,
} from '../components/ProcessingTelemetry'

const STAGE_1_COMPLETE_MESSAGE = `${STAGE_1_COMPLETE_LABEL}. The overall restoration pipeline has not completed.`

export interface CoreConnection {
  connected: boolean
  port: number | null
  sessionToken: string | null
  statusMessage: string
}

export interface ScanJobInput {
  input: string
  output: string
  weightsRoot: string
}

export interface ScanJobCreated {
  jobId: string
  eventCursor: number
}

export const disconnectedCore: CoreConnection = {
  connected: false,
  port: null,
  sessionToken: null,
  statusMessage: 'The desktop core runtime is not connected.',
}

/** Dev-server route that reports a locally running nirmal-core (see vite.config.ts). */
export const DEV_CORE_BRIDGE_PATH = '/__nirmal_dev_core'
const DEV_CORE_BRIDGE_TIMEOUT_MS = 800

/**
 * Asks the Vite dev server whether nirmal-core is running. Any failure (no dev server, a production
 * build, a timeout, a malformed body) means "not bridged", so the caller keeps the preview state.
 */
async function readDevCoreBridge(): Promise<CoreConnection | null> {
  if ((import.meta as { env?: { PROD?: boolean } }).env?.PROD === true) {
    return null
  }
  if (typeof window === 'undefined' || typeof window.location?.origin !== 'string' || !window.location.origin.startsWith('http')) {
    return null
  }
  const controller = new AbortController()
  const timer = window.setTimeout(() => controller.abort(), DEV_CORE_BRIDGE_TIMEOUT_MS)
  try {
    const response = await fetch(`${window.location.origin}${DEV_CORE_BRIDGE_PATH}`, {
      headers: { Accept: 'application/json' },
      cache: 'no-store',
      signal: controller.signal,
    })
    if (!response.ok) return null
    const payload: unknown = await response.json()
    if (!isRecord(payload) || payload.connected !== true) return null
    if (typeof payload.port !== 'number' || !Number.isInteger(payload.port) || payload.port <= 0) return null
    if (typeof payload.sessionToken !== 'string' || payload.sessionToken.length === 0) return null
    return {
      connected: true,
      port: payload.port,
      sessionToken: payload.sessionToken,
      statusMessage: typeof payload.statusMessage === 'string' ? payload.statusMessage : 'Connected to nirmal-core through the dev bridge.',
    }
  } catch {
    return null
  } finally {
    window.clearTimeout(timer)
  }
}

export async function loadCoreConnection(): Promise<CoreConnection> {
  if (!isTauri()) {
    const bridged = await readDevCoreBridge()
    if (bridged) return bridged
    return {
      ...disconnectedCore,
      statusMessage: 'Browser preview only. Launch the Nirmal Studio desktop app to connect to nirmal-core.',
    }
  }
  try {
    return await invoke<CoreConnection>('get_core_connection')
  } catch {
    return {
      ...disconnectedCore,
      statusMessage: 'The desktop core connection could not be read.',
    }
  }
}

function apiBase(connection: CoreConnection): string {
  if (!connection.connected || connection.port === null || !connection.sessionToken) {
    throw new Error(connection.statusMessage)
  }
  return `http://127.0.0.1:${connection.port}`
}

async function apiRequest<T>(connection: CoreConnection, path: string, init: RequestInit = {}): Promise<T> {
  const response = await fetch(`${apiBase(connection)}${path}`, {
    ...init,
    headers: {
      Accept: 'application/json',
      ...(init.body === undefined ? {} : { 'Content-Type': 'application/json' }),
      Authorization: `Bearer ${connection.sessionToken}`,
      ...init.headers,
    },
  })
  const payload = await response.json().catch(() => null) as unknown
  if (!response.ok) {
    const error = isRecord(payload) && isRecord(payload.error) ? payload.error : payload
    const message = isRecord(error) && typeof error.message === 'string'
      ? error.message
      : `Core request failed (${response.status}).`
    throw new Error(message)
  }
  return payload as T
}

export async function createScanJob(connection: CoreConnection, input: ScanJobInput): Promise<ScanJobCreated> {
  const outputRoot = parentDirectory(input.output)
  const created = await apiRequest<{ job_id?: unknown; event_cursor?: unknown }>(connection, '/api/v1/jobs', {
    method: 'POST',
    body: JSON.stringify({
      input: input.input,
      output: input.output,
      selection: { kind: 'whole' },
      settings: {
        detector_id: 'rfdetr-seg-medium',
        model_id: 'kiyo-ltx-v1.2',
        weights_root: input.weightsRoot,
        output_root: outputRoot,
      },
    }),
  })
  if (typeof created.job_id !== 'string' || !isUuid(created.job_id)) {
    throw new Error('Core returned an invalid job ID.')
  }
  const eventCursor = typeof created.event_cursor === 'number' && Number.isSafeInteger(created.event_cursor) && created.event_cursor >= 0
    ? created.event_cursor
    : 0
  return { jobId: created.job_id, eventCursor }
}

export interface ScanSubscription {
  close: () => void
}

/** Consecutive failed reconnects before the scan stream gives up; a successful auth resets the count. */
export const SCAN_RECONNECT_ATTEMPT_LIMIT = 8

export function subscribeToScanJob(
  connection: CoreConnection,
  jobId: string,
  afterSequence: number,
  onTelemetry: (telemetry: ProcessingTelemetry) => void,
  onStatus: (status: ProcessingStatus, message: string) => void,
): ScanSubscription {
  if (!isUuid(jobId)) throw new Error('Cannot subscribe to an invalid job ID.')
  const base = apiBase(connection)
  let socket: WebSocket | null = null
  let reconnectTimer: number | null = null
  let retryDelay = 500
  let reconnectAttempts = 0
  let lastSequence = Math.max(0, afterSequence)
  let closed = false
  let authenticated = false
  let terminal = false
  let scanStageComplete = false
  let observedStatus: ProcessingStatus = 'running'
  let lastTelemetry: ProcessingTelemetry | null = null

  const publishStatus = (nextStatus: ProcessingStatus, nextMessage: string) => {
    observedStatus = nextStatus
    onStatus(nextStatus, nextMessage)
  }

  const publishTelemetry = (nextTelemetry: ProcessingTelemetry) => {
    lastTelemetry = nextTelemetry
    onTelemetry(nextTelemetry)
  }

  const connect = () => {
    if (closed) return
    authenticated = false
    if (!scanStageComplete && !terminal) {
      publishStatus('running', 'Connecting to the live scan event stream…')
    }
    const currentSocket = new WebSocket(`${base.replace(/^http:/, 'ws:')}/api/v1/events`)
    socket = currentSocket
    currentSocket.addEventListener('open', () => {
      currentSocket.send(JSON.stringify({ type: 'auth', protocol_version: 1, token: connection.sessionToken }))
    })
    currentSocket.addEventListener('message', (message) => {
      let frame: unknown
      try {
        frame = JSON.parse(String(message.data))
      } catch {
        terminal = true
        publishStatus('failed', 'Core sent an unreadable event frame.')
        currentSocket.close(1002, 'Core sent invalid event data')
        return
      }
      if (!isRecord(frame)) return
      if (frame.type === 'auth.ok') {
        authenticated = true
        retryDelay = 500
        reconnectAttempts = 0
        currentSocket.send(JSON.stringify({ type: 'subscribe', job_ids: [jobId], after_seq: lastSequence }))
        if (!scanStageComplete && !terminal) {
          publishStatus('running', 'Connected to live scan telemetry.')
        }
        return
      }
      if (frame.type === 'error' || isRecord(frame.error)) {
        const error = isRecord(frame.error) ? frame.error : frame.data
        const detail = isRecord(error) && typeof error.message === 'string' ? error.message : 'Core event subscription failed.'
        terminal = true
        scanStageComplete = false
        publishStatus('failed', detail)
        currentSocket.close(1008, 'Core rejected event subscription')
        return
      }
      if (frame.job_id !== jobId || frame.protocol_version !== 1) return
      if (typeof frame.seq === 'number' && Number.isSafeInteger(frame.seq) && frame.seq > lastSequence) {
        lastSequence = frame.seq
      }
      if (frame.type === 'job.snapshot' && isRecord(frame.data)) {
        const rawState = frame.data.state
        const progress = frame.data.progress
        const scanProgress = isRecord(progress) && progress.stage === 'scan' && isScanProgressData(progress)
          ? progress
          : null
        const isStage1CompleteWaiting = rawState === 'scanning'
          && (frame.data.stage == null || frame.data.stage === 'scan')
          && (scanProgress?.phase === 'complete' || hasCompletedScanStage(frame.data.stage_runs))
        const status: ProcessingStatus = isStage1CompleteWaiting ? 'stage-complete' : statusFromCore(rawState)
        scanStageComplete = isStage1CompleteWaiting
        terminal = status === 'failed' || status === 'cancelled' || status === 'completed'
        publishStatus(
          status,
          isStage1CompleteWaiting
            ? STAGE_1_COMPLETE_MESSAGE
            : statusMessage(status, 'Job snapshot received.'),
        )
        if (scanProgress) {
          const snapshotTelemetry = telemetryFromProgressEvent({
            protocol_version: 1,
            job_id: jobId,
            seq: typeof frame.seq === 'number' ? frame.seq : lastSequence,
            at: typeof frame.at === 'string' ? frame.at : new Date().toISOString(),
            type: 'scan.progress',
            data: scanProgress,
          })
          if (isStage1CompleteWaiting && scanProgress.phase !== 'complete') {
            publishTelemetry(createStageCompleteTelemetry(jobId, snapshotTelemetry))
          } else {
            publishTelemetry({ ...snapshotTelemetry, status })
          }
        } else if (isStage1CompleteWaiting) {
          publishTelemetry(createStageCompleteTelemetry(jobId, lastTelemetry))
        }
        return
      }
      if (frame.type === 'scan.progress' && isScanProgressData(frame.data)) {
        if (terminal) return
        const nextTelemetry = telemetryFromProgressEvent(frame as unknown as Extract<ProcessingProgressEvent, { type: 'scan.progress' }>)
        if (frame.data.phase === 'complete') {
          scanStageComplete = true
          publishStatus('stage-complete', STAGE_1_COMPLETE_MESSAGE)
          publishTelemetry({ ...nextTelemetry, status: 'stage-complete' })
        } else {
          scanStageComplete = false
          if (observedStatus !== 'paused') {
            publishStatus('running', 'Scanning video and measuring progress.')
          }
          publishTelemetry({ ...nextTelemetry, status: observedStatus })
        }
        return
      }
      if (frame.type === 'stage.changed' && isRecord(frame.data)) {
        if (frame.data.stage === 'scan' && frame.data.state === 'completed' && !terminal) {
          scanStageComplete = true
          publishStatus('stage-complete', STAGE_1_COMPLETE_MESSAGE)
          if (lastTelemetry?.status !== 'stage-complete') {
            publishTelemetry(createStageCompleteTelemetry(jobId, lastTelemetry))
          } else {
            publishTelemetry({
              ...lastTelemetry,
              phase: STAGE_1_COMPLETE_LABEL,
              throughput: null,
              etaSeconds: null,
            })
          }
        } else if (frame.data.stage !== 'scan' && frame.data.state === 'running') {
          scanStageComplete = false
        }
        return
      }
      if (frame.type === 'job.state' && isRecord(frame.data)) {
        const rawState = frame.data.state
        const isStage1CompleteWaiting = rawState === 'scanning' && scanStageComplete
        const status: ProcessingStatus = isStage1CompleteWaiting ? 'stage-complete' : statusFromCore(rawState)
        if (rawState !== 'scanning') {
          scanStageComplete = false
        }
        terminal = status === 'failed' || status === 'cancelled' || status === 'completed'
        publishStatus(
          status,
          isStage1CompleteWaiting
            ? STAGE_1_COMPLETE_MESSAGE
            : statusMessage(status, `Job state: ${String(rawState ?? 'unknown')}.`),
        )
      } else if (frame.type === 'job.failed' || frame.type === 'job.cancelled' || frame.type === 'job.completed') {
        const status: ProcessingStatus = frame.type === 'job.failed' ? 'failed' : frame.type === 'job.cancelled' ? 'cancelled' : 'completed'
        scanStageComplete = false
        terminal = true
        publishStatus(status, frame.type === 'job.completed' ? 'Job completed.' : frame.type === 'job.failed' ? 'Job failed.' : 'Job cancelled.')
      }
    })
    currentSocket.addEventListener('error', () => {
      if (authenticated) {
        publishStatus(
          scanStageComplete ? 'stage-complete' : 'running',
          scanStageComplete
            ? `${STAGE_1_COMPLETE_MESSAGE} Live event stream interrupted; reconnecting…`
            : 'Live event stream interrupted; reconnecting…',
        )
      }
    })
    currentSocket.addEventListener('close', (event) => {
      if (socket !== currentSocket) return
      socket = null
      if (closed || terminal) return
      if (event.code === 1008) {
        terminal = true
        publishStatus('failed', 'Core rejected the session or job subscription.')
        return
      }
      if (reconnectAttempts >= SCAN_RECONNECT_ATTEMPT_LIMIT) {
        // Stop retrying forever against a core that is gone; the job itself keeps running on the core.
        terminal = true
        scanStageComplete = false
        publishStatus(
          'failed',
          'Live telemetry stopped after repeated reconnect attempts. The job keeps running in nirmal-core; reopen it to resume telemetry.',
        )
        return
      }
      reconnectAttempts += 1
      publishStatus(
        scanStageComplete ? 'stage-complete' : 'running',
        scanStageComplete
          ? `${STAGE_1_COMPLETE_MESSAGE} Live event stream disconnected; reconnecting…`
          : 'Live event stream disconnected; reconnecting…',
      )
      reconnectTimer = window.setTimeout(connect, retryDelay)
      retryDelay = Math.min(retryDelay * 2, 10_000)
    })
  }

  connect()
  return {
    close: () => {
      closed = true
      if (reconnectTimer !== null) window.clearTimeout(reconnectTimer)
      const currentSocket = socket
      socket = null
      currentSocket?.close(1000, 'Studio unsubscribed')
    },
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function isUuid(value: string): boolean {
  return /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(value)
}

function parentDirectory(path: string): string {
  const trimmed = path.replace(/[\\/]+$/, '')
  const separator = Math.max(trimmed.lastIndexOf('\\'), trimmed.lastIndexOf('/'))
  if (separator === 2 && /^[a-z]:/i.test(trimmed)) return trimmed.slice(0, 3)
  if (separator === 0 && trimmed.startsWith('/')) return '/'
  return separator > 0 ? trimmed.slice(0, separator) : ''
}

function isScanProgressData(value: unknown): value is Extract<ProcessingProgressEvent, { type: 'scan.progress' }>['data'] {
  if (!isRecord(value)) return false
  return (value.phase === 'coarse' || value.phase === 'fine' || value.phase === 'complete')
    && (value.progress_scope === undefined || value.progress_scope === 'phase' || value.progress_scope === 'stage')
    && isNullableNumber(value.processed_samples)
    && isNullableNumber(value.total_samples)
    && isNullableNumber(value.progress_percent)
    && typeof value.elapsed_seconds === 'number'
    && Number.isFinite(value.elapsed_seconds)
    && isNullableNumber(value.samples_per_second)
    && isNullableNumber(value.phase_eta_seconds)
    && isNullableNumber(value.last_processed_frame)
    && isOptionalNullableNumber(value.decoded_frame)
    && isOptionalNullableNumber(value.total_frames)
    && isOptionalNullableNumber(value.detector_fps)
    && isOptionalNullableNumber(value.positive_count)
    && isOptionalNullableNumber(value.skipped_frame_count)
}

function isNullableNumber(value: unknown): value is number | null {
  return value === null || (typeof value === 'number' && Number.isFinite(value))
}

function isOptionalNullableNumber(value: unknown): value is number | null | undefined {
  return value === undefined || isNullableNumber(value)
}

function hasCompletedScanStage(stageRuns: unknown): boolean {
  if (!Array.isArray(stageRuns)) return false
  return stageRuns.some(
    (run) => isRecord(run) && run.stage === 'scan' && run.state === 'completed',
  )
}

function statusFromCore(value: unknown): ProcessingStatus {
  if (value === 'paused') return 'paused'
  if (value === 'failed') return 'failed'
  if (value === 'cancelled') return 'cancelled'
  if (value === 'completed') return 'completed'
  if (value === 'queued') return 'queued'
  return 'running'
}

function statusMessage(status: ProcessingStatus, fallback: string): string {
  if (status === 'stage-complete') return STAGE_1_COMPLETE_MESSAGE
  if (status === 'failed') return 'The core job failed. Check the live log for details.'
  if (status === 'paused') return 'The job is paused.'
  if (status === 'completed') return 'Job completed.'
  if (status === 'cancelled') return 'Job cancelled.'
  return fallback
}
