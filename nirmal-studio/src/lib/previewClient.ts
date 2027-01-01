/**
 * Typed client for the local core's instant per-frame preview routes.
 *
 * Fail-closed: without a connected core with a valid port and session token, no request is sent.
 * The session token only travels in the X-Nirmal-Token header. It never appears in a URL, and any
 * server text echoed into an error message is redacted before it is returned.
 */
import type { CoreConnection } from './coreClient'
import type { ConvertSettings, QualityPreset, UpscaleFamily } from '../components/upscale/types'
import type { Quantization, RescueMode, Sensitivity } from './studioProfiles'

export type PreviewRenderMode =
  | 'original'
  | 'demosaic'
  | 'deblur'
  | 'face'
  | 'upscale'
  | 'demosaic_and_upscale'
  | 'convert'
  | 'subtitle'
  | 'multi'

export type PreviewMediaStreamMode =
  | 'direct'
  | 'remux'
  | 'live_transcode'
  | 'cached_proxy'
  | 'preparing'

export interface PreviewMediaStream {
  streamUrl: string
  mediaType: string
  transcoded: boolean
  mode?: PreviewMediaStreamMode
  status?: 'ready' | 'preparing' | 'error'
  jobId?: string | null
  message?: string | null
}

export interface PreviewConvertEstimate {
  estimated_bytes: number | null
  estimated_ratio: number | null
  estimated_vmaf: number | null
  estimated_xpsnr: number | null
  chosen_crf: number | null
  encoder: string | null
  vmaf_floor_warning?: string | null
}

export const PREVIEW_TOKEN_HEADER = 'Authorization'
export const PREVIEW_PROBE_PATH = '/api/v1/preview/probe'
export const PREVIEW_FRAME_PATH = '/api/v1/preview/frame'
export const PREVIEW_UNLOAD_PATH = '/api/v1/preview/unload'
export const PREVIEW_MEDIA_TICKET_PATH = '/api/v1/preview/media-ticket'
export const PREVIEW_CANCEL_PATH = '/api/v1/preview/cancel'

const TIMEOUT_MS = {
  probe: 15_000,
  frame: 90_000,
  // The isolated LTX worker permits a 20-minute first inference. Leave one minute
  // for the preview API to serialize and return the completed image response.
  ltxFrame: 1_260_000,
  unload: 10_000,
  mediaTicket: 30_000,
  cancel: 5_000,
} as const
const MAX_MESSAGE_LENGTH = 300
const DATA_URL_PATTERN = /^data:image\/(?:png|jpeg|webp);base64,[A-Za-z0-9+/]+={0,2}$/
const NOT_READY_CODES = new Set(['model_not_ready', 'gpu_not_ready', 'not_ready'])

export type PreviewErrorCode =
  | 'disconnected'
  | 'unreachable'
  | 'cancelled'
  | 'unauthorized'
  | 'not_ready'
  | 'rejected'
  | 'invalid_response'

export type PreviewResult<T> =
  | { ok: true; value: T }
  | { ok: false; code: PreviewErrorCode; message: string; retryable: boolean }

export interface PreviewVideoInfo {
  width: number
  height: number
  fps: number
  frameCount: number
  durationSeconds: number
  codec: string
  sizeBytes?: number | null
  frameCountEstimated?: boolean
  isVfr?: boolean
  canDirectPlay?: boolean
  needsTranscode?: boolean
  audioCodec?: string | null
  container?: string | null
}

export interface PreviewDemosaicParams {
  enabled: boolean
  modelId: string
  rescueMode: RescueMode
  sensitivity: Sensitivity
  quantization: Quantization
}

export interface PreviewUpscaleParams {
  enabled: boolean
  modelId: string
  family: UpscaleFamily
  preset: QualityPreset
  scaleFactor: number
}

export interface PreviewBlurParams {
  enabled: boolean
  backend?: 'auto' | 'restormer_defocus' | 'restormer_motion'
}

export interface PreviewFaceParams {
  enabled: boolean
  backend?: 'auto' | 'codeformer' | 'gfpgan'
}

export interface PreviewSubtitleParams {
  enabled: boolean
  checkpoint?: string
  task?: 'transcribe' | 'translate'
}

interface PreviewFrameRequestOptions {
  path: string
  /** Optional client-generated request ID for cooperative backend cancellation. */
  requestId?: string
  /** false decodes and returns only the original frame; true also runs the enabled GPU stages. */
  render: boolean
  demosaic: PreviewDemosaicParams
  upscale: PreviewUpscaleParams
  blurRescue?: PreviewBlurParams
  faceEnhancement?: PreviewFaceParams
  subtitlePreview?: PreviewSubtitleParams
  roiBox?: [number, number, number, number]
  nonCommercialAccepted?: boolean
  strength?: number
  convert_settings?: ConvertSettings
}

/** The preview API accepts exactly one frame selector. */
export type PreviewFrameRequest = PreviewFrameRequestOptions & (
  | { frameIndex: number; timestampSeconds?: never }
  | { frameIndex?: never; timestampSeconds: number }
)

export interface PreviewFrameResult {
  frameIndex: number
  originalDataUrl: string
  renderedDataUrl: string | null
  renderMs: number | null
  activeModelId: string | null
  renderError?: string | null
  stagesApplied?: string[]
  sharpnessDeltaPct?: number | null
  subtitleText?: string | null
  subtitleLanguage?: string | null
  cacheHit?: boolean
  decodeMs?: number | null
  convert_estimate?: PreviewConvertEstimate | null
}

export interface PreviewRequestOptions {
  signal?: AbortSignal
  fetchImpl?: typeof fetch
  timeoutMs?: number
  /** Clear a failed playback-proxy result and attempt preparation again. */
  retry?: boolean
}

export async function probeVideoPreview(
  connection: CoreConnection,
  path: string,
  options: PreviewRequestOptions = {},
): Promise<PreviewResult<PreviewVideoInfo>> {
  if (path.trim().length === 0) {
    return failure('rejected', 'No video path to probe.', false)
  }
  const response = await postPreviewRoute(
    connection,
    PREVIEW_PROBE_PATH,
    { path },
    options.timeoutMs ?? TIMEOUT_MS.probe,
    options,
  )
  if (!response.ok) return response
  return parseProbeResponse(response.value)
}

export async function renderPreviewFrame(
  connection: CoreConnection,
  request: PreviewFrameRequest,
  options: PreviewRequestOptions = {},
): Promise<PreviewResult<PreviewFrameResult>> {
  if (request.path.trim().length === 0) {
    return failure('rejected', 'No video path to preview.', false)
  }
  if (request.frameIndex !== undefined && (!Number.isSafeInteger(request.frameIndex) || request.frameIndex < 0)) {
    return failure('rejected', 'Preview frame index must be a non-negative integer.', false)
  }
  if (request.frameIndex === undefined && (
    typeof request.timestampSeconds !== 'number'
    || !Number.isFinite(request.timestampSeconds)
    || request.timestampSeconds < 0
  )) {
    return failure('rejected', 'Preview timestamp must be a non-negative finite number.', false)
  }
  const response = await postPreviewRoute(
    connection,
    PREVIEW_FRAME_PATH,
    buildPreviewFrameBody(request),
    options.timeoutMs ?? previewFrameTimeoutMs(request),
    options,
  )
  if (!response.ok) return response
  return parseFrameResponse(response.value)
}

export function previewFrameTimeoutMs(request: PreviewFrameRequest): number {
  const usesLtxDemosaic = request.demosaic.enabled && request.demosaic.modelId === 'kiyo-ltx-v1.2'
  const usesLtxSmudgeRescue = Boolean(request.blurRescue?.enabled)
    && request.demosaic.modelId === 'kiyo-ltx-v1.2'
    && (request.blurRescue?.backend ?? 'auto') === 'auto'
  return request.render && (usesLtxDemosaic || usesLtxSmudgeRescue)
    ? TIMEOUT_MS.ltxFrame
    : TIMEOUT_MS.frame
}

export async function requestPlayableMediaStream(
  connection: CoreConnection,
  path: string,
  options: PreviewRequestOptions = {},
): Promise<PreviewResult<PreviewMediaStream>> {
  if (path.trim().length === 0) {
    return failure('rejected', 'No video path to stream.', false)
  }
  const target = resolveTarget(connection)
  if (!target) {
    return failure('disconnected', 'The desktop core is not connected.', false)
  }
  const response = await postPreviewRoute(
    connection,
    PREVIEW_MEDIA_TICKET_PATH,
    { path, ...(options.retry === true ? { retry: true } : {}) },
    options.timeoutMs ?? TIMEOUT_MS.mediaTicket,
    options,
  )
  if (!response.ok) return response
  if (!isRecord(response.value)) return invalidResponse()
  const streamPath = response.value.stream_path
  const mediaType = response.value.media_type
  const transcoded = response.value.transcoded === true
  const rawMode = response.value.mode
  const mode: PreviewMediaStreamMode | undefined =
    rawMode === 'direct'
    || rawMode === 'remux'
    || rawMode === 'live_transcode'
    || rawMode === 'cached_proxy'
    || rawMode === 'preparing'
      ? rawMode
      : undefined
  const rawStatus = response.value.status
  const status: 'ready' | 'preparing' | 'error' | undefined =
    rawStatus === 'ready' || rawStatus === 'preparing' || rawStatus === 'error'
      ? rawStatus
      : undefined
  const jobId = typeof response.value.job_id === 'string' ? response.value.job_id : null
  const message = typeof response.value.message === 'string' ? response.value.message : null
  if (typeof streamPath !== 'string' || !streamPath.startsWith('/api/v1/preview/stream/')) {
    return invalidResponse()
  }
  return {
    ok: true,
    value: {
      streamUrl: `${target.baseUrl}${streamPath}`,
      mediaType: typeof mediaType === 'string' && mediaType ? mediaType : 'video/mp4',
      transcoded,
      ...(mode !== undefined ? { mode } : {}),
      ...(status !== undefined ? { status } : {}),
      ...(jobId !== null ? { jobId } : {}),
      ...(message !== null ? { message } : {}),
    },
  }
}

export async function cancelPreviewRequest(
  connection: CoreConnection,
  requestId: string,
  options: PreviewRequestOptions = {},
): Promise<PreviewResult<{ cancelled: boolean }>> {
  if (!requestId.trim()) {
    return { ok: true, value: { cancelled: false } }
  }
  const response = await postPreviewRoute(
    connection,
    PREVIEW_CANCEL_PATH,
    { request_id: requestId },
    options.timeoutMs ?? TIMEOUT_MS.cancel,
    options,
  )
  if (!response.ok) return response
  const cancelled = isRecord(response.value) && response.value.cancelled === true
  return { ok: true, value: { cancelled } }
}

export async function unloadPreviewModels(
  connection: CoreConnection,
  options: PreviewRequestOptions = {},
): Promise<PreviewResult<{ released: boolean }>> {
  const response = await postPreviewRoute(connection, PREVIEW_UNLOAD_PATH, {}, options.timeoutMs ?? TIMEOUT_MS.unload, options)
  if (!response.ok) return response
  const released = isRecord(response.value) && (
    response.value.released === true
    || response.value.cuda_cache_cleared === true
    || typeof response.value.unloaded_models === 'number'
  )
  return { ok: true, value: { released } }
}

/** Snake-case wire body for POST /api/v1/preview/frame matching nirmal-core preview.py. */
export function buildPreviewFrameBody(request: PreviewFrameRequest): Record<string, unknown> {
  const wantBlur = Boolean(request.blurRescue?.enabled)
  const wantFace = Boolean(request.faceEnhancement?.enabled)
  const wantSub = Boolean(request.subtitlePreview?.enabled)
  const hasExtended = wantBlur || wantFace || wantSub

  let renderMode: PreviewRenderMode = 'original'
  if (request.render) {
    if (hasExtended) {
      const enabledCount =
        (request.demosaic.enabled ? 1 : 0)
        + (wantBlur ? 1 : 0)
        + (wantFace ? 1 : 0)
        + (request.upscale.enabled ? 1 : 0)
        + (wantSub ? 1 : 0)
      if (enabledCount === 1 && wantBlur) {
        renderMode = 'deblur'
      } else if (enabledCount === 1 && wantFace) {
        renderMode = 'face'
      } else if (enabledCount === 1 && wantSub) {
        renderMode = 'subtitle'
      } else {
        renderMode = 'multi'
      }
    } else if (request.demosaic.enabled && request.upscale.enabled) {
      renderMode = 'demosaic_and_upscale'
    } else if (request.demosaic.enabled) {
      renderMode = 'demosaic'
    } else if (request.upscale.enabled) {
      renderMode = 'upscale'
    } else if (request.convert_settings !== undefined) {
      renderMode = 'convert'
    }
  }
  const restorationModelId = request.demosaic.modelId === 'kiyo-ltx-v1.2' ? 'kiyo-ltx-v1.2' : 'kiyo-v4'
  const allowedUpscalers = new Set(['auto', 'fast.span', 'fast.realplksr', 'fast.realesrgan-x4plus'])
  const upscaleModelId = allowedUpscalers.has(request.upscale.modelId) ? request.upscale.modelId : 'auto'
  const frameSelector = request.frameIndex !== undefined
    ? { frame_index: request.frameIndex }
    : { timestamp_seconds: request.timestampSeconds }
  return {
    path: request.path,
    ...frameSelector,
    ...(typeof request.requestId === 'string' && request.requestId.trim().length > 0
      ? { request_id: request.requestId.trim() }
      : {}),
    render_mode: renderMode,
    restoration_model_id: restorationModelId,
    ...(request.demosaic.rescueMode ? { rescue_mode: request.demosaic.rescueMode } : {}),
    upscale_model_id: upscaleModelId,
    max_preview_edge: 1280,
    ...(request.upscale.enabled && [1.5, 2.0, 4.0].includes(request.upscale.scaleFactor)
      ? { scale_factor: request.upscale.scaleFactor }
      : {}),
    ...(request.convert_settings !== undefined ? { convert_settings: request.convert_settings } : {}),
    ...(request.nonCommercialAccepted !== undefined ? { non_commercial_accepted: request.nonCommercialAccepted } : {}),
    ...(typeof request.strength === 'number' && Number.isFinite(request.strength) ? { restoration_strength: request.strength } : {}),
    ...(hasExtended ? { demosaic_enabled: request.demosaic.enabled } : {}),
    ...(wantBlur ? { blur_rescue_enabled: true, blur_backend: request.blurRescue?.backend ?? 'auto' } : {}),
    ...(wantFace ? { face_enhancement_enabled: true, face_backend: request.faceEnhancement?.backend ?? 'auto' } : {}),
    ...(wantSub ? {
      subtitle_preview_enabled: true,
      subtitle_checkpoint: request.subtitlePreview?.checkpoint ?? 'faster-whisper-small',
      subtitle_task: request.subtitlePreview?.task ?? 'transcribe',
    } : {}),
    ...(request.roiBox ? { roi_box: request.roiBox } : {}),
  }
}

export function parseProbeResponse(payload: unknown): PreviewResult<PreviewVideoInfo> {
  if (!isRecord(payload)) return invalidResponse()
  const { width, height, fps, frame_count: frameCount, duration_seconds: duration, codec, size_bytes: sizeBytes } = payload
  if (!isPositiveInteger(width) || !isPositiveInteger(height)) return invalidResponse()
  if (typeof fps !== 'number' || !Number.isFinite(fps) || fps <= 0) return invalidResponse()
  if (!isPositiveInteger(frameCount)) return invalidResponse()
  if (typeof duration !== 'number' || !Number.isFinite(duration) || duration < 0) return invalidResponse()
  if (typeof codec !== 'string' || codec.length === 0 || codec.length > 32) return invalidResponse()
  if (sizeBytes !== undefined && sizeBytes !== null && !isNonNegativeInteger(sizeBytes)) return invalidResponse()
  return {
    ok: true,
    value: {
      width,
      height,
      fps,
      frameCount,
      durationSeconds: duration,
      codec,
      ...(typeof sizeBytes === 'number' ? { sizeBytes } : {}),
      ...(typeof payload.frame_count_estimated === 'boolean' ? { frameCountEstimated: payload.frame_count_estimated } : {}),
      ...(typeof payload.is_vfr === 'boolean' ? { isVfr: payload.is_vfr } : {}),
      ...(typeof payload.can_direct_play === 'boolean' ? { canDirectPlay: payload.can_direct_play } : {}),
      ...(typeof payload.needs_transcode === 'boolean' ? { needsTranscode: payload.needs_transcode } : {}),
      ...(typeof payload.audio_codec === 'string' || payload.audio_codec === null ? { audioCodec: payload.audio_codec } : {}),
      ...(typeof payload.container === 'string' || payload.container === null ? { container: payload.container } : {}),
    },
  }
}

export function parseFrameResponse(payload: unknown): PreviewResult<PreviewFrameResult> {
  if (!isRecord(payload)) return invalidResponse()
  const frameIndex = payload.frame_index
  const original = payload.original_data_url
  const renderedDataUrl = payload.rendered_data_url ?? null
  const renderMs = payload.render_ms ?? null
  const activeModelId = payload.model_used ?? payload.active_model_id ?? null
  if (!isNonNegativeInteger(frameIndex)) return invalidResponse()
  if (!isImageDataUrl(original)) return invalidResponse()
  if (!isNullableImageDataUrl(renderedDataUrl)) return invalidResponse()
  if (!isNullableNonNegativeNumber(renderMs)) return invalidResponse()
  if (!isNullableString(activeModelId)) return invalidResponse()
  let convertEstimate: PreviewConvertEstimate | null | undefined
  if (Object.hasOwn(payload, 'convert_estimate')) {
    const rawEst = payload.convert_estimate
    if (rawEst === null) {
      convertEstimate = null
    } else if (isRecord(rawEst)) {
      const {
        estimated_bytes = null,
        estimated_ratio = null,
        estimated_vmaf = null,
        estimated_xpsnr = null,
        chosen_crf = null,
        encoder = null,
        vmaf_floor_warning: rawFloorWarning = null,
      } = rawEst
      if (
        !isNullableNonNegativeNumber(estimated_bytes)
        || !isNullableNonNegativeNumber(estimated_ratio)
        || !isNullableNonNegativeNumber(estimated_vmaf)
        || !isNullableNonNegativeNumber(estimated_xpsnr)
        || !isNullableNonNegativeNumber(chosen_crf)
        || !isNullableString(encoder)
        || (rawFloorWarning !== null && typeof rawFloorWarning !== 'boolean' && typeof rawFloorWarning !== 'string')
      ) {
        return invalidResponse()
      }
      const floorWarning = typeof rawFloorWarning === 'string'
        ? (rawFloorWarning.trim() || null)
        : rawFloorWarning === true
          ? 'Estimated VMAF is below the minimum quality floor.'
          : null
      convertEstimate = {
        estimated_bytes,
        estimated_ratio,
        estimated_vmaf,
        estimated_xpsnr,
        chosen_crf,
        encoder,
        ...(Object.hasOwn(rawEst, 'vmaf_floor_warning') ? { vmaf_floor_warning: floorWarning } : {}),
      }
    } else {
      return invalidResponse()
    }
  }
  const renderError = typeof payload.render_error === 'string' && payload.render_error.trim().length > 0
    ? payload.render_error.trim()
    : null
  const stagesApplied = Array.isArray(payload.stages_applied)
    ? payload.stages_applied.filter((s): s is string => typeof s === 'string')
    : undefined
  const sharpnessDeltaPct = typeof payload.sharpness_delta_pct === 'number' && Number.isFinite(payload.sharpness_delta_pct)
    ? payload.sharpness_delta_pct
    : null
  const subtitleText = typeof payload.subtitle_text === 'string' ? payload.subtitle_text : null
  const subtitleLanguage = typeof payload.subtitle_language === 'string' ? payload.subtitle_language : null
  const cacheHit = typeof payload.cache_hit === 'boolean' ? payload.cache_hit : undefined
  const decodeMs = typeof payload.decode_ms === 'number' && Number.isFinite(payload.decode_ms) && payload.decode_ms >= 0
    ? payload.decode_ms
    : undefined

  return {
    ok: true,
    value: {
      frameIndex,
      originalDataUrl: original,
      renderedDataUrl,
      renderMs,
      activeModelId,
      ...(renderError !== null ? { renderError } : {}),
      ...(stagesApplied !== undefined ? { stagesApplied } : {}),
      ...(sharpnessDeltaPct !== null ? { sharpnessDeltaPct } : {}),
      ...(subtitleText !== null ? { subtitleText } : {}),
      ...(subtitleLanguage !== null ? { subtitleLanguage } : {}),
      ...(cacheHit !== undefined ? { cacheHit } : {}),
      ...(decodeMs !== undefined ? { decodeMs } : {}),
      ...(convertEstimate === undefined ? {} : { convert_estimate: convertEstimate }),
    },
  }
}

/** Removes the session token and any bearer credential from text before it reaches the UI. */
export function redactPreviewText(text: string, token: string | null): string {
  let redacted = token && token.length > 0 ? text.split(token).join('[redacted]') : text
  redacted = redacted.replace(/Bearer\s+\S+/gi, 'Bearer [redacted]')
  redacted = redacted.trim()
  return redacted.length > MAX_MESSAGE_LENGTH ? `${redacted.slice(0, MAX_MESSAGE_LENGTH)}…` : redacted
}

interface ConnectionTarget {
  baseUrl: string
  token: string
}

function resolveTarget(connection: CoreConnection): ConnectionTarget | null {
  if (!connection.connected) return null
  const { port, sessionToken } = connection
  if (typeof port !== 'number' || !Number.isInteger(port) || port < 1 || port > 65535) return null
  if (typeof sessionToken !== 'string' || sessionToken.length === 0) return null
  return { baseUrl: `http://127.0.0.1:${port}`, token: sessionToken }
}

async function postPreviewRoute(
  connection: CoreConnection,
  route: string,
  body: Record<string, unknown>,
  timeoutMs: number,
  options: PreviewRequestOptions,
): Promise<PreviewResult<unknown>> {
  const target = resolveTarget(connection)
  if (!target) {
    return failure('disconnected', 'The desktop core is not connected.', false)
  }
  const fetchImpl = options.fetchImpl ?? globalThis.fetch
  if (typeof fetchImpl !== 'function') {
    return failure('unreachable', 'This environment cannot reach the Nirmal core preview service.', false)
  }

  const controller = new AbortController()
  let timedOut = false
  const timer = setTimeout(() => {
    timedOut = true
    controller.abort()
  }, timeoutMs)
  const forwardAbort = () => controller.abort()
  if (options.signal?.aborted) controller.abort()
  options.signal?.addEventListener('abort', forwardAbort, { once: true })

  try {
    const response = await fetchImpl(`${target.baseUrl}${route}`, {
      method: 'POST',
      headers: {
        Accept: 'application/json',
        'Content-Type': 'application/json',
        [PREVIEW_TOKEN_HEADER]: `Bearer ${target.token}`,
      },
      body: JSON.stringify(body),
      signal: controller.signal,
    })
    const payload = await readJson(response)
    if (!response.ok) {
      return mapHttpFailure(response.status, payload, target.token)
    }
    return { ok: true, value: payload }
  } catch {
    if (options.signal?.aborted && !timedOut) {
      return failure('cancelled', 'Preview request was cancelled.', true)
    }
    if (timedOut) {
      const routeTimeoutMessage = route === PREVIEW_PROBE_PATH
        ? 'Video probe timed out while reading container metadata.'
        : route === PREVIEW_MEDIA_TICKET_PATH
          ? 'Preparing the playable video stream timed out.'
          : route === PREVIEW_FRAME_PATH
            ? 'Rendering the preview frame timed out.'
            : 'The core preview request timed out.'
      return failure('unreachable', routeTimeoutMessage, true)
    }
    return failure('unreachable', 'Could not reach the Nirmal core preview service.', true)
  } finally {
    clearTimeout(timer)
    options.signal?.removeEventListener('abort', forwardAbort)
  }
}

function mapHttpFailure(status: number, payload: unknown, token: string): PreviewResult<never> {
  const envelope = isRecord(payload) && isRecord(payload.error) ? payload.error : payload
  const serverCode = isRecord(envelope) && typeof envelope.code === 'string' ? envelope.code : null
  const serverMessage = isRecord(envelope) && typeof envelope.message === 'string'
    ? redactPreviewText(envelope.message, token)
    : null
  if (status === 401 || status === 403) {
    return failure('unauthorized', 'The core rejected the preview session. Reconnect the desktop core.', false)
  }
  if (status === 404) {
    return failure('rejected', 'This core build does not provide the instant preview endpoint yet.', false)
  }
  if (status === 503 || (serverCode !== null && NOT_READY_CODES.has(serverCode))) {
    return failure('not_ready', serverMessage || 'A GPU model is still loading. Try again shortly.', true)
  }
  const retryable = isRecord(envelope) && envelope.retryable === true
  return failure('rejected', serverMessage || `Preview request failed (${status}).`, retryable)
}

async function readJson(response: Response): Promise<unknown> {
  try {
    return await response.json()
  } catch {
    return undefined
  }
}

function failure(code: PreviewErrorCode, message: string, retryable: boolean): { ok: false; code: PreviewErrorCode; message: string; retryable: boolean } {
  return { ok: false, code, message, retryable }
}

function invalidResponse(): PreviewResult<never> {
  return failure('invalid_response', 'The core returned an unreadable preview response.', false)
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function isPositiveInteger(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value > 0
}

function isImageDataUrl(value: unknown): value is string {
  return typeof value === 'string' && value.length < 64_000_000 && DATA_URL_PATTERN.test(value)
}

function isNullableImageDataUrl(value: unknown): value is string | null {
  return value === null || isImageDataUrl(value)
}

function isNonNegativeInteger(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0
}

function isNullableNonNegativeNumber(value: unknown): value is number | null {
  return value === null || (typeof value === 'number' && Number.isFinite(value) && value >= 0)
}

function isNullableString(value: unknown): value is string | null {
  return value === null || typeof value === 'string'
}
