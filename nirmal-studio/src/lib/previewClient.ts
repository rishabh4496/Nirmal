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
import type {
  CoverageMode,
  GpuAccelerationRung,
  InstantFrameTier,
  InstantFrameWsRequest,
  InstantFrameWsResponseHeader,
} from './telemetry_types'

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
export const PREVIEW_WS_PATH = '/api/v2/preview/ws'
/** Raw-byte upload of a browser-picked File. A 404 means this core build cannot stage files. */
export const PREVIEW_STAGE_UPLOAD_PATH = '/api/v1/preview/stage-upload'

export const STILL_IMAGE_EXTENSIONS = [
  '.png',
  '.jpg',
  '.jpeg',
  '.webp',
  '.bmp',
  '.tif',
  '.tiff',
] as const

const STILL_IMAGE_EXTENSION_SET = new Set<string>(STILL_IMAGE_EXTENSIONS)
const GPU_RUNGS = new Set<GpuAccelerationRung>([
  'RUNG_1_TENSORRT_RTX',
  'RUNG_2_TORCH_COMPILE_OR_ORT_CUDA',
  'RUNG_3_PYTORCH_CUDA_FP16',
  'RUNG_4_DIAGNOSTIC_CPU',
])
const WS_MIME_TYPES = new Set<InstantFrameWsResponseHeader['mime_type']>([
  'image/webp',
  'image/png',
  'application/octet-stream',
])
const WS_PACKET_TYPES = new Set<InstantFrameWsResponseHeader['type']>([
  'preview.frame',
  'preview.cancelled',
  'preview.error',
])

export type PreviewMediaKind = 'video' | 'image'

const TIMEOUT_MS = {
  probe: 15_000,
  frame: 90_000,
  // The isolated LTX worker permits a 20-minute first inference. Leave one minute
  // for the preview API to serialize and return the completed image response.
  ltxFrame: 1_260_000,
  unload: 10_000,
  mediaTicket: 30_000,
  cancel: 5_000,
  // Browser-picked files are copied to the core as raw bytes; large video can take minutes.
  stageUpload: 600_000,
} as const
/** Minimum pause before the session tries to return from HTTP fallback to the binary WebSocket. */
export const WS_RECONNECT_COOLDOWN_MS = 3_000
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
  mediaKind?: PreviewMediaKind
  sizeBytes?: number | null
  frameCountEstimated?: boolean
  isVfr?: boolean
  canDirectPlay?: boolean
  needsTranscode?: boolean
  audioCodec?: string | null
  container?: string | null
  pixelFormat?: string | null
}

export interface PreviewMediaInfo extends PreviewVideoInfo {
  mediaKind: PreviewMediaKind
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

export function isStillImagePath(path: string): boolean {
  const trimmed = path.trim()
  if (!trimmed) return false
  const slash = Math.max(trimmed.lastIndexOf('/'), trimmed.lastIndexOf('\\'))
  const basename = slash >= 0 ? trimmed.slice(slash + 1) : trimmed
  const dot = basename.lastIndexOf('.')
  if (dot <= 0) return false
  return STILL_IMAGE_EXTENSION_SET.has(basename.slice(dot).toLowerCase())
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

export async function probeMediaPreview(
  connection: CoreConnection,
  path: string,
  options: PreviewRequestOptions = {},
): Promise<PreviewResult<PreviewMediaInfo>> {
  const result = await probeVideoPreview(connection, path, options)
  if (!result.ok) return result
  const mediaKind: PreviewMediaKind = result.value.mediaKind ?? (isStillImagePath(path) ? 'image' : 'video')
  return {
    ok: true,
    value: {
      ...result.value,
      mediaKind,
    },
  }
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

/**
 * Copies a browser-picked File into the core's staging area as raw bytes, so the core can probe
 * and render it with real GPU Instant Frame. Fails closed without a connected core. Callers keep
 * playing from the blob: URL whenever this returns a failure.
 */
export async function uploadBrowserMediaToCore(
  connection: CoreConnection,
  file: Blob & { readonly name: string },
  options: PreviewRequestOptions = {},
): Promise<PreviewResult<{ path: string }>> {
  const target = resolveTarget(connection)
  if (!target) {
    return failure('disconnected', 'The desktop core is not connected.', false)
  }
  const fetchImpl = options.fetchImpl ?? globalThis.fetch
  if (typeof fetchImpl !== 'function') {
    return failure('unreachable', 'This environment cannot reach the Nirmal core preview service.', false)
  }

  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), options.timeoutMs ?? TIMEOUT_MS.stageUpload)
  const forwardAbort = () => controller.abort()
  if (options.signal?.aborted) controller.abort()
  options.signal?.addEventListener('abort', forwardAbort, { once: true })

  try {
    const response = await fetchImpl(`${target.baseUrl}${PREVIEW_STAGE_UPLOAD_PATH}`, {
      method: 'POST',
      headers: {
        Accept: 'application/json',
        [PREVIEW_TOKEN_HEADER]: `Bearer ${target.token}`,
        'X-Nirmal-Filename': encodeURIComponent(file.name),
        'Content-Type': file.type || 'application/octet-stream',
      },
      body: file,
      signal: controller.signal,
    })
    const payload = await readJson(response)
    if (!response.ok) return mapHttpFailure(response.status, payload, target.token)
    if (!isRecord(payload) || typeof payload.path !== 'string' || payload.path.trim().length === 0) {
      return invalidResponse()
    }
    return { ok: true, value: { path: payload.path } }
  } catch {
    if (options.signal?.aborted) {
      return failure('cancelled', 'Upload was cancelled.', true)
    }
    return failure('unreachable', 'Could not copy the file to the Nirmal core.', true)
  } finally {
    clearTimeout(timer)
    options.signal?.removeEventListener('abort', forwardAbort)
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
      ...(payload.media_kind === 'video' || payload.media_kind === 'image' ? { mediaKind: payload.media_kind } : {}),
      ...(typeof sizeBytes === 'number' ? { sizeBytes } : {}),
      ...(typeof payload.frame_count_estimated === 'boolean' ? { frameCountEstimated: payload.frame_count_estimated } : {}),
      ...(typeof payload.is_vfr === 'boolean' ? { isVfr: payload.is_vfr } : {}),
      ...(typeof payload.can_direct_play === 'boolean' ? { canDirectPlay: payload.can_direct_play } : {}),
      ...(typeof payload.needs_transcode === 'boolean' ? { needsTranscode: payload.needs_transcode } : {}),
      ...(typeof payload.audio_codec === 'string' || payload.audio_codec === null ? { audioCodec: payload.audio_codec } : {}),
      ...(typeof payload.container === 'string' || payload.container === null ? { container: payload.container } : {}),
      ...(typeof payload.pixel_format === 'string' || payload.pixel_format === null ? { pixelFormat: payload.pixel_format } : {}),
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

// ---------------------------------------------------------------------------
// Stage 2 (Pillar C): Binary WebSocket Instant Frame Transport (v2)
// ---------------------------------------------------------------------------

/**
 * Optional hints a core may add to a frame header. The shared telemetry contract is frozen, so they
 * live here. An absent or malformed hint is simply missing: the frame still renders.
 */
export interface InstantFrameHeaderHints {
  engine_used?: string
  detected_regions?: number
  fallback_used?: boolean
  preview_note?: string
}

export type InstantFrameResponseHeader = InstantFrameWsResponseHeader & InstantFrameHeaderHints

export interface ParsedInstantFramePacket {
  header: InstantFrameResponseHeader
  imageBytes: Uint8Array
}

export function encodeInstantFrameBinaryPacket(
  header: InstantFrameWsResponseHeader,
  imageBytes: Uint8Array = new Uint8Array(0),
): Uint8Array {
  const headerBytes = new TextEncoder().encode(JSON.stringify(header))
  const out = new Uint8Array(4 + headerBytes.byteLength + imageBytes.byteLength)
  const view = new DataView(out.buffer, out.byteOffset, out.byteLength)
  view.setUint32(0, headerBytes.byteLength, false)
  out.set(headerBytes, 4)
  out.set(imageBytes, 4 + headerBytes.byteLength)
  return out
}

export function parseInstantFrameBinaryPacket(
  packet: ArrayBuffer | Uint8Array,
): PreviewResult<ParsedInstantFramePacket> {
  const bytes = packet instanceof Uint8Array ? packet : new Uint8Array(packet)
  if (bytes.byteLength < 4) {
    return invalidResponse()
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  const headerLength = view.getUint32(0, false)
  if (headerLength === 0 || 4 + headerLength > bytes.byteLength) {
    return invalidResponse()
  }
  let parsed: unknown
  try {
    const jsonText = new TextDecoder('utf-8', { fatal: true }).decode(
      bytes.subarray(4, 4 + headerLength),
    )
    parsed = JSON.parse(jsonText)
  } catch {
    return invalidResponse()
  }
  const header = parseInstantFrameHeader(parsed)
  if (!header) {
    return invalidResponse()
  }
  const imageBytes = bytes.slice(4 + headerLength)
  return {
    ok: true,
    value: {
      header,
      imageBytes,
    },
  }
}

/** Reads the optional hints leniently: a wrong type is dropped, never a reason to reject the frame. */
function parseHeaderHints(value: Record<string, unknown>): InstantFrameHeaderHints {
  const hints: InstantFrameHeaderHints = {}
  const engine = typeof value.engine_used === 'string' ? value.engine_used.trim() : ''
  if (engine) hints.engine_used = engine
  if (isNonNegativeInteger(value.detected_regions)) hints.detected_regions = value.detected_regions
  if (typeof value.fallback_used === 'boolean') hints.fallback_used = value.fallback_used
  const note = typeof value.preview_note === 'string' ? value.preview_note.trim() : ''
  if (note) hints.preview_note = note
  return hints
}

function parseInstantFrameHeader(value: unknown): InstantFrameResponseHeader | null {
  if (!isRecord(value)) return null
  const type = value.type
  if (typeof type !== 'string' || !WS_PACKET_TYPES.has(type as InstantFrameWsResponseHeader['type'])) {
    return null
  }
  const requestSeq = value.request_seq
  if (!isPositiveInteger(requestSeq)) return null
  const tier = value.tier
  if (tier !== null && tier !== 1 && tier !== 2) return null
  const frameIndex = value.frame_index
  if (!isNonNegativeInteger(frameIndex)) return null
  const width = value.width
  const height = value.height
  if (!isNonNegativeInteger(width) || !isNonNegativeInteger(height)) return null
  const mimeType = value.mime_type
  if (typeof mimeType !== 'string' || !WS_MIME_TYPES.has(mimeType as InstantFrameWsResponseHeader['mime_type'])) {
    return null
  }
  const elapsedMs = value.elapsed_ms
  if (typeof elapsedMs !== 'number' || !Number.isFinite(elapsedMs) || elapsedMs < 0) return null
  const gpuRung = value.gpu_rung
  if (gpuRung !== null && (typeof gpuRung !== 'string' || !GPU_RUNGS.has(gpuRung as GpuAccelerationRung))) {
    return null
  }
  const temporalWindowUsed = value.temporal_window_used
  if (!isNonNegativeInteger(temporalWindowUsed)) return null
  const cancelled = value.cancelled
  if (typeof cancelled !== 'boolean') return null

  const assetUrl = value.asset_url
  if (assetUrl !== undefined && assetUrl !== null && typeof assetUrl !== 'string') return null

  let parsedError: InstantFrameWsResponseHeader['error'] = null
  if (value.error !== undefined && value.error !== null) {
    if (!isRecord(value.error)) return null
    if (
      typeof value.error.code !== 'string'
      || typeof value.error.message !== 'string'
      || typeof value.error.retryable !== 'boolean'
      || !isRecord(value.error.details)
    ) {
      return null
    }
    parsedError = {
      code: value.error.code,
      message: value.error.message,
      retryable: value.error.retryable,
      details: value.error.details,
    }
  }

  return {
    type: type as InstantFrameWsResponseHeader['type'],
    request_seq: requestSeq,
    tier: tier as InstantFrameTier | null,
    frame_index: frameIndex,
    width,
    height,
    mime_type: mimeType as InstantFrameWsResponseHeader['mime_type'],
    elapsed_ms: elapsedMs,
    gpu_rung: gpuRung as GpuAccelerationRung | null,
    temporal_window_used: temporalWindowUsed,
    cancelled,
    ...(assetUrl !== undefined ? { asset_url: assetUrl } : {}),
    ...(value.error !== undefined ? { error: parsedError } : {}),
    ...parseHeaderHints(value),
  }
}

export type InstantFrameSessionState =
  | 'idle'
  | 'connecting'
  | 'authenticating'
  | 'connected'
  | 'fallback_http'
  | 'closed'
  | 'error'

export interface InstantFrameSocketLike {
  binaryType: string
  readyState: number
  addEventListener(type: 'open', listener: () => void): void
  addEventListener(type: 'message', listener: (event: { data: unknown }) => void): void
  addEventListener(type: 'error', listener: () => void): void
  addEventListener(type: 'close', listener: (event: { code?: number; reason?: string }) => void): void
  removeEventListener?(type: string, listener: (...args: unknown[]) => void): void
  send(data: string | ArrayBuffer | Uint8Array): void
  close(code?: number, reason?: string): void
}

export type InstantFrameSocketConstructor = new (url: string) => InstantFrameSocketLike

export interface ObjectUrlManagerLike {
  createObjectURL(blob: Blob): string
  revokeObjectURL(url: string): void
}

export interface InstantFrameDelivered {
  requestSeq: number
  tier: InstantFrameTier
  frameIndex: number
  width: number
  height: number
  mimeType: InstantFrameWsResponseHeader['mime_type']
  elapsedMs: number
  gpuRung: GpuAccelerationRung | null
  temporalWindowUsed: number
  blob: Blob
  objectUrl: string
  transport: 'ws' | 'http_fallback'
  header: InstantFrameResponseHeader
  /** Normalized from the header hints. Absent on the HTTP fallback, which reports none. */
  engineUsed?: string | null
  detectedRegions?: number | null
  fallbackUsed?: boolean
  previewNote?: string | null
}

export interface InstantFrameCancelledEvent {
  requestSeq: number
  tier: InstantFrameTier | null
  frameIndex: number
}

export interface InstantFrameErrorEvent {
  requestSeq: number | null
  code: PreviewErrorCode | string
  message: string
  retryable: boolean
}

export type InstantFrameRequestInput = Omit<InstantFrameWsRequest, 'type' | 'request_seq'> & {
  /** Optional legacy HTTP preview request used when WS falls back to HTTP. */
  httpFallbackRequest?: PreviewFrameRequest
}

export interface InstantFrameSessionOptions {
  connection: CoreConnection
  onTier1Frame?: (frame: InstantFrameDelivered) => void
  onTier2Frame?: (frame: InstantFrameDelivered) => void
  onCancelled?: (info: InstantFrameCancelledEvent) => void
  onError?: (error: InstantFrameErrorEvent) => void
  onStateChange?: (state: InstantFrameSessionState) => void
  webSocketImpl?: InstantFrameSocketConstructor
  fetchImpl?: typeof fetch
  urlImpl?: ObjectUrlManagerLike
  enableHttpFallback?: boolean
  /** Cooldown between background WebSocket reconnect attempts while in HTTP fallback. */
  wsReconnectCooldownMs?: number
}

const WS_OPEN_READY_STATE = 1
/** How many cancelled sequence numbers are remembered. A late frame past this window is still stale by seq. */
const CANCELLED_SEQ_MEMORY = 64

function defaultUrlManager(): ObjectUrlManagerLike {
  return {
    createObjectURL: (blob: Blob) => URL.createObjectURL(blob),
    revokeObjectURL: (url: string) => URL.revokeObjectURL(url),
  }
}

function dataUrlToBlob(dataUrl: string): { blob: Blob; mimeType: 'image/webp' | 'image/png' } | null {
  const comma = dataUrl.indexOf(',')
  if (comma < 0) return null
  const prefix = dataUrl.slice(0, comma)
  const base64 = dataUrl.slice(comma + 1)
  const mimeType: 'image/webp' | 'image/png' = prefix.includes('image/webp') ? 'image/webp' : 'image/png'
  const binary = atob(base64)
  const bytes = new Uint8Array(binary.length)
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i)
  }
  return { blob: new Blob([bytes], { type: mimeType }), mimeType }
}

function buildFallbackHttpRequest(
  request: InstantFrameWsRequest,
  override?: PreviewFrameRequest,
): PreviewFrameRequest {
  if (override) return override
  const mode = request.render_mode
  const render = mode !== 'original'
  const demosaicEnabled = render && (mode === 'demosaic' || mode === 'demosaic_and_upscale' || mode === 'multi')
  const upscaleEnabled = render && (mode === 'upscale' || mode === 'demosaic_and_upscale' || (mode === 'multi' && request.scale_factor != null))
  const blurEnabled = render && (mode === 'deblur' || (mode === 'multi' && request.blur_backend !== 'off'))
  const faceEnabled = render && (mode === 'face' || Boolean(request.face_identity?.face_enhancement_enabled))
  const selector = request.frame_index != null
    ? { frameIndex: request.frame_index }
    : { timestampSeconds: request.timestamp_seconds ?? 0 }
  return {
    path: request.path,
    ...selector,
    requestId: `if-ws-fallback-${request.request_seq}`,
    render,
    demosaic: {
      enabled: demosaicEnabled,
      modelId: request.restoration_model_id ?? 'kiyo-v4',
      rescueMode: 'auto_guided',
      sensitivity: 'normal',
      quantization: 'auto',
    },
    upscale: {
      enabled: upscaleEnabled,
      modelId: request.upscale_model_id ?? 'fast.span',
      family: 'fast',
      preset: 'fast',
      scaleFactor: request.scale_factor ?? 2.0,
    },
    ...(blurEnabled ? {
      blurRescue: {
        enabled: true,
        backend: request.blur_backend === 'restormer_defocus' || request.blur_backend === 'restormer_motion'
          ? request.blur_backend
          : 'auto',
      },
    } : {}),
    ...(faceEnabled ? {
      faceEnhancement: {
        enabled: true,
        backend: request.face_identity?.face_backend ?? 'auto',
      },
    } : {}),
    ...(request.roi_box ? { roiBox: request.roi_box } : {}),
    ...(request.non_commercial_accepted !== undefined ? { nonCommercialAccepted: request.non_commercial_accepted } : {}),
    ...(request.restoration_strength !== undefined ? { strength: request.restoration_strength } : {}),
  }
}

/**
 * Manages a persistent Binary WebSocket Instant Frame v2 session with:
 * - Monotonic request_seq generation & automatic stale-request cancellation
 * - Progressive Tier 1 -> Tier 2 frame callbacks backed by Blob object URLs
 * - Deterministic URL.revokeObjectURL cleanup so rapid scrubbing never leaks memory
 * - Automatic HTTP fallback if the WebSocket closes unexpectedly
 */
export class InstantFrameSessionClient {
  private readonly connection: CoreConnection
  private readonly options: InstantFrameSessionOptions
  private readonly urlManager: ObjectUrlManagerLike
  private readonly enableHttpFallback: boolean

  private seqCounter = 0
  private latestSeq = 0
  private state: InstantFrameSessionState = 'idle'
  private socket: InstantFrameSocketLike | null = null
  private authenticated = false
  private disposed = false

  private pendingWsRequest: { wire: InstantFrameWsRequest; fallback?: PreviewFrameRequest } | null = null
  private activeWsRequest: { wire: InstantFrameWsRequest; fallback?: PreviewFrameRequest } | null = null
  private fallbackAbort: AbortController | null = null
  private activeTierUrls: Partial<Record<InstantFrameTier, string>> = {}
  private readonly wsReconnectCooldownMs: number
  private nextReconnectAt = 0
  /** Sequence numbers the caller cancelled, so their late frames never allocate an object URL. */
  private readonly cancelledSeqs = new Set<number>()

  constructor(options: InstantFrameSessionOptions) {
    this.connection = options.connection
    this.options = options
    this.urlManager = options.urlImpl ?? defaultUrlManager()
    this.enableHttpFallback = options.enableHttpFallback !== false
    this.wsReconnectCooldownMs = Math.max(0, options.wsReconnectCooldownMs ?? WS_RECONNECT_COOLDOWN_MS)
  }

  getState(): InstantFrameSessionState {
    return this.state
  }

  getLatestRequestSeq(): number {
    return this.latestSeq
  }

  nextRequestSeq(): number {
    this.seqCounter += 1
    return this.seqCounter
  }

  connect(): boolean {
    if (this.disposed) return false
    const target = resolveTarget(this.connection)
    if (!target) {
      this.setState('error')
      this.options.onError?.({
        requestSeq: null,
        code: 'disconnected',
        message: 'The desktop core is not connected.',
        retryable: false,
      })
      return false
    }
    if (this.socket && (this.state === 'connecting' || this.state === 'authenticating' || this.state === 'connected')) {
      return true
    }

    const SocketCtor = this.options.webSocketImpl
      ?? (globalThis.WebSocket as unknown as InstantFrameSocketConstructor | undefined)
    if (typeof SocketCtor !== 'function') {
      this.setState(this.enableHttpFallback ? 'fallback_http' : 'error')
      if (!this.enableHttpFallback) {
        this.options.onError?.({
          requestSeq: null,
          code: 'unreachable',
          message: 'WebSocket transport is unavailable in this environment.',
          retryable: false,
        })
      }
      return false
    }

    const wsUrl = `${target.baseUrl.replace(/^http:/, 'ws:')}${PREVIEW_WS_PATH}`
    this.authenticated = false
    this.setState('connecting')
    let socket: InstantFrameSocketLike
    try {
      socket = new SocketCtor(wsUrl)
    } catch {
      this.setState(this.enableHttpFallback ? 'fallback_http' : 'error')
      return false
    }
    socket.binaryType = 'arraybuffer'
    this.socket = socket

    socket.addEventListener('open', () => {
      if (this.socket !== socket || this.disposed) return
      this.setState('authenticating')
      socket.send(JSON.stringify({
        type: 'auth',
        protocol_version: 2,
        token: target.token,
      }))
    })

    socket.addEventListener('message', (event) => {
      if (this.socket !== socket || this.disposed) return
      void this.handleMessage(event.data, target.token)
    })

    socket.addEventListener('error', () => {
      if (this.socket !== socket || this.disposed) return
      if (this.enableHttpFallback) {
        this.setState('fallback_http')
      }
    })

    socket.addEventListener('close', (event) => {
      if (this.socket !== socket) return
      this.socket = null
      this.authenticated = false
      if (this.disposed) {
        this.setState('closed')
        return
      }
      if (event.code === 1008) {
        this.pendingWsRequest = null
        this.activeWsRequest = null
        this.setState('error')
        this.options.onError?.({
          requestSeq: this.latestSeq || null,
          code: 'unauthorized',
          message: 'The core rejected the preview WebSocket session. Reconnect the desktop core.',
          retryable: false,
        })
        return
      }
      const inFlight = this.pendingWsRequest ?? this.activeWsRequest
      this.pendingWsRequest = null
      this.activeWsRequest = null
      if (this.enableHttpFallback) {
        this.setState('fallback_http')
        if (inFlight && inFlight.wire.request_seq === this.latestSeq) {
          void this.runHttpFallback(inFlight.wire, inFlight.fallback)
        }
      } else {
        this.setState('closed')
      }
    })

    return true
  }

  requestFrame(input: InstantFrameRequestInput): number {
    if (this.disposed) {
      throw new Error('Cannot request a frame on a disposed InstantFrameSessionClient.')
    }
    const seq = this.nextRequestSeq()
    const previousPending = this.pendingWsRequest
    const previousSeq = this.latestSeq
    this.latestSeq = seq

    // Abort any superseded HTTP fallback immediately.
    if (this.fallbackAbort) {
      this.fallbackAbort.abort()
      this.fallbackAbort = null
    }

    // Notify cancellation if a queued WS request was superseded before transmission.
    if (previousPending && previousPending.wire.request_seq < seq) {
      this.options.onCancelled?.({
        requestSeq: previousPending.wire.request_seq,
        tier: null,
        frameIndex: previousPending.wire.frame_index ?? 0,
      })
    } else if (previousSeq > 0 && previousSeq < seq && this.state === 'fallback_http') {
      this.options.onCancelled?.({
        requestSeq: previousSeq,
        tier: null,
        frameIndex: input.frame_index ?? 0,
      })
    }

    const { httpFallbackRequest, ...wsFields } = input
    const wire: InstantFrameWsRequest = {
      type: 'preview.request',
      request_seq: seq,
      ...wsFields,
    }

    const target = resolveTarget(this.connection)
    if (!target) {
      this.options.onError?.({
        requestSeq: seq,
        code: 'disconnected',
        message: 'The desktop core is not connected.',
        retryable: false,
      })
      return seq
    }

    if (this.socket && this.authenticated && this.socket.readyState === WS_OPEN_READY_STATE) {
      this.pendingWsRequest = null
      this.activeWsRequest = { wire, fallback: httpFallbackRequest }
      this.socket.send(JSON.stringify(wire))
      return seq
    }

    // A transient socket drop must not trap the session in HTTP fallback. One reconnect attempt per
    // cooldown keeps a dead core from turning every scrub tick into a reconnect storm.
    if (
      this.state === 'fallback_http'
      && this.enableHttpFallback
      && this.socket === null
      && Date.now() >= this.nextReconnectAt
    ) {
      this.nextReconnectAt = Date.now() + this.wsReconnectCooldownMs
      this.pendingWsRequest = { wire, fallback: httpFallbackRequest }
      // On success the queued request is sent when auth.ok arrives. On failure connect() has already
      // moved the state back to fallback_http, so this request falls through to HTTP below.
      if (this.connect() && this.socket !== null) return seq
      this.pendingWsRequest = null
    }

    if (this.state === 'fallback_http') {
      if (this.enableHttpFallback) {
        void this.runHttpFallback(wire, httpFallbackRequest)
      }
      return seq
    }

    this.pendingWsRequest = { wire, fallback: httpFallbackRequest }
    if (!this.socket) {
      const started = this.connect()
      if (!started && this.enableHttpFallback && this.getState() === 'fallback_http') {
        this.pendingWsRequest = null
        void this.runHttpFallback(wire, httpFallbackRequest)
      }
    }
    return seq
  }

  cancel(requestSeq?: number): void {
    const seq = requestSeq ?? this.latestSeq
    if (seq <= 0) return
    this.rememberCancelled(seq)
    if (this.fallbackAbort) {
      this.fallbackAbort.abort()
      this.fallbackAbort = null
    }
    if (this.pendingWsRequest && this.pendingWsRequest.wire.request_seq <= seq) {
      this.pendingWsRequest = null
    }
    if (this.socket && this.authenticated && this.socket.readyState === WS_OPEN_READY_STATE) {
      this.socket.send(JSON.stringify({ type: 'preview.cancel', request_seq: seq }))
    }
  }

  clearObjectUrls(): void {
    for (const tier of [1, 2] as const) {
      const existing = this.activeTierUrls[tier]
      if (existing) {
        this.urlManager.revokeObjectURL(existing)
        delete this.activeTierUrls[tier]
      }
    }
  }

  close(): void {
    if (this.disposed) return
    this.disposed = true
    this.pendingWsRequest = null
    this.activeWsRequest = null
    if (this.fallbackAbort) {
      this.fallbackAbort.abort()
      this.fallbackAbort = null
    }
    const current = this.socket
    this.socket = null
    this.authenticated = false
    if (current) {
      try {
        current.close(1000, 'Preview session closed')
      } catch {
        // Ignore close errors during disposal.
      }
    }
    this.clearObjectUrls()
    this.setState('closed')
  }

  dispose(): void {
    this.close()
  }

  private setState(next: InstantFrameSessionState): void {
    if (this.state === next) return
    // The reconnect cooldown starts when the socket is lost, so the first retry is never immediate.
    if (next === 'fallback_http') this.nextReconnectAt = Date.now() + this.wsReconnectCooldownMs
    this.state = next
    this.options.onStateChange?.(next)
  }

  private rememberCancelled(seq: number): void {
    this.cancelledSeqs.add(seq)
    if (this.cancelledSeqs.size <= CANCELLED_SEQ_MEMORY) return
    const oldest = this.cancelledSeqs.values().next().value
    if (oldest !== undefined) this.cancelledSeqs.delete(oldest)
  }

  private replaceTierUrl(tier: InstantFrameTier, blob: Blob): string {
    const previous = this.activeTierUrls[tier]
    const nextUrl = this.urlManager.createObjectURL(blob)
    this.activeTierUrls[tier] = nextUrl
    if (previous) {
      this.urlManager.revokeObjectURL(previous)
    }
    return nextUrl
  }

  private async handleMessage(data: unknown, token: string): Promise<void> {
    if (typeof data === 'string') {
      let frame: unknown
      try {
        frame = JSON.parse(data)
      } catch {
        return
      }
      if (!isRecord(frame)) return
      if (frame.type === 'auth.ok') {
        this.authenticated = true
        this.setState('connected')
        const pending = this.pendingWsRequest
        this.pendingWsRequest = null
        if (pending && pending.wire.request_seq === this.latestSeq && this.socket) {
          this.activeWsRequest = pending
          this.socket.send(JSON.stringify(pending.wire))
        }
      }
      return
    }

    let rawBytes: Uint8Array | null = null
    if (data instanceof ArrayBuffer) {
      rawBytes = new Uint8Array(data)
    } else if (data instanceof Uint8Array) {
      rawBytes = data
    } else if (typeof Blob !== 'undefined' && data instanceof Blob) {
      rawBytes = new Uint8Array(await data.arrayBuffer())
    }
    if (!rawBytes || this.disposed) return

    const parsed = parseInstantFrameBinaryPacket(rawBytes)
    if (!parsed.ok) {
      this.options.onError?.({
        requestSeq: this.latestSeq || null,
        code: 'invalid_response',
        message: 'The core returned an unreadable Instant Frame binary packet.',
        retryable: false,
      })
      return
    }

    const { header, imageBytes } = parsed.value
    if (header.type === 'preview.cancelled' || header.cancelled) {
      if (this.activeWsRequest?.wire.request_seq === header.request_seq) {
        this.activeWsRequest = null
      }
      this.options.onCancelled?.({
        requestSeq: header.request_seq,
        tier: header.tier,
        frameIndex: header.frame_index,
      })
      return
    }
    // A frame or error for a request the caller cancelled is dropped before any object URL is made.
    if (this.cancelledSeqs.has(header.request_seq)) {
      return
    }

    if (header.type === 'preview.error') {
      if (this.activeWsRequest?.wire.request_seq === header.request_seq) {
        this.activeWsRequest = null
      }
      if (header.request_seq < this.latestSeq) return
      const errCode = header.error?.code ?? 'rejected'
      const errMessage = redactPreviewText(header.error?.message ?? 'Instant Frame render failed.', token)
      this.options.onError?.({
        requestSeq: header.request_seq,
        code: errCode,
        message: errMessage,
        retryable: header.error?.retryable === true,
      })
      return
    }

    // Drop stale frames from superseded requests without allocating object URLs.
    if (header.request_seq < this.latestSeq) {
      return
    }
    if (header.tier !== 1 && header.tier !== 2) {
      return
    }

    const blobBytes = new Uint8Array(imageBytes.byteLength)
    blobBytes.set(imageBytes)
    const blob = new Blob([blobBytes], { type: header.mime_type })
    const objectUrl = this.replaceTierUrl(header.tier, blob)
    const delivered: InstantFrameDelivered = {
      requestSeq: header.request_seq,
      tier: header.tier,
      frameIndex: header.frame_index,
      width: header.width,
      height: header.height,
      mimeType: header.mime_type,
      elapsedMs: header.elapsed_ms,
      gpuRung: header.gpu_rung,
      temporalWindowUsed: header.temporal_window_used,
      blob,
      objectUrl,
      transport: 'ws',
      header,
      engineUsed: header.engine_used ?? null,
      detectedRegions: header.detected_regions ?? null,
      fallbackUsed: header.fallback_used ?? false,
      previewNote: header.preview_note ?? null,
    }
    if (header.tier === 2 && this.activeWsRequest?.wire.request_seq === header.request_seq) {
      this.activeWsRequest = null
    }
    if (header.tier === 1) {
      this.options.onTier1Frame?.(delivered)
    } else {
      this.options.onTier2Frame?.(delivered)
    }
  }

  private async runHttpFallback(
    wire: InstantFrameWsRequest,
    fallbackOverride?: PreviewFrameRequest,
  ): Promise<void> {
    if (this.disposed || wire.request_seq < this.latestSeq) return
    const controller = new AbortController()
    this.fallbackAbort = controller
    const httpReq = buildFallbackHttpRequest(wire, fallbackOverride)
    const started = Date.now()
    const result = await renderPreviewFrame(this.connection, httpReq, {
      signal: controller.signal,
      fetchImpl: this.options.fetchImpl,
    })
    if (this.fallbackAbort === controller) {
      this.fallbackAbort = null
    }
    if (this.disposed || wire.request_seq < this.latestSeq || this.cancelledSeqs.has(wire.request_seq)) return
    if (!result.ok) {
      if (result.code === 'cancelled') {
        this.options.onCancelled?.({
          requestSeq: wire.request_seq,
          tier: 1,
          frameIndex: wire.frame_index ?? 0,
        })
        return
      }
      this.options.onError?.({
        requestSeq: wire.request_seq,
        code: result.code,
        message: result.message,
        retryable: result.retryable,
      })
      return
    }
    const dataUrl = result.value.renderedDataUrl ?? result.value.originalDataUrl
    const decoded = dataUrlToBlob(dataUrl)
    if (!decoded) {
      this.options.onError?.({
        requestSeq: wire.request_seq,
        code: 'invalid_response',
        message: 'Fallback preview returned an unreadable image data URL.',
        retryable: false,
      })
      return
    }
    const objectUrl = this.replaceTierUrl(1, decoded.blob)
    const elapsedMs = result.value.renderMs ?? Math.max(0, Date.now() - started)
    const syntheticHeader: InstantFrameWsResponseHeader = {
      type: 'preview.frame',
      request_seq: wire.request_seq,
      tier: 1,
      frame_index: result.value.frameIndex,
      width: 0,
      height: 0,
      mime_type: decoded.mimeType,
      elapsed_ms: elapsedMs,
      gpu_rung: null,
      temporal_window_used: 1,
      cancelled: false,
    }
    this.options.onTier1Frame?.({
      requestSeq: wire.request_seq,
      tier: 1,
      frameIndex: result.value.frameIndex,
      width: 0,
      height: 0,
      mimeType: decoded.mimeType,
      elapsedMs,
      gpuRung: null,
      temporalWindowUsed: 1,
      blob: decoded.blob,
      objectUrl,
      transport: 'http_fallback',
      header: syntheticHeader,
    })
  }
}

export type { CoverageMode, GpuAccelerationRung, InstantFrameTier, InstantFrameWsRequest, InstantFrameWsResponseHeader }
