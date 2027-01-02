/**
 * Connects InstantFrameSessionClient to the timeline, queue and stage stores.
 * Scrubbing requests Tier 1 only; pause and edits request Tier 1 then Tier 2.
 */
import { useEffect, useRef } from 'react'
import type { CoreConnection } from '../lib/coreClient.ts'
import { licenseAccepted } from '../lib/licenseAcceptance.ts'
import { InstantFrameSessionClient, type InstantFrameDelivered, type InstantFrameRequestInput } from '../lib/previewClient.ts'
import type { GpuAccelerationRung, InstantFrameTier } from '../lib/telemetry_types.ts'
import { queueStore, stageStore, telemetryActions, telemetryStore, timelineStore } from '../stores/index.ts'
import { createTransientStore } from '../stores/stageStore.ts'
import type { WorkflowMode } from '../contracts/opticalStudioContract.ts'
import { BROWSER_PREVIEW_HINT, stageNoticeStore } from './diagnostics.ts'
import { DEMO_MEDIA_ID, getSyntheticPinnable } from './demoShowcase.ts'
import { onInstantFrameRequest, spanAt } from './transport.ts'

/** `data:` and `blob:` sources exist only in this browser session; the core cannot open them. */
const isSyntheticMediaPath = (path: string | null | undefined): boolean =>
  Boolean(path && (path.startsWith('data:') || path.startsWith('blob:')))
const isDemoMedia = (media: { id: string } | null | undefined): boolean => media?.id === DEMO_MEDIA_ID

const SETTLE_MS = 90
const SCRUB_INTERVAL_MS = 80
/** Lets a scrub request finish before superseding it, so slow drags still show results. */
const SCRUB_PATIENCE_MS = 260
const DEFAULT_STRENGTH = 1.05

export interface PreviewMeta {
  mediaId: string | null
  frameIndex: number
  gpuRung: GpuAccelerationRung | null
  temporalWindow: number
  excluded: boolean
  /** The HTTP route has no coverage mode or brush mask, so the HUD must say when it was used. */
  httpFallback: boolean
  tier1Url: string | null
  tier2Url: string | null
}

const EMPTY_META: PreviewMeta = {
  mediaId: null, frameIndex: 0, gpuRung: null, temporalWindow: 0, excluded: false, httpFallback: false,
  tier1Url: null, tier2Url: null,
}

export const previewMetaStore = createTransientStore<PreviewMeta>(EMPTY_META)

export interface PinnableResult {
  delivered: InstantFrameDelivered
  mediaPath: string
  frameIndex: number
  modelId: string
  strength: number
}

const clampStrength = (value: number): number => Math.min(1.5, Math.max(0.2, value))

/**
 * True when a request-scoped error belongs to work that is no longer on screen: a superseded request,
 * or one sent before a clip switch cleared the in-flight request. Connection-level errors carry no
 * request sequence and always surface.
 */
export function isIgnoredRequestError(requestSeq: number | null | undefined, sentSeq: number | null): boolean {
  if (requestSeq === null || requestSeq === undefined) return false
  return sentSeq === null || requestSeq !== sentSeq
}

/**
 * The label a delivered preview is pinned under. Convert and subtitle previews run no restoration
 * model, so they name their own work rather than the restoration model id.
 */
export function previewModelId(mode: WorkflowMode, request: InstantFrameRequestInput): string {
  if (mode === 'upscale') return request.upscale_model_id ?? 'unknown'
  if (request.render_mode === 'convert' || request.convert_settings) {
    const codec = request.convert_settings?.codec
    return `convert:${typeof codec === 'string' ? codec : 'unknown'}`
  }
  if (request.render_mode === 'subtitle' || request.render_mode === 'subtitles' || request.subtitle_preview) {
    const checkpoint = request.subtitle_preview?.checkpoint
    return `subtitle:${typeof checkpoint === 'string' ? checkpoint : 'unknown'}`
  }
  return request.restoration_model_id ?? 'unknown'
}

/**
 * Builds the Instant Frame request for the active media from every store that changes the result:
 * the workflow, restoration and face settings, chained upscale, brush strokes, and the crop box.
 * Returns null when there is nothing to render: no media, or convert/subtitle work with both switched off.
 */
export function buildInstantFrameRequest(mode: WorkflowMode, tiers: InstantFrameTier[]): InstantFrameRequestInput | null {
  const stage = stageStore.getState()
  const media = stage.activeMedia
  if (!media) return null
  const queue = queueStore.getState()
  const timeline = timelineStore.getState()
  const { restoration, faceIdentity, upscale } = queue
  const faceActive = faceIdentity.face_enhancement_enabled || faceIdentity.face_identity_lock_enabled
  const image = media.mediaKind === 'image'
  const factor = upscale.scale.kind === 'factor' ? upscale.scale.value : null
  const window = restoration.ltx_window_frames
  const chained = queue.chainUpscale && (mode === 'demosaic' || mode === 'deblur')

  let renderMode: string = mode
  if (chained) renderMode = mode === 'demosaic' ? 'demosaic_and_upscale' : 'multi'
  // With general restoration off and a face feature on, only the face pass runs.
  if (restoration.restore_general_enabled === false && faceActive) renderMode = 'face'
  // Convert and subtitle previews carry their own settings; convert wins when both are on, as in the batch run.
  let convertFields: Partial<Pick<InstantFrameRequestInput, 'convert_settings' | 'subtitle_preview'>> = {}
  if (mode === 'convert_subtitles') {
    if (queue.convertEnabled) {
      renderMode = 'convert'
      convertFields = { convert_settings: queue.convert as unknown as Record<string, unknown> }
    } else if (queue.subtitlesEnabled) {
      renderMode = 'subtitle'
      convertFields = {
        subtitle_preview: { enabled: true, checkpoint: queue.subtitle.checkpoint, task: queue.subtitle.task ?? 'transcribe' },
      }
    } else {
      return null
    }
  }

  const configuredBlur = restoration.blur_backend ?? 'auto'
  const blurBackend = mode === 'deblur' ? (configuredBlur === 'off' ? 'auto' : configuredBlur) : 'off'
  const strength = restoration.ltx_strength != null ? clampStrength(restoration.ltx_strength) : DEFAULT_STRENGTH

  // A stroke painted without propagation follows the global setting, over the trim range.
  const strokes = stage.manualStrokes.map((stroke) => (
    stage.propagateMode !== 'none' && (stroke.propagate_mode ?? 'none') === 'none'
      ? { ...stroke, propagate_mode: stage.propagateMode, start_frame: timeline.trimInFrame, end_frame: timeline.trimOutFrame }
      : stroke
  ))
  const cropBox = stage.cropBox

  return {
    path: media.path,
    media_kind: media.mediaKind,
    frame_index: image ? 0 : timeline.currentFrame,
    render_mode: renderMode,
    coverage_mode: queue.coverageMode,
    tiers,
    ...(window ? { temporal_window_frames: Math.min(17, Math.max(9, window)) } : {}),
    // Store boxes are corner pairs; the core expects [x, y, width, height].
    ...(cropBox ? { roi_box: [cropBox[0], cropBox[1], cropBox[2] - cropBox[0], cropBox[3] - cropBox[1]] } : {}),
    ...(queue.coverageMode === 'manual_brush' ? { manual_strokes: strokes } : {}),
    restoration_model_id: restoration.model_id,
    restoration_strength: strength,
    blur_backend: blurBackend,
    // Face identity is sent only when a face feature is on, including the identity lock.
    ...(faceActive ? { face_identity: faceIdentity } : {}),
    lora_modules: queue.loraModules.filter((m) => m.enabled && m.path),
    non_commercial_accepted: licenseAccepted(),
    // Same detector, general-restoration and performance choices as the batch request, so the preview matches a run.
    sensitivity: queue.sensitivity,
    restore_general_enabled: restoration.restore_general_enabled ?? null,
    performance_mode: queue.performanceMode,
    ...(mode === 'upscale' || chained ? { upscale_model_id: upscale.model_id, scale_factor: factor } : {}),
    ...convertFields,
  }
}

export function useInstantFrameBridge(connection: CoreConnection, workflowMode: WorkflowMode) {
  const latest = useRef<PinnableResult | null>(null)
  const modeRef = useRef(workflowMode)
  const scheduleRef = useRef<(() => void) | null>(null)
  modeRef.current = workflowMode
  const { connected, port, sessionToken } = connection

  useEffect(() => {
    let timer = 0
    let ownsInference = false
    let sentAt = 0
    let deliveredSeq = 0
    let sent: {
      seq: number
      frame: number
      mediaId: string
      request: InstantFrameRequestInput
      mode: WorkflowMode
    } | null = null

    const setInferring = (value: boolean) => {
      if (!value && !ownsInference) return
      ownsInference = value
      telemetryActions.setPreviewInferring(value)
    }
    const settle = () => {
      sent = null
      setInferring(false)
    }

    const dropPreview = () => {
      latest.current = null
      previewMetaStore.setState(EMPTY_META)
      stageStore.setState({ livePreviewUrl: null, livePreviewTier: null, livePreviewElapsedMs: null })
    }

    const deliver = (delivered: InstantFrameDelivered) => {
      const media = stageStore.getState().activeMedia
      if (!sent || !media || delivered.requestSeq !== sent.seq || media.id !== sent.mediaId) return
      const { request, mode } = sent
      deliveredSeq = sent.seq
      latest.current = {
        delivered,
        mediaPath: media.path,
        frameIndex: sent.frame,
        modelId: previewModelId(mode, request),
        strength: request.restoration_strength ?? 1,
      }
      const meta = previewMetaStore.getState()
      const sameFrame = meta.mediaId === media.id && meta.frameIndex === sent.frame
      previewMetaStore.setState({
        mediaId: media.id,
        frameIndex: sent.frame,
        gpuRung: delivered.gpuRung,
        temporalWindow: delivered.temporalWindowUsed,
        excluded: false,
        httpFallback: delivered.transport === 'http_fallback',
        ...(delivered.tier === 1
          ? { tier1Url: delivered.objectUrl, tier2Url: null }
          : { tier1Url: sameFrame ? meta.tier1Url : null, tier2Url: delivered.objectUrl }),
      })
      stageStore.setState({
        livePreviewUrl: delivered.objectUrl,
        livePreviewTier: delivered.tier,
        livePreviewElapsedMs: delivered.elapsedMs,
        instantPhase: delivered.tier === 2 ? 'tier2_temporal' : 'tier1_fast',
      })
      if (delivered.gpuRung) telemetryStore.setState({ activeRung: delivered.gpuRung })
      stageNoticeStore.setState({ previewError: null })
      if (delivered.tier === 2 || delivered.transport === 'http_fallback' || !request.tiers?.includes(2)) settle()
    }

    let client: InstantFrameSessionClient | null = null
    if (connected) {
      client = new InstantFrameSessionClient({
        connection,
        onTier1Frame: deliver,
        onTier2Frame: deliver,
        onCancelled: (info) => {
          if (sent && info.requestSeq === sent.seq) settle()
        },
        onError: (error) => {
          // After a clip switch nothing is in flight, so a late error from the previous clip must not surface.
          if (isIgnoredRequestError(error.requestSeq, sent?.seq ?? null)) return
          stageNoticeStore.setState({ previewError: { code: String(error.code), message: error.message } })
          // Nothing arrived for these settings, so an older image must not stay up as their result.
          if (sent && deliveredSeq !== sent.seq) dropPreview()
          stageStore.setState({ instantPhase: 'error' })
          settle()
        },
        onStateChange: (state) => {
          if (state === 'closed' || state === 'error') settle()
        },
      })
    }

    /** Cancels the request in flight, if any, without touching what is on screen. */
    const cancelInFlight = () => {
      if (sent) client?.cancel(sent.seq)
      settle()
    }

    const abandon = () => {
      cancelInFlight()
      // A late reply to a cancelled request can revoke the displayed URL, so stop showing it.
      dropPreview()
    }

    const send = (tiers: InstantFrameTier[]) => {
      window.clearTimeout(timer)
      timer = 0
      const media = stageStore.getState().activeMedia
      const { isPlaying, currentFrame, spans } = timelineStore.getState()
      if (!media || isPlaying) return
      if (isSyntheticMediaPath(media.path)) {
        if (isDemoMedia(media)) {
          cancelInFlight()
          latest.current = getSyntheticPinnable(media.id, currentFrame)
          stageNoticeStore.setState({ previewHint: null })
          if (previewMetaStore.getState().mediaId === media.id) {
            previewMetaStore.setState({ frameIndex: currentFrame })
          }
          return
        }
        // A browser file that has not reached the core. Say why nothing renders, rather than going quiet.
        cancelInFlight()
        latest.current = null
        stageNoticeStore.setState({ previewHint: BROWSER_PREVIEW_HINT })
        return
      }
      stageNoticeStore.setState({ previewHint: null })
      if (!client) return
      const frame = media.mediaKind === 'image' ? 0 : currentFrame
      const excluded = queueStore.getState().coverageMode === 'auto_spans'
        && spanAt(spans, frame)?.included === false
      const request = excluded ? null : buildInstantFrameRequest(modeRef.current, tiers)
      if (!request) {
        abandon()
        previewMetaStore.setState({ excluded })
        stageStore.setState({ instantPhase: 'source' })
        return
      }
      // Latest wins: the superseded frame is cancelled so the GPU stops working on it.
      if (sent) client.cancel(sent.seq)
      sent = null
      setInferring(true)
      sentAt = performance.now()
      sent = { seq: client.getLatestRequestSeq() + 1, frame, mediaId: media.id, request, mode: modeRef.current }
      client.requestFrame(request)
    }

    const scrubTick = () => {
      timer = 0
      if (sent && performance.now() - sentAt < SCRUB_PATIENCE_MS) {
        timer = window.setTimeout(scrubTick, SCRUB_INTERVAL_MS)
      } else {
        send([1])
      }
    }

    const schedule = () => {
      if (timelineStore.getState().isScrubbing) {
        if (!timer) timer = window.setTimeout(scrubTick, SCRUB_INTERVAL_MS)
        return
      }
      window.clearTimeout(timer)
      timer = window.setTimeout(() => send([1, 2]), SETTLE_MS)
    }
    scheduleRef.current = schedule

    const markStale = () => {
      if (isSyntheticMediaPath(stageStore.getState().activeMedia?.path)) return
      if (stageStore.getState().instantPhase !== 'source') stageStore.setState({ instantPhase: 'source' })
    }
    const unsubscribers = [
      timelineStore.subscribe((state, prev) => {
        if (state.isPlaying) {
          if (!prev.isPlaying) {
            window.clearTimeout(timer)
            timer = 0
            abandon()
            markStale()
          }
          return
        }
        const scrubEnded = prev.isScrubbing && !state.isScrubbing
        if (scrubEnded) {
          window.clearTimeout(timer)
          timer = 0
        }
        if (state.currentFrame !== prev.currentFrame) markStale()
        // A refreshed span list only matters when it changes whether this frame is processed.
        const inclusionChanged = state.spans !== prev.spans
          && spanAt(state.spans, state.currentFrame)?.included !== spanAt(prev.spans, state.currentFrame)?.included
        // Trim bounds only change the result for propagated brush strokes.
        const trimChanged = (state.trimInFrame !== prev.trimInFrame || state.trimOutFrame !== prev.trimOutFrame)
          && queueStore.getState().coverageMode === 'manual_brush'
        if (state.currentFrame !== prev.currentFrame || prev.isPlaying || scrubEnded || inclusionChanged || trimChanged) {
          schedule()
        }
      }),
      stageStore.subscribe((state, prev) => {
        const media = state.activeMedia
        if (media?.id !== prev.activeMedia?.id) {
          if (isDemoMedia(media)) {
            // The demo sets its own preview state in the same update as the media. Dropping that state
            // here would blank the demo, so only the in-flight request is cancelled.
            cancelInFlight()
            latest.current = getSyntheticPinnable(DEMO_MEDIA_ID, timelineStore.getState().currentFrame)
            stageNoticeStore.setState({ previewError: null, previewHint: null })
            return
          }
          // First: the previous item's result and any in-flight work must not outlive the switch.
          abandon()
          stageNoticeStore.setState({ previewError: null, previewHint: null })
          schedule()
          return
        }
        if (media && !isDemoMedia(media) && media.path !== prev.activeMedia?.path) {
          // Same item, new source: a browser file has reached the core and can render live now.
          schedule()
        } else if (!isSyntheticMediaPath(media?.path) && (state.manualStrokes !== prev.manualStrokes || state.cropBox !== prev.cropBox || state.propagateMode !== prev.propagateMode)) {
          schedule()
        }
      }),
      queueStore.subscribe((state, prev) => {
        if (
          state.coverageMode !== prev.coverageMode || state.restoration !== prev.restoration
          || state.faceIdentity !== prev.faceIdentity || state.loraModules !== prev.loraModules
          || state.upscale !== prev.upscale || state.sensitivity !== prev.sensitivity
          || state.performanceMode !== prev.performanceMode || state.chainUpscale !== prev.chainUpscale
        ) schedule()
      }),
      onInstantFrameRequest(schedule),
    ]
    schedule()

    return () => {
      scheduleRef.current = null
      window.clearTimeout(timer)
      for (const unsubscribe of unsubscribers) unsubscribe()
      settle()
      latest.current = null
      // Disposal revokes the object URLs, so drop every reference to them first.
      previewMetaStore.setState(EMPTY_META)
      stageStore.setState({ livePreviewUrl: null, livePreviewTier: null, livePreviewElapsedMs: null })
      client?.dispose()
    }
    // A new connection object with the same endpoint must not restart the session.
  }, [connected, port, sessionToken])

  useEffect(() => scheduleRef.current?.(), [workflowMode])

  return latest
}
