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
import { getActiveStages, isStageEnabled, propagationFrameRange, resolveUpscaleFactor } from '../stores/queueStore.ts'
import { createTransientStore } from '../stores/stageStore.ts'
import type { WorkflowMode } from '../contracts/opticalStudioContract.ts'
import { BROWSER_PREVIEW_HINT, stageNoticeStore } from './diagnostics.ts'
import { DEMO_MEDIA_ID, getSyntheticPinnable } from './demoShowcase.ts'
import { onInstantFrameRequest, requestInstantFrame, spanAt } from './transport.ts'

/** `data:` and `blob:` sources exist only in this browser session; the core cannot open them. */
const isSyntheticMediaPath = (path: string | null | undefined): boolean =>
  Boolean(path && (path.startsWith('data:') || path.startsWith('blob:')))
const isDemoMedia = (media: { id: string } | null | undefined): boolean => media?.id === DEMO_MEDIA_ID

const SETTLE_MS = 90
const SCRUB_INTERVAL_MS = 80
/** Lets a scrub request finish before superseding it, so slow drags still show results. */
const SCRUB_PATIENCE_MS = 260
const DEFAULT_STRENGTH = 1.05

/** What the viewer shows: the untouched source, Tier 1, Tier 2, or the best rendered tier (`auto`). */
export type PreviewView = 'auto' | 'source' | 'tier1' | 'tier2'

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
  /** The user's choice. It survives clip and frame changes, and never changes what is cached. */
  selectedView: PreviewView
  /** Core-reported engine for the last delivered frame, from the optional header hint. */
  engineUsed: string | null
  detectedRegions: number | null
  fallbackUsed: boolean
  previewNote: string | null
  /** Tier 2 failed while Tier 1 for the same frame stayed on screen. */
  tier2Failed: boolean
}

const EMPTY_META: PreviewMeta = {
  mediaId: null, frameIndex: 0, gpuRung: null, temporalWindow: 0, excluded: false, httpFallback: false,
  tier1Url: null, tier2Url: null, selectedView: 'auto', engineUsed: null, detectedRegions: null,
  fallbackUsed: false, previewNote: null, tier2Failed: false,
}

export const previewMetaStore = createTransientStore<PreviewMeta>(EMPTY_META)

/** Clears the frame's results and keeps the user's view choice. */
const resetFrameMeta = (): void => {
  previewMetaStore.setState({ ...EMPTY_META, selectedView: previewMetaStore.getState().selectedView })
}

export interface PinnableResult {
  delivered: InstantFrameDelivered
  mediaPath: string
  frameIndex: number
  modelId: string
  strength: number
  /** Both tiers for this frame, so the selected view decides which one a snapshot pins. */
  tier1?: InstantFrameDelivered | null
  tier2?: InstantFrameDelivered | null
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

type ViewMeta = Pick<PreviewMeta, 'selectedView' | 'tier1Url' | 'tier2Url'>

/**
 * The live restored frame the view shows. `auto` and `tier2` show Tier 2 once it is rendered, and Tier 1
 * until then. `tier1` shows Tier 1 only. `source` shows no restored frame.
 */
export function liveSelection(meta: ViewMeta): { url: string | null; tier: 1 | 2 | null } {
  if (meta.selectedView === 'source') return { url: null, tier: null }
  if (meta.selectedView === 'tier1') return { url: meta.tier1Url, tier: meta.tier1Url ? 1 : null }
  if (meta.tier2Url) return { url: meta.tier2Url, tier: 2 }
  return { url: meta.tier1Url, tier: meta.tier1Url ? 1 : null }
}

/**
 * The layers the stage stacks under the source. Tier 1 stays underneath while Tier 2 fades in over it,
 * so a Tier 2 view never goes blank before Tier 2 arrives.
 */
export function visibleLayers(meta: ViewMeta): { tier1Url: string | null; tier2Url: string | null } {
  if (meta.selectedView === 'source') return { tier1Url: null, tier2Url: null }
  return { tier1Url: meta.tier1Url, tier2Url: meta.selectedView === 'tier1' ? null : meta.tier2Url }
}

/** The delivered result a snapshot pins. It matches what the view shows, and `source` pins nothing. */
export function pinnableForView(result: PinnableResult, view: PreviewView): InstantFrameDelivered | null {
  if (view === 'source') return null
  if (view === 'tier1') return result.tier1 ?? null
  if (view === 'tier2') return result.tier2 ?? null
  return result.tier2 ?? result.tier1 ?? null
}

/** True when the current frame of the active clip already has this tier's result. */
export function hasTierForCurrentFrame(tier: InstantFrameTier): boolean {
  const media = stageStore.getState().activeMedia
  if (!media) return false
  const meta = previewMetaStore.getState()
  const frame = media.mediaKind === 'image' ? 0 : timelineStore.getState().currentFrame
  if (meta.mediaId !== media.id || meta.frameIndex !== frame) return false
  return (tier === 1 ? meta.tier1Url : meta.tier2Url) !== null
}

/**
 * Sets the view the stage shows. A tier the current frame lacks is rendered now, and the other cached
 * tier stays on screen meanwhile. Source never triggers a render.
 */
export function selectPreviewView(view: PreviewView): void {
  previewMetaStore.setState({ selectedView: view })
  if (view !== 'tier1' && view !== 'tier2') return
  const tier: InstantFrameTier = view === 'tier1' ? 1 : 2
  if (hasTierForCurrentFrame(tier)) return
  const blocker = liveTierBlocker()
  if (blocker) {
    // The click is not silent: the stage says why the live tier cannot render yet.
    stageNoticeStore.setState({ previewHint: blocker })
    return
  }
  requestInstantFrame([tier])
}

/** Whether Nirmal Core is connected, as the bridge last saw it. Read when a live tier is requested. */
let coreOnline = false

/** Why a live tier cannot render right now, or null when it can: playing, Core offline, or an excluded span. */
export function liveTierBlocker(): string | null {
  const { isPlaying, currentFrame, spans } = timelineStore.getState()
  if (isPlaying) return 'Pause to render Tier 1 or Tier 2. Live tiers render on a paused frame.'
  if (!coreOnline) return 'Nirmal Core is offline, so Tier 1 and Tier 2 cannot render. Source playback still works.'
  const frame = stageStore.getState().activeMedia?.mediaKind === 'image' ? 0 : currentFrame
  // Batch runs drop excluded spans under every coverage mode, so the preview checks them under every mode too.
  const excluded = spanAt(spans, frame)?.included === false
  if (excluded) return 'This frame sits in an excluded span, so there is nothing to restore. Include the span to preview it.'
  return null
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
  // A subtitle riding beside a restoration render keeps the restoration label; only the subtitle-only render names itself.
  if (request.render_mode === 'subtitle' || request.render_mode === 'subtitles') {
    const checkpoint = request.subtitle_preview?.checkpoint
    return `subtitle:${typeof checkpoint === 'string' ? checkpoint : 'unknown'}`
  }
  return request.restoration_model_id ?? 'unknown'
}

/**
 * The reason an upscale target cannot render yet: a target size needs the clip's own dimensions to become a factor.
 * Null when no target is in use, or when it resolves.
 */
export function upscaleTargetBlocker(mode: WorkflowMode): string | null {
  const media = stageStore.getState().activeMedia
  if (!media) return null
  const queue = queueStore.getState()
  if (!isStageEnabled({ ...queue, workflowMode: mode }, 'upscale')) return null
  if (resolveUpscaleFactor(queue.upscale.scale, media) !== null) return null
  return 'The upscale target needs this clip\'s dimensions, which are not known yet. Pick a scale factor to preview.'
}

/**
 * The render the batch run's chain resolves to: both restoration passes, or deblur with upscale, is `multi`;
 * de-mosaic with upscale is `demosaic_and_upscale`; a lone upscale is `upscale`.
 */
function chainedRenderMode(restores: readonly WorkflowMode[], upscaling: boolean): string {
  if (restores.length === 2 || (restores.includes('deblur') && upscaling)) return 'multi'
  if (restores.includes('demosaic') && upscaling) return 'demosaic_and_upscale'
  return restores[0] ?? 'upscale'
}

/**
 * Builds the Instant Frame request for the active media from every store that changes the result:
 * the workflow, restoration and face settings, chained stages, brush strokes, and the crop box.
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
  const factor = resolveUpscaleFactor(upscale.scale, media)
  const window = restoration.ltx_window_frames
  // The requested mode is the focus, so it counts even when the store names another workflow.
  const focused = { ...queue, workflowMode: mode }
  const restores = getActiveStages(focused).filter((item) => item === 'demosaic' || item === 'deblur')
  const upscaling = isStageEnabled(focused, 'upscale')
  // An unresolved target has no factor to send, and Core would default to 2x; the preview waits instead.
  if (upscaling && factor === null) return null
  // Convert & Subtitles keeps its own preview unless a restoration or upscale chain takes over, as the batch run does.
  const convertOnly = mode === 'convert_subtitles' && restores.length === 0 && !upscaling

  let renderMode: string = convertOnly ? mode : chainedRenderMode(restores, upscaling)
  // With general restoration off and a face feature on, only the face pass runs.
  if (restoration.restore_general_enabled === false && faceActive) renderMode = 'face'
  // Convert and subtitle previews carry their own settings; convert wins when both are on, as in the batch run.
  const subtitlePreview = { enabled: true, checkpoint: queue.subtitle.checkpoint, task: queue.subtitle.task ?? 'transcribe' }
  let convertFields: Partial<Pick<InstantFrameRequestInput, 'convert_settings' | 'subtitle_preview'>> = {}
  if (convertOnly) {
    if (queue.convertEnabled) {
      renderMode = 'convert'
      // Convert & Subtitles with both on previews both, as the batch run's convert_and_subtitle mode does.
      convertFields = {
        convert_settings: queue.convert as unknown as Record<string, unknown>,
        ...(queue.subtitlesEnabled ? { subtitle_preview: subtitlePreview } : {}),
      }
    } else if (queue.subtitlesEnabled) {
      renderMode = 'subtitle'
      convertFields = { subtitle_preview: subtitlePreview }
    } else {
      return null
    }
  } else if (queue.chainSubtitles || (mode === 'convert_subtitles' && queue.subtitlesEnabled)) {
    // Subtitles ride alongside the restoration or upscale render, as the combined batch mode does.
    convertFields = { subtitle_preview: subtitlePreview }
  }

  const configuredBlur = restoration.blur_backend ?? 'auto'
  const blurBackend = restores.includes('deblur') ? (configuredBlur === 'off' ? 'auto' : configuredBlur) : 'off'
  const strength = restoration.ltx_strength != null ? clampStrength(restoration.ltx_strength) : DEFAULT_STRENGTH

  // A stroke painted without propagation follows the global setting, over the same span-or-trim range the batch run uses.
  // With no clip length yet there is no span to clamp to, so the trim bounds stand in.
  const range = propagationFrameRange(timeline) ?? [timeline.trimInFrame, timeline.trimOutFrame]
  const strokes = stage.manualStrokes.map((stroke) => (
    stage.propagateMode !== 'none' && (stroke.propagate_mode ?? 'none') === 'none'
      ? { ...stroke, propagate_mode: stage.propagateMode, start_frame: range[0], end_frame: range[1] }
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
    ...(upscaling ? { upscale_model_id: upscale.model_id, scale_factor: factor } : {}),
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
    coreOnline = connected
    let timer = 0
    let ownsInference = false
    let sentAt = 0
    let deliveredSeq = 0
    /** True only while requestFrame runs, so its synchronous errors are this request's own. */
    let sending = false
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
      resetFrameMeta()
      stageStore.setState({ livePreviewUrl: null, livePreviewTier: null, livePreviewElapsedMs: null })
    }

    const deliver = (delivered: InstantFrameDelivered) => {
      const media = stageStore.getState().activeMedia
      if (!sent || !media || delivered.requestSeq !== sent.seq || media.id !== sent.mediaId) return
      const { request, mode } = sent
      deliveredSeq = sent.seq
      const meta = previewMetaStore.getState()
      const sameFrame = meta.mediaId === media.id && meta.frameIndex === sent.frame
      // Tier 1 stays with its frame while Tier 2 renders, so the snapshot and the view can still use it.
      const tier1 = delivered.tier === 1 ? delivered : (sameFrame ? latest.current?.tier1 ?? null : null)
      latest.current = {
        delivered,
        tier1,
        tier2: delivered.tier === 2 ? delivered : null,
        mediaPath: media.path,
        frameIndex: sent.frame,
        modelId: previewModelId(mode, request),
        strength: request.restoration_strength ?? 1,
      }
      previewMetaStore.setState({
        mediaId: media.id,
        frameIndex: sent.frame,
        gpuRung: delivered.gpuRung,
        temporalWindow: delivered.temporalWindowUsed,
        excluded: false,
        httpFallback: delivered.transport === 'http_fallback',
        engineUsed: delivered.engineUsed ?? null,
        detectedRegions: delivered.detectedRegions ?? null,
        fallbackUsed: delivered.fallbackUsed ?? false,
        previewNote: delivered.previewNote ?? null,
        tier2Failed: false,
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
          // A synchronous failure inside requestFrame reports its seq before send() stores it, so adopt that seq.
          if (sending && sent && error.requestSeq != null) sent.seq = error.requestSeq
          // After a clip switch nothing is in flight, so a late error from the previous clip must not surface.
          if (isIgnoredRequestError(error.requestSeq, sent?.seq ?? null)) return
          stageNoticeStore.setState({ previewError: { code: String(error.code), message: error.message } })
          // Only a frame delivered for this very request counts as Tier 1 to keep; an older frame on screen does not.
          if (sent?.request.tiers?.includes(2) && deliveredSeq === sent.seq) {
            // A Tier 2 failure keeps the Tier 1 frame from this request on screen and says so, rather than clearing the stage.
            previewMetaStore.setState({ tier2Failed: true })
          } else {
            previewMetaStore.setState({ tier2Failed: false })
            // Nothing arrived for these settings, so an older image must not stay up as their result.
            if (sent && deliveredSeq !== sent.seq) dropPreview()
          }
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
      const excluded = spanAt(spans, frame)?.included === false
      const request = excluded ? null : buildInstantFrameRequest(modeRef.current, tiers)
      if (!request) {
        // Say why nothing renders when an unresolved upscale target is the cause, rather than going quiet.
        if (!excluded) stageNoticeStore.setState({ previewHint: upscaleTargetBlocker(modeRef.current) })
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
      previewMetaStore.setState({ tier2Failed: false })
      // The client owns the sequence counter, so the seq is known only once requestFrame returns.
      const draft = { seq: 0, frame, mediaId: media.id, request, mode: modeRef.current }
      sent = draft
      sending = true
      try {
        draft.seq = client.requestFrame(request)
      } finally {
        sending = false
      }
    }

    const scrubTick = () => {
      timer = 0
      if (sent && performance.now() - sentAt < SCRUB_PATIENCE_MS) {
        timer = window.setTimeout(scrubTick, SCRUB_INTERVAL_MS)
      } else {
        send([1])
      }
    }

    const schedule = (tiers?: InstantFrameTier[]) => {
      // A Tier button renders its tier now, without waiting for the playhead to settle.
      if (tiers && tiers.length > 0) {
        window.clearTimeout(timer)
        timer = 0
        send(tiers)
        return
      }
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
          || state.chainDemosaic !== prev.chainDemosaic || state.chainDeblur !== prev.chainDeblur
          || state.chainSubtitles !== prev.chainSubtitles
          // Convert and subtitle settings (CRF, codec, checkpoint) shape the Instant Frame, so a change refreshes it.
          || state.convert !== prev.convert || state.convertEnabled !== prev.convertEnabled
          || state.subtitle !== prev.subtitle || state.subtitlesEnabled !== prev.subtitlesEnabled
        ) schedule()
      }),
      onInstantFrameRequest((tiers) => schedule(tiers)),
    ]
    schedule()

    return () => {
      scheduleRef.current = null
      window.clearTimeout(timer)
      for (const unsubscribe of unsubscribers) unsubscribe()
      coreOnline = false
      settle()
      latest.current = null
      // Disposal revokes the object URLs, so drop every reference to them first.
      resetFrameMeta()
      stageStore.setState({ livePreviewUrl: null, livePreviewTier: null, livePreviewElapsedMs: null })
      client?.dispose()
    }
    // A new connection object with the same endpoint must not restart the session.
  }, [connected, port, sessionToken])

  useEffect(() => scheduleRef.current?.(), [workflowMode])

  return latest
}
