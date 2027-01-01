/**
 * Connects InstantFrameSessionClient to the timeline, queue and stage stores.
 * Scrubbing requests Tier 1 only; pause and edits request Tier 1 then Tier 2.
 */
import { useEffect, useRef } from 'react'
import type { CoreConnection } from '../lib/coreClient'
import { licenseAccepted } from '../lib/licenseAcceptance'
import { InstantFrameSessionClient, type InstantFrameDelivered, type InstantFrameRequestInput } from '../lib/previewClient'
import type { GpuAccelerationRung, InstantFrameTier } from '../lib/telemetry_types'
import { queueStore, stageStore, telemetryStore, timelineStore } from '../stores'
import { createTransientStore } from '../stores/stageStore'
import type { WorkflowMode } from '../contracts/opticalStudioContract'
import { stageNoticeStore } from './diagnostics'
import { getSyntheticPinnable } from './demoShowcase'
import { onInstantFrameRequest, spanAt } from './transport'

const isSyntheticMediaPath = (path: string | null | undefined): boolean =>
  Boolean(path && (path.startsWith('data:') || path.startsWith('blob:')))

const SETTLE_MS = 90
const SCRUB_INTERVAL_MS = 80
/** Lets a scrub request finish before superseding it, so slow drags still show results. */
const SCRUB_PATIENCE_MS = 260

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

function buildRequest(mode: WorkflowMode, tiers: InstantFrameTier[]): InstantFrameRequestInput | null {
  const media = stageStore.getState().activeMedia
  if (!media || mode === 'convert_subtitles') return null
  const queue = queueStore.getState()
  const { manualStrokes, cropBox } = stageStore.getState()
  const image = media.mediaKind === 'image'
  const { restoration, faceIdentity, upscale } = queue
  const factor = upscale.scale.kind === 'factor' ? upscale.scale.value : null
  const window = restoration.ltx_window_frames
  return {
    path: media.path,
    media_kind: media.mediaKind,
    frame_index: image ? 0 : timelineStore.getState().currentFrame,
    render_mode: mode,
    coverage_mode: queue.coverageMode,
    tiers,
    ...(window ? { temporal_window_frames: Math.min(17, Math.max(9, window)) } : {}),
    // Store boxes are corner pairs; the core expects [x, y, width, height].
    ...(cropBox ? { roi_box: [cropBox[0], cropBox[1], cropBox[2] - cropBox[0], cropBox[3] - cropBox[1]] } : {}),
    ...(queue.coverageMode === 'manual_brush' ? { manual_strokes: manualStrokes } : {}),
    restoration_model_id: restoration.model_id,
    restoration_strength: Math.min(1.5, Math.max(0.2, restoration.ltx_strength ?? 1.05)),
    ...(faceIdentity.face_enhancement_enabled ? { face_identity: faceIdentity } : {}),
    lora_modules: queue.loraModules.filter((m) => m.enabled && m.path),
    non_commercial_accepted: licenseAccepted(),
    ...(mode === 'upscale' ? { upscale_model_id: upscale.model_id, scale_factor: factor } : {}),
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
      if (telemetryStore.getState().isInferring !== value) telemetryStore.setState({ isInferring: value })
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
        modelId: (mode === 'upscale' ? request.upscale_model_id : request.restoration_model_id) ?? 'unknown',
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
          if (sent && error.requestSeq !== null && error.requestSeq < sent.seq) return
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

    const abandon = () => {
      if (sent) client?.cancel(sent.seq)
      settle()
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
        latest.current = getSyntheticPinnable(media.id, currentFrame)
        if (previewMetaStore.getState().mediaId === media.id) {
          previewMetaStore.setState({ frameIndex: currentFrame })
        }
        return
      }
      if (!client) return
      const frame = media.mediaKind === 'image' ? 0 : currentFrame
      const excluded = queueStore.getState().coverageMode === 'auto_spans'
        && spanAt(spans, frame)?.included === false
      const request = excluded ? null : buildRequest(modeRef.current, tiers)
      if (!request) {
        abandon()
        previewMetaStore.setState({ excluded })
        stageStore.setState({ instantPhase: 'source' })
        return
      }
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
        if (state.currentFrame !== prev.currentFrame || prev.isPlaying || scrubEnded || inclusionChanged) {
          schedule()
        }
      }),
      stageStore.subscribe((state, prev) => {
        if (state.activeMedia?.id !== prev.activeMedia?.id) {
          if (isSyntheticMediaPath(state.activeMedia?.path)) {
            latest.current = getSyntheticPinnable(state.activeMedia?.id ?? null, timelineStore.getState().currentFrame)
            stageNoticeStore.setState({ previewError: null })
            return
          }
          abandon()
          stageNoticeStore.setState({ previewError: null })
          schedule()
        } else if (!isSyntheticMediaPath(state.activeMedia?.path) && (state.manualStrokes !== prev.manualStrokes || state.cropBox !== prev.cropBox)) {
          schedule()
        }
      }),
      queueStore.subscribe((state, prev) => {
        if (
          state.coverageMode !== prev.coverageMode || state.restoration !== prev.restoration
          || state.faceIdentity !== prev.faceIdentity || state.loraModules !== prev.loraModules
          || state.upscale !== prev.upscale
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
