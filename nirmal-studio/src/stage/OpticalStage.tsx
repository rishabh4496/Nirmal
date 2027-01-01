/**
 * Central viewer for video and still images. Source, Instant Frame layers, brush mask and crop
 * box share one source-pixel "world" that is panned and zoomed purely on the compositor.
 */
import { useCallback, useEffect, useRef, useState, useSyncExternalStore, type CSSProperties } from 'react'
import type { OpticalStageProps } from '../contracts/opticalStudioContract'
import { getWorkflowModeAccent } from '../scene/themes'
import { stageStore, timelineStore, useStageStore } from '../stores'
import { CompareOverlay } from '../compare/CompareOverlay'
import { CropFrame } from '../paint/CropFrame'
import { PaintBar } from '../paint/PaintBar'
import { PaintSurface } from '../paint/PaintSurface'
import { ensureStageStyles } from './baseStyles'
import { stageNoticeStore } from './diagnostics'
import { InstantFrameHud, StageToolbar } from './StageChrome'
import { clearStrokes } from './paintStrokes'
import { initializeMediaState } from './transport'
import { useCompareRuns } from './useCompareRuns'
import { previewMetaStore, useInstantFrameBridge } from './useInstantFrameBridge'
import { useMediaSource } from './useMediaSource'
import { useVideoSync } from './useVideoSync'
import { createViewport } from './viewport'

/** True while the latest preview belongs on screen. Re-renders only when the answer flips. */
function usePreviewVisible(mediaId: string | null): boolean {
  const subscribe = useCallback((notify: () => void) => {
    const offMeta = previewMetaStore.subscribe(notify)
    const offTimeline = timelineStore.subscribe(notify)
    return () => {
      offMeta()
      offTimeline()
    }
  }, [])
  return useSyncExternalStore(subscribe, () => {
    const meta = previewMetaStore.getState()
    const time = timelineStore.getState()
    return meta.mediaId !== null && meta.mediaId === mediaId && !time.isPlaying
      && (time.isScrubbing || meta.frameIndex === time.currentFrame)
  })
}

export function OpticalStage({ connection, workflowMode, className }: OpticalStageProps) {
  ensureStageStyles()
  const media = useStageStore((s) => s.activeMedia)
  const split = useStageStore((s) => s.compareEnabled)
  // Selected so the compare pair is recomputed whenever the pinned runs change.
  useStageStore((s) => s.compareMode)
  useStageStore((s) => s.pinnedSnapshotA)
  useStageStore((s) => s.pinnedSnapshotB)

  const [viewport] = useState(createViewport)
  const [video, setVideo] = useState<HTMLVideoElement | null>(null)
  const [natural, setNatural] = useState<{ id: string; w: number; h: number } | null>(null)
  const viewportRef = useRef<HTMLDivElement>(null)
  const sourceRef = useRef<HTMLVideoElement | HTMLImageElement | null>(null)
  const mediaId = media?.id ?? null
  const isImage = media?.mediaKind === 'image'
  const fallback = natural && natural.id === mediaId ? natural : null
  const width = media?.width || fallback?.w || 0
  const height = media?.height || fallback?.h || 0

  useEffect(() => {
    // Clearing through the stroke helper also undoes a brush-driven coverage switch.
    if (initializeMediaState(stageStore.getState().activeMedia)) clearStrokes()
  }, [mediaId])
  const { url, loading, onElementError } = useMediaSource(connection, media)
  const mediaError = useSyncExternalStore(stageNoticeStore.subscribe, () => stageNoticeStore.getState().mediaError)
  useVideoSync(video)
  const latest = useInstantFrameBridge(connection, workflowMode)
  const { manager, pin } = useCompareRuns(media?.path ?? null, latest)

  useEffect(() => (viewportRef.current ? viewport.attach(viewportRef.current) : undefined), [viewport])
  useEffect(() => {
    viewport.setMediaSize(width, height)
    viewport.applyPreset('fit')
  }, [viewport, mediaId, width, height])

  const visible = usePreviewVisible(mediaId)
  const meta = useSyncExternalStore(previewMetaStore.subscribe, previewMetaStore.getState)
  const liveUrl = visible ? meta.tier2Url ?? meta.tier1Url : null
  const pair = manager.resolveComparePair(
    { imageUrl: null, label: 'Source' },
    { imageUrl: liveUrl, label: meta.tier2Url ? 'Live · Tier 2' : 'Live · Tier 1' },
  )

  const setVideoElement = useCallback((node: HTMLVideoElement | null) => {
    sourceRef.current = node
    setVideo(node)
  }, [])
  const setImageElement = useCallback((node: HTMLImageElement | null) => {
    sourceRef.current = node
  }, [])
  const getSource = useCallback(() => sourceRef.current, [])
  const remember = (w: number, h: number) => {
    if (mediaId) setNatural({ id: mediaId, w, h })
  }

  return (
    <main
      className={`op-optical-stage${className ? ` ${className}` : ''}`}
      data-testid="optical-stage"
      data-mode={workflowMode}
      style={{ '--op-mode-accent': getWorkflowModeAccent(workflowMode).hex } as CSSProperties}
    >
      <div ref={viewportRef} className="op-viewport">
        {media && (
          <div className="op-world" style={{ width, height }}>
            {url && (isImage ? (
              <img
                key={url}
                ref={setImageElement}
                className="op-layer"
                src={url}
                alt={media.name}
                draggable={false}
                onLoad={(event) => remember(event.currentTarget.naturalWidth, event.currentTarget.naturalHeight)}
                onError={onElementError}
              />
            ) : (
              <video
                key={url}
                ref={setVideoElement}
                className="op-layer"
                src={url}
                preload="auto"
                playsInline
                onLoadedMetadata={(event) => remember(event.currentTarget.videoWidth, event.currentTarget.videoHeight)}
                onError={onElementError}
              />
            ))}
            {visible && !split && meta.tier1Url && (
              <img className="op-layer" src={meta.tier1Url} alt="Tier 1 preview" draggable={false} />
            )}
            {visible && !split && meta.tier2Url && (
              <img key={meta.tier2Url} className="op-layer op-fade-in" src={meta.tier2Url} alt="Tier 2 preview" draggable={false} />
            )}
          </div>
        )}
        <CompareOverlay viewport={viewport} pair={pair} mediaWidth={width} mediaHeight={height} getSource={getSource} />
        {/* A second world above the comparison keeps the mask and region box visible. */}
        {media && (
          <div className="op-world" style={{ width, height, pointerEvents: 'none' }}>
            <PaintSurface mediaWidth={width} mediaHeight={height} />
            <CropFrame />
          </div>
        )}
      </div>

      {(!media || !url) && (
        <div className="op-stage-empty">
          <p className="op-muted">
            {!media
              ? 'Select or drop a video or image to begin.'
              : loading ? 'Preparing the source…' : mediaError ?? connection.statusMessage}
          </p>
        </div>
      )}
      {media && (
        <>
          <InstantFrameHud onPin={pin} />
          <StageToolbar viewport={viewport} />
          <PaintBar />
        </>
      )}
    </main>
  )
}

export default OpticalStage
