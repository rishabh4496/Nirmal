/**
 * Central viewer for video and still images. Source, Instant Frame layers, brush mask and crop
 * box share one source-pixel "world" that is panned and zoomed purely on the compositor.
 */
import {
  useCallback,
  useEffect,
  useRef,
  useState,
  useSyncExternalStore,
  type CSSProperties,
  type ChangeEvent,
  type DragEvent,
  type SyntheticEvent,
} from 'react'
import { isTauri } from '@tauri-apps/api/core'
import type { MediaBinItem, OpticalStageProps, WorkflowMode } from '../contracts/opticalStudioContract.ts'
import type { CoreConnection } from '../lib/coreClient.ts'
import { CompareOverlay } from '../compare/CompareOverlay'
import { activateMedia, isSupportedImagePath } from '../layout/MediaBinSidebar'
import { pickUpscaleFiles } from '../lib/upscalePicker.ts'
import { uploadBrowserMediaToCore } from '../lib/previewClient.ts'
import { CropFrame } from '../paint/CropFrame'
import { PaintBar } from '../paint/PaintBar'
import { PaintSurface } from '../paint/PaintSurface'
import { getWorkflowModeAccent } from '../scene/themes.ts'
import { stageActions, stageStore, timelineActions, timelineStore, trackBlobUrl, pruneBlobUrls, useStageStore } from '../stores/index.ts'
import { ensureStageStyles } from './baseStyles'
import { loadInteractiveStageDemo } from './demoShowcase.ts'
import { stageNoticeStore } from './diagnostics.ts'
import { clearStrokes } from './paintStrokes.ts'
import { InstantFrameHud, StageToolbar } from './StageChrome.tsx'
import { initializeMediaState, samePath } from './transport.ts'
import { useCompareRuns } from './useCompareRuns.ts'
import { previewMetaStore, useInstantFrameBridge } from './useInstantFrameBridge.ts'
import { useMediaSource } from './useMediaSource.ts'
import { useVideoSync } from './useVideoSync.ts'
import { createViewport } from './viewport.ts'

const INVITE_HEADINGS: Readonly<Record<WorkflowMode, { title: string; lead: string }>> = {
  demosaic: {
    title: 'Drop footage to reconstruct mosaic regions',
    lead: '1:1 native-pixel ROI extraction with 2D raised-cosine feather blending and zero non-ROI recompression.',
  },
  deblur: {
    title: 'Drop footage to rescue motion & defocus blur',
    lead: 'Directional blur classification with spatio-temporal frame synthesis on local RTX hardware.',
  },
  upscale: {
    title: 'Drop media for temporal super-resolution',
    lead: 'Clean detail recovery up to 4× scale with Smart GOP splicing and frame-accurate A/B inspection.',
  },
  convert_subtitles: {
    title: 'Drop media to transcribe & translate subtitles',
    lead: 'Offline speech transcription, timing alignment, and container remuxing without cloud uploads.',
  },
}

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

/** Whether the core is reachable, so a browser-picked file can be copied to it. */
function canStageOnCore(connection: CoreConnection): boolean {
  return connection.connected && connection.port !== null && Boolean(connection.sessionToken)
}

/**
 * Adds browser-picked files to the bin. They play at once from their blob: URL. When the core is
 * connected, each file is also copied there, so it can be probed and rendered on the GPU. A failed
 * copy leaves playback untouched.
 */
function addBrowserFilesToStage(fileList: FileList | null, connection: CoreConnection): void {
  if (!fileList || fileList.length === 0) return
  const added: MediaBinItem[] = []
  const copies: Array<{ id: string; file: File }> = []
  for (const file of Array.from(fileList)) {
    const isImg = file.type.startsWith('image/') || isSupportedImagePath(file.name)
    const isVid = file.type.startsWith('video/')
    if (!isImg && !isVid) continue
    const blobUrl = URL.createObjectURL(file)
    trackBlobUrl(blobUrl)
    const id = crypto.randomUUID()
    added.push({
      id,
      path: blobUrl,
      name: file.name,
      mediaKind: isImg ? 'image' : 'video',
      width: 0,
      height: 0,
      // Unknown until the element reports them; onLoadedMetadata fills in the real values.
      fps: null,
      frameCount: isImg ? 1 : 0,
      durationSeconds: null,
      codec: file.type.split('/')[1]?.toUpperCase() ?? null,
      // The blob URL is also the playable fallback while the core path is pending.
      thumbnailUrl: blobUrl,
      sizeBytes: file.size,
    })
    copies.push({ id, file })
  }
  if (added.length === 0) return
  const current = stageStore.getState().mediaBin
  stageStore.setState({ mediaBin: [...added, ...current] })
  activateMedia(added[0]!)
  if (!canStageOnCore(connection)) return
  for (const { id, file } of copies) {
    void uploadBrowserMediaToCore(connection, file).then((result) => {
      // Only a real staged path changes the item. On failure the blob keeps playing.
      if (result.ok) stageActions.patchMedia(id, { path: result.value.path })
    })
  }
}

export function OpticalStage({ connection, workflowMode, className }: OpticalStageProps) {
  ensureStageStyles()
  const media = useStageStore((s) => s.activeMedia)
  const split = useStageStore((s) => s.compareEnabled)

  const [viewport] = useState(createViewport)
  const [video, setVideo] = useState<HTMLVideoElement | null>(null)
  const [natural, setNatural] = useState<{ id: string; w: number; h: number } | null>(null)
  const [dragOver, setDragOver] = useState(false)
  // Enter and leave fire for every child element. Counting them keeps the overlay steady over children.
  const dragDepth = useRef(0)
  const viewportRef = useRef<HTMLDivElement>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)
  const sourceRef = useRef<HTMLVideoElement | HTMLImageElement | null>(null)
  const mediaId = media?.id ?? null
  const isImage = media?.mediaKind === 'image'
  const fallback = natural && natural.id === mediaId ? natural : null
  const width = media?.width || fallback?.w || 0
  const height = media?.height || fallback?.h || 0

  useEffect(() => {
    if (initializeMediaState(stageStore.getState().activeMedia)) clearStrokes()
  }, [mediaId])
  // Object URLs for browser files outlive a mount only while a bin item still uses them.
  useEffect(() => () => pruneBlobUrls(), [])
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

  /** Reports the element's real size and duration, so a new file shows its true frame count. */
  const onVideoMetadata = (event: SyntheticEvent<HTMLVideoElement>) => {
    const element = event.currentTarget
    remember(element.videoWidth, element.videoHeight)
    if (!mediaId) return
    const duration = Number.isFinite(element.duration) && element.duration > 0 ? element.duration : null
    if (duration !== null) timelineActions.applyMediaDuration(duration)
    stageActions.patchMedia(mediaId, {
      width: element.videoWidth || media?.width || 0,
      height: element.videoHeight || media?.height || 0,
      durationSeconds: duration ?? media?.durationSeconds ?? null,
      frameCount: media?.frameCount ? media.frameCount : timelineStore.getState().totalFrames,
    })
  }

  const openPicker = () => {
    if (typeof window !== 'undefined' && isTauri()) {
      void pickUpscaleFiles('Choose video or photo').then((res) => {
        if (res.status !== 'selected' || res.paths.length === 0) return
        const current = stageStore.getState().mediaBin
        const fresh: MediaBinItem[] = []
        const chosen: MediaBinItem[] = []
        for (const p of res.paths) {
          // A file already in the bin is selected, not added a second time.
          const existing = [...current, ...fresh].find((item) => samePath(item.path, p))
          if (existing) {
            chosen.push(existing)
            continue
          }
          const item: MediaBinItem = {
            id: crypto.randomUUID(),
            path: p,
            name: p.split(/[\\/]/).pop() ?? p,
            mediaKind: isSupportedImagePath(p) ? 'image' : 'video',
            width: 0,
            height: 0,
            fps: null,
            frameCount: 0,
            durationSeconds: null,
            codec: null,
            thumbnailUrl: null,
            sizeBytes: null,
          }
          fresh.push(item)
          chosen.push(item)
        }
        if (fresh.length > 0) stageStore.setState({ mediaBin: [...current, ...fresh] })
        activateMedia(chosen[0]!)
      })
      return
    }
    fileInputRef.current?.click()
  }

  const onBrowserFilePick = (event: ChangeEvent<HTMLInputElement>) => {
    addBrowserFilesToStage(event.target.files, connection)
    event.target.value = ''
  }

  const onDrop = (event: DragEvent<HTMLElement>) => {
    event.preventDefault()
    dragDepth.current = 0
    setDragOver(false)
    addBrowserFilesToStage(event.dataTransfer?.files ?? null, connection)
  }

  const copy = INVITE_HEADINGS[workflowMode]

  return (
    <main
      className={`op-optical-stage${className ? ` ${className}` : ''}`}
      data-testid="optical-stage"
      data-mode={workflowMode}
      data-has-media={Boolean(media && url) || undefined}
      data-drop={dragOver || undefined}
      style={{ '--op-mode-accent': getWorkflowModeAccent(workflowMode).hex } as CSSProperties}
      onDragEnter={(event) => {
        event.preventDefault()
        dragDepth.current += 1
        setDragOver(true)
      }}
      onDragOver={(event) => { event.preventDefault() }}
      onDragLeave={() => {
        dragDepth.current = Math.max(0, dragDepth.current - 1)
        if (dragDepth.current === 0) setDragOver(false)
      }}
      onDrop={onDrop}
    >
      <input
        ref={fileInputRef}
        type="file"
        className="visually-hidden"
        accept="video/*,image/*,.mkv,.mov,.avi,.webm,.bmp,.tif,.tiff"
        multiple
        tabIndex={-1}
        onChange={onBrowserFilePick}
      />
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
                onLoadedMetadata={onVideoMetadata}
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
        {media && (
          <div className="op-world" style={{ width, height, pointerEvents: 'none' }}>
            <PaintSurface mediaWidth={width} mediaHeight={height} />
            <CropFrame />
          </div>
        )}
      </div>

      {(!media || !url) && (
        <div className="op-stage-empty">
          {!media ? (
            <div className="op-stage-invite">
              <svg className="op-stage-prism-mark" width="44" height="44" viewBox="0 0 48 48" fill="none" aria-hidden="true">
                <polygon points="24,6 42,38 6,38" stroke="currentColor" strokeWidth="2.2" strokeLinejoin="round" />
                <line x1="3" y1="24" x2="16" y2="22" stroke="currentColor" strokeWidth="2" strokeLinecap="round" opacity="0.7" />
                <line x1="31" y1="20" x2="45" y2="15" stroke="#22d3ee" strokeWidth="2.2" strokeLinecap="round" />
                <line x1="33" y1="25" x2="45" y2="24" stroke="#a78bfa" strokeWidth="2.2" strokeLinecap="round" />
                <line x1="35" y1="30" x2="45" y2="33" stroke="#f59e0b" strokeWidth="2.2" strokeLinecap="round" />
              </svg>
              <h2 className="op-stage-invite-title">{copy.title}</h2>
              <p className="op-stage-invite-lead">{copy.lead}</p>
              <div className="op-stage-invite-actions">
                <button type="button" className="op-stage-cta-primary" onClick={openPicker}>
                  Choose video or photo
                </button>
                <button type="button" className="op-stage-cta-demo" onClick={loadInteractiveStageDemo}>
                  Load interactive A/B demo
                </button>
              </div>
              <p className="op-stage-formats">MP4 · MKV · MOV · WebM · PNG · JPEG · WebP · TIFF</p>
            </div>
          ) : (
            <div className="op-stage-invite op-stage-status-card">
              {loading && <span className="op-stage-spinner" aria-hidden="true" />}
              <strong className="op-stage-invite-title">{loading ? 'Preparing native media stream…' : media.name}</strong>
              <p className="op-stage-invite-lead">{loading ? 'Probing frame geometry and colour metadata.' : mediaError ?? connection.statusMessage}</p>
              {!loading && (
                <div className="op-stage-invite-actions">
                  <button type="button" className="op-stage-cta-demo" onClick={loadInteractiveStageDemo}>
                    Load interactive A/B demo
                  </button>
                  <button type="button" className="op-stage-cta-secondary" onClick={openPicker}>
                    Choose another file
                  </button>
                </div>
              )}
            </div>
          )}
        </div>
      )}

      <div className="op-stage-drop-portal" aria-hidden="true">
        <div className="op-stage-drop-ring">
          <strong>Release to load onto Optical Stage</strong>
        </div>
      </div>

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
