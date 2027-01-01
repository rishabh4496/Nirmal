/** Timeline transport helpers shared by the stage, timeline strip and drawers. */
import { stageStore, timelineStore } from '../stores'
import type { MediaBinItem, SpanHeatmapEntry } from '../contracts/opticalStudioContract'

const previewListeners = new Set<() => void>()
let initializedMediaId: string | null = null

export function onInstantFrameRequest(listener: () => void): () => void {
  previewListeners.add(listener)
  return () => {
    previewListeners.delete(listener)
  }
}

/** Forces a fresh Instant Frame even when the playhead does not move. */
export function requestInstantFrame(): void {
  for (const listener of previewListeners) listener()
}

export function lastFrameOf(totalFrames: number): number {
  return Math.max(0, totalFrames - 1)
}

export function seekToFrame(frame: number): void {
  const state = timelineStore.getState()
  const limit = state.totalFrames > 0 ? lastFrameOf(state.totalFrames) : Number.MAX_SAFE_INTEGER
  const next = Math.min(limit, Math.max(0, Math.round(frame)))
  timelineStore.setState({
    currentFrame: next,
    currentTimeSeconds: state.fps > 0 ? next / state.fps : 0,
  })
}

export function stepFrame(delta: number): void {
  timelineStore.setState({ isPlaying: false })
  seekToFrame(timelineStore.getState().currentFrame + delta)
}

export function togglePlay(): void {
  const { isPlaying, currentFrame, trimInFrame, trimOutFrame } = timelineStore.getState()
  if (!isPlaying && trimOutFrame > trimInFrame && currentFrame >= trimOutFrame) seekToFrame(trimInFrame)
  timelineStore.setState({ isPlaying: !isPlaying })
}

export function jumpToSpan(span: SpanHeatmapEntry): void {
  timelineStore.setState({ isPlaying: false, selectedSpanId: span.spanId })
  seekToFrame(span.startFrame)
  requestInstantFrame()
}

export function spanAt(spans: SpanHeatmapEntry[], frame: number): SpanHeatmapEntry | null {
  return spans.find((s) => frame >= s.startFrame && frame <= s.endFrame) ?? null
}

export function formatTimecode(frame: number, fps: number): string {
  const rate = fps > 0 ? fps : 24
  const seconds = frame / rate
  const pad = (n: number) => String(n).padStart(2, '0')
  const whole = Math.floor(seconds)
  const frames = Math.floor((seconds - whole) * rate + 1e-6)
  return `${pad(Math.floor(whole / 3600))}:${pad(Math.floor(whole / 60) % 60)}:${pad(whole % 60)}:${pad(frames)}`
}

export function samePath(a: string, b: string): boolean {
  return a.replace(/\\/g, '/').toLowerCase() === b.replace(/\\/g, '/').toLowerCase()
}

/**
 * Resets per-media transient state once per media item. Tracked at module level so that
 * remounting the stage never wipes the playhead, spans or painted masks of the same file.
 */
export function initializeMediaState(media: MediaBinItem | null): boolean {
  const id = media?.id ?? null
  if (id === initializedMediaId) return false
  initializedMediaId = id
  const totalFrames = media ? (media.mediaKind === 'image' ? 1 : Math.max(0, media.frameCount)) : 0
  const fps = media?.fps && media.fps > 0 ? media.fps : 24
  timelineStore.setState({
    currentFrame: 0,
    currentTimeSeconds: 0,
    totalFrames,
    fps,
    durationSeconds: media?.durationSeconds ?? (totalFrames > 1 ? totalFrames / fps : 0),
    isPlaying: false,
    isScrubbing: false,
    trimInFrame: 0,
    trimOutFrame: lastFrameOf(totalFrames),
    spans: [],
    selectedSpanId: null,
  })
  stageStore.setState({
    manualStrokes: [],
    cropBox: null,
    livePreviewUrl: null,
    livePreviewTier: null,
    livePreviewElapsedMs: null,
    instantPhase: media ? 'source' : 'idle',
    zoomPreset: 'fit',
  })
  return true
}
