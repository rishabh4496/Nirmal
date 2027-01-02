/** Timeline transport helpers shared by the stage, timeline strip and drawers. */
import { stageStore, timelineStore } from '../stores/index.ts'
import type { MediaBinItem, SpanHeatmapEntry } from '../contracts/opticalStudioContract.ts'
import type { InstantFrameTier } from '../lib/telemetry_types.ts'
import { nextPlaybackRate } from '../stores/timelineStore.ts'

/** Listeners receive the tiers asked for, or nothing when the caller leaves the choice to the bridge. */
type InstantFrameListener = (tiers?: InstantFrameTier[]) => void

const previewListeners = new Set<InstantFrameListener>()
let initializedMediaId: string | null = null

export function onInstantFrameRequest(listener: InstantFrameListener): () => void {
  previewListeners.add(listener)
  return () => {
    previewListeners.delete(listener)
  }
}

/**
 * Forces a fresh Instant Frame even when the playhead does not move. Pass `tiers` to render only
 * those tiers now, such as Tier 2 alone when Tier 1 is already on screen.
 */
export function requestInstantFrame(tiers?: InstantFrameTier[]): void {
  for (const listener of previewListeners) listener(tiers)
}

export function lastFrameOf(totalFrames: number): number {
  return Math.max(0, totalFrames - 1)
}

/**
 * Trim-in frame that stays at least one frame before the out point on a clip with more than one frame,
 * so dragging the handle cannot collapse the range. Single-frame and unknown-length clips keep the plain bound.
 */
export function clampTrimIn(frame: number, trimOutFrame: number, totalFrames: number): number {
  return totalFrames > 1 ? Math.min(frame, Math.max(0, trimOutFrame - 1)) : Math.min(frame, trimOutFrame)
}

/** Trim-out frame that stays at least one frame after the in point and never past the last frame. */
export function clampTrimOut(frame: number, trimInFrame: number, totalFrames: number): number {
  return totalFrames > 1
    ? Math.min(lastFrameOf(totalFrames), Math.max(frame, trimInFrame + 1))
    : Math.max(frame, trimInFrame)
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

/**
 * Starts or stops playback. Starting inside the trim range from outside it (past the out point,
 * or before the in point) first moves the playhead to the in point, so playback honours the trim.
 */
export function togglePlay(): void {
  const { isPlaying, currentFrame, trimInFrame, trimOutFrame } = timelineStore.getState()
  if (isPlaying) {
    timelineStore.setState({ isPlaying: false })
    return
  }
  const trimmed = trimOutFrame > trimInFrame
  if (trimmed && (currentFrame >= trimOutFrame || currentFrame < trimInFrame)) seekToFrame(trimInFrame)
  timelineStore.setState({ isPlaying: true })
}

/** J while paused steps back one frame; J while playing steps the shuttle speed down. */
export function shuttleSlower(): void {
  const { isPlaying, playbackRate } = timelineStore.getState()
  if (!isPlaying) {
    stepFrame(-1)
    return
  }
  timelineStore.setState({ playbackRate: nextPlaybackRate(playbackRate, -1) })
}

/** L while paused starts forward playback at 1×; L while playing steps the shuttle speed up. */
export function shuttleFaster(): void {
  const { isPlaying, playbackRate } = timelineStore.getState()
  if (!isPlaying) {
    timelineStore.setState({ playbackRate: 1 })
    togglePlay()
    return
  }
  timelineStore.setState({ playbackRate: nextPlaybackRate(playbackRate, 1) })
}

/** Sets the in or out point to the playhead, keeping the trim range ordered. */
export function setTrimAtPlayhead(edge: 'in' | 'out'): void {
  const { currentFrame, trimInFrame, trimOutFrame } = timelineStore.getState()
  timelineStore.setState(edge === 'in'
    ? { trimInFrame: Math.min(currentFrame, trimOutFrame) }
    : { trimOutFrame: Math.max(currentFrame, trimInFrame) })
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

/** One transport command, resolved from a key press before anything is applied. */
export type TransportAction =
  | { kind: 'playPause' }
  | { kind: 'slower' }
  | { kind: 'faster' }
  | { kind: 'step'; frames: number }
  | { kind: 'jumpIn' }
  | { kind: 'jumpOut' }
  | { kind: 'trim'; edge: 'in' | 'out' }

export interface TransportKeyInput {
  key: string
  shift: boolean
  /** Ctrl or Meta. Browser and OS shortcuts keep these combinations. */
  ctrlOrMeta: boolean
  alt: boolean
  repeat: boolean
  /** The target is a text field, select, or contenteditable region. */
  editable: boolean
  /** The target is a button. Space there already activates the button natively. */
  onButton: boolean
  /** The pointer is holding Space to pan the viewport. */
  spaceHeld: boolean
}

/**
 * Maps a key press to a transport command. Letters are case-insensitive. Returns null when the
 * key belongs to something else: a text field, a browser shortcut, or a held Space-to-pan.
 */
export function resolveTransportShortcut(input: TransportKeyInput): TransportAction | null {
  if (input.editable || input.ctrlOrMeta || input.alt) return null
  if (input.key === ' ' || input.key === 'Spacebar') {
    if (input.repeat || input.onButton || input.spaceHeld) return null
    return { kind: 'playPause' }
  }
  switch (input.key.toLowerCase()) {
    // Held K would otherwise toggle on every OS auto-repeat; match Space and act once per press.
    case 'k': return input.repeat ? null : { kind: 'playPause' }
    case 'j': return { kind: 'slower' }
    case 'l': return { kind: 'faster' }
    case 'arrowleft': return { kind: 'step', frames: input.shift ? -10 : -1 }
    case 'arrowright': return { kind: 'step', frames: input.shift ? 10 : 1 }
    case 'home': return { kind: 'jumpIn' }
    case 'end': return { kind: 'jumpOut' }
    case 'i': return { kind: 'trim', edge: 'in' }
    case 'o': return { kind: 'trim', edge: 'out' }
    default: return null
  }
}

export function applyTransportAction(action: TransportAction): void {
  switch (action.kind) {
    case 'playPause': togglePlay(); return
    case 'slower': shuttleSlower(); return
    case 'faster': shuttleFaster(); return
    case 'step': stepFrame(action.frames); return
    case 'jumpIn': seekToFrame(timelineStore.getState().trimInFrame); return
    case 'jumpOut': seekToFrame(timelineStore.getState().trimOutFrame); return
    case 'trim': setTrimAtPlayhead(action.edge)
  }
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
