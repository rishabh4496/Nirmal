import type { MediaBinItem, SpanHeatmapEntry, TimelineScrubState } from '../contracts/opticalStudioContract.ts'
import { createTransientStore, useTransientSelector, type EqualityFn } from './stageStore.ts'

/** Shuttle speeds offered by the transport (J slower, L faster). */
export const PLAYBACK_RATES = [0.5, 1, 1.5, 2] as const
export type PlaybackRate = (typeof PLAYBACK_RATES)[number]

/** Playback preferences are part of the timeline so the strip and the `<video>` share one truth. */
export interface TimelineStoreState extends TimelineScrubState {
  playbackRate: PlaybackRate
  /** Linear gain in [0, 1]. */
  volume: number
  muted: boolean
}

export const INITIAL_TIMELINE_STATE: TimelineStoreState = {
  currentFrame: 0,
  currentTimeSeconds: 0,
  totalFrames: 0,
  fps: 24,
  durationSeconds: 0,
  isPlaying: false,
  isScrubbing: false,
  trimInFrame: 0,
  trimOutFrame: 0,
  spans: [],
  selectedSpanId: null,
  playbackRate: 1,
  volume: 1,
  muted: false,
}

export const timelineStore = createTransientStore<TimelineStoreState>(INITIAL_TIMELINE_STATE)

export function useTimelineStore<U = TimelineStoreState>(
  selector: (state: TimelineStoreState) => U = (s) => s as unknown as U,
  isEqual?: EqualityFn<U>,
): U {
  return useTransientSelector(timelineStore, selector, isEqual)
}

const lastFrame = (totalFrames: number): number => Math.max(0, totalFrames - 1)

function clampFrame(frame: number, totalFrames: number): number {
  if (!Number.isFinite(frame)) return 0
  return Math.min(lastFrame(totalFrames), Math.max(0, Math.trunc(frame)))
}

/** Nearest supported shuttle speed; anything non-finite falls back to 1×. */
export function normalizePlaybackRate(rate: number): PlaybackRate {
  if (!Number.isFinite(rate)) return 1
  return PLAYBACK_RATES.reduce((best, value) => (Math.abs(value - rate) < Math.abs(best - rate) ? value : best))
}

/** One shuttle step up (+1) or down (-1), clamped to the supported range. */
export function nextPlaybackRate(current: number, direction: 1 | -1): PlaybackRate {
  const index = PLAYBACK_RATES.indexOf(normalizePlaybackRate(current))
  const next = Math.min(PLAYBACK_RATES.length - 1, Math.max(0, index + direction))
  return PLAYBACK_RATES[next]!
}

export const timelineActions = {
  /** Rebinds the timeline to a source (a still image is a one-frame timeline). */
  loadMedia(media: MediaBinItem | null): void {
    if (!media) {
      const { playbackRate, volume, muted } = timelineStore.getState()
      timelineStore.setState({ ...INITIAL_TIMELINE_STATE, playbackRate, volume, muted })
      return
    }
    const fps = media.fps && media.fps > 0 ? media.fps : INITIAL_TIMELINE_STATE.fps
    const totalFrames = media.mediaKind === 'image' ? 1 : Math.max(0, Math.trunc(media.frameCount))
    const prefs = timelineStore.getState()
    timelineStore.setState({
      ...INITIAL_TIMELINE_STATE,
      playbackRate: prefs.playbackRate,
      volume: prefs.volume,
      muted: prefs.muted,
      fps,
      totalFrames,
      durationSeconds: media.mediaKind === 'image' ? 0 : media.durationSeconds ?? totalFrames / fps,
      trimOutFrame: lastFrame(totalFrames),
    })
  },
  /**
   * Adopts the real duration reported by the media element. Browser-picked files start with no
   * frame count, so the first reported duration also fixes the frame count and the out point.
   */
  applyMediaDuration(durationSeconds: number): void {
    if (!Number.isFinite(durationSeconds) || durationSeconds <= 0) return
    const { fps, totalFrames } = timelineStore.getState()
    if (totalFrames > 0) {
      timelineStore.setState({ durationSeconds })
      return
    }
    const frames = Math.max(1, Math.round(durationSeconds * fps))
    timelineStore.setState({ durationSeconds, totalFrames: frames, trimOutFrame: lastFrame(frames) })
  },
  seekFrame(frame: number): void {
    const { totalFrames, fps } = timelineStore.getState()
    const currentFrame = clampFrame(frame, totalFrames)
    timelineStore.setState({ currentFrame, currentTimeSeconds: currentFrame / fps })
  },
  /** Used by `<video>.currentTime`; keeps the exact time while snapping the frame index. */
  seekTime(seconds: number): void {
    const { totalFrames, fps, durationSeconds } = timelineStore.getState()
    const limit = durationSeconds > 0 ? durationSeconds : lastFrame(totalFrames) / fps
    const currentTimeSeconds = Number.isFinite(seconds) ? Math.min(limit, Math.max(0, seconds)) : 0
    timelineStore.setState({
      currentTimeSeconds,
      currentFrame: clampFrame(currentTimeSeconds * fps + 1e-6, totalFrames),
    })
  },
  stepFrames(delta: number): void {
    timelineActions.seekFrame(timelineStore.getState().currentFrame + delta)
  },
  setPlaying(isPlaying: boolean): void {
    timelineStore.setState({ isPlaying })
  },
  setScrubbing(isScrubbing: boolean): void {
    timelineStore.setState({ isScrubbing })
  },
  setPlaybackRate(rate: number): void {
    timelineStore.setState({ playbackRate: normalizePlaybackRate(rate) })
  },
  setVolume(volume: number): void {
    timelineStore.setState({ volume: Number.isFinite(volume) ? Math.min(1, Math.max(0, volume)) : 1 })
  },
  setMuted(muted: boolean): void {
    timelineStore.setState({ muted })
  },
  toggleMuted(): void {
    timelineStore.setState({ muted: !timelineStore.getState().muted })
  },
  setTrimIn(frame: number): void {
    const { totalFrames, trimOutFrame } = timelineStore.getState()
    timelineStore.setState({ trimInFrame: Math.min(clampFrame(frame, totalFrames), trimOutFrame) })
  },
  setTrimOut(frame: number): void {
    const { totalFrames, trimInFrame } = timelineStore.getState()
    timelineStore.setState({ trimOutFrame: Math.max(clampFrame(frame, totalFrames), trimInFrame) })
  },
  resetTrim(): void {
    timelineStore.setState({ trimInFrame: 0, trimOutFrame: lastFrame(timelineStore.getState().totalFrames) })
  },
  setSpans(spans: SpanHeatmapEntry[]): void {
    const { selectedSpanId } = timelineStore.getState()
    timelineStore.setState({
      spans,
      selectedSpanId: spans.some((span) => span.spanId === selectedSpanId) ? selectedSpanId : null,
    })
  },
  setSpanIncluded(spanId: string, included: boolean): void {
    const { spans } = timelineStore.getState()
    if (!spans.some((span) => span.spanId === spanId && span.included !== included)) return
    timelineStore.setState({
      spans: spans.map((span) => (span.spanId === spanId ? { ...span, included } : span)),
    })
  },
  toggleSpan(spanId: string): void {
    const span = timelineStore.getState().spans.find((entry) => entry.spanId === spanId)
    if (span) timelineActions.setSpanIncluded(spanId, !span.included)
  },
  /** Selects a span and jumps the playhead to its first frame. */
  selectSpan(spanId: string | null): void {
    const span = timelineStore.getState().spans.find((entry) => entry.spanId === spanId)
    timelineStore.setState({ selectedSpanId: span?.spanId ?? null })
    if (span) timelineActions.seekFrame(span.startFrame)
  },
  reset(): void {
    timelineStore.setState(INITIAL_TIMELINE_STATE)
  },
}
