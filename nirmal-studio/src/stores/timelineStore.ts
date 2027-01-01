import type { MediaBinItem, SpanHeatmapEntry, TimelineScrubState } from '../contracts/opticalStudioContract.ts'
import { createTransientStore, useTransientSelector, type EqualityFn } from './stageStore.ts'

export const INITIAL_TIMELINE_STATE: TimelineScrubState = {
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
}

export const timelineStore = createTransientStore<TimelineScrubState>(INITIAL_TIMELINE_STATE)

export function useTimelineStore<U = TimelineScrubState>(
  selector: (state: TimelineScrubState) => U = (s) => s as unknown as U,
  isEqual?: EqualityFn<U>,
): U {
  return useTransientSelector(timelineStore, selector, isEqual)
}

const lastFrame = (totalFrames: number): number => Math.max(0, totalFrames - 1)

function clampFrame(frame: number, totalFrames: number): number {
  if (!Number.isFinite(frame)) return 0
  return Math.min(lastFrame(totalFrames), Math.max(0, Math.trunc(frame)))
}

export const timelineActions = {
  /** Rebinds the timeline to a source (a still image is a one-frame timeline). */
  loadMedia(media: MediaBinItem | null): void {
    if (!media) {
      timelineStore.setState(INITIAL_TIMELINE_STATE)
      return
    }
    const fps = media.fps && media.fps > 0 ? media.fps : INITIAL_TIMELINE_STATE.fps
    const totalFrames = media.mediaKind === 'image' ? 1 : Math.max(0, Math.trunc(media.frameCount))
    timelineStore.setState({
      ...INITIAL_TIMELINE_STATE,
      fps,
      totalFrames,
      durationSeconds: media.mediaKind === 'image' ? 0 : media.durationSeconds ?? totalFrames / fps,
      trimOutFrame: lastFrame(totalFrames),
    })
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
