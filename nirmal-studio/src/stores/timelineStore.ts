// Stage 3 base stub — owned exclusively by SA-04-CLAUDE2B
import { useSyncExternalStore } from 'react'
import type { TimelineScrubState } from '../contracts/opticalStudioContract'
import { createTransientStore } from './stageStore'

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
): U {
  return useSyncExternalStore(
    (cb) => timelineStore.subscribe(cb),
    () => selector(timelineStore.getState()),
    () => selector(INITIAL_TIMELINE_STATE),
  )
}
