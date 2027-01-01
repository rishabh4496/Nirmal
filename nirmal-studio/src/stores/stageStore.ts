// Stage 3 base stub — owned exclusively by SA-04-CLAUDE2B
import { useSyncExternalStore } from 'react'
import type { ExternalStore, StageViewportState } from '../contracts/opticalStudioContract'

export function createTransientStore<T extends object>(initial: T): ExternalStore<T> {
  let state = { ...initial }
  const listeners = new Set<(next: T, prev: T) => void>()
  return {
    getState: () => state,
    setState: (partial) => {
      const prev = state
      const patch = typeof partial === 'function' ? partial(prev) : partial
      state = { ...prev, ...patch }
      for (const listener of listeners) listener(state, prev)
    },
    subscribe: (listener) => {
      listeners.add(listener)
      return () => {
        listeners.delete(listener)
      }
    },
  }
}

export const INITIAL_STAGE_STATE: StageViewportState = {
  activeMedia: null,
  mediaBin: [],
  zoom: 1,
  zoomPreset: 'fit',
  panX: 0,
  panY: 0,
  compareEnabled: false,
  compareMode: 'source_vs_live',
  splitCurtainX: 0.5,
  loupeEnabled: false,
  loupeX: 0.5,
  loupeY: 0.5,
  loupeZoom: 2,
  paintActive: false,
  brushRadiusPx: 28,
  brushErase: false,
  propagateMode: 'none',
  manualStrokes: [],
  cropBox: null,
  instantPhase: 'idle',
  livePreviewUrl: null,
  livePreviewTier: null,
  livePreviewElapsedMs: null,
  pinnedSnapshotA: null,
  pinnedSnapshotB: null,
}

export const stageStore = createTransientStore<StageViewportState>(INITIAL_STAGE_STATE)

export function useStageStore<U = StageViewportState>(
  selector: (state: StageViewportState) => U = (s) => s as unknown as U,
): U {
  return useSyncExternalStore(
    (cb) => stageStore.subscribe(cb),
    () => selector(stageStore.getState()),
    () => selector(INITIAL_STAGE_STATE),
  )
}
