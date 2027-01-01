import type { MediaBinItem } from '../contracts/opticalStudioContract.ts'
import { stageActions, stageStore } from './stageStore.ts'
import { timelineActions } from './timelineStore.ts'

export * from './stageStore.ts'
export * from './timelineStore.ts'
export * from './telemetryStore.ts'
export * from './queueStore.ts'
export * from './themeStore.ts'

/** Media changes that must move the stage and the timeline together. */
export const workspaceActions = {
  addMedia(items: MediaBinItem | MediaBinItem[]): void {
    const before = stageStore.getState().activeMedia
    stageActions.addMedia(items)
    const after = stageStore.getState().activeMedia
    if (after !== before) timelineActions.loadMedia(after)
  },
  activateMedia(id: string): void {
    const before = stageStore.getState().activeMedia
    const after = stageActions.selectMedia(id)
    if (after && after !== before) timelineActions.loadMedia(after)
  },
  removeMedia(id: string): void {
    const before = stageStore.getState().activeMedia
    stageActions.removeMedia(id)
    const after = stageStore.getState().activeMedia
    if (after !== before) timelineActions.loadMedia(after)
  },
}
