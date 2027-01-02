/** Owns the pinned-snapshot manager and mirrors its state into `stageStore`. */
import { useCallback, useEffect, useState, type RefObject } from 'react'
import { createCompareRunsManager, type CompareSlot } from '../lib/compareRuns'
import { queueStore, stageStore } from '../stores'
import { pinnableForView, previewMetaStore, type PinnableResult } from './useInstantFrameBridge'

export function useCompareRuns(mediaPath: string | null, latest: RefObject<PinnableResult | null>) {
  const [manager] = useState(() => createCompareRunsManager())

  useEffect(() => {
    const unsubscribeRuns = manager.subscribe((state) => {
      stageStore.setState({
        compareMode: state.mode,
        pinnedSnapshotA: manager.getSlotSnapshot('A'),
        pinnedSnapshotB: manager.getSlotSnapshot('B'),
      })
    })
    const unsubscribeStore = stageStore.subscribe((state, prev) => {
      if (state.compareMode !== prev.compareMode && state.compareMode !== manager.getState().mode) {
        manager.setMode(state.compareMode)
      }
    })
    return () => {
      unsubscribeRuns()
      unsubscribeStore()
      // Disposal revokes every snapshot URL.
      manager.dispose()
      stageStore.setState({ pinnedSnapshotA: null, pinnedSnapshotB: null, compareMode: 'source_vs_live' })
    }
  }, [manager])

  useEffect(() => manager.setActiveMedia(mediaPath), [manager, mediaPath])

  const pin = useCallback((slot: CompareSlot) => {
    const result = latest.current
    if (!result) return
    // The snapshot is the tier on screen: Tier 1 for a Tier 1 view, Tier 2 for Tier 2, the best for auto.
    const delivered = pinnableForView(result, previewMetaStore.getState().selectedView)
    if (!delivered) return
    const media = stageStore.getState().activeMedia
    manager.pinSnapshot({
      mediaPath: result.mediaPath,
      frameIndex: result.frameIndex,
      tier: delivered.tier,
      modelId: result.modelId,
      strength: result.strength,
      coverageMode: queueStore.getState().coverageMode,
      gpuRung: delivered.gpuRung,
      elapsedMs: delivered.elapsedMs,
      blob: delivered.blob,
      width: delivered.width || media?.width || 0,
      height: delivered.height || media?.height || 0,
    }, slot)
    stageStore.setState({ compareEnabled: true })
  }, [manager, latest])

  return { manager, pin }
}
