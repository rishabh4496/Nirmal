import { useEffect, useRef, type CSSProperties } from 'react'
import type { BatchSummaryView } from '../components/upscale/types'
import { applyApiV2EventToBatches, batchHasActiveWork, mergeBatchSnapshot } from '../components/upscale/v2QueueState'
import { SpecialistDeck } from '../deck/SpecialistDeck'
import { LiveTerminalDrawer } from '../drawers/LiveTerminalDrawer'
import { OvernightQueueDrawer } from '../drawers/OvernightQueueDrawer'
import { ProblemFinderDrawer } from '../drawers/ProblemFinderDrawer'
import { TimelineStrip } from '../editor/TimelineStrip'
import type { CoreConnection } from '../lib/coreClient'
import { createUpscaleApiV2Client } from '../lib/upscaleApiV2'
import { Scene } from '../scene/Scene'
import { getOpticalTheme } from '../scene/themes'
import { OpticalStage } from '../stage/OpticalStage'
import { queueStore, useQueueStore } from '../stores/queueStore'
import { useStageStore } from '../stores/stageStore'
import { telemetryStore, useTelemetryStore } from '../stores/telemetryStore'
import { themeStore, useThemeStore } from '../stores/themeStore'
import { timelineStore } from '../stores/timelineStore'
import { MediaBinSidebar } from './MediaBinSidebar'
import { Splitter } from './Splitter'
import { TopBar, type TopBarProps } from './TopBar'

export interface StudioNotice {
  tone: 'info' | 'error'
  message: string
}

export interface StudioProps {
  connection: CoreConnection
  topBar: TopBarProps
  notice: StudioNotice | null
  onDismissNotice: () => void
  onError: (message: string) => void
  onStartRestoreNow: () => void
  onAddToQueue: () => void
  onOpenOutputFile?: (path: string) => void
}

export const PANEL_LIMITS = {
  left: { min: 200, max: 420 },
  right: { min: 280, max: 520 },
  bottom: { min: 140, max: 640 },
} as const

// Zero-specificity fallbacks: any rule in src/styles/*.css wins over these.
const STUDIO_STYLES = `
:where(.op-studio-root) { position: relative; z-index: 1; display: flex; flex-direction: column; width: 100%; height: 100vh; min-height: 0; overflow: hidden; background: transparent; }
:where(.op-topbar) { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; padding: 6px 10px; }
:where(.op-topbar-group) { display: flex; align-items: center; gap: 6px; min-width: 0; }
:where(.op-topbar-brand .studio-emblem, .op-topbar-brand .emblem-fallback) { width: 34px; height: 34px; flex: none; }
:where(.op-topbar-banner) { flex-basis: 100%; }
:where(.op-topbar-banner:empty) { display: none; }
:where(.op-topbar-button, .op-mode-pill, .op-topbar-select) { display: inline-flex; align-items: center; gap: 6px; min-height: 30px; padding: 0 10px; border: 1px solid var(--nrm-border, #3b4249); border-radius: 6px; color: var(--nrm-text-primary, #f2f4f6); background: var(--nrm-bg-panel, #202428); font: inherit; font-size: 12px; cursor: pointer; }
:where(.op-studio-body) { display: flex; flex: 1; min-height: 0; }
:where(.op-studio-left) { display: flex; flex: 0 0 var(--op-left-bin-w); min-width: 0; }
:where(.op-studio-left > *) { flex: 1; }
:where(.op-studio-center) { display: flex; flex: 1; min-width: 0; min-height: 0; }
:where(.op-studio-center > *) { flex: 1; min-width: 0; }
:where(.op-studio-right) { display: flex; flex: 0 0 var(--op-right-deck-w); min-width: 0; overflow: auto; }
:where(.op-studio-right > *) { flex: 1; min-width: 0; }
:where(.op-splitter) { flex: 0 0 5px; touch-action: none; background: var(--nrm-border, #3b4249); opacity: .45; }
:where(.op-splitter:hover, .op-splitter[data-dragging="true"], .op-splitter:focus-visible) { opacity: 1; }
:where(.op-splitter-x) { cursor: col-resize; }
:where(.op-splitter-y) { cursor: row-resize; }
:where(.op-bottom-dock:not([hidden])) { display: flex; flex-direction: column; flex: 0 0 var(--op-bottom-drawer-h); min-height: 0; }
:where(.op-bottom-dock > .op-drawer) { flex: 1; min-height: 0; overflow: auto; }
:where(.op-notice) { display: flex; align-items: center; justify-content: space-between; gap: 10px; padding: 6px 12px; border-top: 1px solid var(--nrm-border, #3b4249); color: var(--nrm-text-primary, #f2f4f6); background: var(--nrm-bg-panel, #202428); font-size: 12px; }
:where(.op-notice[data-tone="error"]) { border-color: var(--nrm-danger, #f47d7d); }
`

export function jumpToFrame(frameIndex: number) {
  const { totalFrames, fps } = timelineStore.getState()
  const frame = Math.max(0, Math.min(Math.round(frameIndex), Math.max(0, totalFrames - 1)))
  timelineStore.setState({ currentFrame: frame, currentTimeSeconds: frame / (fps || 24), isPlaying: false })
}

/** Keeps accepted batches live: one HTTP snapshot per batch, then the v2 event stream. */
function useBatchUpdates(connection: CoreConnection, onError: (message: string) => void) {
  const batchKey = useQueueStore((state) => state.batches.map((batch) => batch.batch_id).join(','))

  useEffect(() => queueStore.subscribe((next, previous) => {
    if (next.batches === previous.batches) return
    const isInferring = next.batches.some(batchHasActiveWork)
    if (telemetryStore.getState().isInferring !== isInferring) telemetryStore.setState({ isInferring })
  }), [])

  useEffect(() => {
    const token = connection.sessionToken
    if (!connection.connected || connection.port === null || !token || !batchKey) return
    const ids = batchKey.split(',').slice(0, 128)
    const client = createUpscaleApiV2Client({ baseUrl: `http://127.0.0.1:${connection.port}`, token })
    let active = true
    const update = (change: (byId: Record<string, BatchSummaryView>) => Record<string, BatchSummaryView>) => {
      const byId = Object.fromEntries(queueStore.getState().batches.map((batch) => [batch.batch_id, batch]))
      const next = change(byId)
      if (next !== byId) queueStore.setState({ batches: Object.values(next) })
    }
    for (const id of ids) {
      void client.getBatch(id).then((result) => {
        if (active && result.ok) update((byId) => (byId[id] ? { ...byId, [id]: mergeBatchSnapshot(byId[id], result.data) } : byId))
      })
    }
    const subscription = client.subscribeEvents({
      batchIds: ids,
      afterSeqByBatch: Object.fromEntries(queueStore.getState().batches.map((batch) => [batch.batch_id, batch.event_cursor ?? 0])),
      onEvent: (event) => update((byId) => applyApiV2EventToBatches(byId, event)),
      onError: (error) => onError(error.message.split(token).join('[redacted]')),
    })
    return () => { active = false; subscription.close() }
  }, [connection, batchKey, onError])
}

export function Studio({
  connection, topBar, notice, onError, onDismissNotice, onStartRestoreNow, onAddToQueue, onOpenOutputFile,
}: StudioProps) {
  const rootRef = useRef<HTMLDivElement>(null)
  const theme = useThemeStore((state) => state.theme)
  const leftBinOpen = useThemeStore((state) => state.leftBinOpen)
  const leftWidth = useThemeStore((state) => state.leftBinWidthPx)
  const rightWidth = useThemeStore((state) => state.rightDeckWidthPx)
  const bottomHeight = useThemeStore((state) => state.bottomDrawerHeightPx)
  const workflowMode = useQueueStore((state) => state.workflowMode)
  const activeDrawer = useQueueStore((state) => state.activeBottomDrawer)
  const isInferring = useTelemetryStore((state) => state.isInferring)
  const isStillImage = useStageStore((state) => state.activeMedia?.mediaKind === 'image')
  const closeDrawer = () => queueStore.setState({ activeBottomDrawer: 'none' })
  useBatchUpdates(connection, onError)

  // Token-driven legacy components key their light/dark palette off this attribute.
  useEffect(() => {
    document.documentElement.setAttribute('data-nirmal-theme', getOpticalTheme(theme).colorScheme === 'light' ? 'paper' : 'mineral')
  }, [theme])

  const sizes = {
    '--op-left-bin-w': `${leftWidth}px`,
    '--op-right-deck-w': `${rightWidth}px`,
    '--op-bottom-drawer-h': `${bottomHeight}px`,
  } as CSSProperties
  const bottomMax = Math.min(PANEL_LIMITS.bottom.max, Math.round((typeof window === 'undefined' ? 900 : window.innerHeight) * 0.5))

  return (
    <div ref={rootRef} className="op-studio-root" data-optical-theme={theme} data-workflow-mode={workflowMode} style={sizes}>
      <style>{STUDIO_STYLES}</style>
      {/* Negative z keeps the fixed backdrop behind in-flow content inside this stacking context. */}
      <Scene theme={theme} workflowMode={workflowMode} isInferring={isInferring} style={{ zIndex: -1 }} />
      <TopBar {...topBar} />
      <div className="op-studio-body">
        {leftBinOpen ? (
          <>
            <div className="op-studio-left">
              <MediaBinSidebar connection={connection} />
            </div>
            <Splitter
              containerRef={rootRef} cssVar="--op-left-bin-w" axis="x" direction={1} label="Resize Media Bin"
              valuePx={leftWidth} minPx={PANEL_LIMITS.left.min} maxPx={PANEL_LIMITS.left.max}
              onCommit={(px) => themeStore.setState({ leftBinWidthPx: px })}
            />
          </>
        ) : null}
        <div className="op-studio-center">
          <OpticalStage connection={connection} workflowMode={workflowMode} />
        </div>
        <Splitter
          containerRef={rootRef} cssVar="--op-right-deck-w" axis="x" direction={-1} label="Resize specialist deck"
          valuePx={rightWidth} minPx={PANEL_LIMITS.right.min} maxPx={PANEL_LIMITS.right.max}
          onCommit={(px) => themeStore.setState({ rightDeckWidthPx: px })}
        />
        <div className="op-studio-right">
          <SpecialistDeck
            connection={connection}
            workflowMode={workflowMode}
            onStartRestoreNow={onStartRestoreNow}
            onAddToQueue={onAddToQueue}
            onOpenModelHub={() => themeStore.setState({ modelHubOpen: true })}
          />
        </div>
      </div>
      {notice ? (
        <div className="op-notice" role={notice.tone === 'error' ? 'alert' : 'status'} data-tone={notice.tone}>
          <span>{notice.message}</span>
          <button type="button" className="op-topbar-button" onClick={onDismissNotice}>Dismiss</button>
        </div>
      ) : null}
      <div className="op-studio-timeline">
        <TimelineStrip
          connection={connection}
          isStillImage={isStillImage}
          activeDrawer={activeDrawer}
          onSelectDrawer={(drawer) => queueStore.setState({ activeBottomDrawer: drawer })}
        />
      </div>
      {activeDrawer !== 'none' ? (
        <Splitter
          containerRef={rootRef} cssVar="--op-bottom-drawer-h" axis="y" direction={-1} label="Resize bottom drawer"
          valuePx={bottomHeight} minPx={PANEL_LIMITS.bottom.min} maxPx={bottomMax}
          onCommit={(px) => themeStore.setState({ bottomDrawerHeightPx: px })}
        />
      ) : null}
      <div className="op-bottom-dock" hidden={activeDrawer === 'none'}>
        <OvernightQueueDrawer connection={connection} open={activeDrawer === 'queue'} onClose={closeDrawer} onOpenOutputFile={onOpenOutputFile} />
        <ProblemFinderDrawer open={activeDrawer === 'problems'} onClose={closeDrawer} onJumpToFrame={jumpToFrame} />
        <LiveTerminalDrawer connection={connection} open={activeDrawer === 'terminal'} onClose={closeDrawer} />
      </div>
    </div>
  )
}

export default Studio
