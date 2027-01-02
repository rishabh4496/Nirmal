import { memo, useCallback, useEffect, useMemo, useRef, useState, type CSSProperties } from 'react'
import type { BatchSummaryView } from '../components/upscale/types'
import {
  ACTIVE_ITEM_STATES, applyApiV2EventToBatches, batchHasActiveWork, computeItemProgress, mergeBatchSnapshot,
} from '../components/upscale/v2QueueState'
import { SpecialistDeck } from '../deck/SpecialistDeck'
import { LiveTerminalDrawer } from '../drawers/LiveTerminalDrawer'
import { OvernightQueueDrawer, syncQueueToOvernightAndTelemetry } from '../drawers/OvernightQueueDrawer'
import { ProblemFinderDrawer } from '../drawers/ProblemFinderDrawer'
import { TimelineStrip } from '../editor/TimelineStrip'
import type { CoreConnection } from '../lib/coreClient'
import type { BottomDrawerId } from '../contracts/opticalStudioContract'
import { useLiveTerminalLogs } from '../lib/logClient'
import type { TelemetryFrame } from '../lib/telemetry_types'
import { logStreamTarget } from '../lib/terminalView'
import { createUpscaleApiV2Client } from '../lib/upscaleApiV2'
import { Scene } from '../scene/Scene'
import { applyLiteModeAttributes, scenePrefsActions, useScenePrefs } from '../scene/scenePrefsStore'
import { getOpticalTheme } from '../scene/themes'
import { OpticalStage } from '../stage/OpticalStage'
import { queueStore, useQueueStore } from '../stores/queueStore'
import { useStageStore } from '../stores/stageStore'
import { telemetryActions, telemetryStore, useTelemetryStore } from '../stores/telemetryStore'
import { themeStore, useThemeStore } from '../stores/themeStore'
import { timelineStore } from '../stores/timelineStore'
import { MediaBinSidebar } from './MediaBinSidebar'
import { Splitter } from './Splitter'
import { TopBar, type TopBarProps } from './TopBar'

/** API v2 events that move progress; each one refreshes the live telemetry projection. */
const PROGRESS_EVENT_TYPES: ReadonlySet<string> = new Set(['upscale.progress', 'part.progress', 'batch.item'])

/*
 * The log stream flushes about every 50 ms and re-renders Studio each time. These children take only stable
 * props, so memo lets them skip those renders. Their own stores still update them when they change.
 */
const MemoScene = memo(Scene)
const MemoSpecialistDeck = memo(SpecialistDeck)
const MemoTimelineStrip = memo(TimelineStrip)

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

export function jumpToFrame(frameIndex: number) {
  const { totalFrames, fps } = timelineStore.getState()
  const frame = Math.max(0, Math.min(Math.round(frameIndex), Math.max(0, totalFrames - 1)))
  timelineStore.setState({ currentFrame: frame, currentTimeSeconds: frame / (fps || 24), isPlaying: false })
}

/**
 * The bottom dock stays mounted while a countdown runs, so the abortable sleep timer is visible even
 * with every drawer closed. Otherwise a closed dock is hidden.
 */
export function isBottomDockHidden(activeDrawer: BottomDrawerId, overnightRemaining: number | null): boolean {
  return activeDrawer === 'none' && overnightRemaining === null
}

/**
 * Projects the active v2 item onto the frozen TelemetryFrame shape: live FPS from observed throughput,
 * stage, stage and overall progress, and ETA. Null when nothing is running, so the FPS readout clears.
 */
export function telemetryFrameFromBatches(batches: readonly BatchSummaryView[]): TelemetryFrame | null {
  const items = batches.flatMap((batch) => batch.items)
  const active = items.find((item) => ACTIVE_ITEM_STATES.has(item.state))
  if (!active) return null
  const measurement = computeItemProgress(active)
  const ratio = measurement.ratio
  const countable = items.filter((item) => item.state !== 'rejected' && item.state !== 'skipped')
  const completed = countable.filter((item) => item.state === 'completed').length
  const overall = countable.length > 0 ? ((completed + (ratio ?? 0)) / countable.length) * 100 : null
  const throughput = active.observed_throughput
  return {
    fps_current: throughput?.unit === 'frames/s' && Number.isFinite(throughput.value) ? throughput.value : null,
    fps_avg: null,
    vram_used_mb: null,
    vram_total_mb: null,
    stage_name: active.stage ?? null,
    stage_pct: ratio === null ? null : Math.round(ratio * 100),
    overall_pct: overall === null ? null : Math.round(overall),
    eta_sec: active.observed_eta?.seconds ?? null,
    skipped_frames: 0,
    reconstructed_frames: 0,
    bottleneck_stage: null,
    worker_pid: null,
  }
}

/** Mirrors the queue into the job state and the live frame so StageSteps and the GPU pill track v2 work. */
export function syncTelemetryFromBatches(batches: readonly BatchSummaryView[]): void {
  syncQueueToOvernightAndTelemetry(batches)
  telemetryStore.setState({ telemetryFrame: telemetryFrameFromBatches(batches) })
}

/** Keeps accepted batches live: one HTTP snapshot per batch, then the v2 event stream. */
function useBatchUpdates(connection: CoreConnection, onError: (message: string) => void) {
  const batchKey = useQueueStore((state) => state.batches.map((batch) => batch.batch_id).join(','))

  useEffect(() => queueStore.subscribe((next, previous) => {
    if (next.batches === previous.batches) return
    telemetryActions.setBatchInferring(next.batches.some(batchHasActiveWork))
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
      onEvent: (event) => {
        update((byId) => applyApiV2EventToBatches(byId, event))
        if (PROGRESS_EVENT_TYPES.has(event.type)) syncTelemetryFromBatches(queueStore.getState().batches)
      },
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
  const rightDeckOpen = useScenePrefs((state) => state.rightDeckOpen)
  const timelineOpen = useScenePrefs((state) => state.timelineOpen)
  const liteMode = useScenePrefs((state) => state.liteMode)
  const workflowMode = useQueueStore((state) => state.workflowMode)
  const activeDrawer = useQueueStore((state) => state.activeBottomDrawer)
  const overnightRemaining = useQueueStore((state) => state.overnightRemainingSeconds)
  const isInferring = useTelemetryStore((state) => state.isInferring)
  const isStillImage = useStageStore((state) => state.activeMedia?.mediaKind === 'image')
  const terminalOpen = useThemeStore((state) => state.terminalOpen)
  const [viewportHeight, setViewportHeight] = useState(() => (typeof window === 'undefined' ? 900 : window.innerHeight))
  const [topBarHeight, setTopBarHeight] = useState(0)
  const closeDrawer = useCallback(() => queueStore.setState({ activeBottomDrawer: 'none' }), [])
  const openModelHub = useCallback(() => themeStore.setState({ modelHubOpen: true }), [])
  const selectDrawer = useCallback((drawer: BottomDrawerId) => queueStore.setState({ activeBottomDrawer: drawer }), [])
  const sceneStyle = useMemo(() => ({ zIndex: -1 }), [])
  // The log stream runs for the whole session so the TopBar dot and error badge stay live while the overlay is shut.
  const { connected, port, sessionToken } = connection
  const terminalTarget = useMemo(() => logStreamTarget({ connected, port, sessionToken }), [connected, port, sessionToken])
  const terminal = useLiveTerminalLogs(terminalTarget)
  useBatchUpdates(connection, onError)

  useEffect(() => {
    if (typeof window === 'undefined') return undefined
    const onResize = () => setViewportHeight(window.innerHeight)
    window.addEventListener('resize', onResize)
    return () => window.removeEventListener('resize', onResize)
  }, [])

  // The terminal overlay covers the workspace below the TopBar, whose height changes as its controls wrap.
  useEffect(() => {
    const bar = rootRef.current?.querySelector<HTMLElement>('.op-topbar')
    if (!bar || typeof ResizeObserver === 'undefined') return undefined
    const measure = () => setTopBarHeight(bar.offsetHeight)
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(bar)
    return () => observer.disconnect()
  }, [])

  useEffect(() => {
    document.documentElement.setAttribute('data-nirmal-theme', getOpticalTheme(theme).colorScheme === 'light' ? 'paper' : 'mineral')
    applyLiteModeAttributes(liteMode)
  }, [theme, liteMode])

  useEffect(() => {
    document.documentElement.toggleAttribute('data-rendering', isInferring)
    return () => document.documentElement.removeAttribute('data-rendering')
  }, [isInferring])

  // Leaves 360px for the stage and chrome (a usable stage at 960x640), so the drawer never eats the viewer. The saved height is kept.
  const bottomMax = Math.max(PANEL_LIMITS.bottom.min, Math.min(PANEL_LIMITS.bottom.max, viewportHeight - 360))
  const drawerHeight = Math.max(PANEL_LIMITS.bottom.min, Math.min(bottomHeight, bottomMax))
  // The terminal sits 10px below the TopBar island. The TopBar starts 10px down the root, so its bottom is at topBarHeight + 10.
  const sizes = useMemo(() => ({
    '--op-left-bin-w': `${leftWidth}px`,
    '--op-right-deck-w': `${rightWidth}px`,
    '--op-bottom-drawer-h': `${drawerHeight}px`,
    '--op-terminal-top': `${topBarHeight + 20}px`,
  }) as CSSProperties, [leftWidth, rightWidth, drawerHeight, topBarHeight])
  const { connectionState, errorCount } = terminal
  const terminalStatus = useMemo(() => ({ connectionState, errorCount }), [connectionState, errorCount])

  return (
    <div ref={rootRef} className="op-studio-root" data-optical-theme={theme} data-workflow-mode={workflowMode} style={sizes}>
      <MemoScene theme={theme} workflowMode={workflowMode} isInferring={isInferring} style={sceneStyle} />
      <TopBar {...topBar} terminal={terminalStatus} />
      <div className="op-studio-body">
        {leftBinOpen ? (
          <div className="op-studio-left op-floating-island">
            <MediaBinSidebar connection={connection} />
          </div>
        ) : null}
        <Splitter
          containerRef={rootRef}
          cssVar="--op-left-bin-w"
          axis="x"
          direction={1}
          label="Resize Media Bin"
          valuePx={leftWidth}
          defaultPx={256}
          minPx={PANEL_LIMITS.left.min}
          maxPx={PANEL_LIMITS.left.max}
          open={leftBinOpen}
          onToggleOpen={(open) => themeStore.setState({ leftBinOpen: open })}
          foldArrows={['‹', '›']}
          onCommit={(px) => themeStore.setState({ leftBinWidthPx: px })}
        />
        <div className="op-studio-center op-floating-island op-stage-island">
          <OpticalStage connection={connection} workflowMode={workflowMode} />
        </div>
        <Splitter
          containerRef={rootRef}
          cssVar="--op-right-deck-w"
          axis="x"
          direction={-1}
          label="Resize specialist deck"
          valuePx={rightWidth}
          defaultPx={364}
          minPx={PANEL_LIMITS.right.min}
          maxPx={PANEL_LIMITS.right.max}
          open={rightDeckOpen}
          onToggleOpen={(open) => scenePrefsActions.setPanels({ rightDeckOpen: open })}
          foldArrows={['›', '‹']}
          onCommit={(px) => themeStore.setState({ rightDeckWidthPx: px })}
        />
        {rightDeckOpen ? (
          <div className="op-studio-right op-floating-island">
            <MemoSpecialistDeck
              connection={connection}
              workflowMode={workflowMode}
              onStartRestoreNow={onStartRestoreNow}
              onAddToQueue={onAddToQueue}
              onOpenModelHub={openModelHub}
            />
          </div>
        ) : null}
      </div>
      <LiveTerminalDrawer
        connection={connection}
        open={terminalOpen}
        onClose={() => themeStore.setState({ terminalOpen: false })}
        terminalState={terminal}
      />
      {notice ? (
        <div className="op-notice op-floating-island" role={notice.tone === 'error' ? 'alert' : 'status'} data-tone={notice.tone}>
          <span>{notice.message}</span>
          <button type="button" className="op-topbar-button" onClick={onDismissNotice}>Dismiss</button>
        </div>
      ) : null}
      {timelineOpen ? (
        <div className="op-studio-timeline op-floating-island">
          <MemoTimelineStrip
            connection={connection}
            isStillImage={isStillImage}
            activeDrawer={activeDrawer}
            onSelectDrawer={selectDrawer}
          />
        </div>
      ) : null}
      {activeDrawer !== 'none' ? (
        <Splitter
          containerRef={rootRef}
          cssVar="--op-bottom-drawer-h"
          axis="y"
          direction={-1}
          label="Resize bottom drawer"
          valuePx={drawerHeight}
          defaultPx={240}
          minPx={PANEL_LIMITS.bottom.min}
          maxPx={bottomMax}
          onCommit={(px) => themeStore.setState({ bottomDrawerHeightPx: px })}
        />
      ) : null}
      <div className="op-bottom-dock op-floating-island" hidden={isBottomDockHidden(activeDrawer, overnightRemaining)}>
        <OvernightQueueDrawer connection={connection} open={activeDrawer === 'queue'} onClose={closeDrawer} onOpenOutputFile={onOpenOutputFile} />
        <ProblemFinderDrawer open={activeDrawer === 'problems'} onClose={closeDrawer} onJumpToFrame={jumpToFrame} />
      </div>
    </div>
  )
}

export default Studio
