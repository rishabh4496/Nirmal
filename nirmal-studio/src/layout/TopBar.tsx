import { lazy, Suspense, type ReactNode } from 'react'
import {
  IconBolt,
  IconDownload,
  IconFilm,
  IconScan,
  IconSettings,
  IconSpark,
  IconSubtitles,
  IconTerminal,
  IconWand,
} from '../components/StudioIcons.tsx'
import { TopBarGpuPill, type TopBarGpuPillProps } from '../components/TopBarGpuPill.tsx'
import { UpdateNotificationBanner, type UpdateNotificationBannerProps } from '../components/UpdateNotificationBanner.tsx'
import type { LogConnectionState } from '../lib/logClient.ts'
import { CONNECTION_LABELS, connectionTone, formatErrorBadge } from '../lib/terminalView.ts'
import { scenePrefsActions, useScenePrefs } from '../scene/scenePrefsStore.ts'
import {
  OPTICAL_THEMES,
  WORKFLOW_MODE_ACCENTS,
  isOpticalThemeId,
  shouldPauseOpticalScene,
  type WorkflowMode,
} from '../scene/themes.ts'
import { getActiveStages, pendingCountsByStage, queueActions, useQueueStore } from '../stores/queueStore.ts'
import { shallowEqual } from '../stores/stageStore.ts'
import { useTelemetryStore } from '../stores/telemetryStore.ts'
import { themeActions, themeStore, useThemeStore } from '../stores/themeStore.ts'
import { LayoutPopoverMenu, SceneEffectsPopoverMenu, ThemeCardsPopoverMenu } from './TopBarMenus.tsx'

const StudioEmblem = lazy(() => import('../components/StudioEmblem'))

export const WORKFLOW_MODES: readonly WorkflowMode[] = ['demosaic', 'deblur', 'upscale', 'convert_subtitles']

const MODE_ICONS: Readonly<Record<WorkflowMode, ReactNode>> = {
  demosaic: <IconScan size={15} />,
  deblur: <IconWand size={15} />,
  upscale: <IconSpark size={15} />,
  convert_subtitles: <IconSubtitles size={15} />,
}

export interface TopBarProps {
  gpu: Omit<TopBarGpuPillProps, 'selfPoll' | 'onOpenSystem'>
  update: UpdateNotificationBannerProps
}

/** Live log state lifted by Studio: only the status dot and the error badge read it. */
export interface TopBarTerminalStatus {
  connectionState: LogConnectionState
  errorCount: number
}

const OFFLINE_TERMINAL: TopBarTerminalStatus = { connectionState: 'offline', errorCount: 0 }

export function TopBar({ gpu, update, terminal = OFFLINE_TERMINAL }: TopBarProps & { terminal?: TopBarTerminalStatus }) {
  const theme = useThemeStore((state) => state.theme)
  const leftBinOpen = useThemeStore((state) => state.leftBinOpen)
  const modelHubOpen = useThemeStore((state) => state.modelHubOpen)
  const terminalOpen = useThemeStore((state) => state.terminalOpen)
  const inferring = useTelemetryStore((state) => state.isInferring)
  const workflowMode = useQueueStore((state) => state.workflowMode)
  const activeStages = useQueueStore((state) => getActiveStages(state), shallowEqual)
  const pendingByStage = useQueueStore((state) => pendingCountsByStage(state.batches), shallowEqual)
  const liteMode = useScenePrefs((state) => state.liteMode)
  const isProcessing = gpu.isProcessing === true
  // Inference only pauses the emblem loop (`paused`); its WebGL context survives the job. Only Lite tears it down.
  const emblemPaused = shouldPauseOpticalScene({ isInferring: isProcessing, paused: liteMode, theme })

  return (
    <header className="op-topbar">
      <div className="op-topbar-group op-topbar-brand">
        <Suspense fallback={<span className="emblem-fallback" aria-hidden="true" />}>
          <StudioEmblem paused={emblemPaused} suspendWebgl={liteMode} />
        </Suspense>
        <div className="op-brand-lockup">
          <strong className="op-topbar-title">Nirmal Studio</strong>
          <small className="op-brand-tag">Optical Prism v2</small>
        </div>
        <button
          type="button"
          className="op-topbar-button"
          aria-pressed={leftBinOpen}
          title={leftBinOpen ? 'Hide Media Bin shelf' : 'Show Media Bin shelf'}
          onClick={() => themeStore.setState({ leftBinOpen: !leftBinOpen })}
        >
          <IconFilm size={15} />
          <span>Media Bin</span>
        </button>
      </div>

      <nav className="op-topbar-group op-mode-pills" aria-label="Workflow mode">
        {WORKFLOW_MODES.map((mode) => {
          const active = workflowMode === mode
          const chained = activeStages.includes(mode)
          const label = WORKFLOW_MODE_ACCENTS[mode].label
          return (
            <span key={mode} className="op-mode-pill-wrap">
              <button
                type="button"
                className="op-mode-pill"
                data-mode={mode}
                data-chained={chained && activeStages.length > 1 ? 'true' : undefined}
                aria-pressed={active}
                title="Focus this stage. Shift or Ctrl+click adds it to the pipeline."
                onClick={(event) => {
                  if (event.shiftKey || event.ctrlKey || event.metaKey) queueActions.toggleStageChain(mode)
                  else queueActions.focusStage(mode)
                }}
              >
                {MODE_ICONS[mode]}
                <span>{label}</span>
                {(pendingByStage[mode] ?? 0) > 0 && (
                  <b className="op-mode-count" aria-label={`${pendingByStage[mode]} active in queue for ${label}`}>{pendingByStage[mode]}</b>
                )}
              </button>
              <button
                type="button"
                className="op-mode-chain-toggle"
                aria-pressed={chained}
                disabled={chained && activeStages.length === 1}
                aria-label={`Include ${label} in multi-stage pipeline`}
                title={`Combine ${label} with active pipeline (+ / Ctrl+Click)`}
                onClick={() => queueActions.toggleStageChain(mode)}
              >
                {chained ? '✓' : '+'}
              </button>
            </span>
          )
        })}
        {activeStages.length > 1 && (
          <span
            className="op-pipeline-chain"
            title={`Multi-stage pipeline: ${activeStages.map((stage) => WORKFLOW_MODE_ACCENTS[stage].label).join(' → ')}`}
          >
            {activeStages.length} stages
          </span>
        )}
      </nav>

      <div className="op-topbar-group op-topbar-actions">
        <TopBarGpuPill {...gpu} selfPoll={false} onOpenSystem={() => themeStore.setState({ preferencesOpen: true })} />
        <LayoutPopoverMenu />
        <button
          type="button"
          className="op-topbar-button op-lite-toggle"
          aria-pressed={liteMode}
          title={liteMode ? 'Lite mode is on (3D scene & blur paused). Click to restore 3D glass.' : 'Lite mode: turn 3D background and glass blur off'}
          onClick={() => scenePrefsActions.setLiteMode(!liteMode)}
        >
          <IconBolt size={14} />
          <span className="op-menu-label">Lite</span>
        </button>
        <SceneEffectsPopoverMenu />
        <ThemeCardsPopoverMenu />
        {/* Accessible & Visual-QA synchronized native select mirror */}
        <select
          className="visually-hidden op-topbar-select"
          aria-label="Optical Prism theme"
          tabIndex={-1}
          value={theme}
          onChange={(event) => {
            if (isOpticalThemeId(event.target.value)) themeStore.setState({ theme: event.target.value })
          }}
        >
          {OPTICAL_THEMES.map((item) => (
            <option key={item.id} value={item.id}>{item.label}</option>
          ))}
        </select>
        <button
          type="button"
          className="op-topbar-button"
          aria-expanded={modelHubOpen}
          aria-haspopup="dialog"
          onClick={() => themeStore.setState({ modelHubOpen: !modelHubOpen })}
        >
          <IconDownload size={15} />
          <span>Model Hub</span>
        </button>
        <button
          type="button"
          className="op-topbar-button op-terminal-tab"
          aria-pressed={terminalOpen}
          title={`Terminal · ${CONNECTION_LABELS[terminal.connectionState]}${terminal.errorCount > 0 ? ` · ${terminal.errorCount} errors` : ''}`}
          onClick={() => themeActions.setTerminalOpen(!terminalOpen)}
        >
          <IconTerminal size={15} />
          <span className="op-menu-label">Terminal</span>
          <span
            className="op-terminal-dot"
            data-tone={connectionTone(terminal.connectionState)}
            data-pulse={inferring}
            aria-hidden="true"
          />
          {terminal.errorCount > 0 && (
            <b className="op-mode-count op-terminal-err-badge">{formatErrorBadge(terminal.errorCount)}</b>
          )}
        </button>
        <button
          type="button"
          className="op-topbar-button op-icon-only"
          aria-label="Preferences"
          title="Preferences"
          onClick={() => themeStore.setState({ preferencesOpen: true })}
        >
          <IconSettings size={15} />
        </button>
      </div>

      <div className="op-topbar-banner">
        <UpdateNotificationBanner {...update} />
      </div>
    </header>
  )
}

export default TopBar
