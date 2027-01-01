import { lazy, Suspense } from 'react'
import { IconFilm, IconSettings, IconDownload } from '../components/StudioIcons'
import { TopBarGpuPill, type TopBarGpuPillProps } from '../components/TopBarGpuPill'
import { UpdateNotificationBanner, type UpdateNotificationBannerProps } from '../components/UpdateNotificationBanner'
import { OPTICAL_THEMES, WORKFLOW_MODE_ACCENTS, isOpticalThemeId, shouldPauseOpticalScene, type WorkflowMode } from '../scene/themes'
import { queueStore, useQueueStore } from '../stores/queueStore'
import { themeStore, useThemeStore } from '../stores/themeStore'

// The emblem is the only startup consumer of three.js; load it after the shell paints.
const StudioEmblem = lazy(() => import('../components/StudioEmblem'))

export const WORKFLOW_MODES: readonly WorkflowMode[] = ['demosaic', 'deblur', 'upscale', 'convert_subtitles']

export interface TopBarProps {
  gpu: Omit<TopBarGpuPillProps, 'selfPoll' | 'onOpenSystem'>
  update: UpdateNotificationBannerProps
}

export function TopBar({ gpu, update }: TopBarProps) {
  const theme = useThemeStore((state) => state.theme)
  const leftBinOpen = useThemeStore((state) => state.leftBinOpen)
  const modelHubOpen = useThemeStore((state) => state.modelHubOpen)
  const workflowMode = useQueueStore((state) => state.workflowMode)
  const isProcessing = gpu.isProcessing === true
  const emblemPaused = shouldPauseOpticalScene({ isInferring: isProcessing, theme })

  return (
    <header className="op-topbar">
      <div className="op-topbar-group op-topbar-brand">
        <Suspense fallback={null}>
          <StudioEmblem paused={emblemPaused} suspendWebgl={isProcessing} />
        </Suspense>
        <strong className="op-topbar-title">Nirmal Studio</strong>
        <button
          type="button"
          className="op-topbar-button"
          aria-pressed={leftBinOpen}
          onClick={() => themeStore.setState({ leftBinOpen: !leftBinOpen })}
        >
          <IconFilm size={14} />
          <span>Media Bin</span>
        </button>
      </div>

      <nav className="op-topbar-group op-mode-pills" aria-label="Workflow mode">
        {WORKFLOW_MODES.map((mode) => (
          <button
            key={mode}
            type="button"
            className="op-mode-pill"
            data-mode={mode}
            aria-pressed={workflowMode === mode}
            style={workflowMode === mode ? { borderColor: WORKFLOW_MODE_ACCENTS[mode].hex, background: WORKFLOW_MODE_ACCENTS[mode].softRgba } : undefined}
            onClick={() => queueStore.setState({ workflowMode: mode })}
          >
            {WORKFLOW_MODE_ACCENTS[mode].label}
          </button>
        ))}
      </nav>

      <div className="op-topbar-group op-topbar-actions">
        <TopBarGpuPill {...gpu} selfPoll={false} onOpenSystem={() => themeStore.setState({ preferencesOpen: true })} />
        <button
          type="button"
          className="op-topbar-button"
          aria-expanded={modelHubOpen}
          aria-haspopup="dialog"
          onClick={() => themeStore.setState({ modelHubOpen: !modelHubOpen })}
        >
          <IconDownload size={14} />
          <span>Model Hub</span>
        </button>
        <select
          className="op-topbar-select"
          aria-label="Optical Prism theme"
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
          aria-label="Preferences"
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
