/**
 * Right-hand inspector for all four workflow modes, organized as a ReCast-inspired
 * 3D turning tab deck (`rotateY` perspective switch) + tactile 3D launch island.
 */
import { useEffect, useRef, useState, type CSSProperties, type KeyboardEvent } from 'react'
import { IconFolder, IconRefresh } from '../components/StudioIcons.tsx'
import { ExecutionPlanPanel } from '../components/upscale/ExecutionPlanPanel.tsx'
import { OutputPreflightPanel } from '../components/upscale/OutputPreflightPanel.tsx'
import type { SpecialistDeckProps } from '../contracts/opticalStudioContract.ts'
import { pickOutputDirectory } from '../lib/upscalePicker.ts'
import type { WorkflowMode } from '../scene/themes.ts'
import { queueActions, queueStore, resolveUpscaleMode, useQueueStore } from '../stores/queueStore.ts'
import { shallowEqual, useStageStore } from '../stores/stageStore.ts'
import { useTimelineStore } from '../stores/timelineStore.ts'
import { InfoTip, Note, Section, Segmented, Toggle } from './controls.tsx'
import { ConvertSubtitlesSection, SubtitleSection } from './ConvertSubtitlesSection.tsx'
import { buildDeckChecks, pickerFailureMessage, readBuildContext, tabStepTarget, useLicenseAccepted } from './deckModel.tsx'
import { queueSources, submitDeck, type SubmitKind } from './deckSubmit.tsx'
import { FaceIdentitySection } from './FaceIdentitySection.tsx'
import { LoraSection } from './LoraSection.tsx'
import { ModelCards } from './ModelCards.tsx'
import { CoverageSection, PresetBar, RestorationTuningSection, SpliceSection, UpscaleTuningSection } from './RestorationPanels.tsx'
import { StageChainBar } from './StageChainBar.tsx'
import { useDeckRuntime } from './useDeckRuntime.tsx'

const TITLES: Record<WorkflowMode, string> = {
  demosaic: 'De-Mosaic',
  deblur: 'Deblur',
  upscale: 'Upscale',
  convert_subtitles: 'Convert & Subtitles',
}

type DeckTabId = 'models' | 'identity' | 'splice' | 'output'

interface DeckTabDef {
  id: DeckTabId
  label: string
}

function tabsForMode(mode: WorkflowMode): readonly DeckTabDef[] {
  if (mode === 'demosaic' || mode === 'deblur') {
    return [
      { id: 'models', label: 'Model & ROI' },
      { id: 'identity', label: 'Face & LoRA' },
      { id: 'splice', label: 'Splice' },
      { id: 'output', label: 'Output' },
    ]
  }
  if (mode === 'upscale') {
    return [
      { id: 'models', label: 'Upscaler' },
      { id: 'output', label: 'Output' },
    ]
  }
  return [
    { id: 'models', label: 'Convert & Subs' },
    { id: 'output', label: 'Output' },
  ]
}

/** Each tab's panel and tab share ids so assistive tech can pair them. */
const panelAttrs = (id: DeckTabId) => ({ id: `deck-panel-${id}`, role: 'tabpanel', 'aria-labelledby': `deck-tab-${id}` })

export function SpecialistDeck({
  connection, workflowMode, onStartRestoreNow, onAddToQueue, onOpenModelHub, className,
}: SpecialistDeckProps) {
  const config = useQueueStore((s) => ({
    workflowMode: s.workflowMode, coverageMode: s.coverageMode, sensitivity: s.sensitivity,
    spliceMode: s.spliceMode, performanceMode: s.performanceMode, strictAutoRevert: s.strictAutoRevert,
    restoration: s.restoration, faceIdentity: s.faceIdentity, loraModules: s.loraModules,
    upscale: s.upscale, subtitle: s.subtitle, convert: s.convert, output: s.output,
    chainUpscale: s.chainUpscale, chainSubtitles: s.chainSubtitles, chainDeblur: s.chainDeblur,
    convertEnabled: s.convertEnabled, subtitlesEnabled: s.subtitlesEnabled,
  }), shallowEqual)
  const media = useStageStore((s) => s.activeMedia)
  const binCount = useStageStore((s) => s.mediaBin.length)
  // One shallow-compared slice: brush, propagation and crop edits re-render the checks, nothing else does.
  const stage = useStageStore((s) => ({ manualStrokes: s.manualStrokes, propagateMode: s.propagateMode, cropBox: s.cropBox }), shallowEqual)
  const timelineEdited = useTimelineStore((s) => s.spans.some((span) => !span.included)
    || (s.totalFrames > 0 && (s.trimInFrame > 0 || s.trimOutFrame < s.totalFrames - 1)))
  const { capabilities, statuses } = useDeckRuntime(connection)
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState<{ ok: boolean; text: string } | null>(null)
  const [tab, setTab] = useState<DeckTabId>('models')
  const [turnDir, setTurnDir] = useState<1 | -1>(1)
  const [turnTick, setTurnTick] = useState(0)
  const tablistRef = useRef<HTMLDivElement>(null)

  const tabs = tabsForMode(workflowMode)
  const activeTabIndex = Math.max(0, tabs.findIndex((t) => t.id === tab))
  const resolvedTab = tabs[activeTabIndex]?.id ?? 'models'

  useEffect(() => {
    queueActions.setWorkflowMode(workflowMode)
  }, [workflowMode])

  useEffect(() => {
    if (!tabs.some((t) => t.id === tab)) {
      setTab('models')
    }
  }, [tab, tabs])

  const selectTab = (next: DeckTabId) => {
    const nextIdx = tabs.findIndex((t) => t.id === next)
    if (nextIdx < 0 || nextIdx === activeTabIndex) return
    setTurnDir(nextIdx > activeTabIndex ? 1 : -1)
    setTab(next)
    setTurnTick((n) => n + 1)
  }

  const onTabKeyDown = (event: KeyboardEvent<HTMLButtonElement>, index: number) => {
    const target = tabStepTarget(event.key, index, tabs.length)
    if (target === null) return
    event.preventDefault()
    selectTab(tabs[target]!.id)
    tablistRef.current?.querySelectorAll<HTMLButtonElement>('[role="tab"]')[target]?.focus()
  }

  const licenseOk = useLicenseAccepted()
  const queue = { ...queueStore.getState(), ...config, workflowMode }
  const mode = resolveUpscaleMode(queue)
  const checks = buildDeckChecks({
    connection, queue, activeMedia: media, context: readBuildContext(licenseOk, stage), timelineEdited,
  })
  const blocked = checks.filter((check) => check.status === 'blocked')
  const converting = workflowMode === 'convert_subtitles'
  const restoring = workflowMode === 'demosaic' || workflowMode === 'deblur'
  const queueCount = binCount > 0 ? queueSources().length : 0
  const encoders = capabilities.state === 'loaded'
    ? capabilities.value.media_tools.ffmpeg_features.video_encoders
    : null

  const browse = async (key: 'output_root' | 'temp_root') => {
    const result = await pickOutputDirectory(key === 'output_root' ? 'Choose output folder' : 'Choose temp folder')
    const path = result.paths[0]
    if (result.status === 'selected' && path) queueActions.setOutput({ ...queueStore.getState().output, [key]: path })
    else if (result.status !== 'cancelled') setMessage({ ok: false, text: pickerFailureMessage(result) })
  }

  const submit = async (kind: SubmitKind) => {
    setBusy(true)
    setMessage(null)
    try {
      const result = await submitDeck(connection, kind)
      setMessage({ ok: result.ok, text: result.message })
      if (result.ok) (kind === 'now' ? onStartRestoreNow : onAddToQueue)?.()
    } catch (error) {
      setMessage({ ok: false, text: error instanceof Error ? error.message : 'Submission failed.' })
    } finally {
      setBusy(false)
    }
  }

  return (
    <aside
      className={['op-specialist-deck', className].filter(Boolean).join(' ')}
      data-testid="specialist-deck"
      data-mode={workflowMode}
      aria-label={`${TITLES[workflowMode]} settings`}
    >
      <header className="op-deck-header">
        <div className="op-deck-header-top">
          <h2 className="op-deck-title">{TITLES[workflowMode]} &amp; settings</h2>
          <button
            type="button"
            className="op-deck-reset"
            title="Reset inspector settings to defaults"
            onClick={() => {
              // Keeps queued work, Overnight Mode and the chosen folders; only inspector settings reset.
              queueActions.resetSettings()
              queueActions.setWorkflowMode(workflowMode)
            }}
          >
            <IconRefresh size={13} />
            <span>Reset</span>
          </button>
        </div>
        <StageChainBar />
        {!converting && <PresetBar />}
        <div
          ref={tablistRef}
          className="op-deck-tabs"
          role="tablist"
          aria-label="Inspector sections"
          style={{ '--op-tab-count': tabs.length, '--op-tab-idx': activeTabIndex } as CSSProperties}
        >
          <span className="op-deck-tab-ind" aria-hidden="true" />
          {tabs.map((item, index) => (
            <button
              key={item.id}
              id={`deck-tab-${item.id}`}
              type="button"
              role="tab"
              aria-selected={resolvedTab === item.id}
              aria-controls={`deck-panel-${item.id}`}
              tabIndex={resolvedTab === item.id ? 0 : -1}
              className="op-deck-tab"
              onClick={() => selectTab(item.id)}
              onKeyDown={(event) => onTabKeyDown(event, index)}
            >
              {item.label}
            </button>
          ))}
        </div>
      </header>

      <div
        className="op-deck-scroll"
        data-turn-key={turnTick}
        style={{ '--op-turn-dir': turnDir } as CSSProperties}
      >
        <div className="op-deck-pane" data-pane-active={resolvedTab === 'models'} {...panelAttrs('models')}>
          {converting ? (
            <ConvertSubtitlesSection checks={checks} availableEncoders={encoders} />
          ) : (
            <>
              {restoring && (
                <>
                  <CoverageSection />
                  {(workflowMode === 'deblur' || config.chainDeblur) && (
                    <ModelCards slot="blur" statuses={statuses} licenseOk={licenseOk} onOpenModelHub={onOpenModelHub} />
                  )}
                  <ModelCards slot="restoration" statuses={statuses} licenseOk={licenseOk} onOpenModelHub={onOpenModelHub} />
                  <RestorationTuningSection />
                </>
              )}
              {(workflowMode === 'upscale' || config.chainUpscale) && (
                <>
                  <ModelCards slot="upscale" statuses={statuses} licenseOk={licenseOk} onOpenModelHub={onOpenModelHub} />
                  <UpscaleTuningSection />
                </>
              )}
              <Section id="chain" title="Also run" info="also.run">
                {restoring && (
                  <Toggle
                    label="Upscale after restoring"
                    checked={config.chainUpscale}
                    onChange={(chainUpscale) => queueActions.setChain({ chainUpscale })}
                  />
                )}
                <Toggle
                  label="Generate English subtitles"
                  checked={config.chainSubtitles}
                  onChange={(chainSubtitles) => queueActions.setChain({ chainSubtitles })}
                />
                <SubtitleSection checks={checks} />
              </Section>
            </>
          )}
        </div>

        {restoring && (
          <div className="op-deck-pane" data-pane-active={resolvedTab === 'identity'} {...panelAttrs('identity')}>
            <FaceIdentitySection />
            <LoraSection connection={connection} />
          </div>
        )}

        {restoring && (
          <div className="op-deck-pane" data-pane-active={resolvedTab === 'splice'} {...panelAttrs('splice')}>
            <SpliceSection />
          </div>
        )}

        <div className="op-deck-pane" data-pane-active={resolvedTab === 'output'} {...panelAttrs('output')}>
          <div className="op-quick-output-card">
            <div className="op-quick-output-head">
              <strong>Export destination</strong><InfoTip info="deck.destination" />
              <button type="button" className="op-button" onClick={() => void browse('output_root')}>
                <IconFolder size={13} />
                <span>Browse</span>
              </button>
            </div>
            <input
              type="text"
              className="op-quick-output-input"
              aria-label="Output folder path"
              placeholder="F:\Renders\NirmalOutput"
              value={config.output.output_root ?? ''}
              onChange={(e) => queueActions.setOutput({ ...config.output, output_root: e.currentTarget.value })}
            />
            <Segmented
              label="Quick container" info="output.container"
              value={config.output.container}
              options={[
                { value: 'auto', label: 'Auto' },
                { value: 'mkv', label: 'MKV' },
                { value: 'mp4', label: 'MP4' },
              ]}
              onChange={(container) => queueActions.setOutput({ ...config.output, container })}
            />
          </div>
          <Section id="output" title="Output Preflight" defaultOpen={false} info="output.section">
            <OutputPreflightPanel
              settings={config.output}
              preflightChecks={checks}
              availableVideoEncoders={encoders}
              mode={mode ?? undefined}
              onSettingsChange={queueActions.setOutput}
              onBrowseOutputRoot={() => void browse('output_root')}
              onBrowseTempRoot={() => void browse('temp_root')}
            />
          </Section>
          {mode && (
            <Section id="plan" title="Execution Plan" defaultOpen={false} info="output.plan">
              <ExecutionPlanPanel
                mode={mode}
                upscale={config.upscale}
                subtitle={config.subtitle}
                output={config.output}
                sourceCount={queueCount}
                recursive={false}
                capabilities={capabilities}
              />
            </Section>
          )}
        </div>
      </div>

      <footer className="op-deck-cta">
        <div className="op-cta-buttons">
          <button
            type="button"
            className="op-cta-primary"
            data-action="restore-now"
            disabled={busy || blocked.length > 0}
            onClick={() => void submit('now')}
          >
            {converting ? 'Convert Now' : workflowMode === 'upscale' ? 'Upscale Now' : 'Restore Now'}
          </button>
          <button
            type="button"
            className="op-button op-cta-secondary"
            data-action="add-to-queue"
            disabled={busy || blocked.length > 0 || media?.mediaKind !== 'video'}
            onClick={() => void submit('queue')}
          >
            Add to Queue{queueCount > 1 ? ` (${queueCount})` : ''}
          </button>
        </div>
        {blocked.length > 0 && (
          <Note tone="warning">{blocked[0]!.label}: {blocked[0]!.detail}</Note>
        )}
        {message && <Note tone={message.ok ? 'info' : 'error'}>{message.text}</Note>}
      </footer>
    </aside>
  )
}
export default SpecialistDeck
