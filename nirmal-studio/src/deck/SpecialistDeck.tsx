/**
 * Right-hand inspector for all four workflow modes.
 *
 * The deck submits jobs itself. `onStartRestoreNow` / `onAddToQueue` fire after Core has
 * accepted the work, so a parent should use them for UI follow-up and must not resubmit.
 */
import { useEffect, useState } from 'react'
import { ExecutionPlanPanel } from '../components/upscale/ExecutionPlanPanel.tsx'
import { OutputPreflightPanel } from '../components/upscale/OutputPreflightPanel.tsx'
import type { SpecialistDeckProps } from '../contracts/opticalStudioContract.ts'
import { licenseAccepted } from '../lib/licenseAcceptance.ts'
import { pickOutputDirectory } from '../lib/upscalePicker.ts'
import { queueActions, queueStore, resolveUpscaleMode, useQueueStore } from '../stores/queueStore.ts'
import { shallowEqual, useStageStore } from '../stores/stageStore.ts'
import { useTimelineStore } from '../stores/timelineStore.ts'
import { Note, Section, Toggle } from './controls.tsx'
import { ConvertSubtitlesSection, SubtitleSection } from './ConvertSubtitlesSection.tsx'
import { buildDeckChecks, readBuildContext } from './deckModel.tsx'
import { queueSources, submitDeck, type SubmitKind } from './deckSubmit.tsx'
import { FaceIdentitySection } from './FaceIdentitySection.tsx'
import { LoraSection } from './LoraSection.tsx'
import { ModelCards } from './ModelCards.tsx'
import { CoverageSection, PresetBar, SpliceSection } from './RestorationPanels.tsx'
import { useDeckRuntime } from './useDeckRuntime.tsx'

const TITLES = { demosaic: 'De-Mosaic', deblur: 'Deblur', upscale: 'Upscale', convert_subtitles: 'Convert & Subtitles' }

export function SpecialistDeck({
  connection, workflowMode, onStartRestoreNow, onAddToQueue, onOpenModelHub, className,
}: SpecialistDeckProps) {
  // Everything that feeds the request, excluding batch progress and countdown ticks.
  const config = useQueueStore((s) => ({
    workflowMode: s.workflowMode, coverageMode: s.coverageMode, sensitivity: s.sensitivity,
    spliceMode: s.spliceMode, performanceMode: s.performanceMode, strictAutoRevert: s.strictAutoRevert,
    restoration: s.restoration, faceIdentity: s.faceIdentity, loraModules: s.loraModules,
    upscale: s.upscale, subtitle: s.subtitle, convert: s.convert, output: s.output,
    chainUpscale: s.chainUpscale, chainSubtitles: s.chainSubtitles,
    convertEnabled: s.convertEnabled, subtitlesEnabled: s.subtitlesEnabled,
  }), shallowEqual)
  const media = useStageStore((s) => s.activeMedia)
  const binCount = useStageStore((s) => s.mediaBin.length)
  // Subscribed so checks refresh after painting; the values are read through readBuildContext.
  useStageStore((s) => s.manualStrokes.length)
  useStageStore((s) => s.propagateMode)
  const timelineEdited = useTimelineStore((s) => s.spans.some((span) => !span.included)
    || (s.totalFrames > 0 && (s.trimInFrame > 0 || s.trimOutFrame < s.totalFrames - 1)))
  const { capabilities, statuses } = useDeckRuntime(connection)
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState<{ ok: boolean; text: string } | null>(null)

  useEffect(() => {
    queueActions.setWorkflowMode(workflowMode)
  }, [workflowMode])

  const licenseOk = licenseAccepted()
  // The prop wins during the first render, before the effect above has synced the store.
  const queue = { ...queueStore.getState(), ...config, workflowMode }
  const mode = resolveUpscaleMode(queue)
  const checks = buildDeckChecks({
    connection, queue, activeMedia: media, context: readBuildContext(licenseOk), timelineEdited,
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
    else if (result.status !== 'cancelled') setMessage({ ok: false, text: result.message ?? 'The picker is unavailable.' })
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
      <div className="op-deck-scroll">
        {converting ? (
          <ConvertSubtitlesSection checks={checks} availableEncoders={encoders} />
        ) : (
          <>
            <PresetBar />
            {restoring && (
              <>
                <CoverageSection />
                {workflowMode === 'deblur' && (
                  <ModelCards slot="blur" statuses={statuses} licenseOk={licenseOk} onOpenModelHub={onOpenModelHub} />
                )}
                <ModelCards slot="restoration" statuses={statuses} licenseOk={licenseOk} onOpenModelHub={onOpenModelHub} />
              </>
            )}
            {(workflowMode === 'upscale' || config.chainUpscale) && (
              <ModelCards slot="upscale" statuses={statuses} licenseOk={licenseOk} onOpenModelHub={onOpenModelHub} />
            )}
            <Section id="chain" title="Also run">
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
            {restoring && (
              <>
                <FaceIdentitySection />
                <LoraSection connection={connection} />
                <SpliceSection />
              </>
            )}
          </>
        )}
        <Section id="output" title="Output Preflight">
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
          <Section id="plan" title="Execution Plan" defaultOpen={false}>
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
      <footer className="op-deck-cta">
        {blocked.length > 0 && <Note tone="warning">{blocked[0]!.label}: {blocked[0]!.detail}</Note>}
        {message && <Note tone={message.ok ? 'info' : 'error'}>{message.text}</Note>}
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
          className="op-button"
          data-action="add-to-queue"
          disabled={busy || blocked.length > 0 || media?.mediaKind !== 'video'}
          onClick={() => void submit('queue')}
        >
          Add to Queue{queueCount > 1 ? ` (${queueCount})` : ''}
        </button>
      </footer>
    </aside>
  )
}
export default SpecialistDeck
