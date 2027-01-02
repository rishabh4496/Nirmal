/** Reuses the existing converter card and Faster-Whisper panel against the queue store. */
import { ConvertStageCard } from '../components/ConvertStageCard.tsx'
import { SubtitleWorkflowPanel } from '../components/upscale/SubtitleWorkflowPanel.tsx'
import type { PreflightCheck } from '../components/upscale/types.ts'
import { queueActions, resolveUpscaleMode, useQueueStore } from '../stores/queueStore.ts'
import { useStageStore } from '../stores/stageStore.ts'
import { Section, Toggle } from './controls.tsx'

export function SubtitleSection({ checks }: { checks: PreflightCheck[] }) {
  const mode = useQueueStore(resolveUpscaleMode)
  const subtitle = useQueueStore((s) => s.subtitle)
  const output = useQueueStore((s) => s.output)
  if (!mode || !mode.includes('subtitle')) return null
  return (
    <SubtitleWorkflowPanel
      mode={mode}
      settings={subtitle}
      outputContainer={output.container}
      readinessChecks={checks}
      onSettingsChange={queueActions.setSubtitle}
      onOutputContainerChange={(container) => queueActions.setOutput({ ...output, container })}
    />
  )
}

export function ConvertSubtitlesSection({ checks, availableEncoders }: {
  checks: PreflightCheck[]
  availableEncoders: string[] | null
}) {
  const convertEnabled = useQueueStore((s) => s.convertEnabled)
  const subtitlesEnabled = useQueueStore((s) => s.subtitlesEnabled)
  const convert = useQueueStore((s) => s.convert)
  const sizeBytes = useStageStore((s) => s.activeMedia?.sizeBytes ?? null)

  return (
    <>
      <ConvertStageCard
        enabled={convertEnabled}
        onToggle={(enabled) => queueActions.setChain({ convertEnabled: enabled })}
        settings={convert}
        onChange={queueActions.setConvert}
        sourceSizeBytes={sizeBytes}
        availableEncoders={availableEncoders}
      />
      <Section id="subtitles" title="Subtitles" summary={subtitlesEnabled ? 'Faster-Whisper' : 'Off'} info="subtitles.section">
        <Toggle
          label="Generate subtitles with Faster-Whisper"
          info="subtitles.toggle"
          checked={subtitlesEnabled}
          onChange={(enabled) => queueActions.setChain({ subtitlesEnabled: enabled })}
        />
        <SubtitleSection checks={checks} />
      </Section>
    </>
  )
}
