/**
 * Active Pipeline chips at the top of the deck. One click toggles any stage into or out of the
 * multi-stage run, so any combination of De-Mosaic, Deblur, Upscale and Subtitles can run together.
 */
import type { WorkflowMode } from '../scene/themes.ts'
import { getActiveStages, queueActions, useQueueStore } from '../stores/queueStore.ts'
import { shallowEqual } from '../stores/stageStore.ts'
import { InfoTip } from './controls.tsx'

const STAGE_CHIPS: ReadonlyArray<{ mode: WorkflowMode; label: string }> = [
  { mode: 'demosaic', label: 'De-Mosaic' },
  { mode: 'deblur', label: 'Deblur' },
  { mode: 'upscale', label: 'Upscale' },
  { mode: 'convert_subtitles', label: 'Subtitles' },
]

export function StageChainBar() {
  const focus = useQueueStore((state) => state.workflowMode)
  const activeStages = useQueueStore((state) => getActiveStages(state), shallowEqual)
  const convertEnabled = useQueueStore((state) => state.convertEnabled)
  const subtitlesEnabled = useQueueStore((state) => state.subtitlesEnabled)
  return (
    <div className="op-stage-chain" role="group" aria-label="Active pipeline">
      <div className="op-stage-chain-head">
        <span className="op-stage-chain-label">Active Pipeline</span>
        <InfoTip info="deck.pipeline" />
      </div>
      <div className="op-stage-chain-chips">
        {STAGE_CHIPS.map(({ mode, label }) => {
          // In Convert focus the Subtitles chip reports and sets subtitlesEnabled; Convert itself is the focus.
          const subtitleChip = mode === 'convert_subtitles' && focus === 'convert_subtitles'
          const on = subtitleChip ? subtitlesEnabled : activeStages.includes(mode)
          // A chip that is on cannot be removed when it is the last stage. Subtitles can go in Convert focus only while Convert still runs.
          const canTurnOff = subtitleChip ? convertEnabled || activeStages.length > 1 : activeStages.length > 1
          return (
            <button
              key={mode}
              type="button"
              className="op-stage-chip"
              data-stage={mode}
              data-focused={focus === mode ? 'true' : undefined}
              aria-pressed={on}
              disabled={on && !canTurnOff}
              title={on && !canTurnOff
                ? `${label} is the only stage in this pipeline`
                : on ? `${label} runs in this pipeline. Click to remove it.` : `Add ${label} to this pipeline`}
              onClick={() => (subtitleChip
                ? queueActions.setChain({ subtitlesEnabled: !subtitlesEnabled })
                : queueActions.toggleStageChain(mode))}
            >
              {on ? '✓ ' : ''}{label}
            </button>
          )
        })}
      </div>
    </div>
  )
}

export default StageChainBar
