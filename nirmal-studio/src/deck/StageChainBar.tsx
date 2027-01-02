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
  return (
    <div className="op-stage-chain" role="group" aria-label="Active pipeline">
      <div className="op-stage-chain-head">
        <span className="op-stage-chain-label">Active Pipeline</span>
        <InfoTip info="deck.pipeline" />
      </div>
      <div className="op-stage-chain-chips">
        {STAGE_CHIPS.map(({ mode, label }) => {
          const on = activeStages.includes(mode)
          return (
            <button
              key={mode}
              type="button"
              className="op-stage-chip"
              data-stage={mode}
              data-focused={focus === mode ? 'true' : undefined}
              aria-pressed={on}
              title={on ? `${label} runs in this pipeline. Click to remove it.` : `Add ${label} to this pipeline`}
              onClick={() => queueActions.toggleStageChain(mode)}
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
